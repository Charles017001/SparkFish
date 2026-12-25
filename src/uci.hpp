/**
 * @file uci.hpp
 * @version SparkFish 4.1 Alpha
 * @brief SparkFish C++20 Chess Engine - UCI Protocol Assembly,
 *        Dynamic Time Management, Polyglot (.bin) Opening Book Loader & Binary Search,
 *        Multi-Threaded Lazy SMP, MultiPV Root-Move Search, WDL Sigmoid Model & NUMA Policy.
 * @standard C++20 (-std=c++20 / /std:c++20)
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#pragma once

#include "position.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace valkyrie::uci {

#if defined(_WIN32)
    // Windows worker threads default to a 1 MB stack, which risks overflow in deep search; allocate 8 MB to match /STACK:8388608
    class LargeStackThread {
    public:
        LargeStackThread() noexcept = default;

        template <typename Fn>
        explicit LargeStackThread(Fn&& fn) {
            using Func = std::decay_t<Fn>;
            auto* f = new Func(std::forward<Fn>(fn));
            unsigned tid = 0;
            uintptr_t h = _beginthreadex(
                nullptr,
                8U * 1024U * 1024U,
                [](void* arg) -> unsigned {
                    std::unique_ptr<Func> ptr(static_cast<Func*>(arg));
                    (*ptr)();
                    return 0U;
                },
                f,
                0U,
                &tid
            );
            if (h == 0) {
                delete f;
                throw std::runtime_error("Failed to create 8MB-stack worker thread");
            }
            handle_ = reinterpret_cast<HANDLE>(h);
        }

        ~LargeStackThread() {
            if (joinable()) std::terminate();
        }

        LargeStackThread(const LargeStackThread&) = delete;
        LargeStackThread& operator=(const LargeStackThread&) = delete;

        LargeStackThread(LargeStackThread&& other) noexcept : handle_(other.handle_) {
            other.handle_ = nullptr;
        }

        LargeStackThread& operator=(LargeStackThread&& other) noexcept {
            if (this != &other) {
                if (joinable()) std::terminate();
                handle_ = other.handle_;
                other.handle_ = nullptr;
            }
            return *this;
        }

        [[nodiscard]] bool joinable() const noexcept { return handle_ != nullptr; }

        void join() {
            if (handle_ != nullptr) {
                WaitForSingleObject(handle_, INFINITE);
                CloseHandle(handle_);
                handle_ = nullptr;
            }
        }

    private:
        HANDLE handle_ = nullptr;
    };
#else
    // Explicitly allocate an 8 MB stack on POSIX (Linux / macOS / Android) to avoid stack overflow on macOS (512 KB) or Android (1 MB)
    class LargeStackThread {
    public:
        LargeStackThread() noexcept = default;

        template <typename Fn>
        explicit LargeStackThread(Fn&& fn) {
            using Func = std::decay_t<Fn>;
            auto* f = new Func(std::forward<Fn>(fn));
            pthread_attr_t attr{};
            pthread_attr_init(&attr);
            constexpr size_t kStackSize = 8U * 1024U * 1024U;
            (void)pthread_attr_setstacksize(&attr, kStackSize);
            const int rc = pthread_create(
                &thread_,
                &attr,
                [](void* arg) -> void* {
                    std::unique_ptr<Func> ptr(static_cast<Func*>(arg));
                    (*ptr)();
                    return nullptr;
                },
                f
            );
            pthread_attr_destroy(&attr);
            if (rc != 0) {
                delete f;
                throw std::runtime_error("Failed to create 8MB-stack POSIX worker thread");
            }
            active_ = true;
        }

        ~LargeStackThread() {
            if (joinable()) std::terminate();
        }

        LargeStackThread(const LargeStackThread&) = delete;
        LargeStackThread& operator=(const LargeStackThread&) = delete;

        LargeStackThread(LargeStackThread&& other) noexcept
            : thread_(other.thread_), active_(other.active_) {
            other.active_ = false;
        }

        LargeStackThread& operator=(LargeStackThread&& other) noexcept {
            if (this != &other) {
                if (joinable()) std::terminate();
                thread_ = other.thread_;
                active_ = other.active_;
                other.active_ = false;
            }
            return *this;
        }

        [[nodiscard]] bool joinable() const noexcept { return active_; }

        void join() {
            if (active_) {
                (void)pthread_join(thread_, nullptr);
                active_ = false;
            }
        }

    private:
        pthread_t thread_{};
        bool      active_ = false;
    };
#endif

// Big-endian byte-swap helpers (for parsing Polyglot .bin opening books)
[[nodiscard]] constexpr uint16_t bswap16(uint16_t v) noexcept {
    return static_cast<uint16_t>((v >> 8U) | (v << 8U));
}

[[nodiscard]] constexpr uint32_t bswap32(uint32_t v) noexcept {
    return ((v & 0x000000FFU) << 24U) |
           ((v & 0x0000FF00U) <<  8U) |
           ((v & 0x00FF0000U) >>  8U) |
           ((v & 0xFF000000U) >> 24U);
}

// ============================================================================
// 1. Polyglot Opening Book (.bin): 64-bit Zobrist Key & 16-Byte Binary Search Loader
// ============================================================================

namespace polyglot {

// Standard Polyglot 781-entry 64-bit Zobrist random table (Fabien Letouzey / Polyglot specification)
// Layout:
//   [  0 .. 767] : 12 piece kinds (bp=0, wp=1, bn=2, wn=3, bb=4, wb=5, br=6, wr=7, bq=8, wq=9, bk=10, wk=11) x 64 squares
//   [768 .. 771] : castling rights (WK=768, WQ=769, BK=770, BQ=771)
//   [772 .. 779] : en passant file (files a..h; XORed only if an adjacent side-to-move pawn can capture en passant)
//   [780]        : side to move (XORed when White is to move)
inline constexpr std::array<uint64_t, 781> kPolyglotRandom = {
    0x9D39247E33776D41ULL, 0x2AF7398005AAA5C7ULL, 0x44DB015024623547ULL, 0x9C15F73E62A76AE2ULL,
    0x75834465489C0C89ULL, 0x3290AC3A203001BFULL, 0x0FBBAD1F61042279ULL, 0xE83A908FF2FB60CAULL,
    0x0D7E765D58755C10ULL, 0x1A083822CEAFE02DULL, 0x9605D5F0E25EC3B0ULL, 0xD021FF5CD13A2ED5ULL,
    0x40BDF15D4A672E32ULL, 0x011355146FD56395ULL, 0x5DB4832046F3D9E5ULL, 0x239F8B2D7FF719CCULL,
    0x05D1A1AE85B49AA1ULL, 0x679F848F6E8FC971ULL, 0x7449BBFF801FED0BULL, 0x7D11CDB1C3B7ADF0ULL,
    0x82C7709E781EB7CCULL, 0xF3218F1C9510786CULL, 0x331478F3AF51BBE6ULL, 0x4BB38DE5E7219443ULL,
    0xAA649C6EBCFD50FCULL, 0x8DBD98A352AFD40BULL, 0x87D2074B81D79217ULL, 0x19F3C751D3E92AE1ULL,
    0xB4AB30F062B19ABFULL, 0x7B0500AC42047AC4ULL, 0xC9452CA81A09D85DULL, 0x24AA6C514DA27500ULL,
    0x4C9F34427501B447ULL, 0x14A68FD73C910841ULL, 0xA71B9B83461CBD93ULL, 0x03488B95B0F1850FULL,
    0x637B2B34FF93C040ULL, 0x09D1BC9A3DD90A94ULL, 0x3575668334A1DD3BULL, 0x735E2B97A4C45A23ULL,
    0x18727070F1BD400BULL, 0x1FCBACD259BF02E7ULL, 0xD310A7C2CE9B6555ULL, 0xBF983FE0FE5D8244ULL,
    0x9F74D14F7454A824ULL, 0x51EBDC4AB9BA3035ULL, 0x5C82C505DB9AB0FAULL, 0xFCF7FE8A3430B241ULL,
    0x3253A729B9BA3DDEULL, 0x8C74C368081B3075ULL, 0xB9BC6C87167C33E7ULL, 0x7EF48F2B83024E20ULL,
    0x11D505D4C351BD7FULL, 0x6568FCA92C76A243ULL, 0x4DE0B0F40F32A7B8ULL, 0x96D693460CC37E5DULL,
    0x42E240CB63689F2FULL, 0x6D2BDCDAE2919661ULL, 0x42880B0236E4D951ULL, 0x5F0F4A5898171BB6ULL,
    0x39F890F579F92F88ULL, 0x93C5B5F47356388BULL, 0x63DC359D8D231B78ULL, 0xEC16CA8AEA98AD76ULL,
    0x5355F900C2A82DC7ULL, 0x07FB9F855A997142ULL, 0x5093417AA8A7ED5EULL, 0x7BCBC38DA25A7F3CULL,
    0x19FC8A768CF4B6D4ULL, 0x637A7780DECFC0D9ULL, 0x8249A47AEE0E41F7ULL, 0x79AD695501E7D1E8ULL,
    0x14ACBAF4777D5776ULL, 0xF145B6BECCDEA195ULL, 0xDABF2AC8201752FCULL, 0x24C3C94DF9C8D3F6ULL,
    0xBB6E2924F03912EAULL, 0x0CE26C0B95C980D9ULL, 0xA49CD132BFBF7CC4ULL, 0xE99D662AF4243939ULL,
    0x27E6AD7891165C3FULL, 0x8535F040B9744FF1ULL, 0x54B3F4FA5F40D873ULL, 0x72B12C32127FED2BULL,
    0xEE954D3C7B411F47ULL, 0x9A85AC909A24EAA1ULL, 0x70AC4CD9F04F21F5ULL, 0xF9B89D3E99A075C2ULL,
    0x87B3E2B2B5C907B1ULL, 0xA366E5B8C54F48B8ULL, 0xAE4A9346CC3F7CF2ULL, 0x1920C04D47267BBDULL,
    0x87BF02C6B49E2AE9ULL, 0x092237AC237F3859ULL, 0xFF07F64EF8ED14D0ULL, 0x8DE8DCA9F03CC54EULL,
    0x9C1633264DB49C89ULL, 0xB3F22C3D0B0B38EDULL, 0x390E5FB44D01144BULL, 0x5BFEA5B4712768E9ULL,
    0x1E1032911FA78984ULL, 0x9A74ACB964E78CB3ULL, 0x4F80F7A035DAFB04ULL, 0x6304D09A0B3738C4ULL,
    0x2171E64683023A08ULL, 0x5B9B63EB9CEFF80CULL, 0x506AACF489889342ULL, 0x1881AFC9A3A701D6ULL,
    0x6503080440750644ULL, 0xDFD395339CDBF4A7ULL, 0xEF927DBCF00C20F2ULL, 0x7B32F7D1E03680ECULL,
    0xB9FD7620E7316243ULL, 0x05A7E8A57DB91B77ULL, 0xB5889C6E15630A75ULL, 0x4A750A09CE9573F7ULL,
    0xCF464CEC899A2F8AULL, 0xF538639CE705B824ULL, 0x3C79A0FF5580EF7FULL, 0xEDE6C87F8477609DULL,
    0x799E81F05BC93F31ULL, 0x86536B8CF3428A8CULL, 0x97D7374C60087B73ULL, 0xA246637CFF328532ULL,
    0x043FCAE60CC0EBA0ULL, 0x920E449535DD359EULL, 0x70EB093B15B290CCULL, 0x73A1921916591CBDULL,
    0x56436C9FE1A1AA8DULL, 0xEFAC4B70633B8F81ULL, 0xBB215798D45DF7AFULL, 0x45F20042F24F1768ULL,
    0x930F80F4E8EB7462ULL, 0xFF6712FFCFD75EA1ULL, 0xAE623FD67468AA70ULL, 0xDD2C5BC84BC8D8FCULL,
    0x7EED120D54CF2DD9ULL, 0x22FE545401165F1CULL, 0xC91800E98FB99929ULL, 0x808BD68E6AC10365ULL,
    0xDEC468145B7605F6ULL, 0x1BEDE3A3AEF53302ULL, 0x43539603D6C55602ULL, 0xAA969B5C691CCB7AULL,
    0xA87832D392EFEE56ULL, 0x65942C7B3C7E11AEULL, 0xDED2D633CAD004F6ULL, 0x21F08570F420E565ULL,
    0xB415938D7DA94E3CULL, 0x91B859E59ECB6350ULL, 0x10CFF333E0ED804AULL, 0x28AED140BE0BB7DDULL,
    0xC5CC1D89724FA456ULL, 0x5648F680F11A2741ULL, 0x2D255069F0B7DAB3ULL, 0x9BC5A38EF729ABD4ULL,
    0xEF2F054308F6A2BCULL, 0xAF2042F5CC5C2858ULL, 0x480412BAB7F5BE2AULL, 0xAEF3AF4A563DFE43ULL,
    0x19AFE59AE451497FULL, 0x52593803DFF1E840ULL, 0xF4F076E65F2CE6F0ULL, 0x11379625747D5AF3ULL,
    0xBCE5D2248682C115ULL, 0x9DA4243DE836994FULL, 0x066F70B33FE09017ULL, 0x4DC4DE189B671A1CULL,
    0x51039AB7712457C3ULL, 0xC07A3F80C31FB4B4ULL, 0xB46EE9C5E64A6E7CULL, 0xB3819A42ABE61C87ULL,
    0x21A007933A522A20ULL, 0x2DF16F761598AA4FULL, 0x763C4A1371B368FDULL, 0xF793C46702E086A0ULL,
    0xD7288E012AEB8D31ULL, 0xDE336A2A4BC1C44BULL, 0x0BF692B38D079F23ULL, 0x2C604A7A177326B3ULL,
    0x4850E73E03EB6064ULL, 0xCFC447F1E53C8E1BULL, 0xB05CA3F564268D99ULL, 0x9AE182C8BC9474E8ULL,
    0xA4FC4BD4FC5558CAULL, 0xE755178D58FC4E76ULL, 0x69B97DB1A4C03DFEULL, 0xF9B5B7C4ACC67C96ULL,
    0xFC6A82D64B8655FBULL, 0x9C684CB6C4D24417ULL, 0x8EC97D2917456ED0ULL, 0x6703DF9D2924E97EULL,
    0xC547F57E42A7444EULL, 0x78E37644E7CAD29EULL, 0xFE9A44E9362F05FAULL, 0x08BD35CC38336615ULL,
    0x9315E5EB3A129ACEULL, 0x94061B871E04DF75ULL, 0xDF1D9F9D784BA010ULL, 0x3BBA57B68871B59DULL,
    0xD2B7ADEEDED1F73FULL, 0xF7A255D83BC373F8ULL, 0xD7F4F2448C0CEB81ULL, 0xD95BE88CD210FFA7ULL,
    0x336F52F8FF4728E7ULL, 0xA74049DAC312AC71ULL, 0xA2F61BB6E437FDB5ULL, 0x4F2A5CB07F6A35B3ULL,
    0x87D380BDA5BF7859ULL, 0x16B9F7E06C453A21ULL, 0x7BA2484C8A0FD54EULL, 0xF3A678CAD9A2E38CULL,
    0x39B0BF7DDE437BA2ULL, 0xFCAF55C1BF8A4424ULL, 0x18FCF680573FA594ULL, 0x4C0563B89F495AC3ULL,
    0x40E087931A00930DULL, 0x8CFFA9412EB642C1ULL, 0x68CA39053261169FULL, 0x7A1EE967D27579E2ULL,
    0x9D1D60E5076F5B6FULL, 0x3810E399B6F65BA2ULL, 0x32095B6D4AB5F9B1ULL, 0x35CAB62109DD038AULL,
    0xA90B24499FCFAFB1ULL, 0x77A225A07CC2C6BDULL, 0x513E5E634C70E331ULL, 0x4361C0CA3F692F12ULL,
    0xD941ACA44B20A45BULL, 0x528F7C8602C5807BULL, 0x52AB92BEB9613989ULL, 0x9D1DFA2EFC557F73ULL,
    0x722FF175F572C348ULL, 0x1D1260A51107FE97ULL, 0x7A249A57EC0C9BA2ULL, 0x04208FE9E8F7F2D6ULL,
    0x5A110C6058B920A0ULL, 0x0CD9A497658A5698ULL, 0x56FD23C8F9715A4CULL, 0x284C847B9D887AAEULL,
    0x04FEABFBBDB619CBULL, 0x742E1E651C60BA83ULL, 0x9A9632E65904AD3CULL, 0x881B82A13B51B9E2ULL,
    0x506E6744CD974924ULL, 0xB0183DB56FFC6A79ULL, 0x0ED9B915C66ED37EULL, 0x5E11E86D5873D484ULL,
    0xF678647E3519AC6EULL, 0x1B85D488D0F20CC5ULL, 0xDAB9FE6525D89021ULL, 0x0D151D86ADB73615ULL,
    0xA865A54EDCC0F019ULL, 0x93C42566AEF98FFBULL, 0x99E7AFEABE000731ULL, 0x48CBFF086DDF285AULL,
    0x7F9B6AF1EBF78BAFULL, 0x58627E1A149BBA21ULL, 0x2CD16E2ABD791E33ULL, 0xD363EFF5F0977996ULL,
    0x0CE2A38C344A6EEDULL, 0x1A804AADB9CFA741ULL, 0x907F30421D78C5DEULL, 0x501F65EDB3034D07ULL,
    0x37624AE5A48FA6E9ULL, 0x957BAF61700CFF4EULL, 0x3A6C27934E31188AULL, 0xD49503536ABCA345ULL,
    0x088E049589C432E0ULL, 0xF943AEE7FEBF21B8ULL, 0x6C3B8E3E336139D3ULL, 0x364F6FFA464EE52EULL,
    0xD60F6DCEDC314222ULL, 0x56963B0DCA418FC0ULL, 0x16F50EDF91E513AFULL, 0xEF1955914B609F93ULL,
    0x565601C0364E3228ULL, 0xECB53939887E8175ULL, 0xBAC7A9A18531294BULL, 0xB344C470397BBA52ULL,
    0x65D34954DAF3CEBDULL, 0xB4B81B3FA97511E2ULL, 0xB422061193D6F6A7ULL, 0x071582401C38434DULL,
    0x7A13F18BBEDC4FF5ULL, 0xBC4097B116C524D2ULL, 0x59B97885E2F2EA28ULL, 0x99170A5DC3115544ULL,
    0x6F423357E7C6A9F9ULL, 0x325928EE6E6F8794ULL, 0xD0E4366228B03343ULL, 0x565C31F7DE89EA27ULL,
    0x30F5611484119414ULL, 0xD873DB391292ED4FULL, 0x7BD94E1D8E17DEBCULL, 0xC7D9F16864A76E94ULL,
    0x947AE053EE56E63CULL, 0xC8C93882F9475F5FULL, 0x3A9BF55BA91F81CAULL, 0xD9A11FBB3D9808E4ULL,
    0x0FD22063EDC29FCAULL, 0xB3F256D8ACA0B0B9ULL, 0xB03031A8B4516E84ULL, 0x35DD37D5871448AFULL,
    0xE9F6082B05542E4EULL, 0xEBFAFA33D7254B59ULL, 0x9255ABB50D532280ULL, 0xB9AB4CE57F2D34F3ULL,
    0x693501D628297551ULL, 0xC62C58F97DD949BFULL, 0xCD454F8F19C5126AULL, 0xBBE83F4ECC2BDECBULL,
    0xDC842B7E2819E230ULL, 0xBA89142E007503B8ULL, 0xA3BC941D0A5061CBULL, 0xE9F6760E32CD8021ULL,
    0x09C7E552BC76492FULL, 0x852F54934DA55CC9ULL, 0x8107FCCF064FCF56ULL, 0x098954D51FFF6580ULL,
    0x23B70EDB1955C4BFULL, 0xC330DE426430F69DULL, 0x4715ED43E8A45C0AULL, 0xA8D7E4DAB780A08DULL,
    0x0572B974F03CE0BBULL, 0xB57D2E985E1419C7ULL, 0xE8D9ECBE2CF3D73FULL, 0x2FE4B17170E59750ULL,
    0x11317BA87905E790ULL, 0x7FBF21EC8A1F45ECULL, 0x1725CABFCB045B00ULL, 0x964E915CD5E2B207ULL,
    0x3E2B8BCBF016D66DULL, 0xBE7444E39328A0ACULL, 0xF85B2B4FBCDE44B7ULL, 0x49353FEA39BA63B1ULL,
    0x1DD01AAFCD53486AULL, 0x1FCA8A92FD719F85ULL, 0xFC7C95D827357AFAULL, 0x18A6A990C8B35EBDULL,
    0xCCCB7005C6B9C28DULL, 0x3BDBB92C43B17F26ULL, 0xAA70B5B4F89695A2ULL, 0xE94C39A54A98307FULL,
    0xB7A0B174CFF6F36EULL, 0xD4DBA84729AF48ADULL, 0x2E18BC1AD9704A68ULL, 0x2DE0966DAF2F8B1CULL,
    0xB9C11D5B1E43A07EULL, 0x64972D68DEE33360ULL, 0x94628D38D0C20584ULL, 0xDBC0D2B6AB90A559ULL,
    0xD2733C4335C6A72FULL, 0x7E75D99D94A70F4DULL, 0x6CED1983376FA72BULL, 0x97FCAACBF030BC24ULL,
    0x7B77497B32503B12ULL, 0x8547EDDFB81CCB94ULL, 0x79999CDFF70902CBULL, 0xCFFE1939438E9B24ULL,
    0x829626E3892D95D7ULL, 0x92FAE24291F2B3F1ULL, 0x63E22C147B9C3403ULL, 0xC678B6D860284A1CULL,
    0x5873888850659AE7ULL, 0x0981DCD296A8736DULL, 0x9F65789A6509A440ULL, 0x9FF38FED72E9052FULL,
    0xE479EE5B9930578CULL, 0xE7F28ECD2D49EECDULL, 0x56C074A581EA17FEULL, 0x5544F7D774B14AEFULL,
    0x7B3F0195FC6F290FULL, 0x12153635B2C0CF57ULL, 0x7F5126DBBA5E0CA7ULL, 0x7A76956C3EAFB413ULL,
    0x3D5774A11D31AB39ULL, 0x8A1B083821F40CB4ULL, 0x7B4A38E32537DF62ULL, 0x950113646D1D6E03ULL,
    0x4DA8979A0041E8A9ULL, 0x3BC36E078F7515D7ULL, 0x5D0A12F27AD310D1ULL, 0x7F9D1A2E1EBE1327ULL,
    0xDA3A361B1C5157B1ULL, 0xDCDD7D20903D0C25ULL, 0x36833336D068F707ULL, 0xCE68341F79893389ULL,
    0xAB9090168DD05F34ULL, 0x43954B3252DC25E5ULL, 0xB438C2B67F98E5E9ULL, 0x10DCD78E3851A492ULL,
    0xDBC27AB5447822BFULL, 0x9B3CDB65F82CA382ULL, 0xB67B7896167B4C84ULL, 0xBFCED1B0048EAC50ULL,
    0xA9119B60369FFEBDULL, 0x1FFF7AC80904BF45ULL, 0xAC12FB171817EEE7ULL, 0xAF08DA9177DDA93DULL,
    0x1B0CAB936E65C744ULL, 0xB559EB1D04E5E932ULL, 0xC37B45B3F8D6F2BAULL, 0xC3A9DC228CAAC9E9ULL,
    0xF3B8B6675A6507FFULL, 0x9FC477DE4ED681DAULL, 0x67378D8ECCEF96CBULL, 0x6DD856D94D259236ULL,
    0xA319CE15B0B4DB31ULL, 0x073973751F12DD5EULL, 0x8A8E849EB32781A5ULL, 0xE1925C71285279F5ULL,
    0x74C04BF1790C0EFEULL, 0x4DDA48153C94938AULL, 0x9D266D6A1CC0542CULL, 0x7440FB816508C4FEULL,
    0x13328503DF48229FULL, 0xD6BF7BAEE43CAC40ULL, 0x4838D65F6EF6748FULL, 0x1E152328F3318DEAULL,
    0x8F8419A348F296BFULL, 0x72C8834A5957B511ULL, 0xD7A023A73260B45CULL, 0x94EBC8ABCFB56DAEULL,
    0x9FC10D0F989993E0ULL, 0xDE68A2355B93CAE6ULL, 0xA44CFE79AE538BBEULL, 0x9D1D84FCCE371425ULL,
    0x51D2B1AB2DDFB636ULL, 0x2FD7E4B9E72CD38CULL, 0x65CA5B96B7552210ULL, 0xDD69A0D8AB3B546DULL,
    0x604D51B25FBF70E2ULL, 0x73AA8A564FB7AC9EULL, 0x1A8C1E992B941148ULL, 0xAAC40A2703D9BEA0ULL,
    0x764DBEAE7FA4F3A6ULL, 0x1E99B96E70A9BE8BULL, 0x2C5E9DEB57EF4743ULL, 0x3A938FEE32D29981ULL,
    0x26E6DB8FFDF5ADFEULL, 0x469356C504EC9F9DULL, 0xC8763C5B08D1908CULL, 0x3F6C6AF859D80055ULL,
    0x7F7CC39420A3A545ULL, 0x9BFB227EBDF4C5CEULL, 0x89039D79D6FC5C5CULL, 0x8FE88B57305E2AB6ULL,
    0xA09E8C8C35AB96DEULL, 0xFA7E393983325753ULL, 0xD6B6D0ECC617C699ULL, 0xDFEA21EA9E7557E3ULL,
    0xB67C1FA481680AF8ULL, 0xCA1E3785A9E724E5ULL, 0x1CFC8BED0D681639ULL, 0xD18D8549D140CAEAULL,
    0x4ED0FE7E9DC91335ULL, 0xE4DBF0634473F5D2ULL, 0x1761F93A44D5AEFEULL, 0x53898E4C3910DA55ULL,
    0x734DE8181F6EC39AULL, 0x2680B122BAA28D97ULL, 0x298AF231C85BAFABULL, 0x7983EED3740847D5ULL,
    0x66C1A2A1A60CD889ULL, 0x9E17E49642A3E4C1ULL, 0xEDB454E7BADC0805ULL, 0x50B704CAB602C329ULL,
    0x4CC317FB9CDDD023ULL, 0x66B4835D9EAFEA22ULL, 0x219B97E26FFC81BDULL, 0x261E4E4C0A333A9DULL,
    0x1FE2CCA76517DB90ULL, 0xD7504DFA8816EDBBULL, 0xB9571FA04DC089C8ULL, 0x1DDC0325259B27DEULL,
    0xCF3F4688801EB9AAULL, 0xF4F5D05C10CAB243ULL, 0x38B6525C21A42B0EULL, 0x36F60E2BA4FA6800ULL,
    0xEB3593803173E0CEULL, 0x9C4CD6257C5A3603ULL, 0xAF0C317D32ADAA8AULL, 0x258E5A80C7204C4BULL,
    0x8B889D624D44885DULL, 0xF4D14597E660F855ULL, 0xD4347F66EC8941C3ULL, 0xE699ED85B0DFB40DULL,
    0x2472F6207C2D0484ULL, 0xC2A1E7B5B459AEB5ULL, 0xAB4F6451CC1D45ECULL, 0x63767572AE3D6174ULL,
    0xA59E0BD101731A28ULL, 0x116D0016CB948F09ULL, 0x2CF9C8CA052F6E9FULL, 0x0B090A7560A968E3ULL,
    0xABEEDDB2DDE06FF1ULL, 0x58EFC10B06A2068DULL, 0xC6E57A78FBD986E0ULL, 0x2EAB8CA63CE802D7ULL,
    0x14A195640116F336ULL, 0x7C0828DD624EC390ULL, 0xD74BBE77E6116AC7ULL, 0x804456AF10F5FB53ULL,
    0xEBE9EA2ADF4321C7ULL, 0x03219A39EE587A30ULL, 0x49787FEF17AF9924ULL, 0xA1E9300CD8520548ULL,
    0x5B45E522E4B1B4EFULL, 0xB49C3B3995091A36ULL, 0xD4490AD526F14431ULL, 0x12A8F216AF9418C2ULL,
    0x001F837CC7350524ULL, 0x1877B51E57A764D5ULL, 0xA2853B80F17F58EEULL, 0x993E1DE72D36D310ULL,
    0xB3598080CE64A656ULL, 0x252F59CF0D9F04BBULL, 0xD23C8E176D113600ULL, 0x1BDA0492E7E4586EULL,
    0x21E0BD5026C619BFULL, 0x3B097ADAF088F94EULL, 0x8D14DEDB30BE846EULL, 0xF95CFFA23AF5F6F4ULL,
    0x3871700761B3F743ULL, 0xCA672B91E9E4FA16ULL, 0x64C8E531BFF53B55ULL, 0x241260ED4AD1E87DULL,
    0x106C09B972D2E822ULL, 0x7FBA195410E5CA30ULL, 0x7884D9BC6CB569D8ULL, 0x0647DFEDCD894A29ULL,
    0x63573FF03E224774ULL, 0x4FC8E9560F91B123ULL, 0x1DB956E450275779ULL, 0xB8D91274B9E9D4FBULL,
    0xA2EBEE47E2FBFCE1ULL, 0xD9F1F30CCD97FB09ULL, 0xEFED53D75FD64E6BULL, 0x2E6D02C36017F67FULL,
    0xA9AA4D20DB084E9BULL, 0xB64BE8D8B25396C1ULL, 0x70CB6AF7C2D5BCF0ULL, 0x98F076A4F7A2322EULL,
    0xBF84470805E69B5FULL, 0x94C3251F06F90CF3ULL, 0x3E003E616A6591E9ULL, 0xB925A6CD0421AFF3ULL,
    0x61BDD1307C66E300ULL, 0xBF8D5108E27E0D48ULL, 0x240AB57A8B888B20ULL, 0xFC87614BAF287E07ULL,
    0xEF02CDD06FFDB432ULL, 0xA1082C0466DF6C0AULL, 0x8215E577001332C8ULL, 0xD39BB9C3A48DB6CFULL,
    0x2738259634305C14ULL, 0x61CF4F94C97DF93DULL, 0x1B6BACA2AE4E125BULL, 0x758F450C88572E0BULL,
    0x959F587D507A8359ULL, 0xB063E962E045F54DULL, 0x60E8ED72C0DFF5D1ULL, 0x7B64978555326F9FULL,
    0xFD080D236DA814BAULL, 0x8C90FD9B083F4558ULL, 0x106F72FE81E2C590ULL, 0x7976033A39F7D952ULL,
    0xA4EC0132764CA04BULL, 0x733EA705FAE4FA77ULL, 0xB4D8F77BC3E56167ULL, 0x9E21F4F903B33FD9ULL,
    0x9D765E419FB69F6DULL, 0xD30C088BA61EA5EFULL, 0x5D94337FBFAF7F5BULL, 0x1A4E4822EB4D7A59ULL,
    0x6FFE73E81B637FB3ULL, 0xDDF957BC36D8B9CAULL, 0x64D0E29EEA8838B3ULL, 0x08DD9BDFD96B9F63ULL,
    0x087E79E5A57D1D13ULL, 0xE328E230E3E2B3FBULL, 0x1C2559E30F0946BEULL, 0x720BF5F26F4D2EAAULL,
    0xB0774D261CC609DBULL, 0x443F64EC5A371195ULL, 0x4112CF68649A260EULL, 0xD813F2FAB7F5C5CAULL,
    0x660D3257380841EEULL, 0x59AC2C7873F910A3ULL, 0xE846963877671A17ULL, 0x93B633ABFA3469F8ULL,
    0xC0C0F5A60EF4CDCFULL, 0xCAF21ECD4377B28CULL, 0x57277707199B8175ULL, 0x506C11B9D90E8B1DULL,
    0xD83CC2687A19255FULL, 0x4A29C6465A314CD1ULL, 0xED2DF21216235097ULL, 0xB5635C95FF7296E2ULL,
    0x22AF003AB672E811ULL, 0x52E762596BF68235ULL, 0x9AEBA33AC6ECC6B0ULL, 0x944F6DE09134DFB6ULL,
    0x6C47BEC883A7DE39ULL, 0x6AD047C430A12104ULL, 0xA5B1CFDBA0AB4067ULL, 0x7C45D833AFF07862ULL,
    0x5092EF950A16DA0BULL, 0x9338E69C052B8E7BULL, 0x455A4B4CFE30E3F5ULL, 0x6B02E63195AD0CF8ULL,
    0x6B17B224BAD6BF27ULL, 0xD1E0CCD25BB9C169ULL, 0xDE0C89A556B9AE70ULL, 0x50065E535A213CF6ULL,
    0x9C1169FA2777B874ULL, 0x78EDEFD694AF1EEDULL, 0x6DC93D9526A50E68ULL, 0xEE97F453F06791EDULL,
    0x32AB0EDB696703D3ULL, 0x3A6853C7E70757A7ULL, 0x31865CED6120F37DULL, 0x67FEF95D92607890ULL,
    0x1F2B1D1F15F6DC9CULL, 0xB69E38A8965C6B65ULL, 0xAA9119FF184CCCF4ULL, 0xF43C732873F24C13ULL,
    0xFB4A3D794A9A80D2ULL, 0x3550C2321FD6109CULL, 0x371F77E76BB8417EULL, 0x6BFA9AAE5EC05779ULL,
    0xCD04F3FF001A4778ULL, 0xE3273522064480CAULL, 0x9F91508BFFCFC14AULL, 0x049A7F41061A9E60ULL,
    0xFCB6BE43A9F2FE9BULL, 0x08DE8A1C7797DA9BULL, 0x8F9887E6078735A1ULL, 0xB5B4071DBFC73A66ULL,
    0x230E343DFBA08D33ULL, 0x43ED7F5A0FAE657DULL, 0x3A88A0FBBCB05C63ULL, 0x21874B8B4D2DBC4FULL,
    0x1BDEA12E35F6A8C9ULL, 0x53C065C6C8E63528ULL, 0xE34A1D250E7A8D6BULL, 0xD6B04D3B7651DD7EULL,
    0x5E90277E7CB39E2DULL, 0x2C046F22062DC67DULL, 0xB10BB459132D0A26ULL, 0x3FA9DDFB67E2F199ULL,
    0x0E09B88E1914F7AFULL, 0x10E8B35AF3EEAB37ULL, 0x9EEDECA8E272B933ULL, 0xD4C718BC4AE8AE5FULL,
    0x81536D601170FC20ULL, 0x91B534F885818A06ULL, 0xEC8177F83F900978ULL, 0x190E714FADA5156EULL,
    0xB592BF39B0364963ULL, 0x89C350C893AE7DC1ULL, 0xAC042E70F8B383F2ULL, 0xB49B52E587A1EE60ULL,
    0xFB152FE3FF26DA89ULL, 0x3E666E6F69AE2C15ULL, 0x3B544EBE544C19F9ULL, 0xE805A1E290CF2456ULL,
    0x24B33C9D7ED25117ULL, 0xE74733427B72F0C1ULL, 0x0A804D18B7097475ULL, 0x57E3306D881EDB4FULL,
    0x4AE7D6A36EB5DBCBULL, 0x2D8D5432157064C8ULL, 0xD1E649DE1E7F268BULL, 0x8A328A1CEDFE552CULL,
    0x07A3AEC79624C7DAULL, 0x84547DDC3E203C94ULL, 0x990A98FD5071D263ULL, 0x1A4FF12616EEFC89ULL,
    0xF6F7FD1431714200ULL, 0x30C05B1BA332F41CULL, 0x8D2636B81555A786ULL, 0x46C9FEB55D120902ULL,
    0xCCEC0A73B49C9921ULL, 0x4E9D2827355FC492ULL, 0x19EBB029435DCB0FULL, 0x4659D2B743848A2CULL,
    0x963EF2C96B33BE31ULL, 0x74F85198B05A2E7DULL, 0x5A0F544DD2B1FB18ULL, 0x03727073C2E134B1ULL,
    0xC7F6AA2DE59AEA61ULL, 0x352787BAA0D7C22FULL, 0x9853EAB63B5E0B35ULL, 0xABBDCDD7ED5C0860ULL,
    0xCF05DAF5AC8D77B0ULL, 0x49CAD48CEBF4A71EULL, 0x7A4C10EC2158C4A6ULL, 0xD9E92AA246BF719EULL,
    0x13AE978D09FE5557ULL, 0x730499AF921549FFULL, 0x4E4B705B92903BA4ULL, 0xFF577222C14F0A3AULL,
    0x55B6344CF97AAFAEULL, 0xB862225B055B6960ULL, 0xCAC09AFBDDD2CDB4ULL, 0xDAF8E9829FE96B5FULL,
    0xB5FDFC5D3132C498ULL, 0x310CB380DB6F7503ULL, 0xE87FBB46217A360EULL, 0x2102AE466EBB1148ULL,
    0xF8549E1A3AA5E00DULL, 0x07A69AFDCC42261AULL, 0xC4C118BFE78FEAAEULL, 0xF9F4892ED96BD438ULL,
    0x1AF3DBE25D8F45DAULL, 0xF5B4B0B0D2DEEEB4ULL, 0x962ACEEFA82E1C84ULL, 0x046E3ECAAF453CE9ULL,
    0xF05D129681949A4CULL, 0x964781CE734B3C84ULL, 0x9C2ED44081CE5FBDULL, 0x522E23F3925E319EULL,
    0x177E00F9FC32F791ULL, 0x2BC60A63A6F3B3F2ULL, 0x222BBFAE61725606ULL, 0x486289DDCC3D6780ULL,
    0x7DC7785B8EFDFC80ULL, 0x8AF38731C02BA980ULL, 0x1FAB64EA29A2DDF7ULL, 0xE4D9429322CD065AULL,
    0x9DA058C67844F20CULL, 0x24C0E332B70019B0ULL, 0x233003B5A6CFE6ADULL, 0xD586BD01C5C217F6ULL,
    0x5E5637885F29BC2BULL, 0x7EBA726D8C94094BULL, 0x0A56A5F0BFE39272ULL, 0xD79476A84EE20D06ULL,
    0x9E4C1269BAA4BF37ULL, 0x17EFEE45B0DEE640ULL, 0x1D95B0A5FCF90BC6ULL, 0x93CBE0B699C2585DULL,
    0x65FA4F227A2B6D79ULL, 0xD5F9E858292504D5ULL, 0xC2B5A03F71471A6FULL, 0x59300222B4561E00ULL,
    0xCE2F8642CA0712DCULL, 0x7CA9723FBB2E8988ULL, 0x2785338347F2BA08ULL, 0xC61BB3A141E50E8CULL,
    0x150F361DAB9DEC26ULL, 0x9F6A419D382595F4ULL, 0x64A53DC924FE7AC9ULL, 0x142DE49FFF7A7C3DULL,
    0x0C335248857FA9E7ULL, 0x0A9C32D5EAE45305ULL, 0xE6C42178C4BBB92EULL, 0x71F1CE2490D20B07ULL,
    0xF1BCC3D275AFE51AULL, 0xE728E8C83C334074ULL, 0x96FBF83A12884624ULL, 0x81A1549FD6573DA5ULL,
    0x5FA7867CAF35E149ULL, 0x56986E2EF3ED091BULL, 0x917F1DD5F8886C61ULL, 0xD20D8C88C8FFE65FULL,
    0x31D71DCE64B2C310ULL, 0xF165B587DF898190ULL, 0xA57E6339DD2CF3A0ULL, 0x1EF6E6DBB1961EC9ULL,
    0x70CC73D90BC26E24ULL, 0xE21A6B35DF0C3AD7ULL, 0x003A93D8B2806962ULL, 0x1C99DED33CB890A1ULL,
    0xCF3145DE0ADD4289ULL, 0xD0E4427A5514FB72ULL, 0x77C621CC9FB3A483ULL, 0x67A34DAC4356550BULL,
    0xF8D626AAAF278509ULL
};

// Convert a UTF-8 or system ANSI path to std::filesystem::path (handles non-ASCII paths on Windows)
[[nodiscard]] inline std::filesystem::path to_fs_path(const std::string& raw) {
#if defined(_WIN32)
    if (raw.empty()) return {};
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, raw.data(), static_cast<int>(raw.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (wlen <= 0) {
        cp = CP_ACP;
        flags = 0;
        wlen = MultiByteToWideChar(cp, flags, raw.data(), static_cast<int>(raw.size()), nullptr, 0);
    }
    if (wlen > 0) {
        std::wstring wide(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(cp, flags, raw.data(), static_cast<int>(raw.size()), wide.data(), wlen);
        return std::filesystem::path(std::move(wide));
    }
    return std::filesystem::path(raw);
#else
    return std::filesystem::path(raw);
#endif
}

// Compute the standard Polyglot 64-bit Zobrist hash for a position
[[nodiscard]] inline uint64_t compute_key(const Position& pos) noexcept {
    uint64_t h = 0ULL;

    // 1. Piece hash: offset = 64 * poly_piece + 8 * rank + file
    for (Square sq : pos.occupancy()) {
        const Piece p = pos.piece_on(sq);
        const int poly_piece = static_cast<int>(piece_type(p)) * 2 +
                               (piece_color(p) == Color::White ? 1 : 0);
        const size_t idx = static_cast<size_t>(poly_piece) * 64U + sq_index(sq);
        h ^= kPolyglotRandom[idx];
    }

    // 2. Castling rights hash [768..771]
    const CastlingRights cr = pos.castling_rights();
    if ((cr & CastlingRights::WhiteKingside)  != CastlingRights::None) h ^= kPolyglotRandom[768];
    if ((cr & CastlingRights::WhiteQueenside) != CastlingRights::None) h ^= kPolyglotRandom[769];
    if ((cr & CastlingRights::BlackKingside)  != CastlingRights::None) h ^= kPolyglotRandom[770];
    if ((cr & CastlingRights::BlackQueenside) != CastlingRights::None) h ^= kPolyglotRandom[771];

    // 3. En passant file hash [772..779]: XOR only when a side-to-move pawn pseudo-legally attacks the ep square
    const Square ep = pos.ep_square();
    if (ep != Square::None) {
        const Color us = pos.side_to_move();
        const Bitboard our_pawns = pos.pieces(us, PieceType::Pawn);
        const Bitboard ep_attackers = attacks::pawn_attacks(~us, ep) & our_pawns;
        if (ep_attackers.any()) {
            h ^= kPolyglotRandom[772U + file_of(ep)];
        }
    }

    // 4. Side-to-move hash [780] (XORed when White is to move)
    if (pos.side_to_move() == Color::White) {
        h ^= kPolyglotRandom[780];
    }

    return h;
}

// Polyglot 16-byte on-disk entry layout (stored big-endian, decoded to host byte order)
struct Entry {
    uint64_t key      = 0ULL;
    uint16_t raw_move = 0;
    uint16_t weight   = 0;
    uint32_t learn    = 0;

    [[nodiscard]] constexpr bool operator<(const Entry& rhs) const noexcept {
        return key < rhs.key;
    }
};

static_assert(sizeof(Entry) == 16, "Polyglot Entry must be 16 bytes");

[[nodiscard]] inline Entry decode_raw_entry(const uint8_t* raw) noexcept {
    uint64_t be_key = 0;
    uint16_t be_mv  = 0;
    uint16_t be_w   = 0;
    uint32_t be_lrn = 0;
    std::memcpy(&be_key, raw + 0,  sizeof(uint64_t));
    std::memcpy(&be_mv,  raw + 8,  sizeof(uint16_t));
    std::memcpy(&be_w,   raw + 10, sizeof(uint16_t));
    std::memcpy(&be_lrn, raw + 12, sizeof(uint32_t));
    return Entry{ bswap64(be_key), bswap16(be_mv), bswap16(be_w), bswap32(be_lrn) };
}

// Decode a Polyglot 16-bit move and match it against the position's legal engine moves
// Polyglot move bit layout:
//   bits  0.. 2 : to_file   (0..7)
//   bits  3.. 5 : to_rank   (0..7)
//   bits  6.. 8 : from_file (0..7)
//   bits  9..11 : from_rank (0..7)
//   bits 12..14 : promotion (0=none, 1=knight, 2=bishop, 3=rook, 4=queen)
[[nodiscard]] inline Move decode_polyglot_move(const Position& pos, uint16_t poly_move) noexcept {
    if (poly_move == 0) return Move::null();

    const uint8_t to_f   = static_cast<uint8_t>(poly_move & 0x07U);
    const uint8_t to_r   = static_cast<uint8_t>((poly_move >> 3U) & 0x07U);
    const uint8_t from_f = static_cast<uint8_t>((poly_move >> 6U) & 0x07U);
    const uint8_t from_r = static_cast<uint8_t>((poly_move >> 9U) & 0x07U);
    const uint8_t promo  = static_cast<uint8_t>((poly_move >> 12U) & 0x07U);

    const Square from = make_square(from_f, from_r);
    const Square to   = make_square(to_f, to_r);

    // Polyglot encodes castling as e1h1 / e1a1 / e8h8 / e8a8, matching the engine's internal king-captures-rook representation
    MoveList legal_moves;
    generate_legal_moves(pos, legal_moves);

    for (Move m : legal_moves) {
        if (m.from_sq() == from && m.to_sq() == to) {
            if (promo == 0 && !m.is_promotion()) {
                return m;
            }
            if (promo > 0 && m.is_promotion() &&
                static_cast<uint8_t>(m.promotion_type()) == promo)
            {
                return m;
            }
        }
    }
    return Move::null();
}

class OpeningBook {
public:
    OpeningBook() {
        std::random_device rd;
        const uint64_t seed =
            (static_cast<uint64_t>(rd()) << 32U) ^
            static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        rng_.seed(seed);
    }

    // Load a local Polyglot .bin book (supports UTF-8/ANSI paths, fallback relative to executable directory, in-memory loading up to 64 MB, and on-disk binary search for larger books)
    bool load(const std::string& path, const std::string& fallback_dir = "") {
        clear();
        if (path.empty() || path == "<empty>") return false;

        std::vector<std::filesystem::path> candidates;
        const std::filesystem::path primary = to_fs_path(path);
        candidates.push_back(primary);
        if (!primary.is_absolute() && !fallback_dir.empty()) {
            const std::filesystem::path base = to_fs_path(fallback_dir);
            candidates.push_back(base / primary);
            candidates.push_back(base / "books" / primary);
        }

        std::ifstream ifs;
        std::filesystem::path opened_path;
        for (const auto& cand : candidates) {
            std::error_code ec;
            if (!std::filesystem::is_regular_file(cand, ec)) continue;
            ifs.open(cand, std::ios::binary | std::ios::ate);
            if (ifs.is_open()) {
                opened_path = cand;
                break;
            }
        }
        if (!ifs.is_open()) return false;

        const std::streampos end_pos = ifs.tellg();
        if (end_pos < static_cast<std::streampos>(sizeof(Entry))) {
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(end_pos);
        if ((file_size % sizeof(Entry)) != 0ULL) {
            return false;
        }

        const size_t num_entries = static_cast<size_t>(file_size / sizeof(Entry));
        static constexpr uint64_t kMaxInMemoryBytes = 64ULL * 1024ULL * 1024ULL; // 64 MB threshold

        if (file_size <= kMaxInMemoryBytes) {
            ifs.seekg(0, std::ios::beg);
            std::vector<uint8_t> raw_buf(static_cast<size_t>(file_size));
            if (!ifs.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(file_size))) {
                return false;
            }

            entries_.resize(num_entries);
            for (size_t i = 0; i < num_entries; ++i) {
                entries_[i] = decode_raw_entry(raw_buf.data() + i * sizeof(Entry));
            }

            // Ensure entries are sorted by ascending key for O(log N) std::lower_bound lookup
            if (!std::is_sorted(entries_.begin(), entries_.end())) {
                std::sort(entries_.begin(), entries_.end());
            }
            disk_mode_ = false;
            disk_entry_count_ = 0;
        } else {
            // Books larger than 64 MB use on-disk O(log N) binary search to avoid high RAM usage and load stalls
            ifs.seekg(0, std::ios::beg);
            disk_stream_ = std::move(ifs);
            disk_mode_ = true;
            disk_entry_count_ = num_entries;
        }

        loaded_path_ = path;
        return true;
    }

    // Insert an in-memory book entry (for unit testing 16-byte binary search lookup)
    void insert_entry_for_test(uint64_t key, uint16_t poly_move, uint16_t weight = 100) {
        disk_mode_ = false;
        disk_entry_count_ = 0;
        if (disk_stream_.is_open()) disk_stream_.close();
        entries_.push_back(Entry{key, poly_move, weight, 0});
        std::sort(entries_.begin(), entries_.end());
    }

    // Export in-memory entries as a standard 16-byte big-endian .bin file (for testing BookPath loading)
    bool save(const std::string& path) const {
        std::ofstream ofs(to_fs_path(path), std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        for (const auto& e : entries_) {
            const uint64_t be_key = bswap64(e.key);
            const uint16_t be_mv  = bswap16(e.raw_move);
            const uint16_t be_w   = bswap16(e.weight);
            const uint32_t be_lrn = bswap32(e.learn);
            ofs.write(reinterpret_cast<const char*>(&be_key), sizeof(uint64_t));
            ofs.write(reinterpret_cast<const char*>(&be_mv),  sizeof(uint16_t));
            ofs.write(reinterpret_cast<const char*>(&be_w),   sizeof(uint16_t));
            ofs.write(reinterpret_cast<const char*>(&be_lrn), sizeof(uint32_t));
        }
        return ofs.good();
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lk(io_mtx_);
        entries_.clear();
        if (disk_stream_.is_open()) {
            disk_stream_.close();
        }
        disk_mode_ = false;
        disk_entry_count_ = 0;
        loaded_path_.clear();
    }

    [[nodiscard]] bool is_loaded() const noexcept {
        return disk_mode_ ? (disk_entry_count_ > 0) : !entries_.empty();
    }
    [[nodiscard]] size_t size() const noexcept {
        return disk_mode_ ? disk_entry_count_ : entries_.size();
    }
    [[nodiscard]] const std::string& path() const noexcept { return loaded_path_; }

    // Binary-search the opening book for the current position:
    //   best_move_only == false (default): weighted random selection
    //   best_move_only == true           : deterministically pick the highest-weight move
    [[nodiscard]] Move probe(const Position& pos, bool best_move_only = false) const noexcept {
        if (!is_loaded()) return Move::null();

        // 1. Standard Polyglot 64-bit Zobrist key lookup
        const uint64_t poly_key = compute_key(pos);
        if (const Move m = select_move_for_key(pos, poly_key, best_move_only); !m.is_none()) {
            return m;
        }

        // 2. Fallback lookup using the engine's internal Zobrist key
        return select_move_for_key(pos, pos.zobrist_key(), best_move_only);
    }

private:
    std::vector<Entry>      entries_{};
    mutable std::ifstream   disk_stream_{};
    mutable std::mutex      io_mtx_{};
    mutable std::mt19937_64 rng_{};
    bool                    disk_mode_ = false;
    size_t                  disk_entry_count_ = 0;
    std::string             loaded_path_{};

    [[nodiscard]] bool read_disk_entry(size_t index, Entry& out) const noexcept {
        if (index >= disk_entry_count_ || !disk_stream_.is_open()) return false;
        uint8_t raw[sizeof(Entry)]{};
        disk_stream_.clear();
        disk_stream_.seekg(static_cast<std::streamoff>(index * sizeof(Entry)), std::ios::beg);
        if (!disk_stream_.read(reinterpret_cast<char*>(raw), sizeof(Entry))) {
            return false;
        }
        out = decode_raw_entry(raw);
        return true;
    }

    [[nodiscard]] Move select_move_for_key(const Position& pos, uint64_t target_key, bool best_move_only) const noexcept {
        struct WeightedMove {
            Move     move;
            uint32_t weight;
        };
        std::vector<WeightedMove> positive_candidates;
        std::vector<WeightedMove> zero_candidates;

        auto collect_entry = [&](const Entry& e) {
            const Move decoded = decode_polyglot_move(pos, e.raw_move);
            if (decoded.is_none()) return;
            if (e.weight > 0) {
                positive_candidates.push_back(WeightedMove{ decoded, static_cast<uint32_t>(e.weight) });
            } else {
                zero_candidates.push_back(WeightedMove{ decoded, 1U });
            }
        };

        if (!disk_mode_) {
            Entry dummy{};
            dummy.key = target_key;
            auto it = std::lower_bound(entries_.begin(), entries_.end(), dummy);
            while (it != entries_.end() && it->key == target_key) {
                collect_entry(*it);
                ++it;
            }
        } else {
            std::lock_guard<std::mutex> lk(io_mtx_);
            size_t lo = 0;
            size_t hi = disk_entry_count_;
            Entry cur{};
            while (lo < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                if (!read_disk_entry(mid, cur)) return Move::null();
                if (cur.key < target_key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            for (size_t idx = lo; idx < disk_entry_count_; ++idx) {
                if (!read_disk_entry(idx, cur) || cur.key != target_key) break;
                collect_entry(cur);
            }
        }

        const auto& pool = !positive_candidates.empty() ? positive_candidates : zero_candidates;
        if (pool.empty()) return Move::null();

        if (best_move_only || pool.size() == 1) {
            Move best_mv = pool[0].move;
            uint32_t best_w = pool[0].weight;
            for (size_t i = 1; i < pool.size(); ++i) {
                if (pool[i].weight > best_w) {
                    best_w = pool[i].weight;
                    best_mv = pool[i].move;
                }
            }
            return best_mv;
        }

        uint64_t total_weight = 0ULL;
        for (const auto& c : pool) {
            total_weight += c.weight;
        }
        if (total_weight == 0ULL) return pool[0].move;

        uint64_t r = 0ULL;
        {
            std::lock_guard<std::mutex> lk(io_mtx_);
            std::uniform_int_distribution<uint64_t> dist(0ULL, total_weight - 1ULL);
            r = dist(rng_);
        }
        uint64_t acc = 0ULL;
        for (const auto& c : pool) {
            acc += c.weight;
            if (r < acc) {
                return c.move;
            }
        }
        return pool.back().move;
    }
};

} // namespace polyglot

// ============================================================================
// 2. WDL (Win / Draw / Loss) Sigmoid Model & NUMA Thread Affinity Policy
// ============================================================================

struct WdlProbabilities {
    int win_permill  = 333;
    int draw_permill = 334;
    int loss_permill = 333;
};

// Weighted material count: material = P + 3N + 3B + 5R + 9Q (startpos = 78)
[[nodiscard]] inline int wdl_material_count(const Position& pos) noexcept {
    const int pawns   = (pos.pieces(Color::White, PieceType::Pawn)   | pos.pieces(Color::Black, PieceType::Pawn)).popcount();
    const int knights = (pos.pieces(Color::White, PieceType::Knight) | pos.pieces(Color::Black, PieceType::Knight)).popcount();
    const int bishops = (pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop)).popcount();
    const int rooks   = (pos.pieces(Color::White, PieceType::Rook)   | pos.pieces(Color::Black, PieceType::Rook)).popcount();
    const int queens  = (pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Queen)).popcount();
    return pawns + 3 * knights + 3 * bishops + 5 * rooks + 9 * queens;
}

// WDL normalization cubic polynomial model (display-only; MLE-fitted on 71,525 plies from 500 self-play games at 10+0.1 UHO, LiteFish-net-v4)
// m = clamp(material, 4, 78) / 58.0; scales +100 cp to approximately 50% win probability across all game phases
[[nodiscard]] inline std::pair<double, double> wdl_win_rate_params(int material) noexcept {
    const double m = std::clamp(static_cast<double>(material), 4.0, 78.0) / 58.0;
    constexpr double as[4] = { -38.197500,  67.707324, -25.745945, 157.684419 };
    constexpr double bs[4] = {  19.773013, -20.760787,  12.775556,  45.776885 };
    const double a = ((as[0] * m + as[1]) * m + as[2]) * m + as[3];
    const double b = ((bs[0] * m + bs[1]) * m + bs[2]) * m + bs[3];
    return { a, b };
}

[[nodiscard]] inline double wdl_win50_internal_unit(int material) noexcept {
    return wdl_win_rate_params(material).first;
}

[[nodiscard]] inline int normalize_score_to_cp(int raw_internal_score, int material) noexcept {
    const double a = wdl_win50_internal_unit(material);
    return static_cast<int>(std::round(100.0 * static_cast<double>(raw_internal_score) / a));
}

// Compute WDL probabilities in permille from raw_internal_score and weighted material, guaranteeing W + D + L == 1000
[[nodiscard]] inline WdlProbabilities compute_wdl(int raw_internal_score, int material) noexcept {
    if (raw_internal_score >= search::kTbWinThreshold) {
        return WdlProbabilities{ 1000, 0, 0 };
    }
    if (raw_internal_score <= -search::kTbWinThreshold) {
        return WdlProbabilities{ 0, 0, 1000 };
    }

    const auto [a, b] = wdl_win_rate_params(material);

    const auto sigmoid = [](double x) noexcept -> double {
        return 1.0 / (1.0 + std::exp(-x));
        };

    const double v = static_cast<double>(raw_internal_score);
    const double p_win = sigmoid((v - a) / b);
    const double p_loss = sigmoid((-v - a) / b);

    int w = static_cast<int>(std::round(p_win * 1000.0));
    int l = static_cast<int>(std::round(p_loss * 1000.0));
    w = std::clamp(w, 0, 1000);
    l = std::clamp(l, 0, 1000 - w);
    const int d = 1000 - w - l;

    return WdlProbabilities{ w, d, l };
}

enum class NumaPolicy : uint8_t {
    None = 0,
    System,
    BindNode,
    Interleave
};

[[nodiscard]] inline NumaPolicy parse_numa_policy(std::string_view sv) noexcept {
    if (sv == "None" || sv == "none")             return NumaPolicy::None;
    if (sv == "BindNode" || sv == "bindnode")     return NumaPolicy::BindNode;
    if (sv == "Interleave" || sv == "interleave") return NumaPolicy::Interleave;
    return NumaPolicy::System;
}

[[nodiscard]] inline std::string numa_policy_to_string(NumaPolicy p) {
    switch (p) {
        case NumaPolicy::None:       return "None";
        case NumaPolicy::System:     return "System";
        case NumaPolicy::BindNode:   return "BindNode";
        case NumaPolicy::Interleave: return "Interleave";
    }
    return "System";
}

// Snapshot the process's initial allowed CPU set once (respects external taskset / cgroups on Linux)
[[nodiscard]] inline const std::vector<size_t>& get_initial_allowed_cpus() noexcept {
    static const std::vector<size_t> allowed = []() {
        std::vector<size_t> cpus;
#if defined(__linux__) && !defined(__ANDROID__)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (sched_getaffinity(0, sizeof(cpu_set_t), &mask) == 0) {
            for (size_t i = 0; i < CPU_SETSIZE; ++i) {
                if (CPU_ISSET(i, &mask)) {
                    cpus.push_back(i);
                }
            }
        }
#endif
        if (cpus.empty()) {
            const unsigned int hw = std::max(1U, std::thread::hardware_concurrency());
            cpus.reserve(hw);
            for (size_t i = 0; i < hw; ++i) cpus.push_back(i);
        }
        return cpus;
    }();
    return allowed;
}

// Detect the calling thread's current NUMA node ID (0 on single-node systems)
[[nodiscard]] inline int detect_current_numa_node() noexcept {
#if defined(__linux__) && !defined(__ANDROID__) && defined(SYS_getcpu)
    unsigned cpu = 0, node = 0;
    if (syscall(SYS_getcpu, &cpu, &node, nullptr) == 0) {
        return static_cast<int>(node);
    }
    return 0;
#elif defined(_WIN32)
    PROCESSOR_NUMBER pn{};
    GetCurrentProcessorNumberEx(&pn);
    USHORT node = 0;
    if (GetNumaProcessorNodeEx(&pn, &node) && node != static_cast<USHORT>(0xFFFFU)) {
        return static_cast<int>(node);
    }
    return 0;
#else
    return 0;
#endif
}

// Bind a search worker thread to a logical CPU within the process's allowed affinity mask
inline void apply_thread_numa_policy(size_t thread_idx, size_t total_threads, NumaPolicy policy) noexcept {
    if (policy == NumaPolicy::None || policy == NumaPolicy::System) return;
    const auto& allowed = get_initial_allowed_cpus();
    const size_t n_cpus = std::max<size_t>(1U, allowed.size());

    size_t slot = thread_idx % n_cpus;
    if (policy == NumaPolicy::Interleave && total_threads > 1 && n_cpus > 1) {
        // Interleave policy: alternate thread placement across halves of the allowed CPU set
        const size_t half = std::max<size_t>(1U, n_cpus / 2U);
        slot = ((thread_idx & 1U) ? half : 0U) + (thread_idx / 2U) % half;
        slot %= n_cpus;
    }
    const size_t target_cpu = allowed[slot];

#if defined(_WIN32)
    const DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << (target_cpu % (sizeof(DWORD_PTR) * 8)));
    SetThreadAffinityMask(GetCurrentThread(), mask);
#elif defined(__linux__) && !defined(__ANDROID__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#elif defined(__ANDROID__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(target_cpu, &cpuset);
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
#else
    (void)target_cpu;
#endif
}

// ============================================================================
// 3. Dynamic Time Manager (wtime / btime / winc / binc / movestogo / movetime)
// ============================================================================

struct GoParameters {
    int64_t  wtime     = -1;
    int64_t  btime     = -1;
    int64_t  winc      = 0;
    int64_t  binc      = 0;
    int      movestogo = 0;
    int64_t  movetime  = -1;
    int      depth     = 0;
    uint64_t nodes     = 0;
    bool     infinite  = false;
    bool     ponder    = false;
};

struct TimeAllocation {
    int64_t soft_time_ms      = 0; // Soft limit checked between iterative deepening iterations
    int64_t hard_time_ms      = 0; // Normal hard limit checked inside search to prevent overshoot
    int64_t emergency_hard_ms = 0; // Extended hard limit unlocked during root fail-low recovery
};

[[nodiscard]] inline TimeAllocation compute_time_allocation(
    const GoParameters& go,
    Color us,
    int fullmove_number,
    int64_t move_overhead_ms = 100,
    bool ponder_enabled = false,
    int legal_move_count = 0) noexcept
{
    const int64_t overhead = std::clamp<int64_t>(move_overhead_ms, 10, 2000);

    // 1. Infinite mode: no time limit until stop is received
    if (go.infinite) {
        return TimeAllocation{0, 0, 0};
    }

    // 2. Fixed time per move: movetime <ms>
    if (go.movetime > 0) {
        const int64_t safe_mt = std::max<int64_t>(5, go.movetime - overhead);
        return TimeAllocation{safe_mt, safe_mt, safe_mt};
    }

    // 3. Smooth proportional clock allocation across the game
    const int64_t my_time = (us == Color::White) ? go.wtime : go.btime;
    const int64_t my_inc  = (us == Color::White) ? go.winc  : go.binc;

    if (my_time > 0) {
        const int64_t usable_time = std::max<int64_t>(10, my_time - overhead);

        // Explicit movestogo time control (e.g., 40 moves per session)
        if (go.movestogo > 0) {
            const int mtg = std::clamp(go.movestogo, 1, 50);
            int64_t opt = (usable_time / mtg) + (my_inc * 4) / 5;
            if (ponder_enabled) {
                opt = (opt * 5) / 4; // Increase optimum budget by 25% when pondering is enabled
            }
            int64_t max_t = std::min<int64_t>(usable_time * 75 / 100, opt * 2);
            int64_t emg_t = std::min<int64_t>(usable_time * 85 / 100, opt * 3);
            opt   = std::clamp<int64_t>(opt, 10, usable_time);
            max_t = std::clamp<int64_t>(max_t, opt, usable_time);
            emg_t = std::clamp<int64_t>(emg_t, max_t, usable_time);
            return TimeAllocation{opt, max_t, emg_t};
        }

        // Smooth estimated moves-to-go curve: 38 at move 1 -> plateaus at 30 from move 40 onward
        const int clamped_move = std::clamp(fullmove_number, 1, 80);
        const double mtg = 38.0 - 0.20 * static_cast<double>(std::min(clamped_move, 40));
        double base_opt_d = static_cast<double>(usable_time) / mtg + static_cast<double>(my_inc) * 0.85;

        // Middlegame focus (fullmoves 12..35)
        if (fullmove_number >= 12 && fullmove_number <= 35) {
            base_opt_d *= 1.20;
        }

        // Add a 25% soft-time bonus when Ponder is enabled (ponder hits reuse background search time)
        if (ponder_enabled) {
            base_opt_d *= 1.25;
        }

        const int64_t raw_optimum = static_cast<int64_t>(base_opt_d);
        int64_t optimum = raw_optimum;

        // Mild discount for positions with very few legal moves (2..5); emergency_hard stays based on raw_optimum
        if (legal_move_count == 2) {
            optimum = (optimum * 65) / 100;
        } else if (legal_move_count == 3) {
            optimum = (optimum * 75) / 100;
        } else if (legal_move_count == 4 || legal_move_count == 5) {
            optimum = (optimum * 85) / 100;
        }

        // Normal hard limit prevents overshoot on simple positions; emergency hard limit protects root fail-lows
        int64_t maximum   = std::min<int64_t>(usable_time * 35 / 100, (optimum * 5) / 2);
        int64_t emergency = std::min<int64_t>(usable_time * 55 / 100, (raw_optimum * 9) / 2);

        // Under severe time trouble (< 3s), tighten all limits to avoid flagging
        if (usable_time < 3000) {
            optimum   = std::min<int64_t>(optimum, usable_time / 4);
            maximum   = std::min<int64_t>(maximum, usable_time * 32 / 100);
            emergency = std::min<int64_t>(emergency, usable_time * 42 / 100);
        }

        optimum   = std::clamp<int64_t>(optimum, 10, usable_time);
        maximum   = std::clamp<int64_t>(maximum, optimum, usable_time);
        emergency = std::clamp<int64_t>(emergency, maximum, usable_time);

        return TimeAllocation{ optimum, maximum, emergency };
    }

    return TimeAllocation{0, 0, 0};
}

// ============================================================================
// 4. MultiPV Line Result & UCI Info Formatters
// ============================================================================

struct MultiPvLine {
    int               multipv_rank = 1;
    int               depth        = 1;
    int               seldepth     = 1;
    int               score        = 0;
    uint64_t          nodes        = 0;
    uint64_t          nps          = 0;
    int               hashfull     = 0;
    int64_t           time_ms = 0;
    uint64_t          tbhits = 0;
    Move              root_move = Move::null();
    std::vector<Move> pv           = {};
};

[[nodiscard]] inline std::string format_uci_score(int score, int material = 78) {
    std::ostringstream oss;
    if (score >= search::kMateThreshold) {
        const int plies_to_mate = search::kMateScore - score;
        const int moves_to_mate = std::max(1, (plies_to_mate + 1) / 2);
        oss << "mate " << moves_to_mate;
    }
    else if (score <= -search::kMateThreshold) {
        const int plies_to_mate = search::kMateScore + score;
        const int moves_to_mate = std::max(1, (plies_to_mate + 1) / 2);
        oss << "mate -" << moves_to_mate;
    }
    else if (score >= search::kTbWinThreshold) {
        oss << "cp 20000";
    }
    else if (score <= -search::kTbWinThreshold) {
        oss << "cp -20000";
    }
    else {
        // WDL-normalized display: +100 cp corresponds to ~50% win probability (display only; internal search scores are unchanged)
        const int cp = normalize_score_to_cp(score, material);
        oss << "cp " << cp;
    }
    return oss.str();
}

[[nodiscard]] inline std::string format_uci_info_line(
    const MultiPvLine& line,
    bool show_wdl,
    int material,
    bool chess960 = false)
{
    std::ostringstream oss;
    oss << "info depth " << line.depth
        << " seldepth " << line.seldepth
        << " multipv " << line.multipv_rank
        << " score " << format_uci_score(line.score, material);

    if (show_wdl) {
        const WdlProbabilities wdl = compute_wdl(line.score, material);
        oss << " wdl " << wdl.win_permill << " " << wdl.draw_permill << " " << wdl.loss_permill;
    }

    oss << " nodes " << line.nodes
        << " nps " << line.nps
        << " hashfull " << line.hashfull
        << " tbhits " << line.tbhits
        << " time " << line.time_ms
        << " pv";

    for (Move m : line.pv) {
        oss << " " << m.to_uci(chess960);
    }
    return oss.str();
}

// ============================================================================
// 5. UCI Engine Controller (Options, Opening Book, Lazy SMP Thread Pool & Async Search)
// ============================================================================


inline std::string get_executable_directory() {
#if defined(_WIN32)
    char buffer[MAX_PATH];
    const DWORD len = GetModuleFileNameA(NULL, buffer, MAX_PATH);
    if (len > 0) {
        std::string p(buffer, len);
        const size_t slash = p.find_last_of("\\/");
        if (slash != std::string::npos) {
            return p.substr(0, slash + 1);
        }
    }
#elif defined(__linux__)
    char buffer[1024];
    const ssize_t len = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if (len > 0) {
        buffer[len] = '\0';
        std::string p(buffer);
        const size_t slash = p.find_last_of('/');
        if (slash != std::string::npos) {
            return p.substr(0, slash + 1);
        }
    }
#elif defined(__APPLE__)
    char buffer[1024];
    uint32_t size = sizeof(buffer);
    if (_NSGetExecutablePath(buffer, &size) == 0) {
        std::string p(buffer);
        const size_t slash = p.find_last_of('/');
        if (slash != std::string::npos) {
            return p.substr(0, slash + 1);
        }
    }
#endif
    return "./";
}

// Map UCI_Elo [1350..3200] to (base_depth, jitter_radius) for human-like fluctuation search after move 10
[[nodiscard]] inline std::pair<int, int> compute_limit_depth_params(int uci_elo) noexcept {
    const int e = std::clamp(uci_elo, 1350, 3200);
    auto lerp_round = [](int x, int x0, int x1, int y0, int y1) noexcept -> int {
        const int num = (x - x0) * (y1 - y0);
        const int den = x1 - x0;
        return y0 + (num >= 0 ? (num + den / 2) / den : (num - den / 2) / den);
    };

    int base_d = 2;
    if (e <= 1400)      base_d = lerp_round(e, 1350, 1400,  2,  3);
    else if (e <= 1800) base_d = lerp_round(e, 1400, 1800,  3,  6);
    else if (e <= 2200) base_d = lerp_round(e, 1800, 2200,  6,  9);
    else if (e <= 2600) base_d = lerp_round(e, 2200, 2600,  9, 13);
    else if (e <= 3000) base_d = lerp_round(e, 2600, 3000, 13, 16);
    else                base_d = lerp_round(e, 3000, 3200, 16, 18);

    int jitter_d = 1;
    if (e <= 1400)      jitter_d = 1;
    else if (e <= 1800) jitter_d = lerp_round(e, 1400, 1800, 1, 2);
    else if (e <  2200) jitter_d = lerp_round(e, 1800, 2200, 2, 4);
    else                jitter_d = 4;

    return { base_d, jitter_d };
}

// Safety guard for BlunderRate PV2 selection: blocks self-mate/TB-loss, missing mate-in-1, or > 400 cp relative drop
[[nodiscard]] inline bool is_pv2_safe_for_blunder(
    const MultiPvLine& pv1,
    const MultiPvLine& pv2,
    int wdl_material) noexcept
{
    const int s1 = pv1.score;
    const int s2 = pv2.score;

    // Never walk into forced mate or tablebase loss
    if (s2 <= -search::kTbWinThreshold) return false;
    // Never miss an immediate mate in 1
    if (s1 >= search::kMateScore - 2) return false;

    // If PV1 is a forced mate / TB win, only allow PV2 if it is also winning by forced mate/TB or >= +600 cp
    if (s1 >= search::kTbWinThreshold) {
        if (s2 >= search::kTbWinThreshold) return true;
        return normalize_score_to_cp(s2, wdl_material) >= 600;
    }

    const int cp1 = normalize_score_to_cp(s1, wdl_material);
    const int cp2 = normalize_score_to_cp(s2, wdl_material);
    return (cp1 - cp2) <= 400;
}

struct EngineOptions {
    size_t      hash_mb = 64;
    size_t      threads = 1;
    NumaPolicy  numa_policy = NumaPolicy::System;
    size_t      multi_pv = 1;
    bool        ponder = false;      // Disabled by default
    bool        uci_chess960 = false; // Chess960 / FRC / DFRC mode toggle
    bool        uci_show_wdl = true;
    bool        own_book = false;    // Disabled by default for tournament/GUI compliance
    bool        book_best_move = false; // false: weighted random selection; true: highest-weight move
    std::string book_path = "<empty>";
    std::string eval_file = "LiteFish-net-v6-threats.bin";
    int64_t     move_overhead_ms = 200; // Safety margin for GUI/network latency (ms)
    std::string style = "Normal"; // Playing style preset: Normal / Aggressive / Solid
    int         contempt = 0;        // Draw contempt in cp: 0 by default, 35 for Aggressive, -25 for Solid
    int         anti_trade = 100;    // Anti-trade scaling factor (0..200%, default 100%; unbiased when Contempt=0)
    bool        uci_limit_strength = false; // Master switch for human-like strength limiting
    int         uci_elo = 2721;      // Target Elo [1350..3200] controlling base depth and depth jitter radius
    int         blunder_rate = 0;    // Probability [0..100]% of playing safe PV2 after move 10 when UCI_LimitStrength=true
    std::string syzygy_path = "<empty>";
    int         syzygy_probe_depth = 1;
    bool        syzygy_50_move_rule = true;
    int         syzygy_probe_limit = 7;
};

class UciEngine {
public:
    explicit UciEngine(std::ostream& out_stream = std::cout)
        : out_(out_stream),
          shared_evaluator_(std::make_shared<nnue::Evaluator>()),
          main_searcher_(options_.hash_mb, shared_evaluator_)
    {
        {
            std::random_device rd;
            const uint64_t t_seed = static_cast<uint64_t>(
                std::chrono::high_resolution_clock::now().time_since_epoch().count());
            const uint64_t r_seed = (static_cast<uint64_t>(rd()) << 32U) ^ static_cast<uint64_t>(rd());
            limit_rng_.seed(r_seed ^ t_seed ^ 0x9E3779B97F4A7C15ULL);
        }
        (void)root_pos_.set_from_fen(Position::kStartFEN);

        // Prefer loading the embedded network; fall back to probing external paths if not linked in
        if (shared_evaluator_->load_embedded_network()) {
            options_.eval_file = "LiteFish-net-v6-threats.bin";
        }
        else {
            const std::string exe_dir = get_executable_directory();
            const std::vector<std::string> search_dirs = {
                "",
                exe_dir,
                "engines/",
                exe_dir + "engines/",
                "../",
                exe_dir + "../"
            };
            for (const auto& fname : { "LiteFish-net-v6-threats.bin", "SparkfishV4.nnue", "custom_1024x2.nnue" }) {
                for (const auto& dir : search_dirs) {
                    const std::string candidate = dir + fname;
                    if (shared_evaluator_->load_network(candidate)) {
                        options_.eval_file = candidate;
                        break;
                    }
                }
                if (shared_evaluator_->is_network_loaded()) break;
            }
        }

        // Auto-detect local syzygy / syzygy345 tablebase directories
        {
            const std::string exe_dir = get_executable_directory();
            for (const std::string& cand : { exe_dir + "syzygy", exe_dir + "syzygy345", std::string("syzygy"), std::string("syzygy345") }) {
                if (tb_init(cand.c_str()) && TB_LARGEST > 0) {
                    options_.syzygy_path = cand;
                    break;
                }
            }
        }

        // Snapshot initial CPU affinity and main NUMA node before any worker thread starts
        (void)get_initial_allowed_cpus();
        main_numa_node_ = detect_current_numa_node();

        // Print startup banner with engine identity and NNUE load status
        out_ << "SparkFish 4.1 Alpha by Charles Everett\n";
        if (shared_evaluator_->is_network_loaded()) {
            out_ << "info string NNUE: \"" << options_.eval_file << "\" loaded and verified ("
                 << nnue::kRawFileSize << " B raw / " << nnue::kPaddedFileSize << " B padded)\n";
        }
        else {
            out_ << "info string CRITICAL WARNING: LiteFish-net-v6-threats.bin NOT FOUND! Engine is running on DUMMY test weights!\n";
        }
        out_ << std::flush;
    }

    ~UciEngine() {
        stop_search();
        shutdown_main_worker();
        shutdown_helper_pool();
        tb_free();
    }

    // Process a single UCI command line; returns false on "quit" to exit the main loop
    bool process_command(const std::string& raw_line) {
        std::istringstream iss(raw_line);
        std::string token;
        if (!(iss >> token)) {
            // Strict UCI compliance: ignore blank lines silently
            return true;
        }

        // Interactive tolerance: handle pasted piped commands such as "echo isready | SparkFish.exe"
        if (token == "echo") {
            std::string sub;
            if (iss >> sub) {
                if (sub == "isready") { cmd_isready(); return true; }
                if (sub == "uci") { cmd_uci(); return true; }
            }
        }

        if (token == "uci") {
            cmd_uci();
        } else if (token == "isready") {
            cmd_isready();
        } else if (token == "ucinewgame") {
            cmd_ucinewgame();
        } else if (token == "setoption") {
            cmd_setoption(iss);
        } else if (token == "position") {
            cmd_position(iss);
        } else if (token == "go") {
            cmd_go(iss);
        } else if (token == "ponderhit") {
            cmd_ponderhit();
        } else if (token == "stop") {
            stop_search();
        } else if (token == "d" || token == "display") {
            out_ << "FEN: " << root_pos_.to_fen() << "\n"
                 << "Zobrist: 0x" << std::hex << root_pos_.zobrist_key()
                 << " | PolyglotKey: 0x" << polyglot::compute_key(root_pos_) << std::dec << "\n" << std::flush;
        } else if (token == "quit") {
            stop_search();
            return false;
        }

        return true;
    }

    // Run the blocking UCI command loop on the input stream
    void run_loop(std::istream& in_stream = std::cin) {
        std::string line;
        while (std::getline(in_stream, line)) {
            if (!process_command(line)) {
                break;
            }
        }
    }

    // Block until the background search thread finishes (used by tests and CLI bench)
    void wait_for_search() {
        std::unique_lock<std::mutex> lk(main_mtx_);
        main_done_cv_.wait(lk, [this]() { return !main_busy_; });
    }

    [[nodiscard]] const EngineOptions& options() const noexcept { return options_; }
    [[nodiscard]] const Position& position() const noexcept { return root_pos_; }
    [[nodiscard]] polyglot::OpeningBook& book() noexcept { return book_; }

private:
    std::ostream&                     out_;
    std::mutex                        io_mutex_{};
    EngineOptions                     options_{};
    Position                          root_pos_{};
    std::vector<StateInfo>            game_state_history_{};

    std::shared_ptr<nnue::Evaluator>  shared_evaluator_;
    search::Searcher                  main_searcher_;
    std::vector<std::unique_ptr<search::Searcher>> helper_searchers_{};
    polyglot::OpeningBook             book_{};
    std::mutex                        limit_rng_mtx_{};
    std::mt19937_64                   limit_rng_{};

    [[nodiscard]] int sample_limit_int(int lo, int hi) noexcept {
        if (hi <= lo) return lo;
        std::lock_guard<std::mutex> lk(limit_rng_mtx_);
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(limit_rng_);
    }

    struct MainSearchJob {
        Position       pos{};
        GoParameters   go{};
        TimeAllocation alloc{};
    };
    struct HelperWorker {
        LargeStackThread        thread{};
        std::mutex              mtx{};
        std::condition_variable cv{};
        std::condition_variable done_cv{};
        bool                    has_job = false;
        bool                    busy = false;
        bool                    quit = false;
        size_t                  idx = 0;
        Position                pos{};
        int                     max_depth = 1;
        TimeAllocation          alloc{};
        std::atomic<uint64_t>*  helper_total_nodes = nullptr;
    };

    LargeStackThread                  main_worker_{};
    std::mutex                        main_mtx_{};
    std::condition_variable           main_cv_{};
    std::condition_variable           main_done_cv_{};
    bool                              main_has_job_ = false;
    bool                              main_busy_ = false;
    bool                              main_quit_ = false;
    MainSearchJob                     main_job_{};

    std::vector<std::unique_ptr<HelperWorker>> helper_pool_{};

    // Per-NUMA-node read-only NNUE weight replicas (eliminates cross-socket traffic on multi-socket servers)
    int                                              main_numa_node_ = 0;
    std::mutex                                       numa_eval_mtx_{};
    std::map<int, std::shared_ptr<nnue::Evaluator>>  numa_evaluators_{};
    std::atomic<uint64_t>                            eval_generation_{ 1ULL };

    [[nodiscard]] std::shared_ptr<nnue::Evaluator> get_local_evaluator_for_node(int node_id) {
        if (node_id == main_numa_node_) {
            return shared_evaluator_;
        }
        std::lock_guard<std::mutex> lk(numa_eval_mtx_);
        auto it = numa_evaluators_.find(node_id);
        if (it != numa_evaluators_.end()) {
            return it->second;
        }
        // Cloned on the calling thread bound to node_id so First-Touch places the 72.9 MB weights locally
        auto local_copy = shared_evaluator_->clone();
        numa_evaluators_[node_id] = local_copy;
        return local_copy;
    }

    void invalidate_numa_evaluators() {
        {
            std::lock_guard<std::mutex> lk(numa_eval_mtx_);
            numa_evaluators_.clear();
        }
        eval_generation_.fetch_add(1ULL, std::memory_order_release);
    }

    std::atomic<bool>                 searching_{ false };
    search::SearchControl             search_ctrl_{};
    std::mutex                        ponder_mtx_{};
    std::condition_variable           ponder_cv_{};
    int                               last_search_score_ = search::kValueNone;

    [[nodiscard]] static std::string to_lower_ascii(std::string_view sv) {
        std::string out(sv);
        for (char& ch : out) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        return out;
    }

    [[nodiscard]] static bool parse_bool_option(std::string_view sv) noexcept {
        if (sv == "1") return true;
        if (sv.size() == 4) {
            return (std::tolower(static_cast<unsigned char>(sv[0])) == 't' &&
                    std::tolower(static_cast<unsigned char>(sv[1])) == 'r' &&
                    std::tolower(static_cast<unsigned char>(sv[2])) == 'u' &&
                    std::tolower(static_cast<unsigned char>(sv[3])) == 'e');
        }
        return false;
    }

    [[nodiscard]] Move resolve_legal_ponder_move(
        const Position& root_pos,
        Move best_move,
        Move candidate_ponder,
        bool prefer_book = false) const noexcept
    {
        if (!options_.ponder || best_move.is_none()) return Move::null();

        Position child = root_pos;
        StateInfo st{};
        child.make_move(best_move, st);

        MoveList child_legal;
        generate_legal_moves(child, child_legal);
        if (child_legal.empty()) return Move::null();

        auto is_legal = [&](Move m) noexcept -> bool {
            if (m.is_none()) return false;
            for (Move lm : child_legal) {
                if (lm == m) return true;
            }
            return false;
        };

        // 1. Validate the candidate ponder move from the PV first
        if (is_legal(candidate_ponder)) {
            return candidate_ponder;
        }

        // 2. If the best move came from the book (standard chess only), probe the book for the most likely reply
        if (prefer_book && !options_.uci_chess960 && !root_pos.is_chess960() && options_.own_book && book_.is_loaded()) {
            const Move book_reply = book_.probe(child, true);
            if (is_legal(book_reply)) {
                return book_reply;
            }
        }

        // 3. Fall back to probing the transposition table (TT) for a legal ponder move
        search::TTEntry tte{};
        if (main_searcher_.tt().probe(child.zobrist_key(), tte)) {
            const Move tt_mv = tte.move();
            if (is_legal(tt_mv)) {
                return tt_mv;
            }
        }

        // 4. Final fallback: probe the opening book if enabled and loaded
        if (!prefer_book && options_.own_book && book_.is_loaded()) {
            const Move book_reply = book_.probe(child, true);
            if (is_legal(book_reply)) {
                return book_reply;
            }
        }

        return Move::null();
    }

    void ensure_main_worker_started() {
        if (main_worker_.joinable()) return;
        main_worker_ = LargeStackThread([this]() {
            while (true) {
                MainSearchJob job{};
                {
                    std::unique_lock<std::mutex> lk(main_mtx_);
                    main_cv_.wait(lk, [this]() { return main_has_job_ || main_quit_; });
                    if (main_quit_ && !main_has_job_) break;
                    job = main_job_;
                    main_has_job_ = false;
                }
                run_lazy_smp_search(job.pos, job.go, job.alloc);
                {
                    std::lock_guard<std::mutex> lk(main_mtx_);
                    main_busy_ = false;
                }
                main_done_cv_.notify_all();
            }
        });
    }

    void shutdown_main_worker() {
        if (!main_worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(main_mtx_);
            main_quit_ = true;
        }
        main_cv_.notify_all();
        main_worker_.join();
    }

    void shutdown_helper_pool() {
        for (auto& w : helper_pool_) {
            if (!w) continue;
            {
                std::lock_guard<std::mutex> lk(w->mtx);
                w->quit = true;
            }
            w->cv.notify_all();
            if (w->thread.joinable()) w->thread.join();
        }
        helper_pool_.clear();
    }

    void cmd_isready() {
        std::lock_guard<std::mutex> lock(io_mutex_);
        if (shared_evaluator_->is_network_loaded()) {
            out_ << "info string NNUE file: \"" << options_.eval_file << "\" loaded and verified ("
                 << nnue::kRawFileSize << " B raw / " << nnue::kPaddedFileSize << " B padded)\n";
        } else {
            out_ << "info string CRITICAL WARNING: LiteFish-net-v6-threats.bin NOT FOUND! Engine is running on DUMMY test weights!\n";
        }
        out_ << "readyok\n" << std::flush;
    }

    void cmd_uci() {
        std::lock_guard<std::mutex> lock(io_mutex_);
        out_ << "id name SparkFish 4.1 Alpha\n"
            << "id author Charles Everett\n"
            << "option name UCI_LimitStrength type check default " << (options_.uci_limit_strength ? "true" : "false") << "\n"
            << "option name UCI_Elo type spin default " << options_.uci_elo << " min 1350 max 3200\n"
            << "option name BlunderRate type spin default " << options_.blunder_rate << " min 0 max 100\n"
            << "option name Hash type spin default " << options_.hash_mb << " min 1 max 262144\n"
            << "option name Threads type spin default " << options_.threads << " min 1 max 512\n"
            << "option name NumaPolicy type combo default " << numa_policy_to_string(options_.numa_policy)
            << " var None var System var BindNode var Interleave\n"
            << "option name MultiPV type spin default " << options_.multi_pv << " min 1 max 16\n"
            << "option name Style type combo default " << options_.style << " var Normal var Aggressive var Solid\n"
            << "option name Contempt type spin default " << options_.contempt << " min -100 max 100\n"
            << "option name AntiTrade type spin default " << options_.anti_trade << " min 0 max 200\n"
            << "option name Ponder type check default " << (options_.ponder ? "true" : "false") << "\n"
            << "option name UCI_Chess960 type check default " << (options_.uci_chess960 ? "true" : "false") << "\n"
            << "option name UCI_ShowWDL type check default " << (options_.uci_show_wdl ? "true" : "false") << "\n"
            << "option name Move Overhead type spin default " << options_.move_overhead_ms << " min 0 max 5000\n"
            << "option name OwnBook type check default " << (options_.own_book ? "true" : "false") << "\n"
            << "option name BookBestMove type check default " << (options_.book_best_move ? "true" : "false") << "\n"
            << "option name BookPath type string default <empty>\n"
            << "option name EvalFile type string default " << options_.eval_file << "\n"
            << "option name SyzygyPath type string default <empty>\n"
            << "option name SyzygyProbeDepth type spin default " << options_.syzygy_probe_depth << " min 1 max 100\n"
            << "option name Syzygy50MoveRule type check default " << (options_.syzygy_50_move_rule ? "true" : "false") << "\n"
            << "option name SyzygyProbeLimit type spin default " << options_.syzygy_probe_limit << " min 0 max 7\n"
            << "uciok\n" << std::flush;
    }

    void cmd_ucinewgame() {
        stop_search();
        main_searcher_.tt().clear(options_.threads);
        main_searcher_.clear_heuristics();
        for (auto& helper : helper_searchers_) {
            helper->clear_heuristics();
        }
        game_state_history_.clear();
        last_search_score_ = search::kValueNone;
        (void)root_pos_.set_from_fen(Position::kStartFEN, options_.uci_chess960);
    }

    void cmd_setoption(std::istringstream& iss) {
        stop_search();

        std::string token, name, value;
        if (!(iss >> token) || to_lower_ascii(token) != "name") return;

        while (iss >> token && to_lower_ascii(token) != "value") {
            if (!name.empty()) name += " ";
            name += token;
        }
        if (to_lower_ascii(token) == "value") {
            std::getline(iss, value);
            const auto first = value.find_first_not_of(" \t");
            if (first != std::string::npos) {
                value = value.substr(first);
            }
            else {
                value.clear();
            }
            // Strip trailing CR and whitespace left over from Windows pipes
            while (!value.empty() && (value.back() == '\r' || value.back() == ' ' || value.back() == '\t')) {
                value.pop_back();
            }
            // Strip optional surrounding double quotes "..."
            if (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
                value = value.substr(1, value.size() - 2);
            }
        }

        const std::string lname = to_lower_ascii(name);
        const std::string lval  = to_lower_ascii(value);

        if (lname == "uci_limitstrength") {
            options_.uci_limit_strength = parse_bool_option(value);
        }
        else if (lname == "uci_elo" || lname == "elo") {
            const int elo = std::clamp(std::stoi(value.empty() ? "2721" : value), 1350, 3200);
            options_.uci_elo = elo;
        }
        else if (lname == "blunderrate" || lname == "blunder rate" || lname == "blunder_rate") {
            const int br = std::clamp(std::stoi(value.empty() ? "0" : value), 0, 100);
            options_.blunder_rate = br;
        }
        else if (lname == "hash") {
            const int mb = std::clamp(std::stoi(value.empty() ? "64" : value), 1, 262144);
            options_.hash_mb = static_cast<size_t>(mb);
            main_searcher_.resize_tt_mb(options_.hash_mb, options_.threads);
        }
        else if (lname == "threads") {
            const int t = std::clamp(std::stoi(value.empty() ? "1" : value), 1, 512);
            options_.threads = static_cast<size_t>(t);
            rebuild_helper_threads();
        }
        else if (lname == "numapolicy") {
            options_.numa_policy = parse_numa_policy(value);
        }
        else if (lname == "multipv") {
            const int mpv = std::clamp(std::stoi(value.empty() ? "1" : value), 1, 16);
            options_.multi_pv = static_cast<size_t>(mpv);
        }
        else if (lname == "style") {
            if (lval == "aggressive") {
                options_.style = "Aggressive";
                options_.contempt = 35; // Aggressive preset: +35 cp draw contempt
            }
            else if (lval == "solid") {
                options_.style = "Solid";
                options_.contempt = -25; // Solid preset: -25 cp draw contempt
            }
            else {
                options_.style = "Normal";
                options_.contempt = 0;   // Normal objective preset
            }
        }
        else if (lname == "contempt") {
            const int c = std::clamp(std::stoi(value.empty() ? "0" : value), -100, 100);
            options_.contempt = c;
            if (c > 15)       options_.style = "Aggressive";
            else if (c < -5)  options_.style = "Solid";
            else              options_.style = "Normal";
        }
        else if (lname == "antitrade") {
            const int at = std::clamp(std::stoi(value.empty() ? "100" : value), 0, 200);
            options_.anti_trade = at;
        }
        else if (lname == "ponder") {
            options_.ponder = parse_bool_option(value);
        }
        else if (lname == "uci_chess960") {
            options_.uci_chess960 = parse_bool_option(value);
            root_pos_.set_chess960(options_.uci_chess960);
        }
        else if (lname == "uci_showwdl") {
            options_.uci_show_wdl = parse_bool_option(value);
        }
        else if (lname == "move overhead" || lname == "moveoverhead") {
            const int64_t ov = std::clamp<int64_t>(std::stoll(value.empty() ? "200" : value), 0LL, 5000LL);
            options_.move_overhead_ms = ov;
        }
        else if (lname == "ownbook") {
            options_.own_book = parse_bool_option(value);
        }
        else if (lname == "bookbestmove" || lname == "bestbookmove") {
            options_.book_best_move = parse_bool_option(value);
        }
        else if (lname == "bookpath" || lname == "bookfile" || lname == "book") {
            if (value.empty() || lval == "<empty>") {
                book_.clear();
                options_.book_path = "<empty>";
            }
            else {
                const bool ok = book_.load(value, get_executable_directory());
                if (ok) {
                    options_.book_path = value;
                }
                std::lock_guard<std::mutex> lock(io_mutex_);
                out_ << "info string Polyglot book \"" << value << "\" "
                    << (ok ? ("loaded (" + std::to_string(book_.size()) + " entries)") : "failed to load")
                    << "\n" << std::flush;
            }
        }
        else if (lname == "syzygypath") {
            options_.syzygy_path = (value.empty() || lval == "<empty>") ? "<empty>" : value;
            if (options_.syzygy_path == "<empty>") {
                tb_free();
            }
            else {
                const bool ok = tb_init(options_.syzygy_path.c_str());
                std::lock_guard<std::mutex> lock(io_mutex_);
                out_ << "info string Found " << TB_LARGEST << "-men Syzygy tablebases ("
                    << (ok ? "ok" : "empty/failed") << ")\n" << std::flush;
            }
        }
        else if (lname == "syzygyprobedepth") {
            options_.syzygy_probe_depth = std::clamp(std::stoi(value.empty() ? "1" : value), 1, 100);
        }
        else if (lname == "syzygy50moverule") {
            options_.syzygy_50_move_rule = parse_bool_option(value);
        }
        else if (lname == "syzygyprobelimit") {
            options_.syzygy_probe_limit = std::clamp(std::stoi(value.empty() ? "7" : value), 0, 7);
        }
        else if (lname == "evalfile") {
            if (value.empty() || lval == "<empty>" || lval == "<embedded>" || lval == "litefish-net-v6-threats.bin") {
                const bool ok = shared_evaluator_->load_embedded_network();
                if (ok) {
                    options_.eval_file = "LiteFish-net-v6-threats.bin";
                    invalidate_numa_evaluators();
                }
                std::lock_guard<std::mutex> lock(io_mutex_);
                out_ << "info string NNUE EvalFile \"LiteFish-net-v6-threats.bin\" "
                    << (ok ? ("loaded (" + std::to_string(nnue::kRawFileSize) + " B raw verified)") : "not available")
                    << "\n" << std::flush;
            }
            else {
                const bool ok = shared_evaluator_->load_network(value);
                if (ok) {
                    options_.eval_file = value;
                    invalidate_numa_evaluators();
                }
                std::lock_guard<std::mutex> lock(io_mutex_);
                out_ << "info string NNUE EvalFile \"" << value << "\" "
                    << (ok ? ("loaded (" + std::to_string(nnue::kRawFileSize) + " B raw verified)") : "failed to load")
                    << "\n" << std::flush;
            }
        }
    }

    void rebuild_helper_threads() {
        shutdown_helper_pool();
        helper_searchers_.clear();
        if (options_.threads > 1) {
            const size_t helper_count = options_.threads - 1;
            helper_searchers_.reserve(helper_count);
            helper_pool_.reserve(helper_count);
            for (size_t i = 0; i < helper_count; ++i) {
                // Lazy SMP: all helper threads share the main searcher's 4-way set-associative TT and NNUE weights
                helper_searchers_.push_back(
                    std::make_unique<search::Searcher>(main_searcher_.shared_tt(), shared_evaluator_));
                auto hw = std::make_unique<HelperWorker>();
                HelperWorker* raw_w = hw.get();
                raw_w->thread = LargeStackThread([this, raw_w]() {
                    bool numa_applied = false;
                    uint64_t bound_eval_gen = 0ULL;
                    while (true) {
                        size_t idx = 0;
                        Position pos{};
                        int max_depth = 1;
                        TimeAllocation alloc{};
                        std::atomic<uint64_t>* total_nodes_ptr = nullptr;
                        {
                            std::unique_lock<std::mutex> lk(raw_w->mtx);
                            raw_w->cv.wait(lk, [raw_w]() { return raw_w->has_job || raw_w->quit; });
                            if (raw_w->quit && !raw_w->has_job) break;
                            idx = raw_w->idx;
                            pos = raw_w->pos;
                            max_depth = raw_w->max_depth;
                            alloc = raw_w->alloc;
                            total_nodes_ptr = raw_w->helper_total_nodes;
                            raw_w->has_job = false;
                        }
                        if (!search_ctrl_.uci_stop.load(std::memory_order_acquire) &&
                            !search_ctrl_.helpers_stop.load(std::memory_order_acquire))
                        {
                            if (!numa_applied) {
                                apply_thread_numa_policy(idx + 1, options_.threads, options_.numa_policy);
                                numa_applied = true;
                            }
                            const uint64_t cur_gen = eval_generation_.load(std::memory_order_acquire);
                            if (bound_eval_gen != cur_gen) {
                                const int node_id = detect_current_numa_node();
                                helper_searchers_[idx]->set_evaluator(get_local_evaluator_for_node(node_id));
                                bound_eval_gen = cur_gen;
                            }
                            search::SearchLimits worker_limits{};
                            worker_limits.max_depth = std::min(search::kMaxPly - 2, max_depth + static_cast<int>(idx & 1U));
                            worker_limits.hard_time_ms = alloc.hard_time_ms;
                            worker_limits.contempt = options_.contempt;
                            worker_limits.anti_trade = options_.anti_trade;
                            worker_limits.thread_id = static_cast<int>(idx + 1);
                            worker_limits.syzygy_probe_depth = options_.syzygy_probe_depth;
                            worker_limits.syzygy_50_move_rule = options_.syzygy_50_move_rule;
                            worker_limits.syzygy_probe_limit = options_.syzygy_probe_limit;
                            const auto st = helper_searchers_[idx]->search_position(
                                pos, worker_limits, nullptr, false, &search_ctrl_);
                            if (total_nodes_ptr) {
                                total_nodes_ptr->fetch_add(st.nodes, std::memory_order_relaxed);
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(raw_w->mtx);
                            raw_w->busy = false;
                        }
                        raw_w->done_cv.notify_all();
                    }
                });
                helper_pool_.push_back(std::move(hw));
            }
        }
    }

    void cmd_position(std::istringstream& iss) {
        stop_search();

        std::string token;
        if (!(iss >> token)) return;

        Position new_pos;
        if (token == "startpos") {
            (void)new_pos.set_from_fen(Position::kStartFEN, options_.uci_chess960);
            iss >> token; // May be "moves"
        } else if (token == "fen") {
            std::string fen;
            while (iss >> token && token != "moves") {
                if (!fen.empty()) fen += " ";
                fen += token;
            }
            if (!new_pos.set_from_fen(fen, options_.uci_chess960)) {
                return;
            }
        } else {
            return;
        }

        game_state_history_.clear();
        game_state_history_.reserve(256);

        if (token == "moves") {
            std::string move_str;
            while (iss >> move_str) {
                for (char& ch : move_str) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                MoveList legal;
                generate_legal_moves(new_pos, legal);
                Move matched = Move::null();
                const bool is_960 = new_pos.is_chess960();
                for (Move m : legal) {
                    if (m.to_uci(is_960) == move_str) {
                        matched = m;
                        break;
                    }
                }
                // Accept alternate castling notation sent by some GUIs around standard/Chess960 transitions
                if (matched.is_none()) {
                    for (Move m : legal) {
                        if (m.is_castling() && m.to_uci(!is_960) == move_str) {
                            matched = m;
                            break;
                        }
                    }
                }
                if (matched.is_none()) break;
                game_state_history_.emplace_back();
                new_pos.make_move(matched, game_state_history_.back());
            }
        }

        root_pos_ = std::move(new_pos);
    }

    void cmd_go(std::istringstream& iss) {
        stop_search();

        GoParameters go{};
        std::string token;
        while (iss >> token) {
            if (token == "perft") {
                int p_depth = 1;
                if (iss >> p_depth) {
                    p_depth = std::max(1, p_depth);
                    Position p_pos = root_pos_;
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto entries = perft_divide(p_pos, p_depth);
                    uint64_t total = 0ULL;
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    for (const auto& e : entries) {
                        out_ << e.move.to_uci(p_pos.is_chess960()) << ": " << e.nodes << "\n";
                        total += e.nodes;
                    }
                    const auto ms = std::max<int64_t>(1,
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count());
                    out_ << "\nNodes searched: " << total
                        << " | Time: " << ms << " ms"
                        << " | NPS: " << (total * 1000ULL) / static_cast<uint64_t>(ms) << "\n" << std::flush;
                }
                return;
            }
            if (token == "wtime")         iss >> go.wtime;
            else if (token == "btime")    iss >> go.btime;
            else if (token == "winc")     iss >> go.winc;
            else if (token == "binc")     iss >> go.binc;
            else if (token == "movestogo") iss >> go.movestogo;
            else if (token == "movetime") iss >> go.movetime;
            else if (token == "depth")    iss >> go.depth;
            else if (token == "nodes")    iss >> go.nodes;
            else if (token == "infinite") go.infinite = true;
            else if (token == "ponder")   go.ponder   = true;
        }

        MoveList go_legal_moves;
        generate_legal_moves(root_pos_, go_legal_moves);

        const TimeAllocation alloc = compute_time_allocation(
            go, root_pos_.side_to_move(), root_pos_.fullmove_number(),
            options_.move_overhead_ms, options_.ponder,
            static_cast<int>(go_legal_moves.size()));

        // Initialize shared SearchControl before waking workers to prevent lost stop/ponderhit races
        const int64_t now_ms = search::SearchControl::now_ms();
        {
            std::lock_guard<std::mutex> plk(ponder_mtx_);
            search_ctrl_.uci_stop.store(false, std::memory_order_relaxed);
            search_ctrl_.helpers_stop.store(false, std::memory_order_relaxed);
            search_ctrl_.ponder.store(go.ponder, std::memory_order_relaxed);
            search_ctrl_.search_start_ms.store(now_ms, std::memory_order_relaxed);
            search_ctrl_.ponderhit_epoch_ms.store(0, std::memory_order_relaxed);
            search_ctrl_.soft_time_ms.store(alloc.soft_time_ms, std::memory_order_relaxed);
            search_ctrl_.hard_time_ms.store(alloc.hard_time_ms, std::memory_order_relaxed);
            search_ctrl_.emergency_hard_ms.store(alloc.emergency_hard_ms, std::memory_order_relaxed);
            search_ctrl_.in_root_fail_low.store(false, std::memory_order_release);
        }
        searching_.store(true, std::memory_order_relaxed);

        const Position search_pos = root_pos_;

        ensure_main_worker_started();
        {
            std::lock_guard<std::mutex> lk(main_mtx_);
            main_job_ = MainSearchJob{ search_pos, go, alloc };
            main_has_job_ = true;
            main_busy_ = true;
        }
        main_cv_.notify_one();
    }

    void cmd_ponderhit() {
        // Opponent played the expected move: atomically transition from pondering to timed search if not already stopped
        bool woke = false;
        {
            std::lock_guard<std::mutex> plk(ponder_mtx_);
            if (search_ctrl_.ponder.load(std::memory_order_acquire) &&
                !search_ctrl_.uci_stop.load(std::memory_order_acquire))
            {
                search_ctrl_.ponderhit_epoch_ms.store(search::SearchControl::now_ms(), std::memory_order_release);
                search_ctrl_.ponder.store(false, std::memory_order_release);
                woke = true;
            }
        }
        if (woke) {
            ponder_cv_.notify_all();
        }
    }

    void stop_search() {
        {
            std::lock_guard<std::mutex> plk(ponder_mtx_);
            search_ctrl_.uci_stop.store(true, std::memory_order_release);
            search_ctrl_.helpers_stop.store(true, std::memory_order_release);
            search_ctrl_.ponder.store(false, std::memory_order_release);
        }
        ponder_cv_.notify_all();
        main_searcher_.request_stop();
        for (auto& helper : helper_searchers_) {
            helper->request_stop();
        }
        {
            std::unique_lock<std::mutex> lk(main_mtx_);
            main_done_cv_.wait(lk, [this]() { return !main_busy_; });
        }
        searching_.store(false, std::memory_order_relaxed);
    }

    // ------------------------------------------------------------------------
    // Multi-Threaded Lazy SMP & MultiPV Root-Move Search Coordinator
    // ------------------------------------------------------------------------
    void run_lazy_smp_search(Position pos, GoParameters go, TimeAllocation alloc) {
        apply_thread_numa_policy(0, options_.threads, options_.numa_policy);

        const auto t_start = std::chrono::steady_clock::now();
        // Strength limiting activates only when UCI_LimitStrength=true, not in infinite analysis, and after fullmove 10
        const bool limit_active = options_.uci_limit_strength && !go.infinite && (pos.fullmove_number() > 10);
        int max_depth = (go.depth > 0)
            ? std::clamp(go.depth, 1, search::kMaxPly - 2)
            : (search::kMaxPly - 2);
        if (limit_active) {
            const auto [base_d, jitter_d] = compute_limit_depth_params(options_.uci_elo);
            const int lo_d = std::max(1, base_d - jitter_d);
            const int hi_d = std::min(search::kMaxPly - 2, base_d + jitter_d);
            const int sampled_d = sample_limit_int(lo_d, hi_d);
            max_depth = (go.depth > 0) ? std::min(max_depth, sampled_d) : sampled_d;
        }

        MoveList legal_root_moves;
        generate_legal_moves(pos, legal_root_moves);

        auto wait_if_pondering = [&]() {
            std::unique_lock<std::mutex> lk(ponder_mtx_);
            ponder_cv_.wait(lk, [this]() {
                return !search_ctrl_.ponder.load(std::memory_order_acquire) ||
                       search_ctrl_.uci_stop.load(std::memory_order_acquire);
            });
        };

        const bool is_960 = pos.is_chess960() || options_.uci_chess960;

        auto emit_bestmove = [&](Move best_mv, Move cand_ponder, bool prefer_book = false) {
            const Move final_ponder = resolve_legal_ponder_move(pos, best_mv, cand_ponder, prefer_book);
            std::lock_guard<std::mutex> lock(io_mutex_);
            out_ << "bestmove " << best_mv.to_uci(is_960);
            if (options_.ponder && !final_ponder.is_none()) {
                out_ << " ponder " << final_ponder.to_uci(is_960);
            }
            out_ << "\n" << std::flush;
        };

        if (legal_root_moves.empty()) {
            wait_if_pondering();
            std::lock_guard<std::mutex> lock(io_mutex_);
            out_ << "bestmove 0000\n" << std::flush;
            searching_.store(false, std::memory_order_relaxed);
            return;
        }

        // If stop was received before search started, emit the first legal move immediately
        if (search_ctrl_.uci_stop.load(std::memory_order_acquire)) {
            emit_bestmove(legal_root_moves[0], Move::null(), false);
            searching_.store(false, std::memory_order_relaxed);
            return;
        }

        // 0. Fast Polyglot opening book probe (standard chess only; skipped in Chess960 and post-opening strength-limited play)
        if (!limit_active && !go.infinite && !is_960 && options_.own_book && book_.is_loaded()) {
            const Move book_move = book_.probe(pos, options_.book_best_move);
            if (!book_move.is_none()) {
                wait_if_pondering();
                {
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    out_ << "info depth 1 seldepth 1 multipv 1 score cp 0 nodes 1 nps 1000 time 0 pv "
                         << book_move.to_uci(is_960) << "\n" << std::flush;
                }
                emit_bestmove(book_move, Move::null(), true);
                searching_.store(false, std::memory_order_relaxed);
                return;
            }
        }

        // Single legal move fast-path: run a brief main-thread-only shallow search to report real eval/PV without waking helpers
        if (!go.infinite && legal_root_moves.size() == 1) {
            const int wdl_mat = wdl_material_count(pos);
            search::SearchLimits quick_limits{};
            quick_limits.max_depth = (go.depth > 0) ? std::min(max_depth, 8) : 8;
            quick_limits.max_nodes = go.nodes;
            const int64_t quick_soft = (alloc.soft_time_ms > 0)
                ? std::clamp<int64_t>(alloc.soft_time_ms / 10, 10, 50)
                : 30;
            const int64_t quick_hard = (alloc.hard_time_ms > 0)
                ? std::clamp<int64_t>(alloc.hard_time_ms / 8, quick_soft, 80)
                : 60;
            quick_limits.soft_time_ms      = quick_soft;
            quick_limits.hard_time_ms      = quick_hard;
            quick_limits.emergency_hard_ms = quick_hard;
            quick_limits.contempt          = options_.contempt;
            quick_limits.anti_trade        = options_.anti_trade;
            quick_limits.syzygy_probe_depth  = options_.syzygy_probe_depth;
            quick_limits.syzygy_50_move_rule = options_.syzygy_50_move_rule;
            quick_limits.syzygy_probe_limit  = limit_active ? 0 : options_.syzygy_probe_limit;

            search_ctrl_.soft_time_ms.store(quick_soft, std::memory_order_relaxed);
            search_ctrl_.hard_time_ms.store(quick_hard, std::memory_order_relaxed);
            search_ctrl_.emergency_hard_ms.store(quick_hard, std::memory_order_release);

            auto on_quick_depth = [&](const search::SearchStats& stats) {
                const auto now = std::chrono::steady_clock::now();
                const int64_t elapsed_ms = std::max<int64_t>(
                    1,
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - t_start).count());
                MultiPvLine line{};
                line.multipv_rank = 1;
                line.depth        = stats.depth;
                line.seldepth     = stats.seldepth;
                line.score        = stats.best_score;
                line.nodes        = stats.nodes;
                line.nps          = (stats.nodes * 1000ULL) / static_cast<uint64_t>(elapsed_ms);
                line.hashfull     = main_searcher_.tt().hashfull();
                line.tbhits       = stats.tbhits;
                line.time_ms      = elapsed_ms;
                line.root_move    = stats.best_move;
                line.pv           = stats.pv_line;
                std::lock_guard<std::mutex> lock(io_mutex_);
                out_ << format_uci_info_line(line, options_.uci_show_wdl, wdl_mat, is_960) << "\n" << std::flush;
            };

            const auto qstats = main_searcher_.search_position(pos, quick_limits, on_quick_depth, true, &search_ctrl_);
            if (qstats.depth > 0) {
                last_search_score_ = qstats.best_score;
            }
            const Move qponder = (qstats.pv_line.size() >= 2) ? qstats.pv_line[1] : Move::null();
            wait_if_pondering();
            emit_bestmove(legal_root_moves[0], qponder, false);
            searching_.store(false, std::memory_order_relaxed);
            return;
        }

        const size_t display_multi_pv = std::min<size_t>(options_.multi_pv, legal_root_moves.size());
        const bool need_blunder_pv2 = limit_active && (options_.blunder_rate > 0) && (legal_root_moves.size() >= 2);
        const size_t search_multi_pv = need_blunder_pv2 ? std::max<size_t>(display_multi_pv, 2) : display_multi_pv;
        const int eff_syzygy_limit = limit_active ? 0 : options_.syzygy_probe_limit;
        const int piece_count = pos.occupancy().popcount();
        const int wdl_material = wdl_material_count(pos);

        // Syzygy root DTZ fast-path (probed before waking helper threads; skipped during post-opening strength limiting)
        const int tb_root_limit = std::min<int>(eff_syzygy_limit, static_cast<int>(TB_LARGEST));
        if (search_multi_pv == 1 && !limit_active && !go.infinite && tb_root_limit > 0 &&
            pos.castling_rights() == CastlingRights::None && piece_count <= tb_root_limit)
        {
            unsigned results[TB_MAX_MOVES]{};
            const unsigned ep_sq = (pos.ep_square() != Square::None) ? static_cast<unsigned>(sq_index(pos.ep_square())) : 0U;
            const unsigned tb_res = tb_probe_root(
                pos.pieces(Color::White).raw(),
                pos.pieces(Color::Black).raw(),
                (pos.pieces(Color::White, PieceType::King) | pos.pieces(Color::Black, PieceType::King)).raw(),
                (pos.pieces(Color::White, PieceType::Queen) | pos.pieces(Color::Black, PieceType::Queen)).raw(),
                (pos.pieces(Color::White, PieceType::Rook) | pos.pieces(Color::Black, PieceType::Rook)).raw(),
                (pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop)).raw(),
                (pos.pieces(Color::White, PieceType::Knight) | pos.pieces(Color::Black, PieceType::Knight)).raw(),
                (pos.pieces(Color::White, PieceType::Pawn) | pos.pieces(Color::Black, PieceType::Pawn)).raw(),
                static_cast<unsigned>(pos.halfmove_clock()),
                0U,
                ep_sq,
                pos.side_to_move() == Color::White,
                results);

            if (tb_res != TB_RESULT_FAILED && tb_res != TB_RESULT_CHECKMATE && tb_res != TB_RESULT_STALEMATE) {
                auto tb_res_to_move = [&](unsigned res) noexcept -> Move {
                    const Square from_sq = static_cast<Square>(TB_GET_FROM(res));
                    const Square to_sq = static_cast<Square>(TB_GET_TO(res));
                    const unsigned promo = TB_GET_PROMOTES(res);
                    for (Move lm : legal_root_moves) {
                        if (lm.from_sq() == from_sq && lm.to_sq() == to_sq) {
                            if (promo == 0 && !lm.is_promotion()) return lm;
                            if (promo != 0 && lm.is_promotion()) {
                                const PieceType pt = lm.promotion_type();
                                if ((promo == TB_PROMOTES_QUEEN && pt == PieceType::Queen) ||
                                    (promo == TB_PROMOTES_ROOK && pt == PieceType::Rook) ||
                                    (promo == TB_PROMOTES_BISHOP && pt == PieceType::Bishop) ||
                                    (promo == TB_PROMOTES_KNIGHT && pt == PieceType::Knight))
                                {
                                    return lm;
                                }
                            }
                        }
                    }
                    return Move::null();
                };

                auto causes_repetition = [&](Move m) noexcept -> bool {
                    Position probe_pos = pos;
                    StateInfo st{};
                    probe_pos.make_move(m, st);
                    return probe_pos.repetition_count() >= 2;
                };

                Move tb_mv = tb_res_to_move(tb_res);
                const unsigned wdl_val = TB_GET_WDL(tb_res);
                const bool is_winning_wdl = (wdl_val == TB_WIN) ||
                    (!options_.syzygy_50_move_rule && wdl_val == TB_CURSED_WIN);

                // Repetition guard on winning TB positions: avoid 2-fold/3-fold repetition draws
                if (!tb_mv.is_none() && is_winning_wdl && causes_repetition(tb_mv)) {
                    Move alt_mv = Move::null();
                    unsigned best_dtz = 0xFFFFFFFFU;
                    for (size_t i = 0; i < TB_MAX_MOVES && results[i] != TB_RESULT_FAILED; ++i) {
                        const unsigned cand_res = results[i];
                        if (TB_GET_WDL(cand_res) != wdl_val) continue;
                        const Move cand_mv = tb_res_to_move(cand_res);
                        if (cand_mv.is_none() || causes_repetition(cand_mv)) continue;
                        const unsigned dtz = TB_GET_DTZ(cand_res);
                        if (dtz < best_dtz) {
                            best_dtz = dtz;
                            alt_mv = cand_mv;
                        }
                    }
                    // If no non-repeating winning DTZ move exists, clear tb_mv and fall through to normal search
                    tb_mv = alt_mv;
                }

                if (!tb_mv.is_none()) {
                    wait_if_pondering();
                    int root_score = 0;
                    if (wdl_val == TB_WIN) root_score = search::kTbWinScore;
                    else if (wdl_val == TB_LOSS) root_score = -search::kTbWinScore;
                    else if ((wdl_val == TB_CURSED_WIN || wdl_val == TB_BLESSED_LOSS) && !options_.syzygy_50_move_rule) {
                        root_score = (wdl_val == TB_CURSED_WIN) ? search::kTbWinScore : -search::kTbWinScore;
                    }
                    MultiPvLine tb_line{};
                    tb_line.multipv_rank = 1;
                    tb_line.depth = 1;
                    tb_line.seldepth = 1;
                    tb_line.score = root_score;
                    tb_line.nodes = 1;
                    tb_line.nps = 1000;
                    tb_line.hashfull = main_searcher_.tt().hashfull();
                    tb_line.tbhits = 1;
                    tb_line.time_ms = 1;
                    tb_line.root_move = tb_mv;
                    tb_line.pv = { tb_mv };
                    {
                        std::lock_guard<std::mutex> lock(io_mutex_);
                        out_ << format_uci_info_line(tb_line, options_.uci_show_wdl, wdl_material, is_960) << "\n" << std::flush;
                    }
                    emit_bestmove(tb_mv, Move::null(), false);
                    searching_.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }

        // 1. Wake persistent Lazy SMP helper threads (Threads 1 .. N-1) only when entering full-strength search
        std::atomic<uint64_t> helper_total_nodes{ 0 };
        const bool dispatch_helpers = !limit_active && (options_.threads > 1 && helper_pool_.size() == options_.threads - 1);

        if (dispatch_helpers) {
            for (size_t idx = 0; idx < helper_pool_.size(); ++idx) {
                auto& hw = helper_pool_[idx];
                {
                    std::lock_guard<std::mutex> lk(hw->mtx);
                    hw->idx = idx;
                    hw->pos = pos;
                    hw->max_depth = max_depth;
                    hw->alloc = alloc;
                    hw->helper_total_nodes = &helper_total_nodes;
                    hw->has_job = true;
                    hw->busy = true;
                }
                hw->cv.notify_one();
            }
        }

        Move best_move   = legal_root_moves[0];
        Move ponder_move = Move::null();

        // 2. Single-PV search: invoke the main searcher directly and emit info lines per completed depth
        if (search_multi_pv == 1) {
            search::SearchLimits limits{};
            limits.max_depth         = max_depth;
            limits.max_nodes         = go.nodes;
            limits.soft_time_ms      = alloc.soft_time_ms;
            limits.hard_time_ms      = alloc.hard_time_ms;
            limits.emergency_hard_ms = alloc.emergency_hard_ms;
            limits.prev_search_score = last_search_score_;
            limits.contempt          = options_.contempt;
            limits.anti_trade        = options_.anti_trade;
            limits.syzygy_probe_depth  = options_.syzygy_probe_depth;
            limits.syzygy_50_move_rule = options_.syzygy_50_move_rule;
            limits.syzygy_probe_limit  = eff_syzygy_limit;

            auto on_depth = [&](const search::SearchStats& stats) {
                const auto now = std::chrono::steady_clock::now();
                const int64_t elapsed_ms = std::max<int64_t>(
                    1,
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - t_start).count());
                uint64_t total_n = stats.nodes;
                uint64_t total_tb = stats.tbhits;
                for (const auto& h : helper_searchers_) {
                    total_n += h->stats().nodes;
                    total_tb += h->stats().tbhits;
                }

                MultiPvLine line{};
                line.multipv_rank = 1;
                line.depth = stats.depth;
                line.seldepth = stats.seldepth;
                line.score = stats.best_score;
                line.nodes = total_n;
                line.nps = (total_n * 1000ULL) / static_cast<uint64_t>(elapsed_ms);
                line.hashfull = main_searcher_.tt().hashfull();
                line.tbhits = total_tb;
                line.time_ms = elapsed_ms;
                line.root_move    = stats.best_move;
                line.pv           = stats.pv_line;

                std::lock_guard<std::mutex> lock(io_mutex_);
                out_ << format_uci_info_line(line, options_.uci_show_wdl, wdl_material, is_960) << "\n" << std::flush;

            };

            const auto stats = main_searcher_.search_position(pos, limits, on_depth, true, &search_ctrl_);
            if (!stats.best_move.is_none()) {
                best_move   = stats.best_move;
                ponder_move = (stats.pv_line.size() >= 2) ? stats.pv_line[1] : Move::null();
                if (stats.depth > 0) {
                    last_search_score_ = stats.best_score;
                }
            }
        } else {
            // 3. Root-exclusion MultiPV (2..16, or internal PV=2 for BlunderRate):
            //    Advances TT generation and ages history ONCE per move, preserving full root PVS/LMR/TT/history reuse.
            main_searcher_.begin_new_search();
            uint64_t cumulative_nodes = 0;
            uint64_t cumulative_tbhits = 0;
            std::array<int, 16> prev_pv_scores{};
            prev_pv_scores.fill(search::kValueNone);
            MultiPvLine completed_pv1{};
            MultiPvLine completed_pv2{};
            bool has_completed_top2 = false;

            for (int d = 1; d <= max_depth; ++d) {
                if (search_ctrl_.uci_stop.load(std::memory_order_acquire)) break;

                std::vector<MultiPvLine> candidates;
                candidates.reserve(search_multi_pv);
                std::array<Move, 16> excluded{};
                uint8_t num_excluded = 0;
                bool aborted_depth = false;

                for (size_t pv_idx = 0; pv_idx < search_multi_pv; ++pv_idx) {
                    if (search_ctrl_.uci_stop.load(std::memory_order_acquire)) {
                        aborted_depth = true;
                        break;
                    }

                    search::SearchLimits sub_limits{};
                    sub_limits.start_depth        = d;
                    sub_limits.max_depth          = d;
                    sub_limits.new_search         = false;
                    sub_limits.initial_prev_score = (pv_idx < prev_pv_scores.size()) ? prev_pv_scores[pv_idx] : search::kValueNone;
                    sub_limits.hard_time_ms       = alloc.hard_time_ms;
                    sub_limits.contempt           = options_.contempt;
                    sub_limits.anti_trade         = options_.anti_trade;
                    sub_limits.syzygy_probe_depth  = options_.syzygy_probe_depth;
                    sub_limits.syzygy_50_move_rule = options_.syzygy_50_move_rule;
                    sub_limits.syzygy_probe_limit  = eff_syzygy_limit;
                    sub_limits.excluded_root_moves = excluded;
                    sub_limits.num_excluded_root_moves = num_excluded;

                    const auto pv_stats = main_searcher_.search_position(
                        pos, sub_limits, nullptr, true, &search_ctrl_);
                    cumulative_nodes  += pv_stats.nodes;
                    cumulative_tbhits += pv_stats.tbhits;

                    if (main_searcher_.is_stopped() || pv_stats.best_move.is_none()) {
                        aborted_depth = true;
                        break;
                    }

                    MultiPvLine line{};
                    line.depth     = d;
                    line.seldepth  = std::max(d, pv_stats.seldepth);
                    line.score     = pv_stats.best_score;
                    line.tbhits    = cumulative_tbhits;
                    line.root_move = pv_stats.best_move;
                    line.pv        = pv_stats.pv_line;
                    if (line.pv.empty()) {
                        line.pv.push_back(pv_stats.best_move);
                    }
                    candidates.push_back(std::move(line));

                    if (num_excluded < excluded.size()) {
                        excluded[num_excluded++] = pv_stats.best_move;
                    }
                }

                if (!candidates.empty() && (!aborted_depth || d == 1)) {
                    std::sort(candidates.begin(), candidates.end(), [](const MultiPvLine& a, const MultiPvLine& b) {
                        return a.score > b.score;
                    });

                    for (size_t k = 0; k < candidates.size() && k < prev_pv_scores.size(); ++k) {
                        prev_pv_scores[k] = candidates[k].score;
                    }

                    const auto now = std::chrono::steady_clock::now();
                    const int64_t elapsed_ms = std::max<int64_t>(
                        1,
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - t_start).count());
                    const uint64_t total_n = cumulative_nodes + helper_total_nodes.load(std::memory_order_relaxed);

                    {
                        std::lock_guard<std::mutex> lock(io_mutex_);
                        for (size_t k = 0; k < display_multi_pv && k < candidates.size(); ++k) {
                            candidates[k].multipv_rank = static_cast<int>(k + 1);
                            candidates[k].nodes        = total_n;
                            candidates[k].nps          = (total_n * 1000ULL) / static_cast<uint64_t>(elapsed_ms);
                            candidates[k].hashfull     = main_searcher_.tt().hashfull();
                            candidates[k].time_ms      = elapsed_ms;
                            out_ << format_uci_info_line(candidates[k], options_.uci_show_wdl, wdl_material, is_960) << "\n";
                        }
                        out_ << std::flush;
                    }

                    best_move   = candidates[0].root_move;
                    ponder_move = (candidates[0].pv.size() >= 2) ? candidates[0].pv[1] : Move::null();

                    if (!aborted_depth && candidates.size() >= 2) {
                        completed_pv1 = candidates[0];
                        completed_pv2 = candidates[1];
                        has_completed_top2 = true;
                    }
                }

                if (aborted_depth || main_searcher_.is_stopped()) break;

                if (!search_ctrl_.ponder.load(std::memory_order_acquire) && alloc.soft_time_ms > 0) {
                    const int64_t now_ms = search::SearchControl::now_ms();
                    const int64_t total_elapsed_ms = now_ms - search_ctrl_.search_start_ms.load(std::memory_order_relaxed);
                    const int64_t ph_epoch = search_ctrl_.ponderhit_epoch_ms.load(std::memory_order_relaxed);
                    const int64_t own_clock_ms = (ph_epoch > 0) ? (now_ms - ph_epoch) : total_elapsed_ms;
                    if (total_elapsed_ms >= alloc.soft_time_ms ||
                        (alloc.hard_time_ms > 0 && own_clock_ms >= std::max<int64_t>(10, alloc.hard_time_ms - 25)))
                    {
                        break;
                    }
                }
            }

            // Apply BlunderRate probabilistic PV2 selection when safe (relative drop <= 400 cp and no mate blunder)
            if (need_blunder_pv2 && has_completed_top2 &&
                is_pv2_safe_for_blunder(completed_pv1, completed_pv2, wdl_material))
            {
                const int roll = sample_limit_int(1, 100);
                if (roll <= options_.blunder_rate) {
                    best_move   = completed_pv2.root_move;
                    ponder_move = (completed_pv2.pv.size() >= 2) ? completed_pv2.pv[1] : Move::null();
                }
            }
        }

        // Signal and wait for all persistent Lazy SMP helper threads to finish this search (shared helpers_stop prevents missed-stop stalls)
        search_ctrl_.helpers_stop.store(true, std::memory_order_release);
        for (auto& h : helper_searchers_) h->request_stop();
        if (dispatch_helpers) {
            for (auto& hw : helper_pool_) {
                std::unique_lock<std::mutex> lk(hw->mtx);
                hw->done_cv.wait(lk, [&hw]() { return !hw->busy; });
            }
        }

        // Multi-threaded Best Thread Voting (enabled only for full-strength MultiPV == 1 with helper threads)
        if (!limit_active && search_multi_pv == 1 && !helper_searchers_.empty()) {
            std::vector<const search::SearchStats*> pool;
            pool.reserve(1 + helper_searchers_.size());
            if (!main_searcher_.stats().best_move.is_none() && main_searcher_.stats().depth > 0) {
                pool.push_back(&main_searcher_.stats());
            }
            for (const auto& h : helper_searchers_) {
                if (!h->stats().best_move.is_none() && h->stats().depth > 0) {
                    pool.push_back(&h->stats());
                }
            }
            if (pool.size() > 1) {
                const search::SearchStats* best_thread = pool[0];
                const bool any_mate = std::any_of(pool.begin(), pool.end(), [](const search::SearchStats* s) {
                    return s->best_score >= search::kMateThreshold;
                    });

                if (any_mate) {
                    for (const auto* s : pool) {
                        if (s->best_score > best_thread->best_score ||
                            (s->best_score == best_thread->best_score && s->depth > best_thread->depth))
                        {
                            best_thread = s;
                        }
                    }
                }
                else {
                    // Only vote among threads that reached the deepest completed depth so shallower
                    // optimistic helpers that missed a tactical refutation cannot outvote a deeper thread.
                    int max_completed_depth = 0;
                    for (const auto* s : pool) {
                        max_completed_depth = std::max(max_completed_depth, s->depth);
                    }

                    std::vector<const search::SearchStats*> deepest_pool;
                    deepest_pool.reserve(pool.size());
                    for (const auto* s : pool) {
                        if (s->depth == max_completed_depth) {
                            deepest_pool.push_back(s);
                        }
                    }

                    int min_score = deepest_pool[0]->best_score;
                    for (const auto* s : deepest_pool) {
                        min_score = std::min(min_score, s->best_score);
                    }
                    min_score = std::max(min_score, -search::kMateThreshold);

                    best_thread = deepest_pool[0];
                    auto vote_for = [&](Move mv) -> int64_t {
                        int64_t v = 0;
                        for (const auto* s : deepest_pool) {
                            if (s->best_move == mv) {
                                const int capped_diff = std::clamp(s->best_score - min_score, 0, 100);
                                v += static_cast<int64_t>(capped_diff + 14) * s->depth;
                            }
                        }
                        return v;
                        };
                    int64_t best_votes = vote_for(best_thread->best_move);
                    for (const auto* s : deepest_pool) {
                        const int64_t v = vote_for(s->best_move);
                        if (v > best_votes ||
                            (s->best_move == best_thread->best_move && s->best_score > best_thread->best_score))
                        {
                            best_votes = v;
                            best_thread = s;
                        }
                    }
                }

                if (best_thread != &main_searcher_.stats()) {
                    best_move = best_thread->best_move;
                    ponder_move = (best_thread->pv_line.size() >= 2) ? best_thread->pv_line[1] : Move::null();

                    uint64_t total_n = main_searcher_.stats().nodes;
                    uint64_t total_tb = main_searcher_.stats().tbhits;
                    for (const auto& h : helper_searchers_) {
                        total_n += h->stats().nodes;
                        total_tb += h->stats().tbhits;
                    }
                    const int64_t elapsed_ms = std::max<int64_t>(
                        1,
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t_start).count());
                    MultiPvLine voted_line{};
                    voted_line.multipv_rank = 1;
                    voted_line.depth = best_thread->depth;
                    voted_line.seldepth = best_thread->seldepth;
                    voted_line.score = best_thread->best_score;
                    voted_line.nodes = total_n;
                    voted_line.nps = (total_n * 1000ULL) / static_cast<uint64_t>(elapsed_ms);
                    voted_line.hashfull = main_searcher_.tt().hashfull();
                    voted_line.tbhits = total_tb;
                    voted_line.time_ms = elapsed_ms;
                    voted_line.root_move = best_thread->best_move;
                    voted_line.pv = best_thread->pv_line;
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    out_ << format_uci_info_line(voted_line, options_.uci_show_wdl, wdl_material, is_960) << "\n" << std::flush;
                }
            }
        }

        // If still pondering (e.g., mate found or max depth reached), wait for ponderhit or stop before emitting bestmove
        wait_if_pondering();

        // Emit final "bestmove <move> [ponder <move>]" with legal ponder validation and TT/book fallback
        emit_bestmove(best_move, ponder_move, false);

        searching_.store(false, std::memory_order_relaxed);
    }
};

} // namespace valkyrie::uci