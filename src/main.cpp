/**
 * @file main.cpp
 * @brief SparkFish C++20 Chess Engine - Main Entry Point & Full-Stack Self-Test Suite
 * @compile
 *   GCC/Clang: gcc -std=c11 -O3 -march=native -Isyzygy -c syzygy/tbprobe.c -o tbprobe.o && g++ -std=c++20 -O3 -march=native -pthread -Isyzygy -Wall -Wextra main.cpp tbprobe.o -o SparkFish
 *   MSVC     : cl /std:c++20 /O2 /EHsc /Isyzygy /W4 main.cpp syzygy/tbprobe.c /Fe:SparkFish.exe
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#include "uci.hpp"
#include "datagen.hpp"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>

#define SF_CHECK(cond)                                                                      \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "[FAIL] Self-test check failed at line " << __LINE__ << ": "       \
                      << #cond << "\n";                                                     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace valkyrie {

// Full-stack self-test covering UCI protocol, Polyglot opening book, MultiPV, WDL, and Lazy SMP
inline void run_stage5_self_test() {
    std::cout << "=== SparkFish 261221L7 (main.cpp + uci.hpp) Full-Stack Self-Test ===\n";

    std::ostringstream uci_out;
    uci::UciEngine engine(uci_out);

    // 1. Verify uci and isready handshake (including default Ponder=false, OwnBook, and BookBestMove options)
    engine.process_command("uci");
    engine.process_command("isready");

    const std::string handshake = uci_out.str();
    SF_CHECK(handshake.find("id name SparkFish 261221L7") != std::string::npos);
    SF_CHECK(handshake.find("option name UCI_LimitStrength type check default false") != std::string::npos);
    SF_CHECK(handshake.find("option name UCI_Elo type spin") != std::string::npos);
    SF_CHECK(handshake.find("option name BlunderRate type spin default 0 min 0 max 100") != std::string::npos);
    SF_CHECK(handshake.find("option name Hash type spin") != std::string::npos);
    SF_CHECK(handshake.find("option name Threads type spin") != std::string::npos);
    SF_CHECK(handshake.find("option name NumaPolicy type combo") != std::string::npos);
    SF_CHECK(handshake.find("option name MultiPV type spin") != std::string::npos);
    SF_CHECK(handshake.find("option name Ponder type check default false") != std::string::npos);
    SF_CHECK(handshake.find("option name UCI_Chess960 type check default false") != std::string::npos);
    SF_CHECK(handshake.find("option name UCI_ShowWDL type check") != std::string::npos);
    SF_CHECK(handshake.find("option name OwnBook type check default true") != std::string::npos);
    SF_CHECK(handshake.find("option name BookBestMove type check default false") != std::string::npos);
    SF_CHECK(handshake.find("option name BookPath type string") != std::string::npos);
    SF_CHECK(handshake.find("option name EvalFile type string") != std::string::npos);
    SF_CHECK(handshake.find("uciok") != std::string::npos);
    SF_CHECK(handshake.find("readyok") != std::string::npos);
    std::cout << "[PASS] UCI Handshake & Options Registered (Ponder=false, OwnBook=true)\n";

    // 2. Verify standard Polyglot hash test vectors (startpos, en passant, castling) and .bin book loading, OwnBook, and weighted selection
    {
        auto verify_poly_key = [](std::string_view fen, uint64_t expected) {
            Position p;
            const bool ok = p.set_from_fen(fen);
            SF_CHECK(ok);
            const uint64_t got = uci::polyglot::compute_key(p);
            SF_CHECK(got == expected);
        };
        verify_poly_key(Position::kStartFEN, 0x463B96181691FC9CULL);
        verify_poly_key("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", 0x823C9B50FD114196ULL);
        verify_poly_key("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 0x22A48B5A8E47FF78ULL);
        verify_poly_key("rnbq1bnr/ppp1pkpp/8/3pPp2/8/8/PPPPKPPP/RNBQ1BNR w - - 2 4", 0x00FDD303C946BDD9ULL);

        Position start_pos;
        (void)start_pos.set_from_fen(Position::kStartFEN);
        const uint64_t poly_key = uci::polyglot::compute_key(start_pos);

        // Polyglot-encoded moves: e2e4 and d2d4
        constexpr uint16_t kPolyMoveE2E4 = static_cast<uint16_t>(4U | (3U << 3U) | (4U << 6U) | (1U << 9U));
        constexpr uint16_t kPolyMoveD2D4 = static_cast<uint16_t>(3U | (3U << 3U) | (3U << 6U) | (1U << 9U));

        uci::polyglot::OpeningBook temp_book;
        temp_book.insert_entry_for_test(poly_key, kPolyMoveE2E4, 500);
        temp_book.insert_entry_for_test(poly_key, kPolyMoveD2D4, 500);
        const std::filesystem::path book_path = std::filesystem::temp_directory_path() / "valkyrie_test_book.bin";
        const std::string book_file = book_path.string();
        const bool saved = temp_book.save(book_file);
        SF_CHECK(saved);

        uci_out.str("");
        uci_out.clear();
        engine.process_command("setoption name BookPath value " + book_file);
        SF_CHECK(engine.book().is_loaded());

        // 2a. Verify weighted random selection (40 samples with equal 500:500 weights should include both e2e4 and d2d4)
        int cnt_e4 = 0, cnt_d4 = 0;
        for (int i = 0; i < 40; ++i) {
            const Move m = engine.book().probe(start_pos, false);
            if (m.to_uci() == "e2e4") ++cnt_e4;
            else if (m.to_uci() == "d2d4") ++cnt_d4;
        }
        SF_CHECK(cnt_e4 > 0 && cnt_d4 > 0);

        // 2b. Verify OwnBook=true returns a book move
        engine.process_command("setoption name OwnBook value true");
        engine.process_command("position startpos");
        engine.process_command("go wtime 60000 btime 60000 winc 1000 binc 1000");
        engine.wait_for_search();

        const std::string book_resp = uci_out.str();
        SF_CHECK(book_resp.find("bestmove e2e4") != std::string::npos ||
                 book_resp.find("bestmove d2d4") != std::string::npos);

        // 2c. Verify OwnBook=false bypasses the book and runs search
        uci_out.str("");
        uci_out.clear();
        engine.process_command("setoption name OwnBook value false");
        engine.process_command("go depth 2");
        engine.wait_for_search();
        SF_CHECK(uci_out.str().find("info depth 2") != std::string::npos);
        engine.process_command("setoption name OwnBook value true");

        std::cout << "[PASS] Official Polyglot Keys, Weighted Random Selection & OwnBook Verified\n";

        // Clear the opening book and remove the temporary file
        engine.process_command("setoption name BookPath value <empty>");
        std::error_code ec;
        std::filesystem::remove(book_path, ec);
    }

    // 3. Test engine options: Hash=32, Threads=2 (Lazy SMP), MultiPV=2, UCI_ShowWDL=true, NumaPolicy=Interleave
    engine.process_command("setoption name Hash value 32");
    engine.process_command("setoption name Threads value 2");
    engine.process_command("setoption name NumaPolicy value Interleave");
    engine.process_command("setoption name MultiPV value 2");
    engine.process_command("setoption name UCI_ShowWDL value true");
    engine.process_command("setoption name Ponder value true");

    uci_out.str("");
    uci_out.clear();
    engine.process_command("position startpos moves e2e4 e7e5 g1f3 b8c6");
    engine.process_command("go wtime 30000 btime 30000 winc 500 binc 500 depth 3");
    engine.wait_for_search();

    const std::string mpv_resp = uci_out.str();
    SF_CHECK(mpv_resp.find("multipv 1") != std::string::npos);
    SF_CHECK(mpv_resp.find("multipv 2") != std::string::npos);
    SF_CHECK(mpv_resp.find("wdl ") != std::string::npos);
    SF_CHECK(mpv_resp.find("bestmove ") != std::string::npos);
    std::cout << "[PASS] Lazy SMP (2 Threads) + MultiPV=2 + WDL + Dynamic Time Control Verified\n";

    // 4. Test go ponder -> ponderhit and rapid stop (ponder miss) race safety
    engine.process_command("setoption name MultiPV value 1");
    uci_out.str("");
    uci_out.clear();
    engine.process_command("position startpos moves d2d4 d7d5");
    engine.process_command("go ponder wtime 30000 btime 30000 depth 3");
    engine.process_command("ponderhit");
    engine.wait_for_search();
    SF_CHECK(uci_out.str().find("bestmove ") != std::string::npos);

    for (int i = 0; i < 10; ++i) {
        uci_out.str("");
        uci_out.clear();
        engine.process_command("go ponder wtime 60000 btime 60000");
        engine.process_command("stop");
        engine.wait_for_search();
        SF_CHECK(uci_out.str().find("bestmove ") != std::string::npos);
    }
    std::cout << "[PASS] Ponder -> Ponderhit & Rapid Ponder-Miss Stop Race Stress Verified\n";

    // 5. Test Chess960 (Shredder-FEN / X-FEN, stay-in-place and swap castling, horizontal pin legality, NNUE delta consistency, and UCI)
    {
        auto find_move = [](const Position& p, std::string_view uci_str) -> Move {
            MoveList leg;
            generate_legal_moves(p, leg);
            for (Move m : leg) {
                if (m.to_uci(p.is_chess960()) == uci_str) return m;
            }
            return Move::null();
        };

        auto check_castle_and_nnue = [&](std::string_view fen, std::string_view move_str, Square exp_k, Square exp_r) {
            Position p;
            SF_CHECK(p.set_from_fen(fen, true));
            const uint64_t orig_key = p.zobrist_key();
            const Move cm = find_move(p, move_str);
            SF_CHECK(!cm.is_none() && cm.is_castling());

            nnue::Evaluator eval;
            (void)eval.load_embedded_network();
            nnue::Accumulator acc_inc{}, acc_ref{};
            eval.refresh_accumulator(p, acc_inc);

            const Color us = p.side_to_move();
            const Piece moved = p.piece_on(cm.from_sq());
            StateInfo st{};
            p.make_move(cm, st);
            SF_CHECK(p.piece_on(exp_k) == make_piece(us, PieceType::King));
            SF_CHECK(p.piece_on(exp_r) == make_piece(us, PieceType::Rook));
            SF_CHECK(p.castling_rights() == CastlingRights::None);
            SF_CHECK(p.zobrist_key() == p.compute_zobrist_from_scratch());

            const nnue::DirtyFeatures df = nnue::extract_dirty_features(p, us, moved, cm, st);
            eval.update_on_make_move(p, df, acc_inc);
            eval.refresh_accumulator(p, acc_ref);
            SF_CHECK(eval.evaluate(p, acc_inc) == eval.evaluate(p, acc_ref));

            p.undo_move(cm, st);
            SF_CHECK(p.zobrist_key() == orig_key);
        };

        // 5a. King stays in place during castling (Kg1 + Rh1 -> Kg1 + Rf1)
        check_castle_and_nnue("4k3/8/8/8/8/8/8/6KR w H - 0 1", "g1h1", Square::g1, Square::f1);
        // 5b. King and rook swap squares during castling (Kf1 + Rg1 -> Kg1 + Rf1)
        check_castle_and_nnue("4k3/8/8/8/8/8/8/5KR1 w G - 0 1", "f1g1", Square::g1, Square::f1);
        // 5c. Queenside castling with rook crossing king (Kd1 + Rb1 -> Kc1 + Rd1)
        check_castle_and_nnue("4k3/8/8/8/8/8/8/1R1K4 w B - 0 1", "d1b1", Square::c1, Square::d1);
        // 5d. Chess960 horizontal pin edge case: black rook on a1 attacks c1 once b1 rook vacates -> queenside castling is illegal
        {
            Position pinned_pos;
            SF_CHECK(pinned_pos.set_from_fen("4k3/8/8/8/8/8/8/rR1K4 w B - 0 1", true));
            SF_CHECK(find_move(pinned_pos, "d1b1").is_none());
        }
        // 5e. UCI_Chess960 protocol: Shredder-FEN, 960 castling move, perft 1, and search
        uci_out.str("");
        uci_out.clear();
        engine.process_command("setoption name Ponder value false");
        engine.process_command("setoption name UCI_Chess960 value true");
        engine.process_command("position fen 4k3/8/8/8/8/8/8/5KR1 w G - 0 1");
        engine.process_command("go perft 1");
        SF_CHECK(uci_out.str().find("f1g1: 1") != std::string::npos);

        uci_out.str("");
        uci_out.clear();
        engine.process_command("position fen 4k3/8/8/8/8/8/8/5KR1 w G - 0 1 moves f1g1");
        engine.process_command("go depth 2");
        engine.wait_for_search();
        SF_CHECK(uci_out.str().find("bestmove ") != std::string::npos);
        engine.process_command("setoption name UCI_Chess960 value false");

        std::cout << "[PASS] Chess960 (Shredder/X-FEN, Swap/Stay Castling, Pin Check, NNUE Delta & UCI) Verified\n";
    }

    // 6. Test UCI_LimitStrength + UCI_Elo Depth Jitter + BlunderRate PV2 Selection & Safety Guards
    {
        // 6a. Anchor curve verification
        SF_CHECK((uci::compute_limit_depth_params(1350) == std::pair<int, int>{2, 1}));
        SF_CHECK((uci::compute_limit_depth_params(1400) == std::pair<int, int>{3, 1}));
        SF_CHECK((uci::compute_limit_depth_params(1800) == std::pair<int, int>{6, 2}));
        SF_CHECK((uci::compute_limit_depth_params(2200) == std::pair<int, int>{9, 4}));
        SF_CHECK((uci::compute_limit_depth_params(2600) == std::pair<int, int>{13, 4}));
        SF_CHECK((uci::compute_limit_depth_params(3000) == std::pair<int, int>{16, 4}));
        SF_CHECK((uci::compute_limit_depth_params(3200) == std::pair<int, int>{18, 4}));

        engine.process_command("setoption name OwnBook value false");
        engine.process_command("setoption name Threads value 1");
        engine.process_command("setoption name MultiPV value 1");
        engine.process_command("setoption name UCI_LimitStrength value true");
        engine.process_command("setoption name UCI_Elo value 1400");
        engine.process_command("setoption name BlunderRate value 0");

        // 6b. Opening protection (fullmove <= 10): move 5 must reach full requested depth 6 despite UCI_Elo=1400 (2..4)
        uci_out.str("");
        uci_out.clear();
        engine.process_command("position fen r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 5");
        engine.process_command("go depth 6");
        engine.wait_for_search();
        SF_CHECK(uci_out.str().find("info depth 6 ") != std::string::npos);

        // 6c. Middlegame Elo-driven depth jitter (fullmove > 10): at UCI_Elo=1400, max depth must stay in [2..4] and vary randomly
        int min_seen_d = 99, max_seen_d = 0;
        for (int trial = 0; trial < 20; ++trial) {
            uci_out.str("");
            uci_out.clear();
            engine.process_command("position fen r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 12");
            engine.process_command("go wtime 60000 btime 60000");
            engine.wait_for_search();
            int last_d = 0;
            std::istringstream ls(uci_out.str());
            std::string line;
            while (std::getline(ls, line)) {
                const auto pos_d = line.find("info depth ");
                if (pos_d != std::string::npos) {
                    last_d = std::stoi(line.substr(pos_d + 11));
                }
            }
            SF_CHECK(last_d >= 2 && last_d <= 4);
            min_seen_d = std::min(min_seen_d, last_d);
            max_seen_d = std::max(max_seen_d, last_d);
        }
        SF_CHECK(max_seen_d > min_seen_d); // Confirms random depth jitter is active even when BlunderRate=0

        // 6d. Safety guard verification: mate-in-1 / huge material drop (> 400 cp) must NEVER pick suicidal PV2 even at BlunderRate=100
        engine.process_command("setoption name BlunderRate value 100");
        uci_out.str("");
        uci_out.clear();
        // White has mate in 1 (Qh7# or Qg7#? Here Ra8# is sole mate-in-1: 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 15)
        engine.process_command("position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 15");
        engine.process_command("go depth 4");
        engine.wait_for_search();
        SF_CHECK(uci_out.str().find("bestmove a1a8") != std::string::npos);

        // Only one move captures the attacking queen (Qd1xd8) while any other move loses > 800 cp: 3q2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 15
        uci_out.str("");
        uci_out.clear();
        engine.process_command("position fen 3q2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 15");
        engine.process_command("go depth 4");
        engine.wait_for_search();
        SF_CHECK(uci_out.str().find("bestmove d1d8") != std::string::npos);
        SF_CHECK(uci_out.str().find("multipv 2") == std::string::npos); // Display remains MultiPV=1

        engine.process_command("setoption name BlunderRate value 0");
        engine.process_command("setoption name UCI_LimitStrength value false");
        std::cout << "[PASS] UCI_LimitStrength + Elo Depth Jitter + BlunderRate PV2 & Safety Guards Verified\n";
    }

    engine.process_command("quit");
    std::cout << "=== All Stage 5 UCI Engine Assembly Assertions Passed! ===\n";
}

// OpenBench deterministic benchmark (prints "<nodes> nodes <nps> nps")
inline int run_openbench_bench(int depth = 12) {
    static constexpr std::array<const char*, 32> kBenchFens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 1 9",
        "r2q1rk1/pp2bppp/2n1bn2/3pp3/8/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 0 10",
        "r2qkb1r/ppp2ppp/2n1bn2/3pp3/4P3/2NP1N2/PPP2PPP/R1BQKB1R w KQkq - 2 6",
        "r1b2rk1/pp1nqppp/2pbpn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 4 9",
        "2rr2k1/1p2qppp/p1n1pn2/3p4/3P4/P1N1PN2/1P2QPPP/2RR2K1 w - - 0 15",
        "r1bqr1k1/pp3pbp/2np1np1/2p1p3/2P1P3/2NP1NP1/PP2PPBP/R1BQ1RK1 w - - 2 10",
        "r2q1rk1/1p1bbppp/p1n1pn2/3p4/3P4/1BN1PN2/PP2QPPP/R1B2RK1 w - - 2 12",
        "r1bq1rk1/pppnbppp/4pn2/3p4/2PP4/2N2NP1/PP2PPBP/R1BQ1RK1 b - - 2 7",
        "2r2rk1/1p1bqppp/p2ppn2/4n3/4P3/1NN1BP2/PPP1Q1PP/2KR1B1R w - - 0 14",
        "r4rk1/1bqn1ppp/p2bpn2/1p6/3P4/2NB1N2/PPQ2PPP/R1B2RK1 w - - 0 13",
        "r1b2rk1/ppq1bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 2 9",
        "3r2k1/pp3ppp/2n1p3/2bp4/8/2P2NP1/PP2PPBP/3R2K1 w - - 0 18",
        "6k1/5ppp/4p3/3pP3/3P4/5N2/5PPP/6K1 w - - 0 30",
        "8/5pk1/6p1/3p3p/3P3P/5PP1/5K2/8 w - - 0 40",
        "2r3k1/5ppp/p3p3/1p1pP3/1P1P4/P3R1P1/5P1P/6K1 w - - 0 28",
        "4r1k1/1p3ppp/p1n2b2/3p4/3P4/P1N2N2/1P3PPP/4R1K1 w - - 0 22",
        "r2r2k1/1p2qppp/p3p3/3n4/3N4/P3Q3/1P3PPP/R2R2K1 w - - 0 20",
        "r1b1r1k1/pp1n1pbp/1qp3p1/3p4/3P4/2NBPN2/PPQ2PPP/R1B1R1K1 w - - 0 12",
        "2rq1rk1/pb1nbppp/1p2pn2/2pp4/2PP4/1PN1PN2/PBQ2PPP/2RR2K1 w - - 0 12",
        "r3r1k1/pp1n1ppp/2p2q2/3p4/3P1B2/2PB1N2/PP3PPP/R2QR1K1 b - - 0 14",
        "8/1p3k2/p2p1p2/3P1P2/1P2K3/P7/8/8 w - - 0 45",
        "3r2k1/p4ppp/1p2p3/2b1P3/8/1P2B3/P4PPP/3R2K1 w - - 0 25",
        "r1b1k2r/pp2bppp/2n1pn2/q2p4/3P4/2NBPN2/PP3PPP/R1BQK2R w KQkq - 3 9",
        "4k3/1R6/8/8/8/8/5P2/4K2r w - - 0 50",
        "r2q1rk1/ppp2ppp/2n2n2/2b1p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 8"
    };

    const int bench_depth = std::clamp(depth, 1, 30);
    auto eval = std::make_shared<nnue::Evaluator>();
    if (!eval->load_embedded_network()) {
        const std::string exe_dir = uci::get_executable_directory();
        bool loaded = false;
        for (const char* fname : { "SparkfishV4.nnue", "custom_1024x2.nnue", "sparkchess.nnue", "valkyrie.nnue" }) {
            if (eval->load_network(exe_dir + fname) || eval->load_network(fname)) {
                loaded = true;
                break;
            }
        }
        if (!loaded) {
            std::cerr << "info string WARNING: bench running without loaded NNUE weights\n";
        }
    }

    search::Searcher searcher(16, eval);
    uint64_t total_nodes = 0ULL;
    const auto t0 = std::chrono::steady_clock::now();

    for (const char* fen : kBenchFens) {
        Position pos;
        if (!pos.set_from_fen(fen, false)) continue;
        searcher.clear_tt();
        searcher.clear_heuristics();
        search::SearchLimits limits{};
        limits.max_depth = bench_depth;
        const search::SearchStats st = searcher.search_position(pos, limits);
        total_nodes += st.nodes;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsed_ms = static_cast<uint64_t>(
        std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count())
    );
    const uint64_t nps = (total_nodes * 1000ULL) / elapsed_ms;
    std::cout << total_nodes << " nodes " << nps << " nps\n" << std::flush;
    return 0;
}

} // namespace valkyrie

int main(int argc, char* argv[]) {
    // Disable C/C++ stdio synchronization for low-latency UCI I/O
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    if (argc > 1) {
        const std::string arg1 = argv[1];
        if (arg1 == "--self-test") {
            valkyrie::run_stage5_self_test();
            return 0;
        }
        if (arg1 == "bench") {
            int depth = 12;
            if (argc > 2) {
                try {
                    depth = std::stoi(argv[2]);
                } catch (...) {
                    depth = 12;
                }
            }
            return valkyrie::run_openbench_bench(depth);
        }
        if (arg1 == "--datagen" || arg1 == "datagen") {
            return valkyrie::datagen::run_datagen_cli(argc, argv);
        }
    }

    // Start the standard UCI command loop
    auto engine = std::make_unique<valkyrie::uci::UciEngine>(std::cout);
    engine->run_loop(std::cin);
    return 0;
}
