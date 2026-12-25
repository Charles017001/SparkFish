/**
 * @file search.hpp
 * @version SparkFish 4.1 Alpha
 * @brief SparkFish C++20 Chess Engine - Transposition Table (TT),
 *        Staged Move Ordering (TT / MVV-LVA + SEE / Killers / Countermove / History),
 *        Quiescence Search, Iterative Deepening + Aspiration Windows, and
 *        PVS with Razoring, RFP, NMP, ProbCut, LMR, LMP, and Singular Extensions.
 * @standard C++20 (-std=c++20 / /std:c++20)
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#pragma once

#include "position.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
extern "C" {
#include "syzygy/tbprobe.h"
}

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <thread>
#if defined(_WIN32)
#include <malloc.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(__linux__)
#include <sys/mman.h>
#endif

namespace valkyrie::search {

// ============================================================================
// 1. Search Constants & Mate Score <-> Ply Normalization
// ============================================================================

#ifndef SPARKFISH_USE_CAPTURE_LMR
#define SPARKFISH_USE_CAPTURE_LMR 1
#endif
#ifndef SPARKFISH_RESTRICT_PASSED_PAWN_EXT
#define SPARKFISH_RESTRICT_PASSED_PAWN_EXT 1
#endif

    inline constexpr int kMaxPly = 128;
inline constexpr int kInfiniteScore = 32000;
inline constexpr int kMateScore     = 31000;
inline constexpr int kMateThreshold = kMateScore - kMaxPly; // 30872
inline constexpr int kTbWinScore = 30000;
inline constexpr int kTbWinThreshold = kTbWinScore - kMaxPly; // 29872
inline constexpr int kValueNone     = 32500;
inline constexpr int kDrawScore     = 0;

// Convert an in-tree mate score to a TT-stored score (ply-independent distance from current node)
[[nodiscard]] constexpr int score_to_tt(int score, int ply) noexcept {
    if (score >= kMateThreshold)  return score + ply;
    if (score <= -kMateThreshold) return score - ply;
    return score;
}

// Restore a TT-stored mate score back to the current search tree ply
[[nodiscard]] constexpr int score_from_tt(int score, int ply) noexcept {
    if (score >= kMateThreshold)  return score - ply;
    if (score <= -kMateThreshold) return score + ply;
    return score;
}

[[nodiscard]] constexpr bool is_mate_score(int score) noexcept {
    return score >= kMateThreshold || score <= -kMateThreshold;
}

[[nodiscard]] constexpr int cp_piece_value(PieceType pt) noexcept {
    switch (pt) {
        case PieceType::Pawn:   return 100;
        case PieceType::Knight: return 320;
        case PieceType::Bishop: return 330;
        case PieceType::Rook:   return 500;
        case PieceType::Queen:  return 950;
        default: return 0;
    }
}

[[nodiscard]] constexpr int cp_piece_value(Piece p) noexcept {
    return (p == Piece::None) ? 0 : cp_piece_value(piece_type(p));
}

// Base piece values (used for MVV-LVA, SEE, and delta/futility pruning; scaled to match kEvalScale = 220 internal NNUE units)
inline constexpr std::array<int, 7> kPieceValue = {
    115,   // Pawn (0.55x scaled from legacy 400-scale table, aligned with kEvalScale = 220)
    430,   // Knight
    455,   // Bishop
    700,   // Rook
    1395,  // Queen
    30000, // King
    0      // None
};

[[nodiscard]] constexpr int piece_value(PieceType pt) noexcept {
    return kPieceValue[static_cast<size_t>(pt)];
}

[[nodiscard]] constexpr int piece_value(Piece p) noexcept {
    return (p == Piece::None) ? 0 : piece_value(piece_type(p));
}

// Returns true if side has any non-pawn, non-king material (used to guard NMP against zugzwang)
[[nodiscard]] inline bool has_non_pawn_material(const Position& pos, Color side) noexcept {
    const Bitboard non_pawn =
        pos.pieces(side, PieceType::Knight) |
        pos.pieces(side, PieceType::Bishop) |
        pos.pieces(side, PieceType::Rook)   |
        pos.pieces(side, PieceType::Queen);
    return non_pawn.any();
}

// Returns true if the pawn of color c on sq is a passed pawn (no enemy pawns ahead on adjacent/same files)
[[nodiscard]] inline bool is_passed_pawn(const Position& pos, Square sq, Color c) noexcept {
    const int f = static_cast<int>(file_of(sq));
    const int r = static_cast<int>(rank_of(sq));
    uint64_t files = (1ULL << f);
    if (f > 0) files |= (1ULL << (f - 1));
    if (f < 7) files |= (1ULL << (f + 1));
    uint64_t span = 0ULL;
    for (int rank = 0; rank < 8; ++rank) span |= (files << (rank * 8));
    const uint64_t forward_mask = (c == Color::White)
        ? ((r >= 7) ? 0ULL : ~((1ULL << ((r + 1) * 8)) - 1ULL)) // No squares ahead when r == 7; avoids UB from 1ULL << 64
        : ((1ULL << (r * 8)) - 1ULL);
    return (pos.pieces(~c, PieceType::Pawn).raw() & span & forward_mask) == 0ULL;
}

// O(1) accessors for incrementally maintained pawn and non-pawn Zobrist keys in Position
[[nodiscard]] inline uint64_t compute_pawn_key(const Position& pos) noexcept {
    return pos.pawn_key();
}

[[nodiscard]] inline uint64_t compute_non_pawn_key(const Position& pos, Color side) noexcept {
    return pos.non_pawn_key(side);
}

// Approximate the Zobrist key after move m for early TT cache-line prefetching
[[nodiscard]] inline uint64_t approximate_key_after(const Position& pos, Move m) noexcept {
    uint64_t k = pos.zobrist_key() ^ zobrist::kKeys.side_to_move;
    const Color us = pos.side_to_move();
    const Square from = m.from_sq();
    const Square to = m.to_sq();
    if (m.is_castling()) {
        const bool ks = (m.flags() == MoveFlag::KingCastle);
        const Square k_to = ks
            ? (us == Color::White ? Square::g1 : Square::g8)
            : (us == Color::White ? Square::c1 : Square::c8);
        const Square r_to = ks
            ? (us == Color::White ? Square::f1 : Square::f8)
            : (us == Color::White ? Square::d1 : Square::d8);
        const Piece king = make_piece(us, PieceType::King);
        const Piece rook = make_piece(us, PieceType::Rook);
        k ^= zobrist::kKeys.piece_sq[static_cast<size_t>(king)][sq_index(from)]
           ^ zobrist::kKeys.piece_sq[static_cast<size_t>(king)][sq_index(k_to)]
           ^ zobrist::kKeys.piece_sq[static_cast<size_t>(rook)][sq_index(to)]
           ^ zobrist::kKeys.piece_sq[static_cast<size_t>(rook)][sq_index(r_to)];
        return k;
    }
    const Piece moved = pos.piece_on(from);
    if (moved != Piece::None) {
        k ^= zobrist::kKeys.piece_sq[static_cast<size_t>(moved)][sq_index(from)];
        const Piece dest_p = m.is_promotion() ? make_piece(us, m.promotion_type()) : moved;
        k ^= zobrist::kKeys.piece_sq[static_cast<size_t>(dest_p)][sq_index(to)];
    }
    const Piece cap = pos.piece_on(to);
    if (cap != Piece::None) {
        k ^= zobrist::kKeys.piece_sq[static_cast<size_t>(cap)][sq_index(to)];
    }
    return k;
}
// ============================================================================
// 2. Transposition Table (TT) - 16-Byte Aligned Entries & Dynamic MB Sizing
// ============================================================================

enum class TTBound : uint8_t {
    None       = 0,
    UpperBound = 1, // Alpha (Fail-Low)
    LowerBound = 2, // Beta  (Fail-High)
    Exact      = 3  // PV Exact
};

// Compact 16-byte TTEntry view returned by probe()
struct alignas(16) TTEntry {
    uint64_t key         = 0ULL; // Full 64-bit Zobrist key
    uint16_t best_move   = 0;    // Move::raw()
    int16_t  score       = 0;    // Score adjusted via score_to_tt
    int16_t  static_eval = 0;    // Cached raw static NNUE evaluation
    int8_t   depth       = -1;   // Search depth
    uint8_t  gen_bound   = 0;    // Bits 7..3: age (0..31), bit 2: tt_pv flag, bits 1..0: TTBound

    [[nodiscard]] constexpr TTBound bound() const noexcept {
        return static_cast<TTBound>(gen_bound & 0x03U);
    }

    [[nodiscard]] constexpr bool is_pv() const noexcept {
        return (gen_bound & 0x04U) != 0U;
    }

    [[nodiscard]] constexpr uint8_t age() const noexcept {
        return static_cast<uint8_t>(gen_bound >> 3U);
    }

    [[nodiscard]] constexpr Move move() const noexcept {
        return Move(best_move);
    }
};

static_assert(sizeof(TTEntry) == 16, "TTEntry must be exactly 16 bytes for cache-line alignment");

// Lockless 16-byte XOR-verified TT slot (prevents key/payload tearing under high thread counts)
struct alignas(16) TTRawEntry {
    std::atomic<uint64_t> key_xor{0ULL}; // key ^ data
    std::atomic<uint64_t> data{0ULL};    // Packed [best_move:16 | score:16 | static_eval:16 | depth:8 | gen_bound:8]
};

static_assert(sizeof(TTRawEntry) == 16, "TTRawEntry must be exactly 16 bytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "64-bit atomic must be lock-free");

// 64-byte cache-line aligned 4-way set-associative cluster
struct alignas(64) TTCluster {
    std::array<TTRawEntry, 4> entries{};
};

static_assert(sizeof(TTCluster) == 64, "TTCluster must match 64-byte hardware cache line");

class TranspositionTable {
public:
    explicit TranspositionTable(size_t size_mb = 16, size_t num_threads = 1) {
        resize_mb(size_mb, num_threads);
    }

    ~TranspositionTable() {
        free_buffer();
    }

    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    // Allocate exact requested Hash (no power-of-2 waste), request Linux THP (2 MB), and parallel-touch pages
    void resize_mb(size_t size_mb, size_t num_threads = 1) {
        size_mb = std::clamp<size_t>(size_mb, 1, 262144);
        const size_t target_bytes = size_mb * 1024ULL * 1024ULL;
        const size_t new_count = std::max<size_t>(1ULL, target_bytes / sizeof(TTCluster));

        free_buffer();

        constexpr size_t kHugeAlign = 2ULL * 1024ULL * 1024ULL;
        const size_t align = (target_bytes >= kHugeAlign) ? kHugeAlign : 64ULL;
        const size_t raw_bytes = new_count * sizeof(TTCluster);
        const size_t padded_bytes = ((raw_bytes + align - 1ULL) / align) * align;

        void* ptr = nullptr;
#if defined(_WIN32)
        ptr = _aligned_malloc(padded_bytes, align);
#else
        if (posix_memalign(&ptr, align, padded_bytes) != 0) {
            ptr = nullptr;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (ptr != nullptr && padded_bytes >= kHugeAlign) {
            (void)madvise(ptr, padded_bytes, MADV_HUGEPAGE);
        }
#endif
#endif
        if (ptr == nullptr) {
            // Fallback to minimal 1 MB allocation on extreme OOM
            const size_t fb_count = (1024ULL * 1024ULL) / sizeof(TTCluster);
            const size_t fb_bytes = fb_count * sizeof(TTCluster);
#if defined(_WIN32)
            ptr = _aligned_malloc(fb_bytes, 64ULL);
#else
            if (posix_memalign(&ptr, 64ULL, fb_bytes) != 0) ptr = nullptr;
#endif
            clusters_      = static_cast<TTCluster*>(ptr);
            cluster_count_ = (ptr != nullptr) ? fb_count : 0ULL;
            alloc_bytes_   = (ptr != nullptr) ? fb_bytes : 0ULL;
        } else {
            clusters_      = static_cast<TTCluster*>(ptr);
            cluster_count_ = new_count;
            alloc_bytes_   = padded_bytes;
        }

        const size_t clear_threads = (num_threads > 1)
            ? num_threads
            : std::min<size_t>(std::max<size_t>(1U, std::thread::hardware_concurrency()), 16U);
        clear(clear_threads);
    }

    void clear(size_t num_threads = 1) noexcept {
        if (clusters_ == nullptr || cluster_count_ == 0ULL) {
            age_ = 0;
            return;
        }
        auto clear_range = [this](size_t beg, size_t end) noexcept {
            for (size_t i = beg; i < end; ++i) {
                for (size_t j = 0; j < 4; ++j) {
                    clusters_[i].entries[j].key_xor.store(0ULL, std::memory_order_relaxed);
                    clusters_[i].entries[j].data.store(0ULL, std::memory_order_relaxed);
                }
            }
        };

        if (num_threads <= 1 || cluster_count_ < 65536ULL) {
            clear_range(0ULL, cluster_count_);
        } else {
            const size_t n_workers = std::min<size_t>(num_threads, 128U);
            const size_t total = cluster_count_;
            const size_t chunk = (total + n_workers - 1ULL) / n_workers;
            std::vector<std::thread> workers;
            workers.reserve(n_workers - 1U);
            for (size_t t = 1; t < n_workers; ++t) {
                const size_t beg = t * chunk;
                if (beg >= total) break;
                const size_t end = std::min(total, beg + chunk);
                workers.emplace_back(clear_range, beg, end);
            }
            clear_range(0ULL, std::min(total, chunk));
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
        }
        age_ = 0;
    }

    void new_search() noexcept {
        age_ = static_cast<uint8_t>((age_ + 1U) & 0x1FU);
    }

    [[nodiscard]] size_t size_entries() const noexcept { return cluster_count_ * 4ULL; }
    [[nodiscard]] size_t size_mb() const noexcept {
        return (cluster_count_ * sizeof(TTCluster)) / (1024ULL * 1024ULL);
    }

    [[nodiscard]] bool probe(uint64_t key, TTEntry& out_entry) const noexcept {
        const TTCluster& c = clusters_[cluster_index(key)];
        for (size_t i = 0; i < 4; ++i) {
            const uint64_t data    = c.entries[i].data.load(std::memory_order_relaxed);
            const uint64_t key_xor = c.entries[i].key_xor.load(std::memory_order_relaxed);
            if ((key_xor ^ data) == key) {
                const uint8_t gb = static_cast<uint8_t>(data >> 56U);
                if ((gb & 0x03U) != 0U) {
                    out_entry.key         = key;
                    out_entry.best_move   = static_cast<uint16_t>(data & 0xFFFFULL);
                    out_entry.score       = static_cast<int16_t>(static_cast<uint16_t>((data >> 16U) & 0xFFFFULL));
                    out_entry.static_eval = static_cast<int16_t>(static_cast<uint16_t>((data >> 32U) & 0xFFFFULL));
                    out_entry.depth       = static_cast<int8_t>(static_cast<uint8_t>((data >> 48U) & 0xFFULL));
                    out_entry.gen_bound   = gb;
                    return true;
                }
            }
        }
        return false;
    }

    // Hardware prefetch: load the 64-byte TTCluster for key into L1 cache
    void prefetch(uint64_t key) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&clusters_[cluster_index(key)]);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(reinterpret_cast<const char*>(&clusters_[cluster_index(key)]), _MM_HINT_T0);
#endif
    }

    void store(
        uint64_t key,
        Move best_move,
        int score,
        int static_eval,
        int depth,
        TTBound bound,
        int ply,
        bool is_pv = false) noexcept
    {
        TTCluster& c = clusters_[cluster_index(key)];

        // Single-pass 4-way scan: simultaneously locate key match, first empty slot, and lowest-priority victim
        int empty_idx = -1;
        size_t victim_idx = 0;
        int min_val = 999999;
        uint8_t victim_age = 0;
        int8_t  victim_depth = 0;

        for (size_t i = 0; i < 4; ++i) {
            const uint64_t data    = c.entries[i].data.load(std::memory_order_relaxed);
            const uint64_t key_xor = c.entries[i].key_xor.load(std::memory_order_relaxed);
            const uint8_t  gb      = static_cast<uint8_t>(data >> 56U);
            const TTBound  eb      = static_cast<TTBound>(gb & 0x03U);
            if (eb == TTBound::None) {
                if (empty_idx < 0) empty_idx = static_cast<int>(i);
                continue;
            }
            const uint8_t e_age   = static_cast<uint8_t>(gb >> 3U);
            const int8_t  e_depth = static_cast<int8_t>(static_cast<uint8_t>((data >> 48U) & 0xFFULL));

            if ((key_xor ^ data) == key) {
                if (best_move.is_none()) {
                    best_move = Move(static_cast<uint16_t>(data & 0xFFFFULL));
                }
                if (bound == TTBound::Exact ||
                    depth + 2 >= static_cast<int>(e_depth) ||
                    e_age != age_)
                {
                    const bool pv_flag = is_pv || ((gb & 0x04U) != 0U);
                    const uint8_t new_gb = static_cast<uint8_t>((age_ << 3U) | (pv_flag ? 0x04U : 0U) | static_cast<uint8_t>(bound));
                    const uint64_t new_data = pack_data(
                        best_move.raw(),
                        static_cast<int16_t>(std::clamp(score_to_tt(score, ply), -32767, 32767)),
                        static_cast<int16_t>(std::clamp(static_eval, -32767, 32767)),
                        static_cast<int8_t>(std::clamp(depth, 0, 127)),
                        new_gb);
                    c.entries[i].data.store(new_data, std::memory_order_relaxed);
                    c.entries[i].key_xor.store(key ^ new_data, std::memory_order_relaxed);
                }
                return;
            }
            if (empty_idx < 0) {
                int val = static_cast<int>(e_depth) * 2;
                if (e_age == age_) val += 128;
                if (eb == TTBound::Exact) val += 16;
                if (val < min_val) {
                    min_val      = val;
                    victim_idx   = i;
                    victim_age   = e_age;
                    victim_depth = e_depth;
                }
            }
        }

        const size_t target_idx = (empty_idx >= 0) ? static_cast<size_t>(empty_idx) : victim_idx;

        // Protect deeper entries from the current search generation against depth-0 qsearch overwrites
        if (empty_idx < 0 && depth == 0 && victim_age == age_ && victim_depth > 0) {
            return;
        }

        const uint8_t new_gb = static_cast<uint8_t>((age_ << 3U) | (is_pv ? 0x04U : 0U) | static_cast<uint8_t>(bound));
        const uint64_t new_data = pack_data(
            best_move.raw(),
            static_cast<int16_t>(std::clamp(score_to_tt(score, ply), -32767, 32767)),
            static_cast<int16_t>(std::clamp(static_eval, -32767, 32767)),
            static_cast<int8_t>(std::clamp(depth, 0, 127)),
            new_gb);
        c.entries[target_idx].data.store(new_data, std::memory_order_relaxed);
        c.entries[target_idx].key_xor.store(key ^ new_data, std::memory_order_relaxed);
    }

    [[nodiscard]] int hashfull() const noexcept {
        if (clusters_ == nullptr || cluster_count_ == 0ULL) return 0;
        const size_t sample_clusters = std::min<size_t>(cluster_count_, 250ULL);
        int used = 0;
        for (size_t i = 0; i < sample_clusters; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                const uint64_t data = clusters_[i].entries[j].data.load(std::memory_order_relaxed);
                const uint8_t gb = static_cast<uint8_t>(data >> 56U);
                if ((gb & 0x03U) != 0U && (gb >> 3U) == age_) {
                    ++used;
                }
            }
        }
        return (used * 1000) / static_cast<int>(sample_clusters * 4);
    }

private:
    [[nodiscard]] inline size_t cluster_index(uint64_t key) const noexcept {
#if defined(__SIZEOF_INT128__)
        return static_cast<size_t>((static_cast<unsigned __int128>(key) * static_cast<unsigned __int128>(cluster_count_)) >> 64U);
#elif defined(_MSC_VER) && defined(_M_X64)
        uint64_t hi = 0;
        (void)_umul128(key, static_cast<uint64_t>(cluster_count_), &hi);
        return static_cast<size_t>(hi);
#else
        return static_cast<size_t>(key % cluster_count_);
#endif
    }

    [[nodiscard]] static constexpr uint64_t pack_data(
        uint16_t best_move,
        int16_t  score,
        int16_t  static_eval,
        int8_t   depth,
        uint8_t  gen_bound) noexcept
    {
        return static_cast<uint64_t>(best_move)
             | (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16U)
             | (static_cast<uint64_t>(static_cast<uint16_t>(static_eval)) << 32U)
             | (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48U)
             | (static_cast<uint64_t>(gen_bound) << 56U);
    }

    void free_buffer() noexcept {
        if (clusters_ != nullptr) {
#if defined(_WIN32)
            _aligned_free(clusters_);
#else
            std::free(clusters_);
#endif
            clusters_      = nullptr;
            cluster_count_ = 0ULL;
            alloc_bytes_   = 0ULL;
        }
    }

    TTCluster* clusters_      = nullptr;
    size_t     cluster_count_ = 0ULL;
    size_t     alloc_bytes_   = 0ULL;
    uint8_t    age_           = 0;
};

// ============================================================================
// 3. Static Exchange Evaluation (SEE) - Classifying Good vs. Bad Captures
// ============================================================================

// Compute bitboard of all pieces of both sides attacking square sq under occupancy occ
[[nodiscard]] inline Bitboard attackers_to_sq(const Position& pos, Square sq, Bitboard occ) noexcept {
    const Bitboard w_pawns   = pos.pieces(Color::White, PieceType::Pawn);
    const Bitboard b_pawns   = pos.pieces(Color::Black, PieceType::Pawn);
    const Bitboard knights   = pos.pieces(Color::White, PieceType::Knight) | pos.pieces(Color::Black, PieceType::Knight);
    const Bitboard kings     = pos.pieces(Color::White, PieceType::King)   | pos.pieces(Color::Black, PieceType::King);
    const Bitboard bishops_q = pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop) |
                               pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Queen);
    const Bitboard rooks_q   = pos.pieces(Color::White, PieceType::Rook)   | pos.pieces(Color::Black, PieceType::Rook)   |
                               pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Queen);

    return (attacks::pawn_attacks(Color::Black, sq) & w_pawns) |
           (attacks::pawn_attacks(Color::White, sq) & b_pawns) |
           (attacks::knight_attacks(sq)             & knights) |
           (attacks::king_attacks(sq)               & kings)   |
           (attacks::bishop_attacks(sq, occ)        & bishops_q) |
           (attacks::rook_attacks(sq, occ)          & rooks_q);
}

// Returns true if the Static Exchange Evaluation (SEE) of move m is >= threshold using incremental X-ray discovery
[[nodiscard]] inline bool see_ge(const Position& pos, Move m, int threshold = 0) noexcept {
    if (m.is_castling()) return threshold <= 0;

    const Square from = m.from_sq();
    const Square to   = m.to_sq();

    const Piece attacker_piece = pos.piece_on(from);
    if (attacker_piece == Piece::None) return false;

    int victim_val = 0;
    if (m.is_en_passant()) {
        victim_val = piece_value(PieceType::Pawn);
    } else {
        victim_val = piece_value(pos.piece_on(to));
    }

    if (m.is_promotion()) {
        victim_val += piece_value(m.promotion_type()) - piece_value(PieceType::Pawn);
    }

    int swap = victim_val - threshold;
    if (swap < 0) return false;

    const PieceType next_victim = m.is_promotion() ? m.promotion_type() : piece_type(attacker_piece);
    swap = piece_value(next_victim) - swap;
    if (swap <= 0) return true;

    Bitboard occ = pos.occupancy();
    occ.clear(from);
    if (m.is_en_passant()) {
        const Square ep_cap = (pos.side_to_move() == Color::White)
            ? static_cast<Square>(sq_index(to) - 8U)
            : static_cast<Square>(sq_index(to) + 8U);
        occ.clear(ep_cap);
    }
    occ.set(to);

    Bitboard attackers = attackers_to_sq(pos, to, occ) & occ;
    Color stm = ~pos.side_to_move();
    int res = 1;

    const Bitboard diag_sliders =
        pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop) |
        pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Queen);
    const Bitboard orth_sliders =
        pos.pieces(Color::White, PieceType::Rook)   | pos.pieces(Color::Black, PieceType::Rook)   |
        pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Queen);

    while (true) {
        const Bitboard stm_attackers = attackers & pos.pieces(stm);
        if (stm_attackers.empty()) break;

        res ^= 1;

        // Find the least valuable attacker (LVA)
        PieceType lva_pt = PieceType::None;
        Square    lva_sq = Square::None;
        for (int pt_i = 0; pt_i <= 5; ++pt_i) {
            const auto pt = static_cast<PieceType>(pt_i);
            const Bitboard sub = stm_attackers & pos.pieces(stm, pt);
            if (sub.any()) {
                lva_pt = pt;
                lva_sq = sub.lsb();
                break;
            }
        }

        if (lva_pt == PieceType::King) {
            // If the opponent still attacks the target square, a king capture loses the king
            if ((attackers & pos.pieces(~stm)).any()) {
                res ^= 1;
            }
            break;
        }

        occ.clear(lva_sq);

        // Reveal X-ray sliding attackers behind the removed piece
        if (lva_pt == PieceType::Pawn || lva_pt == PieceType::Bishop || lva_pt == PieceType::Queen) {
            attackers |= (attacks::bishop_attacks(to, occ) & diag_sliders);
        }
        if (lva_pt == PieceType::Rook || lva_pt == PieceType::Queen) {
            attackers |= (attacks::rook_attacks(to, occ) & orth_sliders);
        }
        attackers &= occ;

        swap = piece_value(lva_pt) - swap;
        if (swap < res) break;

        stm = ~stm;
    }

    return res != 0;
}

// ============================================================================
// 4. Search Heuristics Tables (Killers, Countermoves, History & Correction)
// ============================================================================

struct SearchHeuristics {
    static constexpr int kMaxHistory = 16384;

    // killers[ply][0..1]
    std::array<std::array<Move, 2>, kMaxPly> killers{};
    // countermoves[piece_13][to_64] (indexed by 0..11 active pieces)
    std::array<std::array<Move, 64>, 13> countermoves{};
    // main_history[color_2][from_64][to_64][from_threatened_2][to_threatened_2] (64 KB threat-aware history)
    std::array<std::array<std::array<std::array<std::array<int16_t, 2>, 2>, 64>, 64>, 2> history{};
    // conthist: 1-ply continuation history (opponent's previous move)
    std::array<std::array<std::array<std::array<int16_t, 64>, 12>, 64>, 12> conthist{};
    // conthist2: 2-ply continuation history (our own previous move)
    std::array<std::array<std::array<std::array<int16_t, 64>, 12>, 64>, 12> conthist2{};
    // conthist4: 4-ply continuation history (our move two turns ago)
    std::array<std::array<std::array<std::array<int16_t, 64>, 12>, 64>, 12> conthist4{};
    // capture_history[moved_piece_12][to_64][captured_type_6]
    std::array<std::array<std::array<int16_t, 6>, 64>, 12> capture_history{};
    // correction_history[color_2][16384] (multi-source evaluation correction: pawn + white/black non-pawn keys)
    static constexpr size_t kCorrHistSize = 16384;
    std::array<std::array<int16_t, kCorrHistSize>, 2> corr_hist{};
    std::array<std::array<int16_t, kCorrHistSize>, 2> non_pawn_corr_w{};
    std::array<std::array<int16_t, kCorrHistSize>, 2> non_pawn_corr_b{};

    void clear() noexcept {
        for (auto& ch : corr_hist) ch.fill(0);
        for (auto& ch : non_pawn_corr_w) ch.fill(0);
        for (auto& ch : non_pawn_corr_b) ch.fill(0);
        for (auto& k : killers) k = { Move::null(), Move::null() };
        for (auto& cm : countermoves) cm.fill(Move::null());
        for (auto& side_h : history) {
            for (auto& from_h : side_h) {
                for (auto& to_h : from_h) {
                    for (auto& ft : to_h) {
                        ft.fill(0);
                    }
                }
            }
        }
        for (auto& pp : conthist) {
            for (auto& ps : pp) {
                for (auto& mp : ps) {
                    mp.fill(0);
                }
            }
        }
        for (auto& pp : conthist2) {
            for (auto& ps : pp) {
                for (auto& mp : ps) {
                    mp.fill(0);
                }
            }
        }
        for (auto& pp : conthist4) {
            for (auto& ps : pp) {
                for (auto& mp : ps) {
                    mp.fill(0);
                }
            }
        }
        for (auto& p : capture_history) {
            for (auto& s : p) {
                s.fill(0);
            }
        }
    }

    // Decay all history tables between searches
    void age_history() noexcept {
        for (auto& side_h : history) {
            for (auto& from_h : side_h) {
                for (auto& to_h : from_h) {
                    for (auto& ft : to_h) {
                        for (auto& val : ft) {
                            val /= 2;
                        }
                    }
                }
            }
        }
        for (auto& pp : conthist) {
            for (auto& ps : pp) {
                for (auto& mp : ps) {
                    for (auto& val : mp) {
                        val /= 2;
                    }
                }
            }
        }
        for (auto& pp : conthist2) {
            for (auto& ps : pp) {
                for (auto& mp : ps) {
                    for (auto& val : mp) {
                        val /= 2;
                    }
                }
            }
        }
        for (auto& pp : conthist4) {
            for (auto& ps : pp) {
                for (auto& mp : ps) {
                    for (auto& val : mp) {
                        val /= 2;
                    }
                }
            }
        }
        // Decay capture history to prevent stale opening preferences from biasing later phases
        for (auto& p : capture_history) {
            for (auto& s : p) {
                for (auto& val : s) {
                    val /= 2;
                }
            }
        }
    }

    // 1-ply continuation history accessors
    void update_conthist(Piece prev_p, Square prev_sq, Piece moved_p, Square to_sq, int bonus) noexcept {
        const auto pp = static_cast<size_t>(prev_p);
        const auto ps = static_cast<size_t>(sq_index(prev_sq));
        const auto mp = static_cast<size_t>(moved_p);
        const auto ms = static_cast<size_t>(sq_index(to_sq));
        if (pp < 12U && ps < 64U && mp < 12U && ms < 64U) {
            int16_t& entry = conthist[pp][ps][mp][ms];
            const int clamped = std::clamp(bonus, -kMaxHistory, kMaxHistory);
            entry += static_cast<int16_t>(clamped - (entry * std::abs(clamped)) / kMaxHistory);
        }
    }

    [[nodiscard]] int32_t get_conthist(Piece prev_p, Square prev_sq, Piece moved_p, Square to_sq) const noexcept {
        const auto pp = static_cast<size_t>(prev_p);
        const auto ps = static_cast<size_t>(sq_index(prev_sq));
        const auto mp = static_cast<size_t>(moved_p);
        const auto ms = static_cast<size_t>(sq_index(to_sq));
        if (pp < 12U && ps < 64U && mp < 12U && ms < 64U) {
            return conthist[pp][ps][mp][ms];
        }
        return 0;
    }

    // 2-ply continuation history accessors
    void update_conthist2(Piece prev_p, Square prev_sq, Piece moved_p, Square to_sq, int bonus) noexcept {
        const auto pp = static_cast<size_t>(prev_p);
        const auto ps = static_cast<size_t>(sq_index(prev_sq));
        const auto mp = static_cast<size_t>(moved_p);
        const auto ms = static_cast<size_t>(sq_index(to_sq));
        if (pp < 12U && ps < 64U && mp < 12U && ms < 64U) {
            int16_t& entry = conthist2[pp][ps][mp][ms];
            const int clamped = std::clamp(bonus, -kMaxHistory, kMaxHistory);
            entry += static_cast<int16_t>(clamped - (entry * std::abs(clamped)) / kMaxHistory);
        }
    }

    [[nodiscard]] int32_t get_conthist2(Piece prev_p, Square prev_sq, Piece moved_p, Square to_sq) const noexcept {
        const auto pp = static_cast<size_t>(prev_p);
        const auto ps = static_cast<size_t>(sq_index(prev_sq));
        const auto mp = static_cast<size_t>(moved_p);
        const auto ms = static_cast<size_t>(sq_index(to_sq));
        if (pp < 12U && ps < 64U && mp < 12U && ms < 64U) {
            return conthist2[pp][ps][mp][ms];
        }
        return 0;
    }

    void update_conthist4(Piece prev_p, Square prev_sq, Piece moved_p, Square to_sq, int bonus) noexcept {
        const auto pp = static_cast<size_t>(prev_p);
        const auto ps = static_cast<size_t>(sq_index(prev_sq));
        const auto mp = static_cast<size_t>(moved_p);
        const auto ms = static_cast<size_t>(sq_index(to_sq));
        if (pp < 12U && ps < 64U && mp < 12U && ms < 64U) {
            int16_t& entry = conthist4[pp][ps][mp][ms];
            const int clamped = std::clamp(bonus, -kMaxHistory, kMaxHistory);
            entry += static_cast<int16_t>(clamped - (entry * std::abs(clamped)) / kMaxHistory);
        }
    }

    [[nodiscard]] int32_t get_conthist4(Piece prev_p, Square prev_sq, Piece moved_p, Square to_sq) const noexcept {
        const auto pp = static_cast<size_t>(prev_p);
        const auto ps = static_cast<size_t>(sq_index(prev_sq));
        const auto mp = static_cast<size_t>(moved_p);
        const auto ms = static_cast<size_t>(sq_index(to_sq));
        if (pp < 12U && ps < 64U && mp < 12U && ms < 64U) {
            return conthist4[pp][ps][mp][ms];
        }
        return 0;
    }

    void update_capture_history(Piece moved, Square to, PieceType captured, int bonus) noexcept {
        const auto p_idx = static_cast<size_t>(moved);
        const auto s_idx = static_cast<size_t>(sq_index(to));
        const auto c_idx = static_cast<size_t>(captured);
        if (p_idx < 12U && s_idx < 64U && c_idx < 6U) {
            int16_t& entry = capture_history[p_idx][s_idx][c_idx];
            const int clamped = std::clamp(bonus, -kMaxHistory, kMaxHistory);
            entry += static_cast<int16_t>(clamped - (entry * std::abs(clamped)) / kMaxHistory);
        }
    }

    [[nodiscard]] int32_t get_capture_history(Piece moved, Square to, PieceType captured) const noexcept {
        const auto p_idx = static_cast<size_t>(moved);
        const auto s_idx = static_cast<size_t>(sq_index(to));
        const auto c_idx = static_cast<size_t>(captured);
        if (p_idx < 12U && s_idx < 64U && c_idx < 6U) {
            return capture_history[p_idx][s_idx][c_idx];
        }
        return 0;
    }

    void update_killer(int ply, Move m) noexcept {
        if (ply < 0 || ply >= kMaxPly) return;
        if (killers[static_cast<size_t>(ply)][0] != m) {
            killers[static_cast<size_t>(ply)][1] = killers[static_cast<size_t>(ply)][0];
            killers[static_cast<size_t>(ply)][0] = m;
        }
    }

    void update_countermove(Piece prev_piece, Square prev_to, Move m) noexcept {
        const auto p_idx = static_cast<size_t>(prev_piece);
        const auto s_idx = static_cast<size_t>(sq_index(prev_to));
        if (p_idx < 12U && s_idx < 64U) {
            countermoves[p_idx][s_idx] = m;
        }
    }

    [[nodiscard]] Move get_countermove(Piece prev_piece, Square prev_to) const noexcept {
        const auto p_idx = static_cast<size_t>(prev_piece);
        const auto s_idx = static_cast<size_t>(sq_index(prev_to));
        if (p_idx < 12U && s_idx < 64U) {
            return countermoves[p_idx][s_idx];
        }
        return Move::null();
    }

    void update_history(Color c, Move m, int bonus, bool from_th = false, bool to_th = false) noexcept {
        const int clamped_bonus = std::clamp(bonus, -kMaxHistory, kMaxHistory);
        int16_t& entry = history[static_cast<size_t>(c)][sq_index(m.from_sq())][sq_index(m.to_sq())][from_th ? 1U : 0U][to_th ? 1U : 0U];
        entry += static_cast<int16_t>(clamped_bonus - (static_cast<int>(entry) * std::abs(clamped_bonus)) / kMaxHistory);
    }

    [[nodiscard]] int32_t get_history(Color c, Move m, bool from_th = false, bool to_th = false) const noexcept {
        return history[static_cast<size_t>(c)][sq_index(m.from_sq())][sq_index(m.to_sq())][from_th ? 1U : 0U][to_th ? 1U : 0U];
    }

    [[nodiscard]] int get_correction(Color c, uint64_t pawn_key, uint64_t np_w_key, uint64_t np_b_key) const noexcept {
        const size_t side = static_cast<size_t>(c);
        const int p = static_cast<int>(corr_hist[side][pawn_key & (kCorrHistSize - 1)]);
        const int nw = static_cast<int>(non_pawn_corr_w[side][np_w_key & (kCorrHistSize - 1)]);
        const int nb = static_cast<int>(non_pawn_corr_b[side][np_b_key & (kCorrHistSize - 1)]);
        return (p + nw + nb) / 27;
    }

    void update_correction(Color c, uint64_t pawn_key, uint64_t np_w_key, uint64_t np_b_key, int depth, int diff) noexcept {
        constexpr int kCorrLimit = 2048;
        constexpr int kMaxStep   = kCorrLimit / 4; // 512: cap single-step gravity update at 25% to prevent single-node saturation
        const size_t side = static_cast<size_t>(c);
        const int scaled = std::clamp((diff * depth) / 4, -kMaxStep, kMaxStep);
        if (scaled == 0) return;
        auto update_entry = [&](std::array<std::array<int16_t, kCorrHistSize>, 2>& table, uint64_t key) noexcept {
            int16_t& val = table[side][key & (kCorrHistSize - 1)];
            val += static_cast<int16_t>(scaled - (static_cast<int>(val) * std::abs(scaled)) / kCorrLimit);
        };
        update_entry(corr_hist, pawn_key);
        update_entry(non_pawn_corr_w, np_w_key);
        update_entry(non_pawn_corr_b, np_b_key);
    }
};

// ============================================================================
// 4.5 Node-Level O(1) Exact Check Detector (CheckInfo: Direct & Discovered Checks)
// ============================================================================

struct CheckInfo {
    std::array<Bitboard, 6> check_sq{};
    Bitboard dc_candidates{0ULL};
    Square   enemy_ksq = Square::None;

    void init(const Position& pos) noexcept {
        const Color us   = pos.side_to_move();
        const Color them = ~us;
        const Bitboard ek_bb = pos.pieces(them, PieceType::King);
        if (ek_bb.empty()) {
            enemy_ksq = Square::None;
            check_sq.fill(Bitboard(0ULL));
            dc_candidates = Bitboard(0ULL);
            return;
        }
        enemy_ksq = ek_bb.lsb();
        const Bitboard occ = pos.occupancy();

        check_sq[static_cast<size_t>(PieceType::Pawn)]   = attacks::pawn_attacks(them, enemy_ksq);
        check_sq[static_cast<size_t>(PieceType::Knight)] = attacks::knight_attacks(enemy_ksq);
        check_sq[static_cast<size_t>(PieceType::Bishop)] = attacks::bishop_attacks(enemy_ksq, occ);
        check_sq[static_cast<size_t>(PieceType::Rook)]   = attacks::rook_attacks(enemy_ksq, occ);
        check_sq[static_cast<size_t>(PieceType::Queen)]  = check_sq[static_cast<size_t>(PieceType::Bishop)] |
                                                           check_sq[static_cast<size_t>(PieceType::Rook)];
        check_sq[static_cast<size_t>(PieceType::King)]   = Bitboard(0ULL);

        dc_candidates = Bitboard(0ULL);
        const Bitboard our_diag = pos.pieces(us, PieceType::Bishop) | pos.pieces(us, PieceType::Queen);
        const Bitboard our_orth = pos.pieces(us, PieceType::Rook)   | pos.pieces(us, PieceType::Queen);
        const Bitboard snipers =
            (attacks::bishop_attacks(enemy_ksq, Bitboard(0ULL)) & our_diag) |
            (attacks::rook_attacks(enemy_ksq, Bitboard(0ULL))   & our_orth);

        for (Square s : snipers) {
            const Bitboard between = attacks::between_bb(enemy_ksq, s) & occ;
            if (between.any() && (between.raw() & (between.raw() - 1ULL)) == 0ULL) {
                dc_candidates |= between;
            }
        }
    }

    [[nodiscard]] bool gives_check(const Position& pos, Move m) const noexcept {
        if (enemy_ksq == Square::None) return false;
        const Square from = m.from_sq();
        const Square to   = m.to_sq();
        const Piece moved = pos.piece_on(from);
        if (moved == Piece::None) return false;
        const PieceType pt = piece_type(moved);

        if (!m.is_promotion() && !m.is_en_passant() && !m.is_castling()) {
            if (check_sq[static_cast<size_t>(pt)].test(to)) return true;
            if (dc_candidates.test(from) && !attacks::line_bb(enemy_ksq, from).test(to)) return true;
            return false;
        }

        const Color us = pos.side_to_move();
        const Bitboard occ = pos.occupancy();

        if (m.is_promotion()) {
            if (dc_candidates.test(from) && !attacks::line_bb(enemy_ksq, from).test(to)) return true;
            const Bitboard occ_after = (occ ^ Bitboard::from_square(from)) | Bitboard::from_square(to);
            switch (m.promotion_type()) {
                case PieceType::Knight: return attacks::knight_attacks(to).test(enemy_ksq);
                case PieceType::Bishop: return attacks::bishop_attacks(to, occ_after).test(enemy_ksq);
                case PieceType::Rook:   return attacks::rook_attacks(to, occ_after).test(enemy_ksq);
                case PieceType::Queen:  return attacks::queen_attacks(to, occ_after).test(enemy_ksq);
                default: return false;
            }
        }

        if (m.is_en_passant()) {
            if (check_sq[static_cast<size_t>(PieceType::Pawn)].test(to)) return true;
            const Square cap_sq = (us == Color::White)
                ? static_cast<Square>(sq_index(to) - 8U)
                : static_cast<Square>(sq_index(to) + 8U);
            const Bitboard occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(cap_sq)) | Bitboard::from_square(to);
            const Bitboard our_diag = pos.pieces(us, PieceType::Bishop) | pos.pieces(us, PieceType::Queen);
            const Bitboard our_orth = pos.pieces(us, PieceType::Rook)   | pos.pieces(us, PieceType::Queen);
            return (attacks::bishop_attacks(enemy_ksq, occ_after) & our_diag).any() ||
                   (attacks::rook_attacks(enemy_ksq, occ_after)   & our_orth).any();
        }

        const bool ks = (m.flags() == MoveFlag::KingCastle);
        const Square k_to = ks
            ? (us == Color::White ? Square::g1 : Square::g8)
            : (us == Color::White ? Square::c1 : Square::c8);
        const Square r_to = ks
            ? (us == Color::White ? Square::f1 : Square::f8)
            : (us == Color::White ? Square::d1 : Square::d8);
        const Square r_from = to;
        const Bitboard occ_after = (occ ^ Bitboard::from_square(from) ^ Bitboard::from_square(r_from)) |
                                   Bitboard::from_square(k_to) | Bitboard::from_square(r_to);
        const Bitboard our_diag = pos.pieces(us, PieceType::Bishop) | pos.pieces(us, PieceType::Queen);
        const Bitboard our_rooks_after = (pos.pieces(us, PieceType::Rook) ^ Bitboard::from_square(r_from)) | Bitboard::from_square(r_to);
        const Bitboard our_orth = our_rooks_after | pos.pieces(us, PieceType::Queen);
        return (attacks::rook_attacks(enemy_ksq, occ_after)   & our_orth).any() ||
               (attacks::bishop_attacks(enemy_ksq, occ_after) & our_diag).any();
    }
};

// ============================================================================
// 5. Staged Heuristic Move Ordering (MovePicker)
//    Stage order: TTMove -> GoodCaptures -> Killers -> CounterMove -> Quiets -> BadCaptures
// ============================================================================

enum class PickerStage : uint8_t {
    TTMove = 0,
    GenerateMoves,
    GoodCaptures,
    Killer1,
    ScoreQuiets,       // Lazily generate and score quiet moves after TT, good captures, and killer1 fail to cut off
    QuietMoves,
    QuietChecksRaw,    // FP/LMP triggered before scoring: scan raw quiet moves and yield only quiet checks
    QuietChecksScored, // FP/LMP triggered after scoring: scan remaining quiet moves without selection sort, yielding only quiet checks
    BadCaptures,
    Done
};

struct ScoredMove {
    Move    move;
    int16_t aux;   // Packed into 2B alignment padding (kObviousGoodAux or dynamic SEE threshold)
    int32_t score;
};
static_assert(sizeof(ScoredMove) == 8, "ScoredMove must stay 8 bytes");

class MovePicker {
public:
    // Convenience 7-argument constructor (used by quiescence search)
    MovePicker(
        const Position& pos,
        Move tt_move,
        int ply,
        const SearchHeuristics& heuristics,
        Piece prev_piece,
        Square prev_to,
        bool captures_only) noexcept
        : MovePicker(pos, tt_move, ply, heuristics, prev_piece, prev_to, Piece::None, Square::None, captures_only) {
    }

    // Full constructor supporting 2-ply/4-ply continuation history and lazy threat/check caches (avoids zero-initializing moves_)
    MovePicker(
        const Position& pos,
        Move tt_move,
        int ply,
        const SearchHeuristics& heuristics,
        Piece prev_piece = Piece::None,
        Square prev_to = Square::None,
        Piece prev2_piece = Piece::None,
        Square prev2_to = Square::None,
        bool captures_only = false,
        Piece prev4_piece = Piece::None,
        Square prev4_to = Square::None,
        ThreatInfo* threat_info_ptr = nullptr,
        bool* threat_info_ready = nullptr,
        CheckInfo* check_info_ptr = nullptr,
        bool* check_info_ready = nullptr) noexcept
        : pos_(pos),
        tt_move_(tt_move),
        ply_(ply),
        heuristics_(heuristics),
        prev_piece_(prev_piece),
        prev_to_(prev_to),
        prev2_piece_(prev2_piece),
        prev2_to_(prev2_to),
        prev4_piece_(prev4_piece),
        prev4_to_(prev4_to),
        threat_info_ptr_(threat_info_ptr),
        threat_info_ready_(threat_info_ready),
        check_info_ptr_(check_info_ptr),
        check_info_ready_(check_info_ready),
        captures_only_(captures_only),
        stage_(PickerStage::TTMove)
    {
        if (!captures_only_) {
            if (ply_ >= 0 && ply_ < kMaxPly) {
                killer1_ = heuristics_.killers[static_cast<size_t>(ply_)][0];
                killer2_ = heuristics_.killers[static_cast<size_t>(ply_)][1];
            }
            counter_move_ = heuristics_.get_countermove(prev_piece_, prev_to_);
        }
    }

    static constexpr int32_t kNoCachedHist   = -2147483647;
    static constexpr int16_t kObviousGoodAux = -32768;

    // Lazily yield the next move by stage (captures/promotions first; quiets are generated and scored only after TT, good captures, killers, and countermove fail to cut off)
    [[nodiscard]] Move next_move(PickerStage* out_stage = nullptr) noexcept {
        while (stage_ != PickerStage::Done) {
            switch (stage_) {
            case PickerStage::TTMove: {
                stage_ = PickerStage::GenerateMoves;
                if (!tt_move_.is_none()) {
                    if (!captures_only_ || tt_move_.is_capture() || tt_move_.is_promotion()) {
                        const Color us = pos_.side_to_move();
                        const Piece p = pos_.piece_on(tt_move_.from_sq());
                        if (tt_move_.is_castling()) {
                            // Strictly validate castling TT move: rights, king/rook placement, and unobstructed path (guards against hash collisions and Chess960 mismatches)
                            const bool ks = (tt_move_.flags() == MoveFlag::KingCastle);
                            const CastlingRights req = (us == Color::White)
                                ? (ks ? CastlingRights::WhiteKingside : CastlingRights::WhiteQueenside)
                                : (ks ? CastlingRights::BlackKingside : CastlingRights::BlackQueenside);
                            const size_t c_idx = Position::castling_index(us, ks);
                            if (p == make_piece(us, PieceType::King) &&
                                (pos_.castling_rights() & req) != CastlingRights::None &&
                                tt_move_.to_sq() == pos_.castling_rook_sq(c_idx) &&
                                pos_.piece_on(tt_move_.to_sq()) == make_piece(us, PieceType::Rook) &&
                                (pos_.occupancy() & pos_.castling_path(c_idx)).empty())
                            {
                                if (out_stage) *out_stage = PickerStage::TTMove;
                                return tt_move_;
                            }
                        } else if (p != Piece::None && piece_color(p) == us) {
                            const Piece dest_p = pos_.piece_on(tt_move_.to_sq());
                            if (dest_p == Piece::None || piece_color(dest_p) != us) {
                                if (out_stage) *out_stage = PickerStage::TTMove;
                                return tt_move_;
                            }
                        }
                    }
                }
                break;
            }

                case PickerStage::GenerateMoves: {
                    if (!captures_generated_) {
                        generate_captures_and_partition();
                    }
                    stage_ = PickerStage::GoodCaptures;
                    break;
                }

                case PickerStage::GoodCaptures: {
                    while (good_cap_idx_ < num_good_caps_) {
                        const ScoredMove sm = pick_best(moves_, good_cap_idx_, num_good_caps_);
                        if (sm.aux == kObviousGoodAux || see_ge(pos_, sm.move, static_cast<int>(sm.aux))) {
                            if (out_stage) *out_stage = PickerStage::GoodCaptures;
                            return sm.move;
                        }
                        if (!captures_only_) {
                            moves_[--bad_cap_start_] = sm;
                        }
                    }
                    bad_cap_idx_ = bad_cap_start_;
                    if (captures_only_) {
                        stage_ = PickerStage::Done;
                    } else {
                        stage_ = PickerStage::Killer1;
                    }
                    break;
                }

                case PickerStage::Killer1: {
                    stage_ = PickerStage::ScoreQuiets;
                    if (!killer1_.is_none() && killer1_ != tt_move_ && is_pseudo_legal_quiet(pos_, killer1_)) {
                        tried_k1_ = true;
                        if (out_stage) *out_stage = PickerStage::Killer1;
                        return killer1_;
                    }
                    break;
                }

                case PickerStage::ScoreQuiets: {
                    // Generate and score quiet moves lazily only after TT, good captures, and killer1 fail to cut off
                    ensure_quiets_generated();
                    score_quiet_moves();
                    stage_ = PickerStage::QuietMoves;
                    break;
                }

                case PickerStage::QuietMoves: {
                    if (quiet_idx_ < quiet_end_) {
                        const ScoredMove sm = pick_best(moves_, quiet_idx_, quiet_end_);
                        if (out_stage) *out_stage = PickerStage::QuietMoves;
                        return sm.move;
                    }
                    stage_ = PickerStage::BadCaptures;
                    break;
                }

                case PickerStage::QuietChecksRaw: {
                    ensure_quiets_generated();
                    const CheckInfo* ci = ensure_check_info();
                    while (raw_quiet_idx_ < num_quiets_) {
                        const Move m = raw_list_[raw_quiet_idx_++];
                        if (ci && ci->gives_check(pos_, m)) {
                            if (out_stage) *out_stage = PickerStage::QuietChecksRaw;
                            return m;
                        }
                    }
                    stage_ = PickerStage::BadCaptures;
                    break;
                }

                case PickerStage::QuietChecksScored: {
                    const CheckInfo* ci = ensure_check_info();
                    while (quiet_idx_ < quiet_end_) {
                        const ScoredMove sm = moves_[quiet_idx_++];
                        if (ci && ci->gives_check(pos_, sm.move)) {
                            if (out_stage) *out_stage = PickerStage::QuietChecksScored;
                            return sm.move;
                        }
                    }
                    stage_ = PickerStage::BadCaptures;
                    break;
                }

                case PickerStage::BadCaptures: {
                    if (bad_cap_idx_ < MoveList::kMaxMoves) {
                        const Move m = pick_best(moves_, bad_cap_idx_, MoveList::kMaxMoves).move;
                        if (out_stage) *out_stage = PickerStage::BadCaptures;
                        return m;
                    }
                    stage_ = PickerStage::Done;
                    break;
                }

                case PickerStage::Done:
                    break;
            }
        }

        if (out_stage) *out_stage = PickerStage::Done;
        return Move::null();
    }

    // Skip non-checking quiet moves after LMP/FP triggers (bypassing scoring and selection sort), retaining only quiet checks
    void skip_quiets() noexcept {
        if (stage_ == PickerStage::Killer1 ||
            stage_ == PickerStage::ScoreQuiets)
        {
            if (check_info_ptr_ != nullptr) {
                raw_quiet_idx_ = 0;
                stage_ = PickerStage::QuietChecksRaw;
            } else {
                stage_ = PickerStage::BadCaptures;
            }
        } else if (stage_ == PickerStage::QuietMoves) {
            if (check_info_ptr_ != nullptr) {
                stage_ = PickerStage::QuietChecksScored;
            } else {
                stage_ = PickerStage::BadCaptures;
            }
        }
    }

private:
    const Position&         pos_;
    Move                    tt_move_       = Move::null();
    int                     ply_           = 0;
    const SearchHeuristics& heuristics_;
    Piece                   prev_piece_    = Piece::None;
    Square                  prev_to_       = Square::None;
    Piece                   prev2_piece_ = Piece::None;
    Square                  prev2_to_ = Square::None;
    Piece                   prev4_piece_ = Piece::None;
    Square                  prev4_to_ = Square::None;
    ThreatInfo*             threat_info_ptr_ = nullptr;
    bool*                   threat_info_ready_ = nullptr;
    CheckInfo*              check_info_ptr_ = nullptr;
    bool*                   check_info_ready_ = nullptr;
    bool                    captures_only_ = false;
    PickerStage             stage_         = PickerStage::TTMove;
    bool                    captures_generated_ = false;
    bool                    quiets_generated_   = false;
    bool                    tried_k1_           = false;

    Move killer1_      = Move::null();
    Move killer2_      = Move::null();
    Move counter_move_ = Move::null();

    MoveList raw_list_;
    union {
        std::array<ScoredMove, MoveList::kMaxMoves> moves_;
    };

    size_t num_good_caps_ = 0, good_cap_idx_ = 0;
    size_t num_quiets_    = 0, quiet_idx_    = 0, quiet_end_ = 0, raw_quiet_idx_ = 0;
    size_t bad_cap_start_ = MoveList::kMaxMoves, bad_cap_idx_ = MoveList::kMaxMoves;

    [[nodiscard]] const CheckInfo* ensure_check_info() noexcept {
        if (check_info_ptr_ == nullptr) return nullptr;
        if (check_info_ready_ != nullptr && !*check_info_ready_) {
            check_info_ptr_->init(pos_);
            *check_info_ready_ = true;
        }
        return check_info_ptr_;
    }

    [[nodiscard]] bool contains_raw_move(Move target) const noexcept {
        for (Move m : raw_list_) {
            if (m == target) return true;
        }
        return false;
    }

    // Single-pass selection sort: swap the highest-scored move in [cur_idx .. end_idx) to cur_idx and return it
    [[nodiscard]] static ScoredMove pick_best(
        std::array<ScoredMove, MoveList::kMaxMoves>& arr,
        size_t& cur_idx,
        size_t end_idx) noexcept
    {
        size_t best_i = cur_idx;
        int32_t best_s = arr[cur_idx].score;
        for (size_t i = cur_idx + 1; i < end_idx; ++i) {
            if (arr[i].score > best_s) {
                best_s = arr[i].score;
                best_i = i;
            }
        }
        if (best_i != cur_idx) {
            std::swap(arr[cur_idx], arr[best_i]);
        }
        return arr[cur_idx++];
    }

    // Remove a previously tried special quiet move (killer or countermove) from the quiet pool to avoid duplicate search
    [[nodiscard]] bool remove_quiet_move(Move target) noexcept {
        for (size_t i = 0; i < num_quiets_; ++i) {
            if (raw_list_[i] == target) {
                raw_list_[i] = raw_list_[--num_quiets_];
                return true;
            }
        }
        return false;
    }

    // Lazily score quiet moves: compute ThreatInfo on first use, fold Killer2/CounterMove and tiered threat escape/blunder bonuses
    void score_quiet_moves() noexcept {
        const Color us = pos_.side_to_move();
        ThreatInfo ti{};
        if (threat_info_ptr_ != nullptr) {
            if (threat_info_ready_ != nullptr && !*threat_info_ready_) {
                *threat_info_ptr_ = compute_threat_info(pos_, ~us);
                *threat_info_ready_ = true;
            }
            ti = *threat_info_ptr_;
        }

        const auto& side_hist = heuristics_.history[static_cast<size_t>(us)];
        const auto* ch1 = (static_cast<size_t>(prev_piece_) < 12U && sq_index(prev_to_) < 64U)
            ? &heuristics_.conthist[static_cast<size_t>(prev_piece_)][sq_index(prev_to_)]
            : nullptr;
        const auto* ch2 = (static_cast<size_t>(prev2_piece_) < 12U && sq_index(prev2_to_) < 64U)
            ? &heuristics_.conthist2[static_cast<size_t>(prev2_piece_)][sq_index(prev2_to_)]
            : nullptr;
        const auto* ch4 = (static_cast<size_t>(prev4_piece_) < 12U && sq_index(prev4_to_) < 64U)
            ? &heuristics_.conthist4[static_cast<size_t>(prev4_piece_)][sq_index(prev4_to_)]
            : nullptr;

        quiet_idx_ = num_good_caps_;
        quiet_end_ = num_good_caps_ + num_quiets_;
        for (size_t i = 0; i < num_quiets_; ++i) {
            const Move   m    = raw_list_[i];
            const Square from = m.from_sq();
            const Square to   = m.to_sq();
            const size_t from_i = sq_index(from);
            const size_t to_i   = sq_index(to);

            int32_t q_score = side_hist[from_i][to_i][ti.all.test(from) ? 1U : 0U][ti.all.test(to) ? 1U : 0U];
            const Piece moved_p = pos_.piece_on(from);
            const auto mp = static_cast<size_t>(moved_p);
            if (mp < 12U) {
                if (ch1) q_score += (*ch1)[mp][to_i] * 2;
                if (ch2) q_score += (*ch2)[mp][to_i];
                if (ch4) q_score += (*ch4)[mp][to_i];

                const PieceType pt = piece_type(moved_p);
                if (pt == PieceType::Queen) {
                    if (ti.by_rook.test(from))  q_score += 31000;
                    if (ti.by_rook.test(to))    q_score -= 31000;
                } else if (pt == PieceType::Rook) {
                    if (ti.by_minor.test(from)) q_score += 19375;
                    if (ti.by_minor.test(to))   q_score -= 19375;
                } else if (pt == PieceType::Knight || pt == PieceType::Bishop) {
                    if (ti.by_pawn.test(from))  q_score += 11625;
                    if (ti.by_pawn.test(to))    q_score -= 11625;
                }
            }
            if (m == killer2_)      q_score += 6000;
            if (m == counter_move_) q_score += 4000;
            const uint8_t to_f = file_of(to);
            const uint8_t to_r = rank_of(to);
            if (to_f >= 2U && to_f <= 5U && to_r >= 2U && to_r <= 5U) {
                q_score += 32;
            }
            moves_[quiet_idx_ + i] = ScoredMove{ m, 0, q_score };
        }
    }

    // Generate quiet moves lazily after TT, good captures, and killer1 fail to cut off, deduplicating tried moves
    void ensure_quiets_generated() noexcept {
        if (quiets_generated_) return;
        quiets_generated_ = true;
        generate_quiets(pos_, raw_list_);
        const size_t total = raw_list_.size();
        num_quiets_ = 0;
        for (size_t i = 0; i < total; ++i) {
            const Move m = raw_list_[i];
            if (m == tt_move_) continue;
            raw_list_[num_quiets_++] = m;
        }
        if (tried_k1_) (void)remove_quiet_move(killer1_);
    }

    // Stage 1: generate captures and promotions only (Lazy SEE + dynamic cap_hist threshold + underpromotions deferred to BadCaptures)
    void generate_captures_and_partition() noexcept {
        captures_generated_ = true;
        generate_captures(pos_, raw_list_);
        const Color us = pos_.side_to_move();

        const size_t total = raw_list_.size();
        for (size_t i = 0; i < total; ++i) {
            const Move m = raw_list_[i];
            if (m == tt_move_) continue;

            const Piece attacker_p = pos_.piece_on(m.from_sq());
            const Piece victim_p = m.is_en_passant()
                ? make_piece(~us, PieceType::Pawn)
                : (m.is_capture() ? pos_.piece_on(m.to_sq()) : Piece::None);

            const int32_t attacker_val = piece_value(attacker_p);
            const int32_t victim_val   = piece_value(victim_p);
            const int32_t promo_val    = m.is_promotion() ? piece_value(m.promotion_type()) : 0;
            const int32_t mvv_lva      = victim_val * 13 + promo_val * 11 - attacker_val * 2;
            const int32_t cap_hist     = heuristics_.get_capture_history(attacker_p, m.to_sq(), piece_type(victim_p));

            const int32_t cap_score = mvv_lva + cap_hist;

            if (!captures_only_ && m.is_promotion() && m.promotion_type() != PieceType::Queen) {
                moves_[--bad_cap_start_] = ScoredMove{ m, 0, cap_score };
                continue;
            }

            const int see_thresh = captures_only_ ? 0 : std::clamp(-cap_hist / 230, -100, 0);
            const bool is_obvious_good = m.is_promotion() || (attacker_val <= victim_val);
            const int16_t aux = is_obvious_good ? kObviousGoodAux : static_cast<int16_t>(see_thresh);
            moves_[num_good_caps_++] = ScoredMove{ m, aux, cap_score };
        }
        bad_cap_idx_ = bad_cap_start_;
    }
};

// ============================================================================
// 6. Search Configuration, Time Control & Search Statistics
// ============================================================================

struct SearchControl {
    std::atomic<bool>    uci_stop{false};          // Set true by UCI stop/quit/new command; cleared by cmd_go only when no search is active
    std::atomic<bool>    helpers_stop{false};      // Set true by the main thread when finishing a search to stop helper threads; never written by helpers
    std::atomic<bool>    ponder{false};            // Initialized by cmd_go; cleared by cmd_ponderhit or stop_search
    std::atomic<int64_t> search_start_ms{0};       // Start timestamp for go / go ponder (used to accumulate total elapsed time including ponder)
    std::atomic<int64_t> ponderhit_epoch_ms{0};    // Timestamp when ponderhit arrived (0 if normal search or pending; base for hard-time limit)
    std::atomic<int64_t> soft_time_ms{0};          // Soft time limit (used by main thread only)
    std::atomic<int64_t> hard_time_ms{0};          // Normal hard time limit (enforced by main and helper threads)
    std::atomic<int64_t> emergency_hard_ms{0};     // Extended hard time limit unlocked during root fail-low recovery
    std::atomic<bool>    in_root_fail_low{false};  // True while main thread is resolving a root aspiration fail-low

    [[nodiscard]] static int64_t now_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
};

struct SearchLimits {
    int      max_depth = kMaxPly - 2;
    uint64_t max_nodes = 0;     // 0 = unlimited nodes
    int64_t  soft_time_ms = 0;     // Soft time limit for iterative deepening (0 = unlimited)
    int64_t  hard_time_ms = 0;     // Normal hard time limit inside search (0 = unlimited)
    int64_t  emergency_hard_ms = 0;// Extended hard time limit during root fail-low (0 = same as hard_time_ms)
    int      prev_search_score = kValueNone; // Previous move's root score for cross-move falling_eval
    bool     is_ponder = false; // Pondering mode
    int      contempt = 0;     // Draw contempt in cp (positive avoids draws, negative seeks draws)
    int      anti_trade = 100; // Anti-trade bias scale percentage (0..200, default 100; active when contempt != 0)
    int      thread_id = 0;     // Thread index (0 = main thread, 1..N-1 = helper threads)
    int      syzygy_probe_depth = 1;
    bool     syzygy_50_move_rule = true;
    int      syzygy_probe_limit = 7;
    int      start_depth = 1;                 // Starting iterative-deepening depth (1 for normal search; d for MultiPV pass)
    bool     new_search = true;               // Advance TT generation & age history (false for subsequent MultiPV passes)
    int      initial_prev_score = kValueNone; // Optional aspiration seed from prior MultiPV depth
    std::array<Move, 16> excluded_root_moves{}; // Root moves excluded during MultiPV k >= 2 passes
    uint8_t  num_excluded_root_moves = 0;
};

struct SearchStats {
    uint64_t          nodes      = 0;
    uint64_t          qnodes     = 0;
    uint64_t          tt_hits    = 0;
    int               depth      = 0;
    int               seldepth   = 0;
    int               best_score = 0;
    Move              best_move  = Move::null();
    int64_t           time_ms    = 0;
    uint64_t          nps        = 0;
    std::vector<Move> pv_line{};

    // Pruning and extension telemetry counters
    uint64_t rfp_prunes       = 0;
    uint64_t nmp_prunes       = 0;
    uint64_t lmp_prunes       = 0;
    uint64_t lmr_researches   = 0;
    uint64_t singular_extends = 0;
    uint64_t tbhits = 0;
};

// 1024-scaled fixed-point logarithmic LMR reduction lookup table (fractional LMR)
struct LmrTable {
    std::array<std::array<int, 64>, 64> reductions{};

    LmrTable() noexcept {
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                reductions[static_cast<size_t>(d)][static_cast<size_t>(m)] =
                    static_cast<int>(1024.0 * ((38.0 / 100.0) + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / (283.0 / 100.0)));
            }
        }
    }

    [[nodiscard]] int get_fixed(int depth, int move_count) const noexcept {
        const size_t d = static_cast<size_t>(std::clamp(depth, 0, 63));
        const size_t m = static_cast<size_t>(std::clamp(move_count, 0, 63));
        return reductions[d][m];
    }

    [[nodiscard]] int get(int depth, int move_count) const noexcept {
        return (get_fixed(depth, move_count) + 512) >> 10;
    }
};

inline const LmrTable kLmrTable{};

// ============================================================================
// 6.5 Cuckoo Hash Table (Marcel van Kervinck O(1) Upcoming-Repetition Detection)
// ============================================================================
struct CuckooTable {
    static constexpr size_t kSize = 8192;
    static constexpr size_t kMask = kSize - 1U;

    std::array<uint64_t, kSize> keys{};
    std::array<Move, kSize>     moves{};

    [[nodiscard]] static constexpr size_t h1(uint64_t h) noexcept {
        return static_cast<size_t>(h & kMask);
    }
    [[nodiscard]] static constexpr size_t h2(uint64_t h) noexcept {
        return static_cast<size_t>((h >> 16U) & kMask);
    }

    CuckooTable() noexcept {
        keys.fill(0ULL);
        moves.fill(Move::null());

        for (uint8_t c_idx = 0; c_idx < 2; ++c_idx) {
            const Color c = static_cast<Color>(c_idx);
            for (uint8_t pt_idx = static_cast<uint8_t>(PieceType::Knight); pt_idx <= static_cast<uint8_t>(PieceType::King); ++pt_idx) {
                const PieceType pt = static_cast<PieceType>(pt_idx);
                const Piece p = make_piece(c, pt);
                const size_t p_i = static_cast<size_t>(p);

                for (uint8_t s1_i = 0; s1_i < 64; ++s1_i) {
                    const Square s1 = static_cast<Square>(s1_i);
                    Bitboard att(0ULL);
                    switch (pt) {
                        case PieceType::Knight: att = attacks::knight_attacks(s1); break;
                        case PieceType::Bishop: att = attacks::bishop_attacks(s1, Bitboard(0ULL)); break;
                        case PieceType::Rook:   att = attacks::rook_attacks(s1, Bitboard(0ULL)); break;
                        case PieceType::Queen:  att = attacks::queen_attacks(s1, Bitboard(0ULL)); break;
                        case PieceType::King:   att = attacks::king_attacks(s1); break;
                        default: break;
                    }
                    for (uint8_t s2_i = static_cast<uint8_t>(s1_i + 1U); s2_i < 64; ++s2_i) {
                        const Square s2 = static_cast<Square>(s2_i);
                        if (!att.test(s2)) continue;

                        uint64_t key = zobrist::kKeys.piece_sq[p_i][s1_i]
                                     ^ zobrist::kKeys.piece_sq[p_i][s2_i]
                                     ^ zobrist::kKeys.side_to_move;
                        Move mv(s1, s2, MoveFlag::Quiet);
                        size_t slot = h1(key);
                        for (int kick = 0; kick < 512; ++kick) {
                            std::swap(keys[slot], key);
                            std::swap(moves[slot], mv);
                            if (mv.is_none()) break;
                            slot = (slot == h1(key)) ? h2(key) : h1(key);
                        }
                    }
                }
            }
        }
    }

    // Detect whether a legal reversible non-pawn move reaches a repetition draw (bounded by plies_from_null to never cross null moves)
    [[nodiscard]] bool has_upcoming_repetition(const Position& pos, int ply) const noexcept {
        const int max_dist = std::min<int>(static_cast<int>(pos.halfmove_clock()), static_cast<int>(pos.plies_from_null()));
        if (max_dist < 3 || pos.ep_square() != Square::None) return false;
        const size_t hsize = pos.history_size();
        if (hsize < 3 || hsize > Position::kMaxHistoryCapacity) return false;

        const int end = std::min<int>(max_dist, static_cast<int>(hsize));
        const uint64_t cur_key = pos.zobrist_key();
        const Color us = pos.side_to_move();
        const Bitboard occ = pos.occupancy();
        const bool has_castling = (pos.castling_rights() != CastlingRights::None);

        for (int i = 3; i <= end; i += 2) {
            const uint64_t past_key = pos.history_key_at(hsize - static_cast<size_t>(i));
            const uint64_t move_key = cur_key ^ past_key;
            size_t slot = h1(move_key);
            if (keys[slot] != move_key) {
                slot = h2(move_key);
                if (keys[slot] != move_key) continue;
            }

            const Move cm = moves[slot];
            const Square s1 = cm.from_sq();
            const Square s2 = cm.to_sq();
            if ((occ & attacks::between_bb(s1, s2)).any()) continue;

            const Piece p1 = pos.piece_on(s1);
            const Piece p2 = pos.piece_on(s2);
            Square from = Square::None;
            Square to   = Square::None;
            Piece moved = Piece::None;
            if (p1 != Piece::None && p2 == Piece::None && piece_color(p1) == us) {
                from = s1; to = s2; moved = p1;
            } else if (p2 != Piece::None && p1 == Piece::None && piece_color(p2) == us) {
                from = s2; to = s1; moved = p2;
            } else {
                continue;
            }

            if (has_castling && (piece_type(moved) == PieceType::King || piece_type(moved) == PieceType::Rook)) {
                continue;
            }

            if (i >= ply) {
                bool seen_before = false;
                for (int j = i + 2; j <= end; j += 2) {
                    if (pos.history_key_at(hsize - static_cast<size_t>(j)) == past_key) {
                        seen_before = true;
                        break;
                    }
                }
                if (!seen_before) continue;
            }

            if (is_legal(pos, Move(from, to, MoveFlag::Quiet))) {
                return true;
            }
        }
        return false;
    }
};

inline const CuckooTable kCuckooTable{};

// ============================================================================
// 7. O(1) Null-Move Scope Guard (NullMoveGuard)
//    Thin RAII wrapper around native Position::make_null_move / undo_null_move
// ============================================================================

class NullMoveGuard {
public:
    NullMoveGuard(Position& pos, StateInfo& st) noexcept : pos_(pos), st_(st) {
        pos_.make_null_move(st_);
        active_ = true;
    }

    [[nodiscard]] bool active() const noexcept { return active_; }

    void undo() noexcept {
        if (active_) {
            pos_.undo_null_move(st_);
            active_ = false;
        }
    }

private:
    Position&  pos_;
    StateInfo& st_;
    bool       active_ = false;
};

// ============================================================================
// 8. Core Searcher Engine (PVS + Quiescence + RFP + NMP + ProbCut + LMR + LMP + SE)
// ============================================================================

class Searcher {
public:
    explicit Searcher(size_t tt_size_mb = 16)
        : tt_(std::make_shared<TranspositionTable>(tt_size_mb)),
          evaluator_(std::make_unique<nnue::Evaluator>()),
          ctx_(std::make_unique<SearchContext>())
    {
        ctx_->heuristics.clear();
    }

    Searcher(size_t tt_size_mb, std::shared_ptr<nnue::Evaluator> shared_eval)
        : tt_(std::make_shared<TranspositionTable>(tt_size_mb)),
          evaluator_(std::move(shared_eval)),
          ctx_(std::make_unique<SearchContext>())
    {
        if (!evaluator_) {
            evaluator_ = std::make_unique<nnue::Evaluator>();
        }
        ctx_->heuristics.clear();
    }

    Searcher(std::shared_ptr<TranspositionTable> shared_tt, std::shared_ptr<nnue::Evaluator> shared_eval)
        : tt_(std::move(shared_tt)),
          evaluator_(std::move(shared_eval)),
          ctx_(std::make_unique<SearchContext>())
    {
        if (!tt_) {
            tt_ = std::make_shared<TranspositionTable>(16);
        }
        if (!evaluator_) {
            evaluator_ = std::make_unique<nnue::Evaluator>();
        }
        ctx_->heuristics.clear();
    }

    void resize_tt_mb(size_t mb, size_t num_threads = 1) { tt_->resize_mb(mb, num_threads); }
    void set_evaluator(std::shared_ptr<nnue::Evaluator> evaluator) noexcept {
        if (evaluator) evaluator_ = std::move(evaluator);
    }
    void clear_tt() noexcept { tt_->clear(); }
    void clear_heuristics() noexcept { ctx_->heuristics.clear(); }

    void notify_ponderhit(int64_t soft_ms, int64_t hard_ms, int64_t emergency_hard_ms = 0) noexcept {
        ctrl_->ponderhit_epoch_ms.store(SearchControl::now_ms(), std::memory_order_release);
        ctrl_->soft_time_ms.store(soft_ms, std::memory_order_release);
        ctrl_->hard_time_ms.store(hard_ms, std::memory_order_release);
        ctrl_->emergency_hard_ms.store(emergency_hard_ms > 0 ? emergency_hard_ms : hard_ms, std::memory_order_release);
        ctrl_->ponder.store(false, std::memory_order_release);
    }

    void request_stop() noexcept { local_stop_.store(true, std::memory_order_relaxed); }
    [[nodiscard]] bool is_stopped() const noexcept {
        if (local_stop_.load(std::memory_order_relaxed)) return true;
        if (ctrl_->uci_stop.load(std::memory_order_relaxed)) return true;
        if (!is_main_thread_ && ctrl_->helpers_stop.load(std::memory_order_relaxed)) return true;
        return false;
    }
    [[nodiscard]] bool is_pondering() const noexcept {
        return ctrl_->ponder.load(std::memory_order_acquire);
    }

    [[nodiscard]] const TranspositionTable& tt() const noexcept { return *tt_; }
    [[nodiscard]] TranspositionTable& tt() noexcept { return *tt_; }
    [[nodiscard]] std::shared_ptr<TranspositionTable> shared_tt() const noexcept { return tt_; }
    [[nodiscard]] const nnue::Evaluator& evaluator() const noexcept { return *evaluator_; }
    [[nodiscard]] nnue::Evaluator& evaluator() noexcept { return *evaluator_; }
    [[nodiscard]] const SearchStats& stats() const noexcept { return stats_; }

    // Advance TT generation and age history once per logical search (used by root-exclusion MultiPV)
    void begin_new_search() noexcept {
        tt_->new_search();
        ctx_->heuristics.age_history();
    }

    // ------------------------------------------------------------------------
    // Iterative Deepening + Aspiration Windows Entry Point
    // ------------------------------------------------------------------------
    SearchStats search_position(
        Position& pos,
        const SearchLimits& limits,
        const std::function<void(const SearchStats&)>& on_depth_finish = nullptr,
        bool is_main_thread = true,
        SearchControl* external_ctrl = nullptr) {
        is_main_thread_ = is_main_thread;
        local_stop_.store(false, std::memory_order_relaxed);
        limits_     = limits;
        start_time_ = std::chrono::steady_clock::now();

        if (external_ctrl != nullptr) {
            // Shared external control block: do not overwrite uci_stop/helpers_stop/ponder/start epoch to avoid lost stop/ponderhit races
            ctrl_ = external_ctrl;
        } else {
            ctrl_ = &local_ctrl_;
            local_ctrl_.uci_stop.store(false, std::memory_order_relaxed);
            local_ctrl_.helpers_stop.store(false, std::memory_order_relaxed);
            local_ctrl_.ponder.store(limits.is_ponder, std::memory_order_relaxed);
            local_ctrl_.search_start_ms.store(SearchControl::now_ms(), std::memory_order_relaxed);
            local_ctrl_.ponderhit_epoch_ms.store(0, std::memory_order_relaxed);
            local_ctrl_.soft_time_ms.store(limits.soft_time_ms, std::memory_order_relaxed);
            local_ctrl_.hard_time_ms.store(limits.hard_time_ms, std::memory_order_relaxed);
            local_ctrl_.emergency_hard_ms.store(
                limits.emergency_hard_ms > 0 ? limits.emergency_hard_ms : limits.hard_time_ms,
                std::memory_order_relaxed);
            local_ctrl_.in_root_fail_low.store(false, std::memory_order_relaxed);
        }
        if (is_main_thread) {
            ctrl_->in_root_fail_low.store(false, std::memory_order_relaxed);
        }

        root_color_ = pos.side_to_move(); // Record root side to move

        stats_ = SearchStats{};
        nmp_min_ply_ = 0;
        if (is_main_thread && limits_.new_search) {
            tt_->new_search();
            ctx_->heuristics.age_history();
        }

        // If a stop signal is already set before search starts, return immediately with a legal fallback move
        if (is_stopped()) {
            MoveList root_moves;
            generate_legal_moves(pos, root_moves);
            if (!root_moves.empty()) {
                stats_.best_move = root_moves[0];
                stats_.pv_line   = {root_moves[0]};
            }
            return stats_;
        }

        // Initialize the root NNUE accumulator stack
        ctx_->acc_idx[0] = 0;
        evaluator_->refresh_accumulator(pos, ctx_->acc_stack[0], &ctx_->finny_table);
        for (auto& node : ctx_->node_stack) {
            node = PlyNodeState{};
        }
        ctx_->root_move_nodes.fill(0ULL);

        int prev_score     = (limits_.initial_prev_score != kValueNone) ? limits_.initial_prev_score : 0;
        int avg_score      = limits_.initial_prev_score;
        Move best_root_mv  = Move::null();
        std::vector<Move> best_pv{};
        int move_stability = 0;
        double bestmove_changes = 0.0;

        const int max_d   = std::clamp(limits_.max_depth, 1, kMaxPly - 2);
        const int start_d = std::clamp(limits_.start_depth, 1, max_d);

        for (int depth = start_d; depth <= max_d; ++depth) {
            if (!is_main_thread && depth > 1 && ((depth + limits_.thread_id) % 3 == 0)) {
                continue;
            }
            root_depth_ = depth;
            ctx_->node_stack[0].double_extensions = 0;
            ctx_->node_stack[0].reduction = 0;
            ctx_->pv_length.fill(0);

            // Dynamic aspiration window: base delta 21 (scaled by score magnitude up to 65), searching full depth
            int delta = 21;
            int alpha = -kInfiniteScore;
            int beta = kInfiniteScore;

            // Enable aspiration windows starting at depth >= 4 when a valid previous score is available
            if (depth >= 4 && !is_mate_score(prev_score) && (depth > start_d || limits_.initial_prev_score != kValueNone)) {
                const int ref_avg = (avg_score == kValueNone) ? prev_score : avg_score;
                delta = std::clamp(21 + (ref_avg * ref_avg) / 14000, 21, 65);
                alpha = std::max(-kInfiniteScore, prev_score - delta);
                beta = std::min(kInfiniteScore, prev_score + delta);
            }

            int score = 0;
            int fail_count = 0;

            while (true) {
                score = pvs<true>(pos, depth, 0, alpha, beta, false);
                if (is_stopped()) break;

                // Full-width search already yields an exact bound; exit loop
                if (alpha <= -kInfiniteScore && beta >= kInfiniteScore) {
                    break;
                }

                if (score <= alpha) {
                    // Fail-low: unlock emergency hard time while resolving the tactical drop
                    if (is_main_thread && depth >= 4) {
                        ctrl_->in_root_fail_low.store(true, std::memory_order_release);
                    }
                    // Fail-low: pull beta toward the midpoint and widen alpha
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-kInfiniteScore, score - delta);
                    delta += delta / 2;
                    ++fail_count;
                }
                else if (score >= beta) {
                    // Fail-high: raise alpha conservatively and widen beta
                    alpha = std::max(beta - delta, alpha);
                    beta = std::min(kInfiniteScore, score + delta);
                    delta += delta / 2;
                    ++fail_count;
                }
                else {
                    // Score lies strictly within the aspiration window
                    break;
                }

                // Fall back to a full-width window after repeated fails or when delta > 500
                if (fail_count >= 4 || delta > 500) {
                    alpha = -kInfiniteScore;
                    beta = kInfiniteScore;
                    score = pvs<true>(pos, depth, 0, alpha, beta, false);
                    break;
                }
            }

            if (is_main_thread) {
                ctrl_->in_root_fail_low.store(false, std::memory_order_release);
            }

            if (is_stopped()) {
                break;
            }

            const int last_score = prev_score;
            prev_score = score;
            if (!is_mate_score(score)) {
                avg_score = (avg_score == kValueNone) ? score : (avg_score * 3 + score * 5) / 8;
            }
            if (ctx_->pv_length[0] > 0 && !ctx_->pv_table[0][0].is_none()) {
                const Move new_best = ctx_->pv_table[0][0];
                bestmove_changes *= 0.50;
                if (new_best == best_root_mv) {
                    ++move_stability;
                } else {
                    if (depth > start_d && !best_root_mv.is_none()) {
                        const bool trivial_swap =
                            (std::abs(score) >= 400 || std::abs(score) <= 15) &&
                            std::abs(score - last_score) <= 12;
                        bestmove_changes += trivial_swap ? 0.25 : 1.0;
                    }
                    move_stability = 0;
                }
                best_root_mv = new_best;
                best_pv.assign(
                    ctx_->pv_table[0].begin(),
                    ctx_->pv_table[0].begin() + static_cast<ptrdiff_t>(ctx_->pv_length[0]));
            }

            const int64_t report_elapsed_ms = std::max<int64_t>(
                0, SearchControl::now_ms() - ctrl_->search_start_ms.load(std::memory_order_relaxed));

            stats_.depth      = depth;
            stats_.best_score = prev_score;
            stats_.best_move  = best_root_mv;
            stats_.pv_line    = best_pv;
            stats_.time_ms    = report_elapsed_ms;
            stats_.nps        = (report_elapsed_ms > 0)
                ? (stats_.nodes * 1000ULL) / static_cast<uint64_t>(report_elapsed_ms)
                : stats_.nodes;
            if (on_depth_finish) {
                on_depth_finish(stats_);
            }

            // Early exit once a forced mate has been searched to at least its mate distance in plies
            if (prev_score >= kMateThreshold) {
                const int mate_plies = kMateScore - prev_score;
                if (depth >= mate_plies) {
                    break;
                }
            }

            // Adaptive soft time management (main thread only, when soft_time_ms > 0 and not pondering; check ponder with acquire before sampling clock)
            if (is_main_thread && limits_.soft_time_ms > 0 && !is_pondering()) {
                const int64_t cur_soft_ms = ctrl_->soft_time_ms.load(std::memory_order_relaxed);
                const int64_t cur_hard_ms = ctrl_->hard_time_ms.load(std::memory_order_relaxed);
                if (cur_soft_ms > 0) {
                    const int64_t now_ms = SearchControl::now_ms();
                    const int64_t total_elapsed_ms = std::max<int64_t>(
                        0, now_ms - ctrl_->search_start_ms.load(std::memory_order_relaxed));
                    const int64_t ph_epoch = ctrl_->ponderhit_epoch_ms.load(std::memory_order_relaxed);
                    const int64_t own_clock_ms = (ph_epoch > 0)
                        ? std::max<int64_t>(0, now_ms - ph_epoch)
                        : total_elapsed_ms;

                    int64_t target_soft = cur_soft_ms;
                    const bool low_time_budget = (cur_soft_ms < 1500);

                    // 1. Multi-factor continuous scaling (enabled at depth >= 8 to preserve tactical horizon)
                    if (depth >= 8 && !is_mate_score(prev_score)) {
                        // (a) NodeTM: shorten when nodes concentrate on best move, extend on contention
                        double node_scale = 1.0;
                        if (!best_root_mv.is_none() && stats_.nodes > 0) {
                            const size_t best_idx = (static_cast<size_t>(sq_index(best_root_mv.from_sq())) << 6U) |
                                static_cast<size_t>(sq_index(best_root_mv.to_sq()));
                            const double best_frac = static_cast<double>(ctx_->root_move_nodes[best_idx]) /
                                static_cast<double>(stats_.nodes);
                            node_scale = std::clamp(1.50 - 0.85 * best_frac, 0.65, 1.45);
                        }

                        // (b) Smooth best-move instability & progressive stability decay (baseline 1.00 when stable)
                        const double instability_scale = std::clamp(1.00 + 0.50 * bestmove_changes, 1.00, 1.85);
                        const double stability_decay = (move_stability >= 5)
                            ? std::clamp(1.0 - 0.035 * static_cast<double>(move_stability - 4), 0.78, 1.0)
                            : 1.0;

                        // (c) Continuous falling_eval (combines iteration drop and cross-move drop, damped in decisive/drawn evals)
                        const double iter_drop = (depth >= 2) ? static_cast<double>(last_score - score) : 0.0;
                        const double prev_drop = (limits_.prev_search_score != kValueNone && !is_mate_score(limits_.prev_search_score))
                            ? static_cast<double>(limits_.prev_search_score - score)
                            : 0.0;
                        const double raw_drop = 0.70 * iter_drop + 0.30 * prev_drop;
                        const int abs_score = std::abs(score);
                        const double eval_damp = (abs_score >= 400) ? 0.35 : ((abs_score >= 250) ? 0.65 : 1.0);
                        const double falling_scale = std::clamp(1.0 + (raw_drop * eval_damp) / 140.0, 0.90, 1.55);

                        const double max_scale = low_time_budget ? 1.75 : 2.50;
                        const double total_scale = std::clamp(
                            node_scale * instability_scale * stability_decay * falling_scale,
                            0.55, max_scale);
                        target_soft = static_cast<int64_t>(static_cast<double>(cur_soft_ms) * total_scale);
                    }

                    // Hard-time safety margin: stop before own clock exceeds hard_time - 25 ms
                    if (cur_hard_ms > 0) {
                        const int64_t safe_ceiling = std::max<int64_t>(10, cur_hard_ms - 25);
                        if (own_clock_ms >= safe_ceiling) {
                            break;
                        }
                        if (ph_epoch == 0) {
                            target_soft = std::min(target_soft, safe_ceiling);
                        }
                    }

                    // 2. Soft-time cutoff (uses total_elapsed_ms including ponder time; no extra 0.65 double-discount)
                    if (total_elapsed_ms >= target_soft) {
                        break;
                    }
                }
            }
        }

        // Fallback: if depth 1 produced no best move under tight limits, select the first legal move
        if (stats_.best_move.is_none()) {
            MoveList root_moves;
            generate_legal_moves(pos, root_moves);
            if (!root_moves.empty()) {
                stats_.best_move = root_moves[0];
                stats_.pv_line   = {root_moves[0]};
            }
        }

        const auto end_t = std::chrono::steady_clock::now();
        stats_.time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_t - start_time_).count();
        stats_.nps     = (stats_.time_ms > 0)
            ? (stats_.nodes * 1000ULL) / static_cast<uint64_t>(stats_.time_ms)
            : stats_.nodes;
        return stats_;
    }

private:
    struct PlyNodeState {
        int                 static_eval = kValueNone;
        int                 double_extensions = 0;
        int                 reduction = 0;
        Move                current_move = Move::null();
        Piece               moved_piece = Piece::None;
        Move                excluded_move = Move::null();
        nnue::DirtyFeatures dirty{};
    };

    struct SearchContext {
        SearchHeuristics                                heuristics{};
        std::array<nnue::Accumulator, kMaxPly + 2>      acc_stack{};
        std::array<int, kMaxPly + 2>                    acc_idx{};
        nnue::FinnyTable                                finny_table{};
        std::array<PlyNodeState, kMaxPly + 2>      node_stack{};
        std::array<std::array<Move, kMaxPly>, kMaxPly>  pv_table{};
        std::array<size_t, kMaxPly>                     pv_length{};
        std::array<uint64_t, 4096>                      root_move_nodes{};
    };

    void ensure_accumulator(const Position& pos, int ply) const noexcept {
        const int target_slot = ctx_->acc_idx[static_cast<size_t>(ply)];
        auto& target = ctx_->acc_stack[static_cast<size_t>(target_slot)];
        if (!target.computed_white) {
            int anc = ply;
            bool need_refresh = false;
            while (anc > 0 && !ctx_->acc_stack[static_cast<size_t>(ctx_->acc_idx[static_cast<size_t>(anc)])].computed_white) {
                --anc;
                if (ctx_->acc_idx[static_cast<size_t>(anc + 1)] == ctx_->acc_idx[static_cast<size_t>(anc)]) {
                    continue; // Null move: shares accumulator slot with parent
                }
                const auto& df = ctx_->node_stack[static_cast<size_t>(anc)].dirty;
                if (df.white_king_moved) {
                    if (df.num_removed == 0 || df.num_added == 0 ||
                        nnue::king_bucket_changed(Color::White, df.removed[0].sq, df.added[0].sq))
                    {
                        need_refresh = true;
                        break;
                    }
                }
            }
            const int anc_slot = ctx_->acc_idx[static_cast<size_t>(anc)];
            if (!need_refresh && ctx_->acc_stack[static_cast<size_t>(anc_slot)].computed_white && (target_slot - anc_slot) <= 8) {
                for (int k = anc; k < ply; ++k) {
                    const int src_slot = ctx_->acc_idx[static_cast<size_t>(k)];
                    const int dst_slot = ctx_->acc_idx[static_cast<size_t>(k + 1)];
                    if (dst_slot == src_slot) continue; // Null move: zero-copy reuse
                    const auto& src = ctx_->acc_stack[static_cast<size_t>(src_slot)];
                    auto& dst = ctx_->acc_stack[static_cast<size_t>(dst_slot)];
                    const auto& df = ctx_->node_stack[static_cast<size_t>(k)].dirty;
                    dst.white_king_sq  = df.white_king_moved ? df.added[0].sq : src.white_king_sq;
                    dst.white_bucket   = src.white_bucket;
                    dst.computed_white = true;
                    evaluator_->apply_delta_perspective(
                        Color::White, src.white_king_sq, src.white_bucket,
                        df, src.white, dst.white);
                }
            }
            else {
                need_refresh = true;
            }
            if (need_refresh) {
                evaluator_->refresh_perspective(pos, Color::White, target, &ctx_->finny_table);
            }
        }
        if (!target.computed_black) {
            int anc = ply;
            bool need_refresh = false;
            while (anc > 0 && !ctx_->acc_stack[static_cast<size_t>(ctx_->acc_idx[static_cast<size_t>(anc)])].computed_black) {
                --anc;
                if (ctx_->acc_idx[static_cast<size_t>(anc + 1)] == ctx_->acc_idx[static_cast<size_t>(anc)]) {
                    continue; // Null move: shares accumulator slot with parent
                }
                const auto& df = ctx_->node_stack[static_cast<size_t>(anc)].dirty;
                if (df.black_king_moved) {
                    if (df.num_removed == 0 || df.num_added == 0 ||
                        nnue::king_bucket_changed(Color::Black, df.removed[0].sq, df.added[0].sq))
                    {
                        need_refresh = true;
                        break;
                    }
                }
            }
            const int anc_slot = ctx_->acc_idx[static_cast<size_t>(anc)];
            if (!need_refresh && ctx_->acc_stack[static_cast<size_t>(anc_slot)].computed_black && (target_slot - anc_slot) <= 8) {
                for (int k = anc; k < ply; ++k) {
                    const int src_slot = ctx_->acc_idx[static_cast<size_t>(k)];
                    const int dst_slot = ctx_->acc_idx[static_cast<size_t>(k + 1)];
                    if (dst_slot == src_slot) continue; // Null move: zero-copy reuse
                    const auto& src = ctx_->acc_stack[static_cast<size_t>(src_slot)];
                    auto& dst = ctx_->acc_stack[static_cast<size_t>(dst_slot)];
                    const auto& df = ctx_->node_stack[static_cast<size_t>(k)].dirty;
                    dst.black_king_sq  = df.black_king_moved ? df.added[0].sq : src.black_king_sq;
                    dst.black_bucket   = src.black_bucket;
                    dst.computed_black = true;
                    evaluator_->apply_delta_perspective(
                        Color::Black, src.black_king_sq, src.black_bucket,
                        df, src.black, dst.black);
                }
            }
            else {
                need_refresh = true;
            }
            if (need_refresh) {
                evaluator_->refresh_perspective(pos, Color::Black, target, &ctx_->finny_table);
            }
        }
    }

    std::shared_ptr<TranspositionTable> tt_;
    std::shared_ptr<nnue::Evaluator>    evaluator_;
    std::unique_ptr<SearchContext>      ctx_;
    SearchLimits                        limits_{};
    SearchStats                         stats_{};
    SearchControl                       local_ctrl_{};
    SearchControl*                      ctrl_ = &local_ctrl_;
    bool                                is_main_thread_ = true;
    std::atomic<bool>                   local_stop_{false};
    std::chrono::steady_clock::time_point start_time_{};
    Color root_color_ = Color::White;
    int   root_depth_ = 1;
    int   nmp_min_ply_ = 0; // Minimum ply allowed for NMP during high-depth verification search

    // Smooth 50-move-rule evaluation damping (shuffling damping); does not modify raw_eval stored in TT.
    // Preserves gentle damping for hmc <= 20 (90%..100%) and ramps linearly to 0% at hmc == 100.
    [[nodiscard]] static constexpr int apply_rule50_damping(int eval, int halfmove_clock) noexcept {
        if (eval == kValueNone || is_mate_score(eval)) return eval;
        const int hmc = std::clamp(halfmove_clock, 0, 100);
        if (hmc <= 20) {
            return (eval * (200 - hmc)) / 200;
        }
        return (eval * (100 - hmc) * 9) / 800;
    }

    // Compute draw score for the side to move (converts UCI cp contempt to kEvalScale=220 internal units ~155 = 100 cp, preserving negamax sign)
    [[nodiscard]] int draw_score(const Position& pos, int ply) const noexcept {
        (void)ply;
        if (limits_.contempt == 0) return kDrawScore;
        const int draw_bias = (limits_.contempt * 155) / 100;
        const bool is_root_side = (pos.side_to_move() == root_color_);
        return is_root_side ? -draw_bias : draw_bias;
    }

    // Anti-trade style bias: with positive contempt, penalizes piece/queen trades in balanced positions and tapers to 0 beyond ~2.0 pawns.
    // Calibrated to the 208 = 100 cp scale; clamped amplitude over the 300-unit taper preserves strict monotonicity.
    [[nodiscard]] int compute_style_bias(const Position& pos, int eval) const noexcept {
        if (limits_.contempt == 0 || limits_.anti_trade <= 0 || is_mate_score(eval)) return 0;

        const int eff_style = std::clamp((limits_.contempt * limits_.anti_trade) / 100, -200, 200);
        if (eff_style == 0) return 0;

        const bool is_root_side = (pos.side_to_move() == root_color_);
        const int our_eval = is_root_side ? eval : -eval;

        // Guard band: full strength for |our_eval| <= 120 (~0.58 pawns), linear taper across 120..420 (~0.58..2.02 pawns), zero at >= 420
        const int abs_eval = std::abs(our_eval);
        if (abs_eval >= 420) return 0;
        const int guard = (abs_eval <= 120) ? 100 : ((420 - abs_eval) * 100) / 300;

        // Non-pawn material complexity (queen weight = 3, rook/bishop/knight weight = 1; centered around 8)
        const int minors_rooks =
            (pos.pieces(Color::White, PieceType::Knight) | pos.pieces(Color::Black, PieceType::Knight) |
                pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop) |
                pos.pieces(Color::White, PieceType::Rook) | pos.pieces(Color::Black, PieceType::Rook)).popcount();
        const int queens =
            (pos.pieces(Color::White, PieceType::Queen) | pos.pieces(Color::Black, PieceType::Queen)).popcount();
        const int centered = (minors_rooks + 3 * queens) - 8;

        // Calibration (208 = 100 cp): at Contempt=24, AntiTrade=100 under full guard, trading a pair of queens costs ~18 cp and minors/rooks ~6 cp.
        // Clamped to [-220, 220] (slope |dbias/deval| <= 220/300 = 0.73 < 1) to preserve monotonicity for all valid settings.
        const int bias_for_us = std::clamp((eff_style * centered * guard) / 385, -220, 220);
        return is_root_side ? bias_for_us : -bias_for_us;
    }

    [[nodiscard]] int apply_style_bias(const Position& pos, int eval) const noexcept {
        const int bias = compute_style_bias(pos, eval);
        if (bias == 0) return eval;
        return std::clamp(eval + bias, -kMateThreshold + 1, kMateThreshold - 1);
    }

    // Check max_nodes on every call and hard_time_ms every 1024/2048 nodes
    void check_time_and_limits() noexcept {
        if (limits_.max_nodes > 0 && stats_.nodes >= limits_.max_nodes) {
            local_stop_.store(true, std::memory_order_relaxed);
            return;
        }
        if ((stats_.nodes & 1023ULL) != 0ULL) return;
        // Acquire-load ponder state first so ponderhit_epoch_ms / hard_time_ms written on ponderhit are visible
        if (is_pondering()) return;

        const bool fail_low = ctrl_->in_root_fail_low.load(std::memory_order_acquire);
        int64_t hard_ms = ctrl_->hard_time_ms.load(std::memory_order_relaxed);
        if (fail_low) {
            const int64_t emg_ms = ctrl_->emergency_hard_ms.load(std::memory_order_relaxed);
            if (emg_ms > hard_ms) {
                hard_ms = emg_ms;
            }
        }
        if (hard_ms <= 0) return;
        if (hard_ms >= 1500 && (stats_.nodes & 2047ULL) != 0ULL) return;

        const int64_t ph_epoch = ctrl_->ponderhit_epoch_ms.load(std::memory_order_relaxed);
        const int64_t base_epoch = (ph_epoch > 0)
            ? ph_epoch
            : ctrl_->search_start_ms.load(std::memory_order_relaxed);
        const int64_t elapsed = SearchControl::now_ms() - base_epoch;
        if (elapsed >= hard_ms) {
            local_stop_.store(true, std::memory_order_relaxed);
        }
    }

    void update_pv(int ply, Move m) noexcept {
        const auto p = static_cast<size_t>(ply);
        if (p + 1 >= kMaxPly) return;
        ctx_->pv_table[p][p] = m;
        const size_t child_end = std::min<size_t>(kMaxPly, ctx_->pv_length[p + 1]);
        for (size_t next = p + 1; next < child_end; ++next) {
            ctx_->pv_table[p][next] = ctx_->pv_table[p + 1][next];
        }
        ctx_->pv_length[p] = std::max(p + 1, child_end);
    }

    // ------------------------------------------------------------------------
    // Quiescence Search: Stand-Pat Cutoff & Captures/Promotions to Resolve Horizon
    // ------------------------------------------------------------------------
    [[nodiscard]] static bool may_give_check(const Position& pos, Move m) noexcept {
        if (m.is_promotion() || m.is_en_passant() || m.is_castling()) return true;
        const Color us = pos.side_to_move();
        const Bitboard enemy_k_bb = pos.pieces(~us, PieceType::King);
        if (enemy_k_bb.empty()) return false;
        const Square ksq = enemy_k_bb.lsb();
        const Square from = m.from_sq();
        const Square to   = m.to_sq();
        const PieceType pt = piece_type(pos.piece_on(from));
        switch (pt) {
            case PieceType::Pawn:
                if (attacks::pawn_attacks(us, to).test(ksq)) return true;
                break;
            case PieceType::Knight:
                if (attacks::knight_attacks(to).test(ksq)) return true;
                break;
            case PieceType::Bishop:
                if (attacks::line_bb(ksq, to).any() &&
                    attacks::bishop_attacks(to, pos.occupancy() ^ Bitboard::from_square(from)).test(ksq)) return true;
                break;
            case PieceType::Rook:
                if (attacks::line_bb(ksq, to).any() &&
                    attacks::rook_attacks(to, pos.occupancy() ^ Bitboard::from_square(from)).test(ksq)) return true;
                break;
            case PieceType::Queen:
                if (attacks::line_bb(ksq, to).any() &&
                    attacks::queen_attacks(to, pos.occupancy() ^ Bitboard::from_square(from)).test(ksq)) return true;
                break;
            case PieceType::King:
                break;
            default:
                break;
        }
        // A discovered check is only possible if from is aligned with the enemy king (rank/file/diagonal); O(1) lookup avoids sliding attack calls
        return attacks::line_bb(ksq, from).any();
    }

    template <bool IsPV>
    [[nodiscard]] int quiescence(Position& pos, int ply, int alpha, int beta, int qs_depth = 0, int known_in_check = -1) {
        if (ply > stats_.seldepth) {
            stats_.seldepth = ply;
        }

        check_time_and_limits();
        if (is_stopped()) return 0;

        // 50-move rule, repetition draw, and Cuckoo 1-ply upcoming-repetition detection
        if (ply > 0) {
            const int draw_val = draw_score(pos, ply);
            if (pos.halfmove_clock() >= 100 || pos.is_repetition_draw(ply)) {
                return draw_val;
            }
            if (alpha < draw_val && pos.halfmove_clock() >= 3 && pos.plies_from_null() >= 3 && kCuckooTable.has_upcoming_repetition(pos, ply)) {
                alpha = draw_val;
                if (alpha >= beta) {
                    return alpha;
                }
            }
        }

        if (ply >= kMaxPly - 1) {
            ensure_accumulator(pos, ply);
            return apply_style_bias(pos, evaluator_->evaluate(pos, ctx_->acc_stack[static_cast<size_t>(ctx_->acc_idx[static_cast<size_t>(ply)])]));
        }

        const bool is_in_check = (known_in_check >= 0) ? (known_in_check != 0) : in_check(pos);

        // 1. Transposition table probe
        TTEntry tte{};
        bool tt_hit = false;
        Move tt_move = Move::null();
        int  tt_score = kValueNone;
        const bool allow_tt_cutoff = (pos.halfmove_clock() < 90);
        if (tt_->probe(pos.zobrist_key(), tte)) {
            tt_hit = true;
            ++stats_.tt_hits;
            tt_move = tte.move();
            tt_score = score_from_tt(tte.score, ply);
            // Non-PV nodes use standard TT cutoffs; PV nodes only cut off on deeper PVS entries (depth > 0), skipping qsearch entries (depth <= 0).
            // Disable TT cutoffs at halfmove_clock >= 90 to avoid stale low-hmc scores masking an impending 50-move draw.
            if (allow_tt_cutoff && (!IsPV || tte.depth > 0) &&
                (tte.bound() == TTBound::Exact ||
                 (tte.bound() == TTBound::LowerBound && tt_score >= beta) ||
                 (tte.bound() == TTBound::UpperBound && tt_score <= alpha)))
            {
                return tt_score;
            }
        }

        // 2. Stand-pat static evaluation cutoff (only when not in check)
        int raw_stand_pat = kValueNone;
        int stand_pat = -kInfiniteScore;
        int best_score = -kInfiniteScore;
        if (!is_in_check) {
            if (tt_hit && tte.static_eval != kValueNone) {
                raw_stand_pat = static_cast<int>(tte.static_eval);
            }
            else {
                ensure_accumulator(pos, ply);
                raw_stand_pat = evaluator_->evaluate(pos, ctx_->acc_stack[static_cast<size_t>(ctx_->acc_idx[static_cast<size_t>(ply)])]);
            }
            const int q_corr = ctx_->heuristics.get_correction(
                pos.side_to_move(),
                compute_pawn_key(pos),
                compute_non_pawn_key(pos, Color::White),
                compute_non_pawn_key(pos, Color::Black));
            const int damped_stand_pat = apply_rule50_damping(raw_stand_pat, pos.halfmove_clock());
            stand_pat = apply_style_bias(
                pos,
                std::clamp(damped_stand_pat + q_corr, -kMateThreshold + 1, kMateThreshold - 1));
            best_score = stand_pat;

            // Refine stand-pat baseline with TT score (PV nodes only trust deeper depth > 0 PVS entries; disabled at hmc >= 90)
            if (allow_tt_cutoff && (!IsPV || tte.depth > 0) && tt_hit && !is_mate_score(tt_score) &&
                (tte.bound() == TTBound::Exact ||
                 (tte.bound() == TTBound::LowerBound && tt_score > best_score) ||
                 (tte.bound() == TTBound::UpperBound && tt_score < best_score)))
            {
                best_score = tt_score;
            }

            if (best_score >= beta) {
                if (!tt_hit) {
                    tt_->store(pos.zobrist_key(), Move::null(), best_score, raw_stand_pat, 0, TTBound::LowerBound, ply);
                }
                return best_score;
            }
            if (best_score > alpha) {
                alpha = best_score;
            }
        }

        // 3. Pick captures and promotions (or all legal evasions when in check)
        const Piece  prev_piece = (ply > 0) ? ctx_->node_stack[static_cast<size_t>(ply - 1)].moved_piece : Piece::None;
        const Square prev_to    = (ply > 0 && !ctx_->node_stack[static_cast<size_t>(ply - 1)].current_move.is_none())
            ? ctx_->node_stack[static_cast<size_t>(ply - 1)].current_move.to_sq()
            : Square::None;

        const bool allow_evasions = is_in_check;
        MovePicker picker(pos, tt_move, ply, ctx_->heuristics, prev_piece, prev_to, !allow_evasions);
        bool pinned_computed = is_in_check;
        Bitboard pinned(0ULL);
        auto get_pinned = [&]() noexcept -> Bitboard {
            if (!pinned_computed) {
                pinned = compute_pinned(pos, pos.side_to_move());
                pinned_computed = true;
            }
            return pinned;
        };

        Move best_move = Move::null();
        int legal_moves = 0;

        while (true) {
            PickerStage stage = PickerStage::Done;
            const Move m = picker.next_move(&stage);
            if (m.is_none()) break;

            // Quiescence delta/futility and SEE pruning (aligned with kEvalScale = 220; exempts recaptures to prev_to)
            if (!is_in_check && !m.is_promotion()) {
                const int futility_base = stand_pat + 389;
                const bool is_recapture = (prev_to != Square::None && m.to_sq() == prev_to);
                if (stage != PickerStage::TTMove) {
                    const int gain = m.is_en_passant()
                        ? piece_value(PieceType::Pawn)
                        : piece_value(pos.piece_on(m.to_sq()));
                    if (stand_pat + gain + 489 < alpha) {
                        continue;
                    }
                    if (!is_recapture && futility_base <= alpha && !see_ge(pos, m, 1)) {
                        continue;
                    }
                }

                if (!IsPV && !is_recapture && legal_moves >= 2 && best_score > -kMateThreshold) {
                    const int see_need = std::max(0, alpha - futility_base);
                    if (!see_ge(pos, m, see_need)) {
                        continue;
                    }
                }

                // GoodCaptures already verified see_ge(pos, m, 0) during partitioning; verify other stages such as TTMove
                if (stage != PickerStage::GoodCaptures && !see_ge(pos, m, 0)) {
                    continue;
                }
            }

            const Bitboard pin_bb = (is_in_check || piece_type(pos.piece_on(m.from_sq())) == PieceType::King || m.is_en_passant())
                ? Bitboard(0ULL)
                : get_pinned();
            if (!is_legal(pos, m, pin_bb, is_in_check)) continue;
            ++legal_moves;

            // Prefetch the child position's TT cluster into L1 cache
            tt_->prefetch(approximate_key_after(pos, m));

            ++stats_.nodes;
            ++stats_.qnodes;

            // Lazy NNUE: mark child_acc.computed_white/black = false and record dirty features for deferred update
            const Color us    = pos.side_to_move();
            const Piece moved = pos.piece_on(m.from_sq());
            const bool cand_check = may_give_check(pos, m);
            StateInfo st{};
            pos.make_move(m, st);

            const int next_slot = ctx_->acc_idx[static_cast<size_t>(ply)] + 1;
            ctx_->acc_idx[static_cast<size_t>(ply + 1)] = next_slot;
            auto& child_acc = ctx_->acc_stack[static_cast<size_t>(next_slot)];
            child_acc.computed_white = false;
            child_acc.computed_black = false;
            nnue::extract_dirty_features_into(ctx_->node_stack[static_cast<size_t>(ply)].dirty, pos, us, moved, m, st);

            ctx_->node_stack[static_cast<size_t>(ply)].current_move = m;
            ctx_->node_stack[static_cast<size_t>(ply)].moved_piece  = moved;

            const int child_in_check = cand_check ? (in_check(pos) ? 1 : 0) : 0;
            const int score = (IsPV && legal_moves == 1)
                ? -quiescence<true>(pos, ply + 1, -beta, -alpha, qs_depth + 1, child_in_check)
                : -quiescence<false>(pos, ply + 1, -beta, -alpha, qs_depth + 1, child_in_check);
            pos.undo_move(m, st);

            if (is_stopped()) return 0;

            if (score > best_score) {
                best_score = score;
                best_move  = m;
                if (score > alpha) {
                    alpha = score;
                    if (score >= beta) {
                        tt_->store(pos.zobrist_key(), best_move, best_score, raw_stand_pat, 0, TTBound::LowerBound, ply);
                        return best_score;
                    }
                }
            }
        }

        // In check with no legal evasions indicates checkmate
        if (is_in_check && legal_moves == 0) {
            return -kMateScore + ply;
        }

        const TTBound q_bound = (best_score >= beta) ? TTBound::LowerBound : TTBound::UpperBound;
        tt_->store(pos.zobrist_key(), best_move, best_score, raw_stand_pat, 0, q_bound, ply);
        return best_score;
    }

    // ------------------------------------------------------------------------
    // Alpha-Beta / PVS Main Search Core (Razoring, RFP, NMP, ProbCut, SE, LMP, LMR)
    // ------------------------------------------------------------------------
    template <bool IsPV>
    [[nodiscard]] int pvs(Position& pos, int depth, int ply, int alpha, int beta, bool cut_node, int known_in_check = -1) {
        const auto ply_idx = static_cast<size_t>(ply);
        ctx_->pv_length[ply_idx] = ply_idx;

        if (ply > stats_.seldepth) {
            stats_.seldepth = ply;
        }

        const bool is_root = (ply == 0);
        const Move excluded_move = ctx_->node_stack[ply_idx].excluded_move;

        // 1. Enter quiescence search at leaf nodes (depth <= 0)
        if (depth <= 0) {
            return quiescence<IsPV>(pos, ply, alpha, beta, 0, known_in_check);
        }

        check_time_and_limits();
        if (is_stopped()) return 0;

        if (!is_root) {
            // 50-move rule, repetition draw detection, and Cuckoo 1-ply upcoming-repetition check
            const int draw_val = draw_score(pos, ply);
            if (pos.halfmove_clock() >= 100 || pos.is_repetition_draw(ply)) {
                return draw_val;
            }
            if (alpha < draw_val && pos.halfmove_clock() >= 3 && pos.plies_from_null() >= 3 && kCuckooTable.has_upcoming_repetition(pos, ply)) {
                alpha = draw_val;
                if (alpha >= beta) {
                    return alpha;
                }
            }

            // Mate distance pruning
            alpha = std::max(alpha, -kMateScore + ply);
            beta  = std::min(beta,   kMateScore - ply - 1);
            if (alpha >= beta) {
                return alpha;
            }
        }

        if (ply >= kMaxPly - 1) {
            ensure_accumulator(pos, ply);
            return apply_style_bias(pos, evaluator_->evaluate(pos, ctx_->acc_stack[static_cast<size_t>(ctx_->acc_idx[ply_idx])]));
        }

        // Clear child-ply killers to avoid stale killers from sibling branches
        if (excluded_move.is_none() && ply + 1 < kMaxPly) {
            ctx_->heuristics.killers[ply_idx + 1] = { Move::null(), Move::null() };
        }

        const bool is_in_check = (known_in_check >= 0) ? (known_in_check != 0) : in_check(pos);

        // 2. Transposition table probe
        TTEntry tte{};
        bool tt_hit  = false;
        Move tt_move = Move::null();
        int  tt_score = kValueNone;
        const bool allow_tt_cutoff = (pos.halfmove_clock() < 90);

        if (excluded_move.is_none() && tt_->probe(pos.zobrist_key(), tte)) {
            tt_hit = true;
            ++stats_.tt_hits;
            tt_move = tte.move();
            tt_score = score_from_tt(tte.score, ply);

            // Direct TT cutoff on non-PV nodes when stored depth is sufficient (disabled at hmc >= 90 to prevent 50-move blindness)
            if (!IsPV && allow_tt_cutoff && tte.depth >= depth) {
                if (tte.bound() == TTBound::Exact ||
                    (tte.bound() == TTBound::LowerBound && tt_score >= beta) ||
                    (tte.bound() == TTBound::UpperBound && tt_score <= alpha))
                {
                    return tt_score;
                }
            }
        }

        const bool tt_pv = IsPV || (tt_hit && tte.is_pv());

        // 2.5 Syzygy WDL tablebase probe
        const int tb_limit = std::min<int>(limits_.syzygy_probe_limit, static_cast<int>(TB_LARGEST));
        const int piece_count = pos.occupancy().popcount();
        if (!is_root &&
            excluded_move.is_none() &&
            tb_limit > 0 &&
            pos.castling_rights() == CastlingRights::None &&
            pos.halfmove_clock() == 0 &&
            piece_count <= tb_limit &&
            (depth >= limits_.syzygy_probe_depth || piece_count < tb_limit))
        {
            const unsigned ep_sq = (pos.ep_square() != Square::None) ? static_cast<unsigned>(sq_index(pos.ep_square())) : 0U;
            const unsigned tb_res = tb_probe_wdl(
                pos.pieces(Color::White).raw(),
                pos.pieces(Color::Black).raw(),
                (pos.pieces(Color::White, PieceType::King) | pos.pieces(Color::Black, PieceType::King)).raw(),
                (pos.pieces(Color::White, PieceType::Queen) | pos.pieces(Color::Black, PieceType::Queen)).raw(),
                (pos.pieces(Color::White, PieceType::Rook) | pos.pieces(Color::Black, PieceType::Rook)).raw(),
                (pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop)).raw(),
                (pos.pieces(Color::White, PieceType::Knight) | pos.pieces(Color::Black, PieceType::Knight)).raw(),
                (pos.pieces(Color::White, PieceType::Pawn) | pos.pieces(Color::Black, PieceType::Pawn)).raw(),
                0U,
                0U,
                ep_sq,
                pos.side_to_move() == Color::White);

            if (tb_res != TB_RESULT_FAILED) {
                ++stats_.tbhits;
                int tb_score = 0;
                TTBound tb_bound = TTBound::Exact;
                if (tb_res == TB_WIN) {
                    tb_score = kTbWinScore - ply;
                    tb_bound = TTBound::LowerBound;
                }
                else if (tb_res == TB_LOSS) {
                    tb_score = -kTbWinScore + ply;
                    tb_bound = TTBound::UpperBound;
                }
                else if (tb_res == TB_CURSED_WIN || tb_res == TB_BLESSED_LOSS) {
                    tb_score = limits_.syzygy_50_move_rule
                        ? draw_score(pos, ply)
                        : (tb_res == TB_CURSED_WIN ? (kTbWinScore - ply) : (-kTbWinScore + ply));
                    tb_bound = TTBound::Exact;
                }
                else {
                    tb_score = draw_score(pos, ply);
                    tb_bound = TTBound::Exact;
                }

                if (tb_bound == TTBound::Exact ||
                    (tb_bound == TTBound::LowerBound && tb_score >= beta) ||
                    (tb_bound == TTBound::UpperBound && tb_score <= alpha))
                {
                    tt_->store(pos.zobrist_key(), Move::null(), tb_score, kValueNone, std::min(kMaxPly - 1, depth + 6), tb_bound, ply);
                    return tb_score;
                }
            }
        }

        // 3. Static evaluation & improving trend (raw_eval: raw NNUE, static_eval: corrected/damped/styled, eval: TT-refined)
        int raw_eval = kValueNone;
        int static_eval = kValueNone;
        int eval = kValueNone;
        if (!is_in_check) {
            if (tt_hit && tte.static_eval != kValueNone) {
                raw_eval = tte.static_eval;
            }
            else {
                ensure_accumulator(pos, ply);
                raw_eval = evaluator_->evaluate(pos, ctx_->acc_stack[static_cast<size_t>(ctx_->acc_idx[ply_idx])]);
            }
            // Multi-source correction history: adjust static_eval using pawn and white/black non-pawn keys without modifying raw_eval
            const int corr = ctx_->heuristics.get_correction(
                pos.side_to_move(),
                compute_pawn_key(pos),
                compute_non_pawn_key(pos, Color::White),
                compute_non_pawn_key(pos, Color::Black));
            const int damped_eval = apply_rule50_damping(raw_eval, pos.halfmove_clock());
            const int obj_static_eval = std::clamp(damped_eval + corr, -kMateThreshold + 1, kMateThreshold - 1);
            // Apply style bias consistently with quiescence so pruning, improving, and CorrHist share one scale while raw_eval remains objective in TT
            static_eval = apply_style_bias(pos, obj_static_eval);
            ctx_->node_stack[ply_idx].static_eval = static_eval;

            // Refine eval using the TT score for forward pruning (Razoring/RFP/NMP/FP) without altering static_eval, improving, or CorrHist (disabled at hmc >= 90)
            eval = static_eval;
            if (allow_tt_cutoff && tt_hit && !is_mate_score(tt_score) &&
                (tte.bound() == TTBound::Exact ||
                 (tte.bound() == TTBound::LowerBound && tt_score > eval) ||
                 (tte.bound() == TTBound::UpperBound && tt_score < eval)))
            {
                eval = tt_score;
            }
        }
        else {
            ctx_->node_stack[ply_idx].static_eval = kValueNone;
        }

        // Hindsight reduction adjustment: adjust depth by +1 or -1 based on static evaluation feedback after parent LMR
        if (!is_root && !is_in_check && static_eval != kValueNone && ply >= 1) {
            const int prev_red  = ctx_->node_stack[ply_idx - 1].reduction;
            const int prev_eval = ctx_->node_stack[ply_idx - 1].static_eval;
            if (prev_eval != kValueNone) {
                const int eval_sum = static_eval + prev_eval; // > 0 indicates opponent's previous move worsened their position
                if (prev_red >= 3 && eval_sum <= 0 && ply < 2 * root_depth_ && depth < kMaxPly - 2) {
                    ++depth;
                }
                else if (prev_red >= 2 && depth >= 2 && eval_sum > 91) {
                    --depth;
                }
            }
        }

        bool improving = false;
        if (!is_in_check && static_eval != kValueNone) {
            if (ply >= 2 && ctx_->node_stack[ply_idx - 2].static_eval != kValueNone) {
                improving = (static_eval > ctx_->node_stack[ply_idx - 2].static_eval);
            }
            else if (ply >= 4 && ctx_->node_stack[ply_idx - 4].static_eval != kValueNone) {
                improving = (static_eval > ctx_->node_stack[ply_idx - 4].static_eval);
            }
        }

        // Extract 1-ply, 2-ply, and 4-ply prior moves for continuation history, countermove, and ProbCut ordering
        const Piece  prev_piece = (ply > 0) ? ctx_->node_stack[ply_idx - 1].moved_piece : Piece::None;
        const Square prev_to = (ply > 0 && !ctx_->node_stack[ply_idx - 1].current_move.is_none())
            ? ctx_->node_stack[ply_idx - 1].current_move.to_sq()
            : Square::None;
        const Piece  prev2_piece = (ply >= 2) ? ctx_->node_stack[ply_idx - 2].moved_piece : Piece::None;
        const Square prev2_to = (ply >= 2 && !ctx_->node_stack[ply_idx - 2].current_move.is_none())
            ? ctx_->node_stack[ply_idx - 2].current_move.to_sq()
            : Square::None;
        const Piece  prev4_piece = (ply >= 4) ? ctx_->node_stack[ply_idx - 4].moved_piece : Piece::None;
        const Square prev4_to = (ply >= 4 && !ctx_->node_stack[ply_idx - 4].current_move.is_none())
            ? ctx_->node_stack[ply_idx - 4].current_move.to_sq()
            : Square::None;

        // 4. Forward pruning for non-PV, non-check, non-singular nodes (Razoring, RFP, NMP & ProbCut)
        if (!IsPV && !is_in_check && excluded_move.is_none()) {

            // (A0) Razoring: verify very low eval at shallow depths (depth <= 3) via quiescence search
            if (depth <= 3 &&
                eval != kValueNone &&
                std::abs(alpha) < kMateThreshold &&
                eval + 178 + 137 * depth <= alpha)
            {
                const int q_score = quiescence<false>(pos, ply, alpha, beta, 0, is_in_check ? 1 : 0);
                if (q_score <= alpha) {
                    return q_score; // Quiescence confirms fail-low; prune subtree
                }
            }

            // (A) Reverse Futility Pruning (RFP)
            const int rfp_margin = (improving ? 41 : 167) * depth;
            if (depth <= 8 &&
                eval != kValueNone &&
                eval - rfp_margin >= beta &&
                std::abs(beta) < kMateThreshold &&
                std::abs(eval) < kMateThreshold)
            {
                ++stats_.rfp_prunes;
                return beta;
            }

            // (A2) Fast TT ProbCut: cut off immediately when a sufficiently deep TT lower/exact bound exceeds beta + 350
            if (allow_tt_cutoff &&
                depth >= 5 &&
                tt_hit &&
                tte.depth >= depth - 4 &&
                (tte.bound() == TTBound::LowerBound || tte.bound() == TTBound::Exact) &&
                std::abs(beta) < kMateThreshold &&
                !is_mate_score(tt_score) &&
                tt_score >= beta + 350)
            {
                return tt_score;
            }

            // (B) Null Move Pruning (NMP): active for depth >= 3, allows shallow null_depth <= 0 to enter qsearch, with verification at depth >= 12
            const bool prev_was_null = (ply > 0 && ctx_->node_stack[ply_idx - 1].current_move.is_none());
            if (depth >= 3 &&
                ply >= nmp_min_ply_ &&
                !prev_was_null &&
                eval != kValueNone &&
                eval >= beta &&
                std::abs(beta) < kMateThreshold &&
                has_non_pawn_material(pos, pos.side_to_move()))
            {
                const int r = 3 + depth / 6 + std::min(3, (eval - beta) / 42);
                const int null_depth = depth - r;

                StateInfo null_st{};
                NullMoveGuard null_guard(pos, null_st);
                if (null_guard.active()) {
                    // Prefetch the TT cluster for the post-null-move position
                    tt_->prefetch(pos.zobrist_key());
                    // Zero-copy null move: reuse parent accumulator slot directly without copying 4 KB
                    ctx_->acc_idx[ply_idx + 1] = ctx_->acc_idx[ply_idx];
                    ctx_->node_stack[ply_idx].dirty.reset_psq();

                    ctx_->node_stack[ply_idx].current_move = Move::null();
                    ctx_->node_stack[ply_idx].moved_piece = Piece::None;
                    ctx_->node_stack[ply_idx].reduction = 0;
                    ctx_->node_stack[ply_idx + 1].double_extensions = ctx_->node_stack[ply_idx].double_extensions;

                    const int null_score = -pvs<false>(pos, null_depth, ply + 1, -beta, -beta + 1, !cut_node, 0);
                    null_guard.undo();

                    if (is_stopped()) return 0;

                    if (null_score >= beta) {
                        if (depth < 12 || nmp_min_ply_ > 0) {
                            ++stats_.nmp_prunes;
                            return beta; // Return beta rather than null_score to avoid inflating parent bounds
                        }
                        // High-depth verification search: disable NMP in this subtree and confirm position still fails high
                        nmp_min_ply_ = ply + (3 * (depth - r)) / 4;
                        const int verify_score = pvs<false>(pos, depth - r, ply, beta - 1, beta, false, is_in_check ? 1 : 0);
                        nmp_min_ply_ = 0;

                        if (is_stopped()) return 0;
                        if (verify_score >= beta) {
                            ++stats_.nmp_prunes;
                            return beta;
                        }
                    }
                }
            }

            // (C) ProbCut: after RFP and NMP, test high-SEE captures/promotions via qsearch pre-check and reduced-depth PVS verification
            const int prob_beta = beta + 213 - 60 * (improving ? 1 : 0);
            if (depth >= 5 &&
                std::abs(beta) < kMateThreshold &&
                prob_beta < kMateThreshold &&
                static_eval != kValueNone)
            {
                if (allow_tt_cutoff &&
                    tt_hit &&
                    tte.depth >= depth - 3 &&
                    (tte.bound() == TTBound::LowerBound || tte.bound() == TTBound::Exact) &&
                    !is_mate_score(tt_score) &&
                    tt_score >= prob_beta)
                {
                    return tt_score;
                }
                if (!(tt_hit && tte.depth >= depth - 3 && tt_score < prob_beta &&
                      (tte.bound() == TTBound::UpperBound || tte.bound() == TTBound::Exact)))
                {
                const int prob_depth = depth - 4;
                const int see_thresh = std::max(1, prob_beta - static_eval);
                MovePicker prob_picker(pos, tt_move, ply, ctx_->heuristics, prev_piece, prev_to, prev2_piece, prev2_to, true);
                while (true) {
                    const Move pm = prob_picker.next_move();
                    if (pm.is_none()) break;
                    if (!see_ge(pos, pm, see_thresh)) continue;
                    if (!is_legal(pos, pm)) continue;

                    ++stats_.nodes;
                    tt_->prefetch(approximate_key_after(pos, pm));

                    const Color prob_us = pos.side_to_move();
                    const Piece prob_moved = pos.piece_on(pm.from_sq());
                    const bool cand_check = may_give_check(pos, pm);
                    StateInfo prob_st{};
                    pos.make_move(pm, prob_st);

                    // Lazy NNUE bookkeeping and node_stack sync (prevents unnecessary full refreshes and ContHist/prev_was_null contamination)
                    const int prob_next_slot = ctx_->acc_idx[ply_idx] + 1;
                    ctx_->acc_idx[ply_idx + 1] = prob_next_slot;
                    auto& child_acc = ctx_->acc_stack[static_cast<size_t>(prob_next_slot)];
                    child_acc.computed_white = false;
                    child_acc.computed_black = false;
                    nnue::extract_dirty_features_into(ctx_->node_stack[ply_idx].dirty, pos, prob_us, prob_moved, pm, prob_st);
                    ctx_->node_stack[ply_idx].current_move = pm;
                    ctx_->node_stack[ply_idx].moved_piece = prob_moved;
                    ctx_->node_stack[ply_idx].reduction = 0;
                    ctx_->node_stack[ply_idx + 1].double_extensions = ctx_->node_stack[ply_idx].double_extensions;

                    const int child_in_check = cand_check ? (in_check(pos) ? 1 : 0) : 0;
                    int prob_score = -quiescence<false>(pos, ply + 1, -prob_beta, -prob_beta + 1, 0, child_in_check);
                    if (prob_score >= prob_beta && prob_depth > 0) {
                        prob_score = -pvs<false>(pos, prob_depth, ply + 1, -prob_beta, -prob_beta + 1, !cut_node, child_in_check);
                    }
                    pos.undo_move(pm, prob_st);

                    if (is_stopped()) return 0;
                    if (prob_score >= prob_beta) {
                        tt_->store(pos.zobrist_key(), pm, prob_score, raw_eval, depth - 3, TTBound::LowerBound, ply, tt_pv);
                        return prob_score;
                    }
                }
                }
            }
        }

        // 5. Staged move iteration and main PVS loop
        // (B2) Internal Iterative Reductions (IIR): reduce depth by 1 when no TT move is available on PV or cut nodes
        if (depth >= 4 && tt_move.is_none() && (IsPV || cut_node)) {
            --depth;
        }

        // Lazy single-pass tiered enemy threats: computed at most once per node for quiet scoring, pruning, LMR, and history updates
        ThreatInfo threat_info{};
        bool threat_info_ready = false;
        auto get_enemy_threats = [&]() noexcept -> Bitboard {
            if (!threat_info_ready) {
                threat_info = compute_threat_info(pos, ~pos.side_to_move());
                threat_info_ready = true;
            }
            return threat_info.all;
        };

        // Lazy node-level exact check info (initialized once on first need for pruning exemptions and gives_check reuse)
        CheckInfo check_info{};
        bool check_info_ready = false;
        auto get_check_info = [&]() noexcept -> const CheckInfo& {
            if (!check_info_ready) {
                check_info.init(pos);
                check_info_ready = true;
            }
            return check_info;
        };

        MovePicker picker(pos, tt_move, ply, ctx_->heuristics, prev_piece, prev_to, prev2_piece, prev2_to, false, prev4_piece, prev4_to, &threat_info, &threat_info_ready, &check_info, &check_info_ready);
        bool pinned_computed = is_in_check;
        Bitboard pinned(0ULL);
        auto get_pinned = [&]() noexcept -> Bitboard {
            if (!pinned_computed) {
                pinned = compute_pinned(pos, pos.side_to_move());
                pinned_computed = true;
            }
            return pinned;
        };

        int  best_score = -kInfiniteScore;
        Move best_move = Move::null();
        int  legal_moves = 0;
        int  move_count = 0;
        int  quiet_count = 0;
        const int orig_alpha = alpha;
        const bool tt_capture = !tt_move.is_none() && (tt_move.is_capture() || tt_move.is_promotion());
        const bool is_shuffling = (pos.halfmove_clock() >= 24);

        struct SearchedCapture {
            uint16_t  move_raw;
            Piece     moved;
            PieceType captured;
        };
        uint16_t        searched_quiets[64];
        size_t          num_searched_quiets = 0;
        SearchedCapture searched_captures[32];
        size_t          num_searched_captures = 0;

        while (true) {
            PickerStage stage = PickerStage::Done;
            int32_t cached_total_h = MovePicker::kNoCachedHist;
            const Move m = picker.next_move(&stage);
            if (m.is_none()) break;
            if (m == excluded_move) continue;
            if (is_root && limits_.num_excluded_root_moves > 0) {
                bool skip_root = false;
                for (uint8_t ei = 0; ei < limits_.num_excluded_root_moves; ++ei) {
                    if (m == limits_.excluded_root_moves[ei]) {
                        skip_root = true;
                        break;
                    }
                }
                if (skip_root) continue;
            }

            const bool is_quiet = (!m.is_capture() && !m.is_promotion());
            ++move_count;

            int known_move_check = (stage == PickerStage::QuietChecksRaw || stage == PickerStage::QuietChecksScored) ? 1 : -1;

            // 1. Pruning guard: disable move-loop forward pruning on PV, in-check, first candidate move, or near-mate scores
            if (!IsPV && !is_in_check && move_count > 1 && best_score > -kMateThreshold) {
                if (is_quiet) {
                    const bool move_gives_check = (known_move_check >= 0)
                        ? (known_move_check != 0)
                        : get_check_info().gives_check(pos, m);
                    known_move_check = move_gives_check ? 1 : 0;

                    if (!move_gives_check) {
                        // Compute 4-table weighted history sum (history + 2*conthist + conthist2 + conthist4, total weight 5) and cache for reuse by LMR
                        const Bitboard th = get_enemy_threats();
                        const Piece q_moved = pos.piece_on(m.from_sq());
                        int32_t hp_hist = ctx_->heuristics.get_history(
                            pos.side_to_move(), m, th.test(m.from_sq()), th.test(m.to_sq()));
                        if (prev_piece != Piece::None && prev_to != Square::None) {
                            hp_hist += ctx_->heuristics.get_conthist(prev_piece, prev_to, q_moved, m.to_sq()) * 2;
                        }
                        int32_t total_h = hp_hist;
                        if (prev2_piece != Piece::None && prev2_to != Square::None) {
                            total_h += ctx_->heuristics.get_conthist2(prev2_piece, prev2_to, q_moved, m.to_sq());
                        }
                        if (prev4_piece != Piece::None && prev4_to != Square::None) {
                            total_h += ctx_->heuristics.get_conthist4(prev4_piece, prev4_to, q_moved, m.to_sq());
                        }
                        cached_total_h = total_h;

                        const int base_lmr_r = (depth >= 3) ? kLmrTable.get(depth, std::max(1, legal_moves + 1)) : 0;
                        const int base_lmr_depth = std::max(0, depth - 1 - base_lmr_r);

                        int r_fixed = (depth >= 3) ? kLmrTable.get_fixed(depth, std::max(1, legal_moves + 1)) : 0;
                        if (tt_pv)                         r_fixed -= 860;
                        if (stage == PickerStage::Killer1) r_fixed -= 1024;
                        if (!improving)                    r_fixed += 816;
                        if (cut_node)                      r_fixed += 1002;
                        if (tt_capture)                    r_fixed += 1024;
                        r_fixed -= (total_h * 183) >> 10;
                        const int lmr_r = std::max(0, (r_fixed + 512) >> 10);
                        const int lmr_depth = std::max(0, depth - 1 - lmr_r);

                        // (C1) Futility Pruning (FP): prune quiet moves at lmr_depth <= 8 when eval + fp_margin <= alpha
                        if (lmr_depth <= 8) {
                            const int fp_margin = (improving ? 228 : 225) + (improving ? 421 : 178) * lmr_depth;
                            if (eval != kValueNone && eval + fp_margin <= alpha) {
                                if (stage == PickerStage::QuietMoves) {
                                    picker.skip_quiets();
                                }
                                continue;
                            }
                        }

                        // (C1.5) Quiet SEE Pruning: prune quiet moves at lmr_depth <= 8 failing quadratic SEE threshold (kEvalScale = 220 scale)
                        if (lmr_depth <= 8) {
                            if (!see_ge(pos, m, -29 * lmr_depth * lmr_depth - 77)) {
                                continue;
                            }
                        }

                        // (C2) Late Move Pruning (LMP): prune late quiet moves for depth <= 10
                        if (depth <= 10) {
                            const int lmp_limit = (400 + depth * depth * 71) / (100 * (2 - (improving ? 1 : 0)));
                            if (quiet_count >= lmp_limit) {
                                ++stats_.lmp_prunes;
                                if (stage == PickerStage::QuietMoves) {
                                    picker.skip_quiets();
                                }
                                continue;
                            }
                        }

                        // (C3) History Pruning: prune quiet moves at base_lmr_depth <= 4 using 2-table sum (history + 2*conthist, total weight 3)
                        if (base_lmr_depth <= 4) {
                            if (hp_hist < -4047 * (base_lmr_depth + 1)) {
                                continue;
                            }
                        }
                    }
                    else if (depth <= 6) {
                        // Quiet checks bypass FP/LMP/History pruning; apply only a conservative SEE guard against heavy material blunders
                        if (!see_ge(pos, m, -77 * depth)) {
                            continue;
                        }
                    }
                }
                else {
                    // (C1.5b) Capture Futility Pruning (non-promotion, non-checking captures)
                    if (!m.is_promotion() && eval != kValueNone) {
                        const bool cap_gives_check = (known_move_check >= 0)
                            ? (known_move_check != 0)
                            : get_check_info().gives_check(pos, m);
                        known_move_check = cap_gives_check ? 1 : 0;
                        if (!cap_gives_check) {
                            const int cap_lmr_r = (depth >= 3) ? (kLmrTable.get(depth, std::max(1, legal_moves + 1)) / 2) : 0;
                            const int cap_lmr_depth = std::max(0, depth - 1 - cap_lmr_r);
                            if (cap_lmr_depth <= 6) {
                                const Piece cap_moved = pos.piece_on(m.from_sq());
                                const PieceType cap_victim = m.is_en_passant()
                                    ? PieceType::Pawn
                                    : piece_type(pos.piece_on(m.to_sq()));
                                const int cap_hist = (cap_victim != PieceType::None)
                                    ? ctx_->heuristics.get_capture_history(cap_moved, m.to_sq(), cap_victim)
                                    : 0;
                                const int cap_fp_margin = 200 + 240 * cap_lmr_depth + piece_value(cap_victim) + cap_hist / 16;
                                if (eval + cap_fp_margin <= alpha) {
                                    continue;
                                }
                            }
                        }
                    }
                    if (stage == PickerStage::BadCaptures && depth <= 8) {
                        // (C1.6) Bad Capture SEE Pruning: prune heavily losing captures in BadCaptures (no check exemption)
                        if (!see_ge(pos, m, -116 * depth)) {
                            continue;
                        }
                    }
                }
            }

            // 2. Defer legality check until after pruning so pruned moves incur no legality verification cost
            const Bitboard pin_bb = (is_in_check || piece_type(pos.piece_on(m.from_sq())) == PieceType::King || m.is_en_passant())
                ? Bitboard(0ULL)
                : get_pinned();
            if (!is_legal(pos, m, pin_bb, is_in_check)) continue;
            ++legal_moves;
            if (is_quiet) ++quiet_count;
            ++stats_.nodes;

            // 3. Prefetch the child position's TT cluster into L1 cache
            tt_->prefetch(approximate_key_after(pos, m));

            // (D) Singular Extensions (with per-path double-extension cap, multi-cut, and negative extensions) and check extensions
            int extension = 0;
            if (!is_root &&
                ply < 2 * root_depth_ &&
                depth >= 8 &&
                m == tt_move &&
                excluded_move.is_none() &&
                tt_hit &&
                tte.depth >= depth - 3 &&
                (tte.bound() == TTBound::LowerBound || tte.bound() == TTBound::Exact) &&
                std::abs(tt_score) < kMateThreshold)
            {
                const int singular_beta = tt_score - (13 * depth) / 10;
                const int singular_depth = (depth - 1) / 2;

                ctx_->node_stack[ply_idx].excluded_move = m;
                const int se_score = pvs<false>(pos, singular_depth, ply, singular_beta - 1, singular_beta, cut_node, is_in_check ? 1 : 0);
                ctx_->node_stack[ply_idx].excluded_move = Move::null();

                if (is_stopped()) return 0;

                if (se_score < singular_beta) {
                    if (!IsPV &&
                        !is_shuffling &&
                        ctx_->node_stack[ply_idx].double_extensions <= 6 &&
                        se_score < singular_beta - std::max(60, 5 * depth))
                    {
                        extension = 2;
                    }
                    else if (!is_shuffling || ply < root_depth_ + 10) {
                        extension = 1;
                    }
                    ++stats_.singular_extends;
                }
                else if (singular_beta >= beta) {
                    // Multi-Cut: an alternative move with tt_move excluded still exceeds beta
                    return singular_beta;
                }
                else if (se_score >= beta) {
                    return beta;
                }
                else if (tt_score >= beta) {
                    // Negative extension (-1): tt_score >= beta while an alternative also beats singular_beta
                    extension = -1;
                }
                else if (cut_node) {
                    // Negative extension (-2) on cut nodes when multiple moves are viable
                    extension = -2;
                }
            }

            // Reuse node-level exact gives_check (avoids post-move in_check() and unnecessary check-SEE on non-checking moves)
            const Color us = pos.side_to_move();
            const Piece moved = pos.piece_on(m.from_sq());
            const bool gives_check = (known_move_check >= 0)
                ? (known_move_check != 0)
                : get_check_info().gives_check(pos, m);
            bool is_see_good = (stage == PickerStage::GoodCaptures);
            if (!is_see_good && extension == 0) {
                const bool need_check_see = (depth <= 6 && gives_check);
                const uint8_t to_r = rank_of(m.to_sq());
                const bool need_pawn_see =
#if SPARKFISH_RESTRICT_PASSED_PAWN_EXT
                    (depth <= 8 && piece_type(moved) == PieceType::Pawn &&
                     ((us == Color::White && to_r >= 5U) || (us == Color::Black && to_r <= 2U)));
#else
                    false;
#endif
                if (need_check_see || need_pawn_see) {
                    is_see_good = see_ge(pos, m, 0);
                }
            }
            // Lazily compute enemy threats before make_move only if entering LMR without a cached pruning-block history score
            const bool need_lmr_threats = is_quiet && cached_total_h == MovePicker::kNoCachedHist && depth >= 3 && legal_moves >= (IsPV ? 4 : 2);
            const Bitboard lmr_threats = need_lmr_threats ? get_enemy_threats() : Bitboard(0ULL);

            StateInfo st{};
            pos.make_move(m, st);

            const int next_slot = ctx_->acc_idx[ply_idx] + 1;
            ctx_->acc_idx[ply_idx + 1] = next_slot;
            auto& child_acc = ctx_->acc_stack[static_cast<size_t>(next_slot)];
            child_acc.computed_white = false;
            child_acc.computed_black = false;
            nnue::extract_dirty_features_into(ctx_->node_stack[ply_idx].dirty, pos, us, moved, m, st);
            const uint64_t root_nodes_before = is_root ? stats_.nodes : 0ULL;

            ctx_->node_stack[ply_idx].current_move = m;
            ctx_->node_stack[ply_idx].moved_piece = moved;
            ctx_->node_stack[ply_idx].reduction = 0;
            ctx_->node_stack[ply_idx + 1].double_extensions =
                ctx_->node_stack[ply_idx].double_extensions + (extension == 2 ? 1 : 0);

            if (extension == 0 && ply < 2 * root_depth_ && gives_check && depth <= 6 && is_see_good) {
                extension = 1;
            }

            // (D2) Passed Pawn Push Extension (guarded by ply < 2 * root_depth_ to bound endgame search trees)
            if (extension == 0 && ply < 2 * root_depth_ && piece_type(moved) == PieceType::Pawn
#if SPARKFISH_RESTRICT_PASSED_PAWN_EXT
                && depth <= 8 && is_see_good
#endif
                ) {
                const uint8_t to_r = rank_of(m.to_sq());
                if (((us == Color::White && to_r >= 5U) || (us == Color::Black && to_r <= 2U)) &&
                    is_passed_pawn(pos, m.to_sq(), us)) {
                    extension = 1;
                }
            }

            const int new_depth = depth - 1 + extension;
            int score = 0;

            // (E) PVS + Late Move Reductions (LMR)
            if (legal_moves == 1) {
                // Search the first legal move with the full window (cut_node = false)
                ctx_->node_stack[ply_idx].reduction = 0;
                score = -pvs<IsPV>(pos, new_depth, ply + 1, -beta, -alpha, false, gives_check ? 1 : 0);
            } else {
                int reduction = 0;
                const bool can_lmr_quiet = is_quiet && depth >= 3 && legal_moves >= (IsPV ? 4 : 2);
                const bool can_lmr_bad_cap = (stage == PickerStage::BadCaptures) && depth >= 3 && legal_moves >= (IsPV ? 4 : 2);
#if SPARKFISH_USE_CAPTURE_LMR
                const bool can_lmr_good_cap = (stage == PickerStage::GoodCaptures) && !IsPV && !m.is_promotion() && depth >= 4 && legal_moves >= 2;
#else
                const bool can_lmr_good_cap = false;
#endif

                if (can_lmr_quiet || can_lmr_bad_cap || can_lmr_good_cap) {
                    int r = kLmrTable.get_fixed(depth, legal_moves);

                    if (can_lmr_good_cap) {
                        // Mild LMR for GoodCaptures: halved base reduction adjusted by capture history, capped at 2 plies
                        r /= 2;
                        if (tt_pv)       r -= 860;
                        if (gives_check) r -= 1024;
                        if (!improving)  r += 408;
                        if (cut_node)    r += 501;
                        const PieceType cap_pt = m.is_en_passant() ? PieceType::Pawn : piece_type(st.captured_piece);
                        if (cap_pt != PieceType::None) {
                            r -= (ctx_->heuristics.get_capture_history(moved, m.to_sq(), cap_pt) * 184) >> 10;
                        }
                        reduction = (r + 512) >> 10;
                        reduction = std::min(reduction, 2);
                    }
                    else {
                        if (tt_pv)       r -= 860;
                        if (gives_check) r -= 1024;
                        if (stage == PickerStage::Killer1) {
                            r -= 1024;
                        }
                        if (!improving)  r += 816;
                        if (cut_node)    r += 1002;

                        if (is_quiet) {
                            if (tt_capture) r += 1024;
                            // Reuse the 4-table weighted history sum (history + 2*conthist + conthist2 + conthist4, total weight 5) cached in the pruning block when available
                            int32_t total_hist = cached_total_h;
                            if (total_hist == MovePicker::kNoCachedHist) {
                                total_hist = ctx_->heuristics.get_history(
                                    us, m, lmr_threats.test(m.from_sq()), lmr_threats.test(m.to_sq()));
                                if (prev_piece != Piece::None && prev_to != Square::None) {
                                    total_hist += ctx_->heuristics.get_conthist(prev_piece, prev_to, moved, m.to_sq()) * 2;
                                }
                                if (prev2_piece != Piece::None && prev2_to != Square::None) {
                                    total_hist += ctx_->heuristics.get_conthist2(prev2_piece, prev2_to, moved, m.to_sq());
                                }
                                if (prev4_piece != Piece::None && prev4_to != Square::None) {
                                    total_hist += ctx_->heuristics.get_conthist4(prev4_piece, prev4_to, moved, m.to_sq());
                                }
                            }
                            r -= (total_hist * 183) >> 10;
                            reduction = (r + 512) >> 10;
                        }
                        else {
                            // BadCaptures: add 1 ply to base reduction, adjust by capture history, capped at 3 plies
                            r += 1024;
                            const PieceType cap_pt = m.is_en_passant() ? PieceType::Pawn : piece_type(st.captured_piece);
                            if (cap_pt != PieceType::None) {
                                r -= (ctx_->heuristics.get_capture_history(moved, m.to_sq(), cap_pt) * 184) >> 10;
                            }
                            reduction = (r + 512) >> 10;
                            reduction = std::min(reduction, 3);
                        }
                    }

                    // Light protection for passed pawns pushed to the 6th/7th rank (reduce LMR by 1 ply)
                    const bool is_passed_high_pawn = (piece_type(moved) == PieceType::Pawn &&
                        ((us == Color::White && rank_of(m.to_sq()) >= 5U) ||
                         (us == Color::Black && rank_of(m.to_sq()) <= 2U)) &&
                        is_passed_pawn(pos, m.to_sq(), us));
                    if (is_passed_high_pawn) {
                        reduction = std::max(0, reduction - 1);
                    }

                    reduction = std::clamp(reduction, 0, std::max(0, new_depth - 1));
                }

                // 1) Reduced-depth zero-window probe (LMR + PVS)
                const int d_reduced = new_depth - reduction;
                ctx_->node_stack[ply_idx].reduction = reduction;
                score = -pvs<false>(pos, d_reduced, ply + 1, -alpha - 1, -alpha, true, gives_check ? 1 : 0);

                // 2) Re-search at dynamically adjusted depth (doDeeperSearch / doShallowerSearch) if the reduced search beats alpha
                if (reduction > 0 && score > alpha) {
                    const bool do_deeper_search    = score > (best_score + 56 + 2 * new_depth);
                    const bool do_shallower_search = score < best_score + new_depth;
                    const int research_depth = std::max(0, new_depth + (do_deeper_search ? 1 : 0) - (do_shallower_search ? 1 : 0));

                    if (research_depth > d_reduced) {
                        ++stats_.lmr_researches;
                        ctx_->node_stack[ply_idx].reduction = 0;
                        score = -pvs<false>(pos, research_depth, ply + 1, -alpha - 1, -alpha, !cut_node, gives_check ? 1 : 0);
                    }
                }

                // 3) On PV nodes, re-search with full window if the zero-window search falls inside (alpha, beta)
                if constexpr (IsPV) {
                    if (score > alpha && score < beta) {
                        ctx_->node_stack[ply_idx].reduction = 0;
                        score = -pvs<true>(pos, new_depth, ply + 1, -beta, -alpha, false, gives_check ? 1 : 0);
                    }
                }
            }

            pos.undo_move(m, st);

            if constexpr (IsPV) {
                if (is_root) {
                    const size_t r_idx = (static_cast<size_t>(sq_index(m.from_sq())) << 6U) |
                        static_cast<size_t>(sq_index(m.to_sq()));
                    ctx_->root_move_nodes[r_idx] += (stats_.nodes - root_nodes_before);
                }
            }

            if (is_stopped()) return 0;

            if (is_quiet && num_searched_quiets < 64) {
                searched_quiets[num_searched_quiets++] = m.raw();
            }
            else if (m.is_capture() && num_searched_captures < 32) {
                const PieceType cap_pt = m.is_en_passant()
                    ? PieceType::Pawn
                    : piece_type(pos.piece_on(m.to_sq()));
                if (cap_pt != PieceType::None) {
                    searched_captures[num_searched_captures++] = SearchedCapture{ m.raw(), moved, cap_pt };
                }
            }

            if (score > best_score) {
                best_score = score;
                best_move  = m;

                if (score > alpha) {
                    alpha = score;
                    if constexpr (IsPV) {
                        update_pv(ply, m);
                    }

                    if (score >= beta) {
                        // Beta cutoff: update killer, countermove, and history tables (including malus for prior failing quiets)
                        if (is_quiet) {
                            const Bitboard th = get_enemy_threats();
                            ctx_->heuristics.update_killer(ply, m);
                            if (ply > 0) {
                                ctx_->heuristics.update_countermove(prev_piece, prev_to, m);
                            }
                            const int bonus = std::min(2400, 419 * depth - 200);
                            ctx_->heuristics.update_history(
                                us, m, bonus, th.test(m.from_sq()), th.test(m.to_sq()));
                            if (prev_piece != Piece::None && prev_to != Square::None) {
                                ctx_->heuristics.update_conthist(prev_piece, prev_to, moved, m.to_sq(), bonus);
                            }
                            if (prev2_piece != Piece::None && prev2_to != Square::None) {
                                ctx_->heuristics.update_conthist2(prev2_piece, prev2_to, moved, m.to_sq(), bonus);
                            }
                            if (prev4_piece != Piece::None && prev4_to != Square::None) {
                                ctx_->heuristics.update_conthist4(prev4_piece, prev4_to, moved, m.to_sq(), bonus);
                            }
                            for (size_t q = 0; q + 1 < num_searched_quiets; ++q) {
                                const Move qm(searched_quiets[q]);
                                ctx_->heuristics.update_history(
                                    us, qm, -bonus,
                                    th.test(qm.from_sq()),
                                    th.test(qm.to_sq()));
                                const Piece prev_q_moved = pos.piece_on(qm.from_sq());
                                if (prev_piece != Piece::None && prev_to != Square::None) {
                                    ctx_->heuristics.update_conthist(prev_piece, prev_to, prev_q_moved, qm.to_sq(), -bonus);
                                }
                                if (prev2_piece != Piece::None && prev2_to != Square::None) {
                                    ctx_->heuristics.update_conthist2(prev2_piece, prev2_to, prev_q_moved, qm.to_sq(), -bonus);
                                }
                                if (prev4_piece != Piece::None && prev4_to != Square::None) {
                                    ctx_->heuristics.update_conthist4(prev4_piece, prev4_to, prev_q_moved, qm.to_sq(), -bonus);
                                }
                            }
                            // Quiet cutoff: apply half malus to previously searched failing captures to avoid over-penalizing tactics
                            const int cap_malus_on_quiet = -(bonus / 2);
                            for (size_t c = 0; c < num_searched_captures; ++c) {
                                ctx_->heuristics.update_capture_history(
                                    searched_captures[c].moved,
                                    Move(searched_captures[c].move_raw).to_sq(),
                                    searched_captures[c].captured,
                                    cap_malus_on_quiet);
                            }
                        }
                        else if (m.is_capture()) {
                            // Capture cutoff: full bonus for the cutoff capture and full malus for prior failing captures (including en passant)
                            const PieceType victim_pt = m.is_en_passant()
                                ? PieceType::Pawn
                                : piece_type(pos.piece_on(m.to_sq()));
                            const int bonus = std::min(2400, 419 * depth - 200);
                            if (victim_pt != PieceType::None) {
                                ctx_->heuristics.update_capture_history(moved, m.to_sq(), victim_pt, bonus);
                            }
                            const int cap_malus_on_capture = -bonus;
                            for (size_t c = 0; c < num_searched_captures; ++c) {
                                const Move cm(searched_captures[c].move_raw);
                                if (cm == m) continue;
                                ctx_->heuristics.update_capture_history(
                                    searched_captures[c].moved,
                                    cm.to_sq(),
                                    searched_captures[c].captured,
                                    cap_malus_on_capture);
                            }
                        }
                        break;
                    }
                }
            }
        }

        // 6. Checkmate and stalemate detection
        if (legal_moves == 0) {
            if (!excluded_move.is_none() || (is_root && limits_.num_excluded_root_moves > 0)) {
                return alpha;
            }
            return is_in_check ? (-kMateScore + ply) : draw_score(pos, ply);
        }

        // 7. Store result in TT (skip during singular-extension and MultiPV root-excluded searches)
        if (excluded_move.is_none() && !(is_root && limits_.num_excluded_root_moves > 0)) {
            const TTBound bound = (best_score >= beta)
                ? TTBound::LowerBound
                : (best_score > orig_alpha ? TTBound::Exact : TTBound::UpperBound);
            tt_->store(pos.zobrist_key(), best_move, best_score, raw_eval, depth, bound, ply, tt_pv);

            // Update multi-source correction history (skip captures/promotions and bounds inconsistent with static_eval)
            if (!is_in_check &&
                static_eval != kValueNone &&
                !is_mate_score(best_score) &&
                (bound == TTBound::UpperBound || best_move.is_none() || (!best_move.is_capture() && !best_move.is_promotion())) &&
                !(bound == TTBound::LowerBound && best_score <= static_eval) &&
                !(bound == TTBound::UpperBound && best_score >= static_eval))
            {
                ctx_->heuristics.update_correction(
                    pos.side_to_move(),
                    compute_pawn_key(pos),
                    compute_non_pawn_key(pos, Color::White),
                    compute_non_pawn_key(pos, Color::Black),
                    depth,
                    best_score - static_eval);
            }
        }

        return best_score;
    }
};

} // namespace valkyrie::search

// ============================================================================
// 9. Standalone PVS Search & Pruning Self-Test Entry Point (define VALKYRIE_STAGE4_MAIN)
//    g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Werror -x c++ -DVALKYRIE_STAGE4_MAIN search.hpp -o search_test
// ============================================================================
#ifdef VALKYRIE_STAGE4_MAIN
int main() {
    using namespace valkyrie;

    std::cout << "=== SparkFish 4.1 Alpha (search.hpp) - Stage 4 TT, MovePicker & PVS Self-Test ===\n";

    // 1. Verify Mate Score <-> Ply normalization identity
    constexpr int kTestMateIn3 = search::kMateScore - 5; // Mate score at ply = 5
    constexpr int kStoredTT    = search::score_to_tt(kTestMateIn3, 5);
    constexpr int kRestoredPly8 = search::score_from_tt(kStoredTT, 8);
    static_assert(kStoredTT == search::kMateScore, "TT Mate normalization failed");
    static_assert(kRestoredPly8 == search::kMateScore - 8, "TT Mate ply restoration failed");
    std::cout << "[PASS] Mate Score <-> Ply Normalization : Verified\n";

    // 2. Initialize 16 MB Transposition Table and Searcher
    search::Searcher searcher(16);
    std::cout << "[PASS] Transposition Table Allocated    : " << searcher.tt().size_mb()
              << " MB (" << searcher.tt().size_entries() << " entries, 16B/entry)\n";

    // 3. Test tactical mate-in-1 detection (Scholar's Mate: Qxf7#)
    Position mate_pos;
    const bool ok1 = mate_pos.set_from_fen("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4");
    assert(ok1);

    search::SearchLimits mate_limits{};
    mate_limits.max_depth = 4;
    const auto mate_stats = searcher.search_position(mate_pos, mate_limits);
    std::cout << "[TEST] Mate-in-1 Tactical Position      : BestMove = " << mate_stats.best_move.to_uci()
              << " | Score = " << mate_stats.best_score
              << " | Nodes = " << mate_stats.nodes << "\n";
    assert(mate_stats.best_move.to_uci() == "h5f7");
    assert(mate_stats.best_score >= search::kMateThreshold);

    // 4. Test Kiwipete complex middlegame at depth 6 (iterative deepening, aspiration windows, and PVS pruning)
    Position kiwi_pos;
    const bool ok2 = kiwi_pos.set_from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    assert(ok2);

    search::SearchLimits kiwi_limits{};
    kiwi_limits.max_depth    = 6;
    kiwi_limits.hard_time_ms = 5000;
    const auto kiwi_stats = searcher.search_position(kiwi_pos, kiwi_limits);

    std::cout << "[TEST] Kiwipete Iterative Deepening d=6 : BestMove = " << kiwi_stats.best_move.to_uci()
              << " | Score = " << kiwi_stats.best_score << " cp"
              << " | Depth = " << kiwi_stats.depth << "/" << kiwi_stats.seldepth
              << " | Nodes = " << kiwi_stats.nodes
              << " | TT Hits = " << kiwi_stats.tt_hits
              << " | NPS = " << kiwi_stats.nps << "\n";
    std::cout << "       Pruning Telemetry -> RFP: " << kiwi_stats.rfp_prunes
              << ", NMP: " << kiwi_stats.nmp_prunes
              << ", LMP: " << kiwi_stats.lmp_prunes
              << ", LMR Researches: " << kiwi_stats.lmr_researches << "\n";
    std::cout << "       PV Line: ";
    for (Move m : kiwi_stats.pv_line) {
        std::cout << m.to_uci() << " ";
    }
    std::cout << "\n";

    assert(!kiwi_stats.best_move.is_none());
    assert(kiwi_stats.nodes > 0);

    std::cout << "=== All Stage 4 Search & Pruning Assertions Passed! ===\n";
    return 0;
}
#endif