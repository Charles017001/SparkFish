/**
 * @file nnue.hpp
 * @version SparkFish 4.1 Alpha
 * @brief SparkFish C++20 Chess Engine - Bullet 1.0 NNUE Evaluation Network:
 *        (768 x 16hm PSQ + 23,296 Slider Threats = 35,584) -> 1024 (SCReLU) x 2 -> 1 x 8,
 *        Default Weights: LiteFish-net-v6-threats.bin (72,910,864 B raw / 72,910,912 B 64B-padded),
 *        Dual-Perspective Incremental Accumulator & FinnyTable, and Endgame Scale Factor System.
 * @standard C++20 (-std=c++20 / /std:c++20)
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#pragma once

#include "movegen.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

// Non-MSVC compilers (Linux/macOS/Android/MinGW) support compile-time .incbin embedded weights (OpenBench EVALFILE compatible).
// MSVC continues to use Win32 .rc resource sections (nnue_embed.res), unaffected.
#if !defined(_MSC_VER) && defined(SPARKFISH_EMBED_NNUE)
#if !defined(SPARKFISH_EVALFILE)
#if defined(EVALFILE)
#define SPARKFISH_EVALFILE EVALFILE
#else
#define SPARKFISH_EVALFILE "LiteFish-net-v6-threats.bin"
#endif
#endif

extern "C" {
    extern const uint8_t sparkfish_embedded_nnue_start[];
    extern const uint8_t sparkfish_embedded_nnue_end[];
}

#if defined(__APPLE__)
__asm__(
    ".section __TEXT,__const\n"
    ".balign 64\n"
    ".globl _sparkfish_embedded_nnue_start\n"
    "_sparkfish_embedded_nnue_start:\n"
    ".incbin \"" SPARKFISH_EVALFILE "\"\n"
    ".globl _sparkfish_embedded_nnue_end\n"
    "_sparkfish_embedded_nnue_end:\n"
    ".section __TEXT,__text\n"
);
#elif defined(_WIN32)
#if defined(_WIN64)
__asm__(
    ".section .rdata,\"dr\"\n"
    ".balign 64\n"
    ".globl sparkfish_embedded_nnue_start\n"
    "sparkfish_embedded_nnue_start:\n"
    ".incbin \"" SPARKFISH_EVALFILE "\"\n"
    ".globl sparkfish_embedded_nnue_end\n"
    "sparkfish_embedded_nnue_end:\n"
    ".text\n"
);
#else
__asm__(
    ".section .rdata,\"dr\"\n"
    ".balign 64\n"
    ".globl _sparkfish_embedded_nnue_start\n"
    "_sparkfish_embedded_nnue_start:\n"
    ".incbin \"" SPARKFISH_EVALFILE "\"\n"
    ".globl _sparkfish_embedded_nnue_end\n"
    "_sparkfish_embedded_nnue_end:\n"
    ".text\n"
);
#endif
#else
__asm__(
    ".section .rodata\n"
    ".balign 64\n"
    ".global sparkfish_embedded_nnue_start\n"
    "sparkfish_embedded_nnue_start:\n"
    ".incbin \"" SPARKFISH_EVALFILE "\"\n"
    ".global sparkfish_embedded_nnue_end\n"
    "sparkfish_embedded_nnue_end:\n"
    ".previous\n"
);
#endif
#endif

namespace valkyrie::nnue {

// ============================================================================
// 1. Network Topology Constants & Parallel PSQ + Slider Threats Feature Indexing
//    PSQ:     768 x 16 Horizontally Mirrored King Buckets (12,288 dims)
//    Threats: {Q, R, B} directed rays (2,912) x {Q, R, B, N} targets (4) x 2 dirs (23,296 dims)
//    Total:   35,584 -> 1024 (SCReLU) x 2 -> 1 x 8
// ============================================================================

inline constexpr size_t  kNumInputBuckets  = 16;
inline constexpr size_t  kPsqInputDims     = kNumInputBuckets * 768; // 12,288
inline constexpr size_t  kNumSliderRays    = 2912;                   // Q: 1456 + R: 896 + B: 560
inline constexpr size_t  kNumThreatTargets = 4;                      // Q, R, B, N
inline constexpr size_t  kNumThreatDirs    = 2;                      // 0: friendly->enemy, 1: enemy->friendly
inline constexpr size_t  kThreatInputDims  = kNumSliderRays * kNumThreatTargets * kNumThreatDirs; // 23,296
inline constexpr size_t  kFtInputDims      = kPsqInputDims + kThreatInputDims; // 35,584
inline constexpr size_t  kFtHalfDims       = 1024;
inline constexpr size_t  kNumOutputBuckets = 8;

inline constexpr int32_t kQA        = 255;
inline constexpr int32_t kQB        = 64;
inline constexpr int64_t kEvalScale = 220;

// Exact raw payload size (psq_ft_weights + threat_ft_weights + ft_biases + out_weights + out_biases)
inline constexpr size_t kRawFileSize =
    (kFtInputDims * kFtHalfDims + kFtHalfDims + kNumOutputBuckets * (2 * kFtHalfDims) + kNumOutputBuckets) * sizeof(int16_t);
// Bullet 1.0 to_quantised_buffer(..., pad=true) pads the file tail to a 64-byte boundary (+48 B)
inline constexpr size_t kPaddedFileSize   = ((kRawFileSize + 63ULL) / 64ULL) * 64ULL;
inline constexpr size_t kExpectedFileSize = kRawFileSize;

static_assert(kPsqInputDims == 12288ULL, "Unexpected PSQ input dims");
static_assert(kThreatInputDims == 23296ULL, "Unexpected Slider Threat input dims");
static_assert(kFtInputDims == 35584ULL, "Unexpected total FT input dims");
static_assert(kRawFileSize == 72910864ULL, "Unexpected Threats NNUE raw network size");
static_assert(kPaddedFileSize == 72910912ULL, "Unexpected Threats NNUE padded network size");

// 32-square half-board king bucket layout (expanded across files as [0,1,2,3,3,2,1,0])
inline constexpr std::array<int, 32> kBucketLayout32 = {
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
};

// Horizontal mirror mask matching Bullet ChessBucketsMirrored (flip files when king file > 3)
[[nodiscard]] constexpr uint8_t bullet_h_flip(Color perspective, Square ksq) noexcept {
    const uint8_t rel_ksq = (perspective == Color::White)
        ? sq_index(ksq)
        : static_cast<uint8_t>(sq_index(ksq) ^ 56U);
    return ((rel_ksq & 7U) > 3U) ? 7U : 0U;
}

// Compute king input bucket [0..15] for the given perspective
[[nodiscard]] constexpr int bullet_king_bucket(Color perspective, Square ksq) noexcept {
    const uint8_t rel_ksq = (perspective == Color::White)
        ? sq_index(ksq)
        : static_cast<uint8_t>(sq_index(ksq) ^ 56U);
    const uint8_t h_flip = ((rel_ksq & 7U) > 3U) ? 7U : 0U;
    return kBucketLayout32[static_cast<size_t>((rel_ksq >> 3U) * 4U + ((rel_ksq ^ h_flip) & 3U))];
}

// Return true iff a king move changes either the input bucket or the horizontal mirror orientation
[[nodiscard]] constexpr bool king_bucket_changed(Color perspective, Square old_ksq, Square new_ksq) noexcept {
    return bullet_h_flip(perspective, old_ksq) != bullet_h_flip(perspective, new_ksq) ||
           bullet_king_bucket(perspective, old_ksq) != bullet_king_bucket(perspective, new_ksq);
}

// Compute Bullet 1.0 ChessBucketsMirrored feature index in [0..12287]
[[nodiscard]] constexpr int bullet_feature_index(Color perspective, Square ksq, int bucket, Piece p, Square sq) noexcept {
    assert(p != Piece::None && ksq != Square::None && sq != Square::None);
    assert(bucket >= 0 && bucket < static_cast<int>(kNumInputBuckets));

    const uint8_t h_flip = bullet_h_flip(perspective, ksq);
    const uint8_t rel_sq = static_cast<uint8_t>(
        ((perspective == Color::White) ? sq_index(sq) : static_cast<uint8_t>(sq_index(sq) ^ 56U)) ^ h_flip);
    const int color_offset = (piece_color(p) == perspective) ? 0 : 384;
    const int pt = static_cast<int>(piece_type(p));
    const int idx = bucket * 768 + color_offset + pt * 64 + static_cast<int>(rel_sq);

    assert(idx >= 0 && idx < static_cast<int>(kPsqInputDims));
    return idx;
}

// ============================================================================
// 1.5 Compile-Time {Q, R, B} Slider Threat Ray Compression Table (< 2 KB L1-resident)
// ============================================================================

// Canonical attacker slot: Queen=0 (1456 rays), Rook=1 (896 rays), Bishop=2 (560 rays)
[[nodiscard]] constexpr int threat_attacker_slot(PieceType pt) noexcept {
    switch (pt) {
        case PieceType::Queen:  return 0;
        case PieceType::Rook:   return 1;
        case PieceType::Bishop: return 2;
        default:                return -1;
    }
}

// Canonical target slot: Queen=0, Rook=1, Bishop=2, Knight=3
[[nodiscard]] constexpr int threat_target_slot(PieceType pt) noexcept {
    switch (pt) {
        case PieceType::Queen:  return 0;
        case PieceType::Rook:   return 1;
        case PieceType::Bishop: return 2;
        case PieceType::Knight: return 3;
        default:                return -1;
    }
}

struct SliderRayTable {
    std::array<std::array<uint64_t, 64>, 3> empty_mask{};
    std::array<std::array<uint16_t, 64>, 3> ray_offset{};
    uint16_t total_rays = 0;
};

[[nodiscard]] consteval SliderRayTable build_slider_ray_table() noexcept {
    SliderRayTable tbl{};
    uint16_t offset = 0;
    for (int att = 0; att < 3; ++att) {
        const bool do_orth = (att == 0 || att == 1); // Queen, Rook
        const bool do_diag = (att == 0 || att == 2); // Queen, Bishop
        for (uint8_t from = 0; from < 64U; ++from) {
            const int fr = static_cast<int>(from >> 3U);
            const int ff = static_cast<int>(from & 7U);
            uint64_t mask = 0ULL;
            for (uint8_t to = 0; to < 64U; ++to) {
                if (from == to) continue;
                const int tr = static_cast<int>(to >> 3U);
                const int tf = static_cast<int>(to & 7U);
                const int dr = tr - fr;
                const int df = tf - ff;
                const bool orth = (dr == 0 || df == 0);
                const bool diag = (dr == df || dr == -df);
                if ((do_orth && orth) || (do_diag && diag)) {
                    mask |= (1ULL << to);
                }
            }
            tbl.empty_mask[static_cast<size_t>(att)][from] = mask;
            tbl.ray_offset[static_cast<size_t>(att)][from] = offset;
            offset = static_cast<uint16_t>(offset + static_cast<uint16_t>(std::popcount(mask)));
        }
    }
    tbl.total_rays = offset;
    return tbl;
}

inline constexpr SliderRayTable kSliderRays = build_slider_ray_table();
static_assert(kSliderRays.total_rays == kNumSliderRays, "Expected exactly 2912 directed {Q,R,B} rays");
static_assert(kSliderRays.ray_offset[1][0] == 1456U, "Expected 1456 Queen rays");
static_assert(kSliderRays.ray_offset[2][0] == 1456U + 896U, "Expected 896 Rook rays");

// O(1) compressed ray id in [0..2911] matching canonical (att_slot, rel_from, rel_to) enumeration
[[nodiscard]] constexpr int slider_ray_id(int att_slot, uint8_t rel_from, uint8_t rel_to) noexcept {
    assert(att_slot >= 0 && att_slot < 3 && rel_from < 64U && rel_to < 64U);
    const uint64_t mask = kSliderRays.empty_mask[static_cast<size_t>(att_slot)][rel_from];
    assert((mask & (1ULL << rel_to)) != 0ULL);
    const uint64_t below = (1ULL << rel_to) - 1ULL;
    return static_cast<int>(kSliderRays.ray_offset[static_cast<size_t>(att_slot)][rel_from]) +
           std::popcount(mask & below);
}

// Compute Threat feature local index in [0..23295] (global FT index = kPsqInputDims + threat_local_idx)
[[nodiscard]] constexpr int threat_feature_index(
    Color perspective,
    Square ksq,
    Color attacker_color,
    int att_slot,
    Square from_sq,
    int tgt_slot,
    Square to_sq) noexcept
{
    const uint8_t h_flip   = bullet_h_flip(perspective, ksq);
    const uint8_t v_flip   = (perspective == Color::Black) ? 56U : 0U;
    const uint8_t sq_xor   = static_cast<uint8_t>(v_flip ^ h_flip);
    const uint8_t rel_from = static_cast<uint8_t>(sq_index(from_sq) ^ sq_xor);
    const uint8_t rel_to   = static_cast<uint8_t>(sq_index(to_sq)   ^ sq_xor);
    const int dir_slot     = (attacker_color == perspective) ? 0 : 1;
    const int ray_id       = slider_ray_id(att_slot, rel_from, rel_to);
    const int idx          = (dir_slot * static_cast<int>(kNumSliderRays) + ray_id) * static_cast<int>(kNumThreatTargets) + tgt_slot;
    assert(idx >= 0 && idx < static_cast<int>(kThreatInputDims));
    return idx;
}

[[nodiscard]] inline Bitboard slider_attacks_by_slot(int att_slot, Square sq, Bitboard occ) noexcept {
    if (att_slot == 0) return attacks::queen_attacks(sq, occ);
    if (att_slot == 1) return attacks::rook_attacks(sq, occ);
    return attacks::bishop_attacks(sq, occ);
}

// Select output bucket [0..7] matching Bullet MaterialCount::<8>
[[nodiscard]] constexpr int select_output_bucket(int piece_count) noexcept {
    return std::clamp((piece_count - 2) / 4, 0, static_cast<int>(kNumOutputBuckets) - 1);
}

// ============================================================================
// 2. Dual-Perspective Incremental Accumulator & DirtyFeatures Delta Tracking
// ============================================================================

struct alignas(64) Accumulator {
    alignas(64) std::array<int16_t, kFtHalfDims> white{};
    alignas(64) std::array<int16_t, kFtHalfDims> black{};
    Square white_king_sq = Square::None;
    Square black_king_sq = Square::None;
    int    white_bucket = -1;
    int    black_bucket = -1;
    bool   computed_white = false;
    bool   computed_black = false;

    [[nodiscard]] constexpr std::array<int16_t, kFtHalfDims>& operator[](Color c) noexcept {
        return (c == Color::White) ? white : black;
    }

    [[nodiscard]] constexpr const std::array<int16_t, kFtHalfDims>& operator[](Color c) const noexcept {
        return (c == Color::White) ? white : black;
    }
};

// Perspective-independent slider threat delta packed in 32 bits (shared by White & Black perspectives)
struct ThreatDelta {
    uint32_t packed = 0U;

    constexpr ThreatDelta() noexcept = default;
    constexpr ThreatDelta(Color att_color, int att_slot, Square from_sq, int tgt_slot, Square to_sq) noexcept
        : packed(static_cast<uint32_t>(att_color)
               | (static_cast<uint32_t>(att_slot) << 1U)
               | (static_cast<uint32_t>(sq_index(from_sq)) << 3U)
               | (static_cast<uint32_t>(tgt_slot) << 9U)
               | (static_cast<uint32_t>(sq_index(to_sq)) << 11U)) {}

    [[nodiscard]] constexpr Color  att_color() const noexcept { return static_cast<Color>(packed & 1U); }
    [[nodiscard]] constexpr int    att_slot()  const noexcept { return static_cast<int>((packed >> 1U) & 3U); }
    [[nodiscard]] constexpr Square from_sq()   const noexcept { return static_cast<Square>((packed >> 3U) & 63U); }
    [[nodiscard]] constexpr int    tgt_slot()  const noexcept { return static_cast<int>((packed >> 9U) & 3U); }
    [[nodiscard]] constexpr Square to_sq()     const noexcept { return static_cast<Square>((packed >> 11U) & 63U); }
};

// Records PSQ + perspective-independent slider threat additions/removals for a single make_move / undo_move.
// Storing threat deltas here immediately after make_move guarantees lazy multi-ply accumulator catch-up
// never needs intermediate Position snapshots.
struct DirtyFeatures {
    static constexpr size_t kMaxChanged       = 2;
    static constexpr size_t kMaxThreatChanged = 32;

    struct PieceSq {
        Piece  piece = Piece::None;
        Square sq    = Square::None;
    };

    std::array<PieceSq, kMaxChanged>           removed;
    std::array<PieceSq, kMaxChanged>           added;
    std::array<ThreatDelta, kMaxThreatChanged> rem_threats;
    std::array<ThreatDelta, kMaxThreatChanged> add_threats;
    uint8_t num_removed      = 0;
    uint8_t num_added        = 0;
    uint8_t num_rem_threats  = 0;
    uint8_t num_add_threats  = 0;
    bool    white_king_moved = false;
    bool    black_king_moved = false;
    bool    threats_computed = false;

    constexpr void reset_psq() noexcept {
        num_removed      = 0;
        num_added        = 0;
        num_rem_threats  = 0;
        num_add_threats  = 0;
        white_king_moved = false;
        black_king_moved = false;
        threats_computed = false;
    }

    constexpr void add_removed(Piece p, Square s) noexcept {
        assert(num_removed < kMaxChanged);
        removed[num_removed++] = PieceSq{p, s};
    }

    constexpr void add_added(Piece p, Square s) noexcept {
        assert(num_added < kMaxChanged);
        added[num_added++] = PieceSq{p, s};
    }

    constexpr void add_rem_threat(Color att_color, int att_slot, Square from_sq, int tgt_slot, Square to_sq) noexcept {
        assert(num_rem_threats < kMaxThreatChanged);
        rem_threats[num_rem_threats++] = ThreatDelta(att_color, att_slot, from_sq, tgt_slot, to_sq);
    }

    constexpr void add_add_threat(Color att_color, int att_slot, Square from_sq, int tgt_slot, Square to_sq) noexcept {
        assert(num_add_threats < kMaxThreatChanged);
        add_threats[num_add_threats++] = ThreatDelta(att_color, att_slot, from_sq, tgt_slot, to_sq);
    }
};

// Populate perspective-independent slider threat deltas into df given pos_after_move and df.removed/added
inline void populate_threat_deltas(const Position& pos_after, DirtyFeatures& df) noexcept {
    df.num_rem_threats  = 0;
    df.num_add_threats  = 0;
    df.threats_computed = true;

    Bitboard removed_sq_mask(0ULL);
    Bitboard added_sq_mask(0ULL);
    for (uint8_t r = 0; r < df.num_removed; ++r) {
        removed_sq_mask.set(df.removed[r].sq);
    }
    for (uint8_t a = 0; a < df.num_added; ++a) {
        added_sq_mask.set(df.added[a].sq);
    }
    const Bitboard changed_sqs = removed_sq_mask | added_sq_mask;
    if (changed_sqs.empty()) return;

    Bitboard targets_after[2] = {
        pos_after.pieces(Color::White, PieceType::Queen)  | pos_after.pieces(Color::White, PieceType::Rook) |
        pos_after.pieces(Color::White, PieceType::Bishop) | pos_after.pieces(Color::White, PieceType::Knight),
        pos_after.pieces(Color::Black, PieceType::Queen)  | pos_after.pieces(Color::Black, PieceType::Rook) |
        pos_after.pieces(Color::Black, PieceType::Bishop) | pos_after.pieces(Color::Black, PieceType::Knight)
    };
    Bitboard targets_before[2] = { targets_after[0], targets_after[1] };
    for (uint8_t a = 0; a < df.num_added; ++a) {
        if (threat_target_slot(piece_type(df.added[a].piece)) >= 0) {
            targets_before[static_cast<size_t>(piece_color(df.added[a].piece))].clear(df.added[a].sq);
        }
    }
    for (uint8_t r = 0; r < df.num_removed; ++r) {
        if (threat_target_slot(piece_type(df.removed[r].piece)) >= 0) {
            targets_before[static_cast<size_t>(piece_color(df.removed[r].piece))].set(df.removed[r].sq);
        }
    }

    // Fast exit in pawn/king endgames with no non-pawn/non-king targets
    if ((targets_before[0] | targets_before[1] | targets_after[0] | targets_after[1]).empty()) return;

    const Bitboard occ_after  = pos_after.occupancy();
    const Bitboard occ_before = (occ_after & ~added_sq_mask) | removed_sq_mask;

    auto piece_before = [&](Square sq) noexcept -> Piece {
        for (uint8_t r = 0; r < df.num_removed; ++r) {
            if (df.removed[r].sq == sq) return df.removed[r].piece;
        }
        return pos_after.piece_on(sq);
    };

    // 1. Removed sliders: remove their old attacks under occ_before
    for (uint8_t r = 0; r < df.num_removed; ++r) {
        const Piece p = df.removed[r].piece;
        const int att_slot = threat_attacker_slot(piece_type(p));
        if (att_slot < 0) continue;
        const Color att_c = piece_color(p);
        const Bitboard opp_tgts = targets_before[static_cast<size_t>(~att_c)];
        const Square from_sq = df.removed[r].sq;
        if ((kSliderRays.empty_mask[att_slot][sq_index(from_sq)] & opp_tgts.raw()) == 0ULL) continue;
        Bitboard hits = slider_attacks_by_slot(att_slot, from_sq, occ_before) & opp_tgts;
        while (hits.any()) {
            const Square to_sq = hits.pop_lsb();
            const int tgt_slot = threat_target_slot(piece_type(piece_before(to_sq)));
            assert(tgt_slot >= 0);
            df.add_rem_threat(att_c, att_slot, from_sq, tgt_slot, to_sq);
        }
    }

    // 2. Added sliders: add their new attacks under occ_after
    for (uint8_t a = 0; a < df.num_added; ++a) {
        const Piece p = df.added[a].piece;
        const int att_slot = threat_attacker_slot(piece_type(p));
        if (att_slot < 0) continue;
        const Color att_c = piece_color(p);
        const Bitboard opp_tgts = targets_after[static_cast<size_t>(~att_c)];
        const Square from_sq = df.added[a].sq;
        if ((kSliderRays.empty_mask[att_slot][sq_index(from_sq)] & opp_tgts.raw()) == 0ULL) continue;
        Bitboard hits = slider_attacks_by_slot(att_slot, from_sq, occ_after) & opp_tgts;
        while (hits.any()) {
            const Square to_sq = hits.pop_lsb();
            const int tgt_slot = threat_target_slot(piece_type(pos_after.piece_on(to_sq)));
            assert(tgt_slot >= 0);
            df.add_add_threat(att_c, att_slot, from_sq, tgt_slot, to_sq);
        }
    }

    // 3. Surviving sliders whose rays intersect any changed square (blocking, discovered attacks, or in-place target replacement)
    const Bitboard surviving_orth =
        (pos_after.pieces(Color::White, PieceType::Rook)  | pos_after.pieces(Color::White, PieceType::Queen) |
         pos_after.pieces(Color::Black, PieceType::Rook)  | pos_after.pieces(Color::Black, PieceType::Queen)) & ~changed_sqs;
    const Bitboard surviving_diag =
        (pos_after.pieces(Color::White, PieceType::Bishop) | pos_after.pieces(Color::White, PieceType::Queen) |
         pos_after.pieces(Color::Black, PieceType::Bishop) | pos_after.pieces(Color::Black, PieceType::Queen)) & ~changed_sqs;

    if ((surviving_orth | surviving_diag).any()) {
        Bitboard affected_sliders(0ULL);
        Bitboard c_iter = changed_sqs;
        while (c_iter.any()) {
            const Square c_sq = c_iter.pop_lsb();
            const uint8_t ci = sq_index(c_sq);
            if ((kSliderRays.empty_mask[1][ci] & surviving_orth.raw()) != 0ULL) {
                affected_sliders |= (attacks::rook_attacks(c_sq, occ_before) | attacks::rook_attacks(c_sq, occ_after)) & surviving_orth;
            }
            if ((kSliderRays.empty_mask[2][ci] & surviving_diag.raw()) != 0ULL) {
                affected_sliders |= (attacks::bishop_attacks(c_sq, occ_before) | attacks::bishop_attacks(c_sq, occ_after)) & surviving_diag;
            }
        }

        while (affected_sliders.any()) {
            const Square s_sq = affected_sliders.pop_lsb();
            const Piece sp = pos_after.piece_on(s_sq);
            const Color att_c = piece_color(sp);
            const int att_slot = threat_attacker_slot(piece_type(sp));
            assert(att_slot >= 0);

            const Bitboard opp_before = targets_before[static_cast<size_t>(~att_c)];
            const Bitboard opp_after  = targets_after[static_cast<size_t>(~att_c)];
            if ((kSliderRays.empty_mask[att_slot][sq_index(s_sq)] & (opp_before | opp_after).raw()) == 0ULL) continue;

            const Bitboard att_before = slider_attacks_by_slot(att_slot, s_sq, occ_before) & opp_before;
            const Bitboard att_after  = slider_attacks_by_slot(att_slot, s_sq, occ_after)  & opp_after;
            const Bitboard unchanged  = (att_before & att_after) & ~changed_sqs;

            Bitboard rem_hits = att_before & ~unchanged;
            Bitboard add_hits = att_after  & ~unchanged;

            // Cancel identical target type on the same changed square (e.g., same-type recapture)
            Bitboard overlap = rem_hits & add_hits;
            while (overlap.any()) {
                const Square o_sq = overlap.pop_lsb();
                if (threat_target_slot(piece_type(piece_before(o_sq))) == threat_target_slot(piece_type(pos_after.piece_on(o_sq)))) {
                    rem_hits.clear(o_sq);
                    add_hits.clear(o_sq);
                }
            }

            while (rem_hits.any()) {
                const Square to_sq = rem_hits.pop_lsb();
                const int tgt_slot = threat_target_slot(piece_type(piece_before(to_sq)));
                assert(tgt_slot >= 0);
                df.add_rem_threat(att_c, att_slot, s_sq, tgt_slot, to_sq);
            }
            while (add_hits.any()) {
                const Square to_sq = add_hits.pop_lsb();
                const int tgt_slot = threat_target_slot(piece_type(pos_after.piece_on(to_sq)));
                assert(tgt_slot >= 0);
                df.add_add_threat(att_c, att_slot, s_sq, tgt_slot, to_sq);
            }
        }
    }
}

// In-place PSQ DirtyFeatures extractor (zero-init/zero-copy: avoids clearing rem_threats/add_threats arrays)
constexpr void extract_psq_dirty_into(
    DirtyFeatures& df,
    Color mover_color,
    Piece moved_piece_before,
    Move m,
    const StateInfo& st) noexcept
{
    df.reset_psq();
    const Square   from = m.from_sq();
    const Square   to   = m.to_sq();
    const MoveFlag fl   = m.flags();

    if (piece_type(moved_piece_before) == PieceType::King) {
        if (mover_color == Color::White) df.white_king_moved = true;
        else                             df.black_king_moved = true;
    }

    // Castling (unified King-captures-Rook encoding: from=king origin, to=rook origin): remove original king/rook and place on target squares
    if (fl == MoveFlag::KingCastle || fl == MoveFlag::QueenCastle) {
        const bool ks = (fl == MoveFlag::KingCastle);
        const Square k_to = ks
            ? (mover_color == Color::White ? Square::g1 : Square::g8)
            : (mover_color == Color::White ? Square::c1 : Square::c8);
        const Square r_to = ks
            ? (mover_color == Color::White ? Square::f1 : Square::f8)
            : (mover_color == Color::White ? Square::d1 : Square::d8);
        const Square r_from = to;
        const Piece  rook   = make_piece(mover_color, PieceType::Rook);
        df.add_removed(moved_piece_before, from);
        df.add_removed(rook, r_from);
        df.add_added(moved_piece_before, k_to);
        df.add_added(rook, r_to);
        return;
    }

    // 1. Remove moved piece from origin square
    df.add_removed(moved_piece_before, from);

    // 2. Add placed piece on destination square (accounting for promotion)
    const Piece placed = m.is_promotion()
        ? make_piece(mover_color, m.promotion_type())
        : moved_piece_before;
    df.add_added(placed, to);

    // 3. Remove captured piece (normal capture or en passant)
    if (fl == MoveFlag::EnPassantCapture) {
        const Square cap_sq = (mover_color == Color::White)
            ? static_cast<Square>(sq_index(to) - 8U)
            : static_cast<Square>(sq_index(to) + 8U);
        df.add_removed(st.captured_piece, cap_sq);
    } else if (st.captured_piece != Piece::None) {
        df.add_removed(st.captured_piece, to);
    }
}

// Extract complete DirtyFeatures in-place (zero-copy)
inline void extract_dirty_features_into(
    DirtyFeatures& df,
    const Position& pos_after_move,
    Color mover_color,
    Piece moved_piece_before,
    Move m,
    const StateInfo& st) noexcept
{
    extract_psq_dirty_into(df, mover_color, moved_piece_before, m, st);
    populate_threat_deltas(pos_after_move, df);
}

// Extract PSQ-only DirtyFeatures (backward-compatible signature)
[[nodiscard]] constexpr DirtyFeatures extract_dirty_features(
    Color mover_color,
    Piece moved_piece_before,
    Move m,
    const StateInfo& st) noexcept
{
    DirtyFeatures df{};
    extract_psq_dirty_into(df, mover_color, moved_piece_before, m, st);
    return df;
}

// Extract complete DirtyFeatures (PSQ + perspective-independent slider threat deltas) immediately after make_move
[[nodiscard]] inline DirtyFeatures extract_dirty_features(
    const Position& pos_after_move,
    Color mover_color,
    Piece moved_piece_before,
    Move m,
    const StateInfo& st) noexcept
{
    DirtyFeatures df{};
    extract_dirty_features_into(df, pos_after_move, mover_color, moved_piece_before, m, st);
    return df;
}

// Extract all active global FT indices ([0..12287] PSQ + [12288..35583] Threats) for a perspective
inline void extract_active_features(const Position& pos, Color perspective, std::vector<int>& out) {
    out.clear();
    const Bitboard king_bb = pos.pieces(perspective, PieceType::King);
    if (king_bb.empty()) return;
    const Square ksq = king_bb.lsb();
    const int bucket = bullet_king_bucket(perspective, ksq);

    // 1. PSQ features [0..12287]
    for (Square sq : pos.occupancy()) {
        const Piece p = pos.piece_on(sq);
        out.push_back(bullet_feature_index(perspective, ksq, bucket, p, sq));
    }

    // 2. Slider Threat features [12288..35583]
    const Bitboard occ = pos.occupancy();
    const Bitboard targets[2] = {
        pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::White, PieceType::Rook) |
        pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::White, PieceType::Knight),
        pos.pieces(Color::Black, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Rook) |
        pos.pieces(Color::Black, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Knight)
    };
    constexpr PieceType kAttTypes[3] = { PieceType::Queen, PieceType::Rook, PieceType::Bishop };
    for (int c_idx = 0; c_idx < 2; ++c_idx) {
        const Color att_c = static_cast<Color>(c_idx);
        const Bitboard enemy_targets = targets[c_idx ^ 1];
        if (enemy_targets.empty()) continue;
        for (int att_slot = 0; att_slot < 3; ++att_slot) {
            Bitboard sliders = pos.pieces(att_c, kAttTypes[att_slot]);
            while (sliders.any()) {
                const Square from_sq = sliders.pop_lsb();
                Bitboard hits = slider_attacks_by_slot(att_slot, from_sq, occ) & enemy_targets;
                while (hits.any()) {
                    const Square to_sq = hits.pop_lsb();
                    const int tgt_slot = threat_target_slot(piece_type(pos.piece_on(to_sq)));
                    assert(tgt_slot >= 0);
                    out.push_back(static_cast<int>(kPsqInputDims) +
                                  threat_feature_index(perspective, ksq, att_c, att_slot, from_sq, tgt_slot, to_sq));
                }
            }
        }
    }
}

// ============================================================================
// 3. Full Network Parameters (Bullet 1.0 Quantized Layout)
// ============================================================================

struct alignas(64) NetworkParameters {
    // 1. PSQ Feature Transformer weights: int16_t[12288 * 1024] (25,165,824 B)
    alignas(64) std::array<int16_t, kPsqInputDims * kFtHalfDims> psq_ft_weights{};
    // 2. Slider Threat Feature Transformer weights: int16_t[23296 * 1024] (47,710,208 B)
    alignas(64) std::array<int16_t, kThreatInputDims * kFtHalfDims> threat_ft_weights{};
    // 3. Shared Feature Transformer biases: int16_t[1024] (2,048 B)
    alignas(64) std::array<int16_t, kFtHalfDims> ft_biases{};
    // 4. Output weights: int16_t[8][2048] (32,768 B, layout [bucket][0..1023=stm, 1024..2047=ntm])
    alignas(64) std::array<std::array<int16_t, 2 * kFtHalfDims>, kNumOutputBuckets> out_weights{};
    // 5. Output biases: int16_t[8] (16 B, quantized by kQA * kQB)
    alignas(64) std::array<int16_t, kNumOutputBuckets> out_biases{};
};

// ============================================================================
// 3.5 Endgame Scale Factor System
//     Covers: KNNK, insufficient material, wrong-colored bishop + rook pawn (KBPK),
//             pure opposite-colored bishops (OCB), heavy-piece OCB (KRB vs KRB / KQB vs KQB),
//             and rook + single pawn vs rook (KRPKR Philidor / rook pawn draws).
// ============================================================================
[[nodiscard]] inline int calculate_endgame_scale_factor(const Position& pos) noexcept {
    const Bitboard w_pawns   = pos.pieces(Color::White, PieceType::Pawn);
    const Bitboard b_pawns   = pos.pieces(Color::Black, PieceType::Pawn);
    const Bitboard w_knights = pos.pieces(Color::White, PieceType::Knight);
    const Bitboard b_knights = pos.pieces(Color::Black, PieceType::Knight);
    const Bitboard w_rooks   = pos.pieces(Color::White, PieceType::Rook);
    const Bitboard b_rooks   = pos.pieces(Color::Black, PieceType::Rook);
    const Bitboard w_queens  = pos.pieces(Color::White, PieceType::Queen);
    const Bitboard b_queens  = pos.pieces(Color::Black, PieceType::Queen);

    // Zero-popcount middlegame fast paths: none of rules (A)-(E) can trigger when
    // (1) both queens and rooks are present, or (2) pawns, knights, and heavy pieces are all present
    if (((w_queens | b_queens).any() && (w_rooks | b_rooks).any()) ||
        ((w_pawns | b_pawns).any() && (w_knights | b_knights).any() && (w_rooks | b_rooks | w_queens | b_queens).any()))
    {
        return 64;
    }

    const Bitboard w_bishops = pos.pieces(Color::White, PieceType::Bishop);
    const Bitboard b_bishops = pos.pieces(Color::Black, PieceType::Bishop);
    const int w_p_count = w_pawns.popcount();
    const int b_p_count = b_pawns.popcount();
    const int total_pawns = w_p_count + b_p_count;

    // ------------------------------------------------------------------------
    // (A) Pawnless special endgames (insufficient material / KNNK / two minors vs one minor / rook+minor theoretical draws)
    // ------------------------------------------------------------------------
    if (total_pawns == 0 && w_queens.empty() && b_queens.empty()) {
        const int w_minors = w_knights.popcount() + w_bishops.popcount();
        const int b_minors = b_knights.popcount() + b_bishops.popcount();

        if (w_rooks.empty() && b_rooks.empty()) {
            constexpr uint64_t kDarkSquares = 0xAA55AA55AA55AA55ULL;
            auto has_opp_bishops = [](Bitboard bb) noexcept -> bool {
                return (bb.raw() & kDarkSquares) != 0ULL && (bb.raw() & ~kDarkSquares) != 0ULL;
                };

            // KBK / KNK / KBKB (single minor vs single minor, same or opposite color): insufficient material draw
            if (w_minors <= 1 && b_minors <= 1) return 0;

            // Multiple same-colored bishops vs bare king (e.g. from promotion): cannot control opposite color complex, draw
            if ((w_knights.empty() && b_minors == 0 && !has_opp_bishops(w_bishops)) ||
                (b_knights.empty() && w_minors == 0 && !has_opp_bishops(b_bishops)))
            {
                return 0;
            }

            // KNNK (two knights vs bare king): cannot force checkmate against a lone king
            if ((w_knights.popcount() == 2 && w_bishops.empty() && b_minors == 0) ||
                (b_knights.popcount() == 2 && b_bishops.empty() && w_minors == 0))
            {
                return 0;
            }

            // KNN vs KB / KN (two knights vs single bishop or knight): theoretical draw
            if ((w_knights.popcount() == 2 && w_bishops.empty() && b_minors == 1) ||
                (b_knights.popcount() == 2 && b_bishops.empty() && w_minors == 1))
            {
                return 4;
            }

            // Two minors vs one minor: only opposite-colored bishop pair vs knight (KBB vs KN) is theoretically winning (full scale);
            // same-colored bishops vs knight, KBN vs KB / KBN vs KN / KBB vs KB are scaled down as drawish
            if ((w_minors == 2 && b_minors == 1) || (b_minors == 2 && w_minors == 1)) {
                const bool w_kbb_vs_kn = (w_bishops.popcount() == 2 && has_opp_bishops(w_bishops) && b_knights.popcount() == 1);
                const bool b_kbb_vs_kn = (b_bishops.popcount() == 2 && has_opp_bishops(b_bishops) && w_knights.popcount() == 1);
                if (!w_kbb_vs_kn && !b_kbb_vs_kn) {
                    return 8;
                }
            }
        }

        // KR vs KN / KR vs KB (rook vs single minor)
        if (w_rooks.popcount() == 1 && b_rooks.empty() && w_minors == 0 && b_minors == 1) {
            return b_bishops.any() ? 6 : 10;
        }
        if (b_rooks.popcount() == 1 && w_rooks.empty() && b_minors == 0 && w_minors == 1) {
            return w_bishops.any() ? 6 : 10;
        }

        // KRN vs KR / KRB vs KR (rook + minor vs rook)
        if (w_rooks.popcount() == 1 && b_rooks.popcount() == 1) {
            if ((w_minors == 1 && b_minors == 0) || (b_minors == 1 && w_minors == 0)) {
                return 16;
            }
        }
    }

    // ------------------------------------------------------------------------
    // (A2) Single minor vs single pawn (KB vs KP / KN vs KP): single minor cannot force mate, typically drawish
    // ------------------------------------------------------------------------
    if (total_pawns == 1 && w_queens.empty() && b_queens.empty() && w_rooks.empty() && b_rooks.empty()) {
        const int w_minors = w_knights.popcount() + w_bishops.popcount();
        const int b_minors = b_knights.popcount() + b_bishops.popcount();
        if ((w_minors == 1 && b_minors == 0 && w_p_count == 0 && b_p_count == 1) ||
            (b_minors == 1 && w_minors == 0 && b_p_count == 0 && w_p_count == 1))
        {
            return 8;
        }
    }

    // ------------------------------------------------------------------------
    // (B) Wrong-Colored Bishop & Rook Pawn Theoretical Draw (KBPK)
    // ------------------------------------------------------------------------

    {
        auto check_wrong_bishop = [&](Color superior, Color inferior) -> bool {
            if (pos.pieces(inferior, PieceType::Pawn).any() ||
                pos.pieces(inferior, PieceType::Knight).any() ||
                pos.pieces(inferior, PieceType::Bishop).any() ||
                pos.pieces(inferior, PieceType::Rook).any()   ||
                pos.pieces(inferior, PieceType::Queen).any())
            {
                return false;
            }
            if (pos.pieces(superior, PieceType::Knight).any() ||
                pos.pieces(superior, PieceType::Rook).any()   ||
                pos.pieces(superior, PieceType::Queen).any()  ||
                pos.pieces(superior, PieceType::Bishop).popcount() != 1)
            {
                return false;
            }

            const Bitboard sup_pawns = pos.pieces(superior, PieceType::Pawn);
            if (sup_pawns.empty()) return false;

            constexpr Bitboard a_file_bb(0x0101010101010101ULL);
            constexpr Bitboard h_file_bb(0x8080808080808080ULL);

            const bool all_a = (sup_pawns & ~a_file_bb).empty();
            const bool all_h = (sup_pawns & ~h_file_bb).empty();
            if (!all_a && !all_h) return false;

            const Square queening_sq = all_a
                ? (superior == Color::White ? Square::a8 : Square::a1)
                : (superior == Color::White ? Square::h8 : Square::h1);

            const Square bishop_sq = pos.pieces(superior, PieceType::Bishop).lsb();
            const bool b_dark = ((file_of(bishop_sq) + rank_of(bishop_sq)) & 1) == 0;
            const bool q_dark = ((file_of(queening_sq) + rank_of(queening_sq)) & 1) == 0;

            if (b_dark == q_dark) return false;

            const Square inf_ksq = pos.pieces(inferior, PieceType::King).lsb();
            const int king_dist = std::max(
                std::abs(static_cast<int>(file_of(inf_ksq)) - static_cast<int>(file_of(queening_sq))),
                std::abs(static_cast<int>(rank_of(inf_ksq)) - static_cast<int>(rank_of(queening_sq))));

            return (king_dist <= 2);
        };

        if (check_wrong_bishop(Color::White, Color::Black) ||
            check_wrong_bishop(Color::Black, Color::White))
        {
            return 0; // Wrong-colored bishop with rook pawn fortress: theoretical draw (scale 0)
        }
    }

    // ------------------------------------------------------------------------
    // (C) Pure Opposite-Colored Bishops Endgame (Opposite-Colored Bishops + Pawns)
    // ------------------------------------------------------------------------
    if (w_knights.empty() && b_knights.empty() &&
        w_rooks.empty() && b_rooks.empty() &&
        w_queens.empty() && b_queens.empty() &&
        w_bishops.popcount() == 1 && b_bishops.popcount() == 1)
    {
        const Square w_bsq = w_bishops.lsb();
        const Square b_bsq = b_bishops.lsb();
        const bool w_dark = ((file_of(w_bsq) + rank_of(w_bsq)) & 1) == 0;
        const bool b_dark = ((file_of(b_bsq) + rank_of(b_bsq)) & 1) == 0;

        if (w_dark != b_dark) {
            // Advanced pawn safeguard: when either side has advanced 6th/7th-rank pawns (such as passed pawns
            // on ranks 6-7 for White or ranks 2-3 for Black), bypass drawish OCB scaling and return full scale (64/64).
            const bool has_advanced_pawns =
                ((w_pawns & Bitboard(0x00FFFF0000000000ULL)).any() ||
                    (b_pawns & Bitboard(0x0000000000FFFF00ULL)).any());
            if (has_advanced_pawns) {
                return 64; // Full scale (64/64): bypass OCB drawish scaling
            }

            const int pawn_diff = std::abs(w_p_count - b_p_count);
            const Square w_ksq = pos.pieces(Color::White, PieceType::King).lsb();
            const Square b_ksq = pos.pieces(Color::Black, PieceType::King).lsb();

            int locked_pairs = 0;
            for (Square s : b_pawns) {
                const Square blocker = static_cast<Square>(sq_index(s) - 8U);
                if (sq_index(blocker) < 64U && w_pawns.test(blocker)) {
                    ++locked_pairs;
                }
            }

            bool adv_pawn_blockaded = false;
            if (b_pawns.test(Square::g2) && w_ksq == Square::g1) adv_pawn_blockaded = true;
            if (b_pawns.test(Square::h2) && w_ksq == Square::h1) adv_pawn_blockaded = true;
            if (b_pawns.test(Square::a2) && w_ksq == Square::a1) adv_pawn_blockaded = true;
            if (b_pawns.test(Square::b2) && w_ksq == Square::b1) adv_pawn_blockaded = true;
            if (w_pawns.test(Square::g7) && b_ksq == Square::g8) adv_pawn_blockaded = true;
            if (w_pawns.test(Square::h7) && b_ksq == Square::h8) adv_pawn_blockaded = true;
            if (w_pawns.test(Square::a7) && b_ksq == Square::a8) adv_pawn_blockaded = true;
            if (w_pawns.test(Square::b7) && b_ksq == Square::b8) adv_pawn_blockaded = true;

            if (pawn_diff == 0) {
                if (locked_pairs >= 1 || adv_pawn_blockaded) return 0; // Equal pawns with blockade/lock: dead draw (scale 0)
                if (total_pawns <= 4) return 2;
                return 8;
            }
            if (pawn_diff == 1) {
                if (locked_pairs >= 2) return 0; // At least two locked pawn pairs: impenetrable fortress (scale 0)
                if (locked_pairs >= 1 && adv_pawn_blockaded) return 0;
                if (locked_pairs >= 1) return 8;
                return 16;
            }
            if (pawn_diff == 2) {
                if (locked_pairs >= 3) return 0;
                if (locked_pairs >= 2) return 8;
                return 24;
            }
            return 40;
        }
    }

    // ------------------------------------------------------------------------
    // (D) Opposite-Colored Bishops with Heavy Pieces (KRB vs KRB / KQB vs KQB)
    // ------------------------------------------------------------------------
    if (w_knights.empty() && b_knights.empty() &&
        w_bishops.popcount() == 1 && b_bishops.popcount() == 1)
    {
        const Square w_bsq = w_bishops.lsb();
        const Square b_bsq = b_bishops.lsb();
        const bool w_dark = ((file_of(w_bsq) + rank_of(w_bsq)) & 1) == 0;
        const bool b_dark = ((file_of(b_bsq) + rank_of(b_bsq)) & 1) == 0;

        if (w_dark != b_dark) {
            if (w_queens.empty() && b_queens.empty() && w_rooks.popcount() == 1 && b_rooks.popcount() == 1) {
                const int pawn_diff = std::abs(w_p_count - b_p_count);
                if (pawn_diff <= 1) return 36;
                if (pawn_diff == 2) return 48;
            }
            if (w_rooks.empty() && b_rooks.empty() && w_queens.popcount() == 1 && b_queens.popcount() == 1) {
                const int pawn_diff = std::abs(w_p_count - b_p_count);
                if (pawn_diff <= 1) return 40;
            }
        }
    }

    // ------------------------------------------------------------------------
    // (E) Rook + Single Pawn vs Rook Endgame (KRPKR - Philidor defense & rook pawn draw)
    // ------------------------------------------------------------------------
    if (w_queens.empty() && b_queens.empty() &&
        w_knights.empty() && b_knights.empty() &&
        w_bishops.empty() && b_bishops.empty() &&
        w_rooks.popcount() == 1 && b_rooks.popcount() == 1)
    {
        auto check_krpkr = [&](Color superior, Color inferior) -> int {
            if (pos.pieces(inferior, PieceType::Pawn).any() ||
                pos.pieces(superior, PieceType::Pawn).popcount() != 1)
            {
                return 64;
            }

            const Square pawn_sq = pos.pieces(superior, PieceType::Pawn).lsb();
            const Square inf_ksq = pos.pieces(inferior, PieceType::King).lsb();
            const uint8_t p_file = file_of(pawn_sq);
            const uint8_t k_file = file_of(inf_ksq);

            if (p_file == 0U || p_file == 7U) {
                const Square q_sq = (p_file == 0U)
                    ? (superior == Color::White ? Square::a8 : Square::a1)
                    : (superior == Color::White ? Square::h8 : Square::h1);
                const int k_dist = std::max(
                    std::abs(static_cast<int>(file_of(inf_ksq)) - static_cast<int>(file_of(q_sq))),
                    std::abs(static_cast<int>(rank_of(inf_ksq)) - static_cast<int>(rank_of(q_sq))));
                if (k_dist <= 2) return 8;
            }

            if (p_file == k_file) {
                const uint8_t p_rank = rank_of(pawn_sq);
                const uint8_t k_rank = rank_of(inf_ksq);
                const bool king_in_front = (superior == Color::White) ? (k_rank > p_rank) : (k_rank < p_rank);
                if (king_in_front) {
                    return 16;
                }
            }

            return 64;
        };

        const int s_w = check_krpkr(Color::White, Color::Black);
        if (s_w < 64) return s_w;
        const int s_b = check_krpkr(Color::Black, Color::White);
        if (s_b < 64) return s_b;
    }

    return 64;
}

// 3.8 Finny Table (per-thread king-move incremental refresh cache, lock-free)
struct alignas(64) FinnyEntry {
    alignas(64) std::array<int16_t, kFtHalfDims> acc{};
    std::array<Bitboard, 12>                     piece_bbs{};
    bool                                         valid = false;
};

struct FinnyTable {
    // [perspective 2][h_flip 2][kNumInputBuckets]: avoids cache thrashing when king crosses the d/e file boundary
    std::array<std::array<std::array<FinnyEntry, kNumInputBuckets>, 2>, 2> entries{};
    uint64_t network_id = 0ULL;

    void clear() noexcept {
        for (auto& side : entries) {
            for (auto& flip : side) {
                for (auto& e : flip) {
                    e.valid = false;
                }
            }
        }
    }
};

// 4. Evaluator Core Class (binary loader, incremental accumulator, SCReLU forward inference)
// ============================================================================

class Evaluator {
public:
    Evaluator() : params_(std::make_unique<NetworkParameters>()) {
        init_deterministic_test_weights();
    }

    // Initialize deterministic non-zero test weights (used for self-test and incremental verification when no external .nnue file is loaded)
    void init_deterministic_test_weights() noexcept {
        uint64_t rng = 0x3C203E726A448AFAULL;
        auto next_val = [&]() noexcept -> uint64_t {
            rng ^= rng >> 12U;
            rng ^= rng << 25U;
            rng ^= rng >> 27U;
            return rng * 2685821657736338717ULL;
        };

        for (size_t i = 0; i < kFtHalfDims; ++i) {
            params_->ft_biases[i] = static_cast<int16_t>((next_val() % 65ULL) - 32ULL);
        }

        // Populate PSQ FT weights deterministically with distinct per-bucket, per-piece (including king), and per-square values
        constexpr int16_t kPieceBase[6] = {12, 34, 36, 52, 96, 18};
        for (size_t b = 0; b < kNumInputBuckets; ++b) {
            for (size_t side = 0; side < 2; ++side) {
                const int sign = (side == 0) ? 1 : -1;
                for (size_t pt = 0; pt < 6; ++pt) {
                    const int base = sign * kPieceBase[pt];
                    for (size_t sq = 0; sq < 64; ++sq) {
                        const size_t feat_idx = b * 768 + side * 384 + pt * 64 + sq;
                        int16_t* w_row = &params_->psq_ft_weights[feat_idx * kFtHalfDims];
                        const int center_bonus = 7 - static_cast<int>(
                            std::abs(static_cast<int>(sq & 7) - 3) + std::abs(static_cast<int>(sq >> 3) - 3));
                        for (size_t d = 0; d < kFtHalfDims; ++d) {
                            const int jitter = static_cast<int>(((feat_idx * 131 + d * 17) & 15)) - 7;
                            w_row[d] = static_cast<int16_t>(std::clamp(base + sign * center_bonus + jitter, -127, 127));
                        }
                    }
                }
            }
        }

        // Populate Threat FT weights deterministically with distinct non-zero per-ray, per-target, per-direction values
        for (size_t t_idx = 0; t_idx < kThreatInputDims; ++t_idx) {
            int16_t* w_row = &params_->threat_ft_weights[t_idx * kFtHalfDims];
            const int dir_sign = (t_idx < kNumSliderRays * kNumThreatTargets) ? 1 : -1;
            const int tgt_bonus = 8 + static_cast<int>((t_idx & 3U) * 5U);
            for (size_t d = 0; d < kFtHalfDims; ++d) {
                const int jitter = static_cast<int>((((t_idx + 17) * 97 + d * 29) & 31)) - 15;
                w_row[d] = static_cast<int16_t>(std::clamp(dir_sign * tgt_bonus + jitter, -127, 127));
            }
        }

        // Keep test output weights within Bullet AdamW clipping bounds (|w| <= 64 < 127)
        for (size_t ob = 0; ob < kNumOutputBuckets; ++ob) {
            auto& ow = params_->out_weights[ob];
            for (size_t i = 0; i < ow.size(); ++i) {
                ow[i] = static_cast<int16_t>((next_val() % 65ULL) - 32ULL);
            }
            params_->out_biases[ob] = static_cast<int16_t>((next_val() % 257ULL) - 128ULL);
        }

        ++network_id_;
    }

    // ------------------------------------------------------------------------
    // Unified in-memory network loader: accepts raw (72,910,864 B) or Bullet 64B-padded (72,910,912 B) binaries
    // ------------------------------------------------------------------------
    [[nodiscard]] bool load_network_from_memory(const void* data, size_t size) {
        network_loaded_ = false;
        if (data == nullptr || (size != kRawFileSize && size != kPaddedFileSize)) {
            return false;
        }

        const auto* bytes = static_cast<const uint8_t*>(data);
        size_t offset = 0;

        auto read_bytes = [&](void* dst, size_t n) -> bool {
            if (offset + n > kRawFileSize) return false;
            std::memcpy(dst, bytes + offset, n);
            offset += n;
            return true;
        };

        // Strictly matches Bullet 1.0 SavedFormat order: psq_ft_weights -> threat_ft_weights -> ft_biases -> out_weights -> out_biases
        if (!read_bytes(params_->psq_ft_weights.data(),    params_->psq_ft_weights.size() * sizeof(int16_t)))    return false;
        if (!read_bytes(params_->threat_ft_weights.data(), params_->threat_ft_weights.size() * sizeof(int16_t))) return false;
        if (!read_bytes(params_->ft_biases.data(),         params_->ft_biases.size() * sizeof(int16_t)))         return false;
        for (size_t b = 0; b < kNumOutputBuckets; ++b) {
            if (!read_bytes(params_->out_weights[b].data(), params_->out_weights[b].size() * sizeof(int16_t))) {
                return false;
            }
        }
        if (!read_bytes(params_->out_biases.data(), params_->out_biases.size() * sizeof(int16_t))) return false;

        assert(offset == kRawFileSize);
        ++network_id_;
        network_loaded_ = true;
        return true;
    }

    // Zero-copy load of embedded default NNUE weights from executable read-only resource section
    [[nodiscard]] bool load_embedded_network() {
#if !defined(_MSC_VER) && defined(SPARKFISH_EMBED_NNUE)
        const size_t emb_sz = static_cast<size_t>(::sparkfish_embedded_nnue_end - ::sparkfish_embedded_nnue_start);
        if (emb_sz > 0 && load_network_from_memory(::sparkfish_embedded_nnue_start, emb_sz)) {
            return true;
        }
#endif
#if defined(_WIN32)
        HMODULE h_mod = GetModuleHandleA(nullptr);
        HRSRC   h_res = FindResourceA(h_mod, MAKEINTRESOURCEA(101), RT_RCDATA);
        if (!h_res) return false;
        HGLOBAL h_data = LoadResource(h_mod, h_res);
        if (!h_data) return false;
        const void* ptr = LockResource(h_data);
        const DWORD sz = SizeofResource(h_mod, h_res);
        if (!ptr || sz == 0) return false;
        return load_network_from_memory(ptr, static_cast<size_t>(sz));
#else
        return false;
#endif
    }

    // External disk file loader (used for hot-swapping weights via EvalFile)
    [[nodiscard]] bool load_network(const std::string& path) {
        network_loaded_ = false;
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) return false;

        const std::streampos end_pos = ifs.tellg();
        if (end_pos <= 0) return false;
        const auto file_size = static_cast<size_t>(end_pos);
        if (file_size != kRawFileSize && file_size != kPaddedFileSize) {
            return false;
        }
        ifs.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(file_size);
        if (!ifs.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(file_size))) {
            return false;
        }
        return load_network_from_memory(buffer.data(), buffer.size());
    }

    // Export raw Bullet 1.0 binary network file (72,910,864 bytes) for local load_network() self-test verification
    [[nodiscard]] bool save_network(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;

        ofs.write(reinterpret_cast<const char*>(params_->psq_ft_weights.data()),
                  static_cast<std::streamsize>(params_->psq_ft_weights.size() * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(params_->threat_ft_weights.data()),
                  static_cast<std::streamsize>(params_->threat_ft_weights.size() * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(params_->ft_biases.data()),
                  static_cast<std::streamsize>(params_->ft_biases.size() * sizeof(int16_t)));
        for (size_t b = 0; b < kNumOutputBuckets; ++b) {
            ofs.write(reinterpret_cast<const char*>(params_->out_weights[b].data()),
                      static_cast<std::streamsize>(params_->out_weights[b].size() * sizeof(int16_t)));
        }
        ofs.write(reinterpret_cast<const char*>(params_->out_biases.data()),
                  static_cast<std::streamsize>(params_->out_biases.size() * sizeof(int16_t)));

        return ofs.good();
    }

    // ------------------------------------------------------------------------
    // Full Accumulator Refresh & Incremental Updates (synchronized with make_move / undo_move)
    // ------------------------------------------------------------------------

    // Helper: collect active threat weight row pointers for the given position and perspective
    size_t collect_active_threat_rows(
        const Position& pos,
        Color perspective,
        Square ksq,
        const int16_t** out_rows,
        size_t max_rows) const noexcept
    {
        size_t count = 0;
        const Bitboard occ = pos.occupancy();
        const Bitboard targets[2] = {
            pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::White, PieceType::Rook) |
            pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::White, PieceType::Knight),
            pos.pieces(Color::Black, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Rook) |
            pos.pieces(Color::Black, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Knight)
        };
        constexpr PieceType kAttTypes[3] = { PieceType::Queen, PieceType::Rook, PieceType::Bishop };
        for (int c_idx = 0; c_idx < 2; ++c_idx) {
            const Color att_c = static_cast<Color>(c_idx);
            const Bitboard enemy_targets = targets[c_idx ^ 1];
            if (enemy_targets.empty()) continue;
            for (int att_slot = 0; att_slot < 3; ++att_slot) {
                Bitboard sliders = pos.pieces(att_c, kAttTypes[att_slot]);
                while (sliders.any()) {
                    const Square from_sq = sliders.pop_lsb();
                    Bitboard hits = slider_attacks_by_slot(att_slot, from_sq, occ) & enemy_targets;
                    while (hits.any()) {
                        const Square to_sq = hits.pop_lsb();
                        const int tgt_slot = threat_target_slot(piece_type(pos.piece_on(to_sq)));
                        assert(tgt_slot >= 0);
                        if (count < max_rows) {
                            const int t_idx = threat_feature_index(perspective, ksq, att_c, att_slot, from_sq, tgt_slot, to_sq);
                            out_rows[count++] = &params_->threat_ft_weights[static_cast<size_t>(t_idx) * kFtHalfDims];
                        }
                    }
                }
            }
        }
        return count;
    }

    // Refresh a single perspective (White or Black): PSQ-only FinnyTable diff + fresh active slider threats
    void refresh_perspective(const Position& pos, Color perspective, Accumulator& acc, FinnyTable* ft = nullptr) const noexcept {
        const Bitboard king_bb = pos.pieces(perspective, PieceType::King);
        if (king_bb.empty()) return;
        const Square ksq    = king_bb.lsb();
        const int    bucket = bullet_king_bucket(perspective, ksq);
        const bool   h_flip = bullet_h_flip(perspective, ksq) != 0U;

        auto& vec = acc[perspective];

        const int16_t* threat_rows[128];
        const size_t num_threats = collect_active_threat_rows(pos, perspective, ksq, threat_rows, 128);

        if (ft != nullptr) {
            if (ft->network_id != network_id_) {
                ft->clear();
                ft->network_id = network_id_;
            }
            FinnyEntry& entry = ft->entries[static_cast<size_t>(perspective)][h_flip ? 1U : 0U][static_cast<size_t>(bucket)];
            if (!entry.valid) {
                entry.acc = params_->ft_biases;
                entry.piece_bbs.fill(Bitboard(0ULL));
                entry.valid = true;
            }

            const int16_t* rem_rows[32];
            const int16_t* add_rows[32];
            size_t num_rem = 0;
            size_t num_add = 0;

            for (size_t p_idx = 0; p_idx < 12; ++p_idx) {
                const Piece p = static_cast<Piece>(p_idx);
                const Bitboard cur_bb = pos.pieces(p);
                const Bitboard prev_bb = entry.piece_bbs[p_idx];
                if (cur_bb == prev_bb) continue;

                Bitboard removed = prev_bb & ~cur_bb;
                Bitboard added   = cur_bb & ~prev_bb;

                while (removed.any()) {
                    const Square sq = removed.pop_lsb();
                    const int feat_idx = bullet_feature_index(perspective, ksq, bucket, p, sq);
                    rem_rows[num_rem++] = &params_->psq_ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
                }
                while (added.any()) {
                    const Square sq = added.pop_lsb();
                    const int feat_idx = bullet_feature_index(perspective, ksq, bucket, p, sq);
                    add_rows[num_add++] = &params_->psq_ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
                }
                entry.piece_bbs[p_idx] = cur_bb;
            }

            if (num_rem > 0 || num_add > 0 || num_threats > 0) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
                // Prefetch first 512B block (8 cache lines) of active threat weight rows
                for (size_t t = 0; t < num_threats; ++t) {
                    const char* p = reinterpret_cast<const char*>(threat_rows[t]);
                    _mm_prefetch(p,       _MM_HINT_T0);
                    _mm_prefetch(p + 64,  _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                    _mm_prefetch(p + 384, _MM_HINT_T0);
                    _mm_prefetch(p + 448, _MM_HINT_T0);
                }
                // 8-ZMM register-blocked single pass (256 int16 = 512 bytes per iteration)
                for (size_t i = 0; i < kFtHalfDims; i += 256) {
                    if (i + 256 < kFtHalfDims) {
                        for (size_t t = 0; t < num_threats; ++t) {
                            const char* p = reinterpret_cast<const char*>(threat_rows[t] + i + 256);
                            _mm_prefetch(p,       _MM_HINT_T0);
                            _mm_prefetch(p + 64,  _MM_HINT_T0);
                            _mm_prefetch(p + 128, _MM_HINT_T0);
                            _mm_prefetch(p + 192, _MM_HINT_T0);
                            _mm_prefetch(p + 256, _MM_HINT_T0);
                            _mm_prefetch(p + 320, _MM_HINT_T0);
                            _mm_prefetch(p + 384, _MM_HINT_T0);
                            _mm_prefetch(p + 448, _MM_HINT_T0);
                        }
                    }
                    __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i]));
                    __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i + 32]));
                    __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i + 64]));
                    __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i + 96]));
                    __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i + 128]));
                    __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i + 160]));
                    __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i + 192]));
                    __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&entry.acc[i + 224]));
                    for (size_t r = 0; r < num_rem; ++r) {
                        const int16_t* w = rem_rows[r] + i;
                        a0 = _mm512_sub_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                        a1 = _mm512_sub_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                        a2 = _mm512_sub_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                        a3 = _mm512_sub_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
                        a4 = _mm512_sub_epi16(a4, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 128)));
                        a5 = _mm512_sub_epi16(a5, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 160)));
                        a6 = _mm512_sub_epi16(a6, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 192)));
                        a7 = _mm512_sub_epi16(a7, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 224)));
                    }
                    for (size_t a = 0; a < num_add; ++a) {
                        const int16_t* w = add_rows[a] + i;
                        a0 = _mm512_add_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                        a1 = _mm512_add_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                        a2 = _mm512_add_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                        a3 = _mm512_add_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
                        a4 = _mm512_add_epi16(a4, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 128)));
                        a5 = _mm512_add_epi16(a5, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 160)));
                        a6 = _mm512_add_epi16(a6, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 192)));
                        a7 = _mm512_add_epi16(a7, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 224)));
                    }
                    if (num_rem > 0 || num_add > 0) {
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i]),       a0);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i + 32]),  a1);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i + 64]),  a2);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i + 96]),  a3);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i + 128]), a4);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i + 160]), a5);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i + 192]), a6);
                        _mm512_store_si512(reinterpret_cast<__m512i*>(&entry.acc[i + 224]), a7);
                    }
                    for (size_t t = 0; t < num_threats; ++t) {
                        const int16_t* w = threat_rows[t] + i;
                        a0 = _mm512_add_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                        a1 = _mm512_add_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                        a2 = _mm512_add_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                        a3 = _mm512_add_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
                        a4 = _mm512_add_epi16(a4, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 128)));
                        a5 = _mm512_add_epi16(a5, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 160)));
                        a6 = _mm512_add_epi16(a6, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 192)));
                        a7 = _mm512_add_epi16(a7, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 224)));
                    }
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i]),       a0);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 32]),  a1);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 64]),  a2);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 96]),  a3);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 128]), a4);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 160]), a5);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 192]), a6);
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 224]), a7);
                }
#elif defined(__AVX2__)
                // Prefetch first 256B block of active threat weight rows (45.5 MiB table often misses L3)
                for (size_t t = 0; t < num_threats; ++t) {
                    const char* p = reinterpret_cast<const char*>(threat_rows[t]);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                }
                // 8-YMM register-blocked single pass: updates PSQ-only entry.acc, then adds active threats into target vec
                for (size_t i = 0; i < kFtHalfDims; i += 128) {
                    if (i + 128 < kFtHalfDims) {
                        for (size_t t = 0; t < num_threats; ++t) {
                            const char* p = reinterpret_cast<const char*>(threat_rows[t] + i + 128);
                            _mm_prefetch(p, _MM_HINT_T0);
                            _mm_prefetch(p + 64, _MM_HINT_T0);
                            _mm_prefetch(p + 128, _MM_HINT_T0);
                            _mm_prefetch(p + 192, _MM_HINT_T0);
                        }
                    }
                    __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i]));
                    __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 16]));
                    __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 32]));
                    __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 48]));
                    __m256i a4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 64]));
                    __m256i a5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 80]));
                    __m256i a6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 96]));
                    __m256i a7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 112]));
                    for (size_t r = 0; r < num_rem; ++r) {
                        const int16_t* w = rem_rows[r] + i;
                        a0 = _mm256_sub_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                        a1 = _mm256_sub_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                        a2 = _mm256_sub_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                        a3 = _mm256_sub_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
                        a4 = _mm256_sub_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
                        a5 = _mm256_sub_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
                        a6 = _mm256_sub_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
                        a7 = _mm256_sub_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
                    }
                    for (size_t a = 0; a < num_add; ++a) {
                        const int16_t* w = add_rows[a] + i;
                        a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                        a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                        a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                        a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
                        a4 = _mm256_add_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
                        a5 = _mm256_add_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
                        a6 = _mm256_add_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
                        a7 = _mm256_add_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
                    }
                    if (num_rem > 0 || num_add > 0) {
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i]),       a0);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 16]),  a1);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 32]),  a2);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 48]),  a3);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 64]),  a4);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 80]),  a5);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 96]),  a6);
                        _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 112]), a7);
                    }
                    for (size_t t = 0; t < num_threats; ++t) {
                        const int16_t* w = threat_rows[t] + i;
                        a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                        a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                        a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                        a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
                        a4 = _mm256_add_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
                        a5 = _mm256_add_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
                        a6 = _mm256_add_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
                        a7 = _mm256_add_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
                    }
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i]),       a0);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 16]),  a1);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 32]),  a2);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 48]),  a3);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 64]),  a4);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 80]),  a5);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 96]),  a6);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 112]), a7);
                }
#elif defined(__ARM_NEON) || defined(__aarch64__)
#if defined(__GNUC__) || defined(__clang__)
                for (size_t t = 0; t < num_threats; ++t) {
                    const char* p = reinterpret_cast<const char*>(threat_rows[t]);
                    __builtin_prefetch(p,      0, 3);
                    __builtin_prefetch(p + 64, 0, 3);
                }
#endif
                // 8-NEON-register blocked single pass (64 int16 = 128 bytes per iteration)
                for (size_t i = 0; i < kFtHalfDims; i += 64) {
#if defined(__GNUC__) || defined(__clang__)
                    if (i + 64 < kFtHalfDims) {
                        for (size_t t = 0; t < num_threats; ++t) {
                            const char* p = reinterpret_cast<const char*>(threat_rows[t] + i + 64);
                            __builtin_prefetch(p,      0, 3);
                            __builtin_prefetch(p + 64, 0, 3);
                        }
                    }
#endif
                    int16x8_t a0 = vld1q_s16(&entry.acc[i]);
                    int16x8_t a1 = vld1q_s16(&entry.acc[i + 8]);
                    int16x8_t a2 = vld1q_s16(&entry.acc[i + 16]);
                    int16x8_t a3 = vld1q_s16(&entry.acc[i + 24]);
                    int16x8_t a4 = vld1q_s16(&entry.acc[i + 32]);
                    int16x8_t a5 = vld1q_s16(&entry.acc[i + 40]);
                    int16x8_t a6 = vld1q_s16(&entry.acc[i + 48]);
                    int16x8_t a7 = vld1q_s16(&entry.acc[i + 56]);
                    for (size_t r = 0; r < num_rem; ++r) {
                        const int16_t* w = rem_rows[r] + i;
                        a0 = vsubq_s16(a0, vld1q_s16(w));
                        a1 = vsubq_s16(a1, vld1q_s16(w + 8));
                        a2 = vsubq_s16(a2, vld1q_s16(w + 16));
                        a3 = vsubq_s16(a3, vld1q_s16(w + 24));
                        a4 = vsubq_s16(a4, vld1q_s16(w + 32));
                        a5 = vsubq_s16(a5, vld1q_s16(w + 40));
                        a6 = vsubq_s16(a6, vld1q_s16(w + 48));
                        a7 = vsubq_s16(a7, vld1q_s16(w + 56));
                    }
                    for (size_t a = 0; a < num_add; ++a) {
                        const int16_t* w = add_rows[a] + i;
                        a0 = vaddq_s16(a0, vld1q_s16(w));
                        a1 = vaddq_s16(a1, vld1q_s16(w + 8));
                        a2 = vaddq_s16(a2, vld1q_s16(w + 16));
                        a3 = vaddq_s16(a3, vld1q_s16(w + 24));
                        a4 = vaddq_s16(a4, vld1q_s16(w + 32));
                        a5 = vaddq_s16(a5, vld1q_s16(w + 40));
                        a6 = vaddq_s16(a6, vld1q_s16(w + 48));
                        a7 = vaddq_s16(a7, vld1q_s16(w + 56));
                    }
                    if (num_rem > 0 || num_add > 0) {
                        vst1q_s16(&entry.acc[i],      a0);
                        vst1q_s16(&entry.acc[i + 8],  a1);
                        vst1q_s16(&entry.acc[i + 16], a2);
                        vst1q_s16(&entry.acc[i + 24], a3);
                        vst1q_s16(&entry.acc[i + 32], a4);
                        vst1q_s16(&entry.acc[i + 40], a5);
                        vst1q_s16(&entry.acc[i + 48], a6);
                        vst1q_s16(&entry.acc[i + 56], a7);
                    }
                    for (size_t t = 0; t < num_threats; ++t) {
                        const int16_t* w = threat_rows[t] + i;
                        a0 = vaddq_s16(a0, vld1q_s16(w));
                        a1 = vaddq_s16(a1, vld1q_s16(w + 8));
                        a2 = vaddq_s16(a2, vld1q_s16(w + 16));
                        a3 = vaddq_s16(a3, vld1q_s16(w + 24));
                        a4 = vaddq_s16(a4, vld1q_s16(w + 32));
                        a5 = vaddq_s16(a5, vld1q_s16(w + 40));
                        a6 = vaddq_s16(a6, vld1q_s16(w + 48));
                        a7 = vaddq_s16(a7, vld1q_s16(w + 56));
                    }
                    vst1q_s16(&vec[i],      a0);
                    vst1q_s16(&vec[i + 8],  a1);
                    vst1q_s16(&vec[i + 16], a2);
                    vst1q_s16(&vec[i + 24], a3);
                    vst1q_s16(&vec[i + 32], a4);
                    vst1q_s16(&vec[i + 40], a5);
                    vst1q_s16(&vec[i + 48], a6);
                    vst1q_s16(&vec[i + 56], a7);
                }
#else
                for (size_t r = 0; r < num_rem; ++r) {
                    const int16_t* w_row = rem_rows[r];
                    for (size_t i = 0; i < kFtHalfDims; ++i) {
                        entry.acc[i] = static_cast<int16_t>(entry.acc[i] - w_row[i]);
                    }
                }
                for (size_t a = 0; a < num_add; ++a) {
                    const int16_t* w_row = add_rows[a];
                    for (size_t i = 0; i < kFtHalfDims; ++i) {
                        entry.acc[i] = static_cast<int16_t>(entry.acc[i] + w_row[i]);
                    }
                }
                vec = entry.acc;
                for (size_t t = 0; t < num_threats; ++t) {
                    const int16_t* w_row = threat_rows[t];
                    for (size_t i = 0; i < kFtHalfDims; ++i) {
                        vec[i] = static_cast<int16_t>(vec[i] + w_row[i]);
                    }
                }
#endif
            } else {
                vec = entry.acc;
            }
        }
        else {
            const int16_t* all_rows[160];
            size_t num_rows = 0;
            for (Square sq : pos.occupancy()) {
                const Piece p = pos.piece_on(sq);
                const int feat_idx = bullet_feature_index(perspective, ksq, bucket, p, sq);
                all_rows[num_rows++] = &params_->psq_ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
            }
            for (size_t t = 0; t < num_threats; ++t) {
                all_rows[num_rows++] = threat_rows[t];
            }
#if defined(__AVX512F__) && defined(__AVX512BW__)
            for (size_t i = 0; i < kFtHalfDims; i += 128) {
                __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&params_->ft_biases[i]));
                __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&params_->ft_biases[i + 32]));
                __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&params_->ft_biases[i + 64]));
                __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&params_->ft_biases[i + 96]));
                for (size_t r = 0; r < num_rows; ++r) {
                    const int16_t* w = all_rows[r] + i;
                    a0 = _mm512_add_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                    a1 = _mm512_add_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                    a2 = _mm512_add_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                    a3 = _mm512_add_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
                }
                _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i]),      a0);
                _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 32]), a1);
                _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 64]), a2);
                _mm512_store_si512(reinterpret_cast<__m512i*>(&vec[i + 96]), a3);
            }
#elif defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 64) {
                __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&params_->ft_biases[i]));
                __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&params_->ft_biases[i + 16]));
                __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&params_->ft_biases[i + 32]));
                __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&params_->ft_biases[i + 48]));
                for (size_t r = 0; r < num_rows; ++r) {
                    const int16_t* w = all_rows[r] + i;
                    a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                    a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                    a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                    a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i]),      a0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 16]), a1);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 32]), a2);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 48]), a3);
            }
#elif defined(__ARM_NEON) || defined(__aarch64__)
            for (size_t i = 0; i < kFtHalfDims; i += 32) {
                int16x8_t a0 = vld1q_s16(&params_->ft_biases[i]);
                int16x8_t a1 = vld1q_s16(&params_->ft_biases[i + 8]);
                int16x8_t a2 = vld1q_s16(&params_->ft_biases[i + 16]);
                int16x8_t a3 = vld1q_s16(&params_->ft_biases[i + 24]);
                for (size_t r = 0; r < num_rows; ++r) {
                    const int16_t* w = all_rows[r] + i;
                    a0 = vaddq_s16(a0, vld1q_s16(w));
                    a1 = vaddq_s16(a1, vld1q_s16(w + 8));
                    a2 = vaddq_s16(a2, vld1q_s16(w + 16));
                    a3 = vaddq_s16(a3, vld1q_s16(w + 24));
                }
                vst1q_s16(&vec[i],      a0);
                vst1q_s16(&vec[i + 8],  a1);
                vst1q_s16(&vec[i + 16], a2);
                vst1q_s16(&vec[i + 24], a3);
            }
#else
            vec = params_->ft_biases;
            for (size_t r = 0; r < num_rows; ++r) {
                const int16_t* w_row = all_rows[r];
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    vec[i] = static_cast<int16_t>(vec[i] + w_row[i]);
                }
            }
#endif
        }

        if (perspective == Color::White) {
            acc.white_king_sq  = ksq;
            acc.white_bucket   = bucket;
            acc.computed_white = true;
        }
        else {
            acc.black_king_sq  = ksq;
            acc.black_bucket   = bucket;
            acc.computed_black = true;
        }
    }

    // Full refresh of both accumulator perspectives
    void refresh_accumulator(const Position& pos, Accumulator& acc, FinnyTable* ft = nullptr) const noexcept {
        refresh_perspective(pos, Color::White, acc, ft);
        refresh_perspective(pos, Color::Black, acc, ft);
    }

    // Fast incremental Accumulator update after make_move:
    // - Refresh a perspective only when uncomputed or when its king changed (bucket, h_flip);
    // - Otherwise apply int16_t feature deltas (including same-bucket/same-flip king moves).
    void update_on_make_move(
        const Position& pos_after_move,
        const DirtyFeatures& df,
        Accumulator& acc) const noexcept
    {
        // White perspective update
        if (!acc.computed_white) {
            refresh_perspective(pos_after_move, Color::White, acc);
        }
        else if (df.white_king_moved) {
            const Bitboard wk_bb = pos_after_move.pieces(Color::White, PieceType::King);
            if (wk_bb.empty() || king_bucket_changed(Color::White, acc.white_king_sq, wk_bb.lsb())) {
                refresh_perspective(pos_after_move, Color::White, acc);
            }
            else {
                apply_delta_perspective(Color::White, acc.white_king_sq, acc.white_bucket, df, acc.white, false);
                acc.white_king_sq = wk_bb.lsb();
            }
        }
        else {
            apply_delta_perspective(Color::White, acc.white_king_sq, acc.white_bucket, df, acc.white, false);
        }

        // Black perspective update
        if (!acc.computed_black) {
            refresh_perspective(pos_after_move, Color::Black, acc);
        }
        else if (df.black_king_moved) {
            const Bitboard bk_bb = pos_after_move.pieces(Color::Black, PieceType::King);
            if (bk_bb.empty() || king_bucket_changed(Color::Black, acc.black_king_sq, bk_bb.lsb())) {
                refresh_perspective(pos_after_move, Color::Black, acc);
            }
            else {
                apply_delta_perspective(Color::Black, acc.black_king_sq, acc.black_bucket, df, acc.black, false);
                acc.black_king_sq = bk_bb.lsb();
            }
        }
        else {
            apply_delta_perspective(Color::Black, acc.black_king_sq, acc.black_bucket, df, acc.black, false);
        }
    }

    // Zero-copy parent-to-child update: compute delta directly from parent accumulator into child, eliminating a 4 KB memcpy
    void update_on_make_move(
        const Position& pos_after_move,
        const DirtyFeatures& df,
        const Accumulator& parent,
        Accumulator& child,
        FinnyTable* ft = nullptr) const noexcept
    {
        if (!parent.computed_white) {
            refresh_perspective(pos_after_move, Color::White, child, ft);
        }
        else if (df.white_king_moved) {
            const Bitboard wk_bb = pos_after_move.pieces(Color::White, PieceType::King);
            if (wk_bb.empty() || king_bucket_changed(Color::White, parent.white_king_sq, wk_bb.lsb())) {
                refresh_perspective(pos_after_move, Color::White, child, ft);
            }
            else {
                child.white_king_sq  = wk_bb.lsb();
                child.white_bucket   = parent.white_bucket;
                child.computed_white = true;
                apply_delta_perspective(Color::White, parent.white_king_sq, parent.white_bucket, df, parent.white, child.white);
            }
        }
        else {
            child.white_king_sq  = parent.white_king_sq;
            child.white_bucket   = parent.white_bucket;
            child.computed_white = true;
            apply_delta_perspective(Color::White, parent.white_king_sq, parent.white_bucket, df, parent.white, child.white);
        }

        if (!parent.computed_black) {
            refresh_perspective(pos_after_move, Color::Black, child, ft);
        }
        else if (df.black_king_moved) {
            const Bitboard bk_bb = pos_after_move.pieces(Color::Black, PieceType::King);
            if (bk_bb.empty() || king_bucket_changed(Color::Black, parent.black_king_sq, bk_bb.lsb())) {
                refresh_perspective(pos_after_move, Color::Black, child, ft);
            }
            else {
                child.black_king_sq  = bk_bb.lsb();
                child.black_bucket   = parent.black_bucket;
                child.computed_black = true;
                apply_delta_perspective(Color::Black, parent.black_king_sq, parent.black_bucket, df, parent.black, child.black);
            }
        }
        else {
            child.black_king_sq  = parent.black_king_sq;
            child.black_bucket   = parent.black_bucket;
            child.computed_black = true;
            apply_delta_perspective(Color::Black, parent.black_king_sq, parent.black_bucket, df, parent.black, child.black);
        }
    }

    // Fast reverse Accumulator rollback after undo_move (or restore saved accumulator from stack)
    void update_on_undo_move(
        const Position& pos_after_undo,
        const DirtyFeatures& df,
        Accumulator& acc) const noexcept
    {
        if (!acc.computed_white) {
            refresh_perspective(pos_after_undo, Color::White, acc);
        }
        else if (df.white_king_moved) {
            const Bitboard wk_bb = pos_after_undo.pieces(Color::White, PieceType::King);
            if (wk_bb.empty() || king_bucket_changed(Color::White, acc.white_king_sq, wk_bb.lsb())) {
                refresh_perspective(pos_after_undo, Color::White, acc);
            }
            else {
                apply_delta_perspective(Color::White, acc.white_king_sq, acc.white_bucket, df, acc.white, true);
                acc.white_king_sq = wk_bb.lsb();
            }
        }
        else {
            apply_delta_perspective(Color::White, acc.white_king_sq, acc.white_bucket, df, acc.white, true);
        }

        if (!acc.computed_black) {
            refresh_perspective(pos_after_undo, Color::Black, acc);
        }
        else if (df.black_king_moved) {
            const Bitboard bk_bb = pos_after_undo.pieces(Color::Black, PieceType::King);
            if (bk_bb.empty() || king_bucket_changed(Color::Black, acc.black_king_sq, bk_bb.lsb())) {
                refresh_perspective(pos_after_undo, Color::Black, acc);
            }
            else {
                apply_delta_perspective(Color::Black, acc.black_king_sq, acc.black_bucket, df, acc.black, true);
                acc.black_king_sq = bk_bb.lsb();
            }
        }
        else {
            apply_delta_perspective(Color::Black, acc.black_king_sq, acc.black_bucket, df, acc.black, true);
        }
    }

    // Convenience wrapper: perform Position::make_move + incremental Accumulator update together
    void make_move_with_nnue(Position& pos, Move m, StateInfo& st, Accumulator& acc) const {
        const Color us    = pos.side_to_move();
        const Piece moved = pos.piece_on(m.from_sq());
        pos.make_move(m, st);
        const DirtyFeatures df = extract_dirty_features(pos, us, moved, m, st);
        update_on_make_move(pos, df, acc);
    }

    // Convenience wrapper: perform Position::undo_move + reverse Accumulator update together
    void undo_move_with_nnue(Position& pos, Move m, const StateInfo& st, Accumulator& acc) const noexcept {
        const Color us = ~pos.side_to_move();
        const Piece moved_before = m.is_castling()
            ? make_piece(us, PieceType::King)
            : (m.is_promotion() ? make_piece(us, PieceType::Pawn) : pos.piece_on(m.to_sq()));
        const DirtyFeatures df = extract_dirty_features(pos, us, moved_before, m, st);
        pos.undo_move(m, st);
        update_on_undo_move(pos, df, acc);
    }

    // ------------------------------------------------------------------------
    // Forward inference entry point: evaluate(pos, acc) (SCReLU + 8 output buckets)
    // ------------------------------------------------------------------------
    [[nodiscard]] int evaluate(const Position& pos, Accumulator& acc) const noexcept {
        if (!acc.computed_white) refresh_perspective(pos, Color::White, acc);
        if (!acc.computed_black) refresh_perspective(pos, Color::Black, acc);

        const Color us   = pos.side_to_move();
        const Color them = ~us;

        const auto& us_acc   = acc[us];
        const auto& them_acc = acc[them];

        const int bucket = select_output_bucket(pos.occupancy().popcount());
        const int16_t* us_w   = params_->out_weights[static_cast<size_t>(bucket)].data();
        const int16_t* them_w = us_w + kFtHalfDims;

        int64_t sum = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        // 4 independent int32 512-bit vector accumulators reduce to int64_t (bit-exact with scalar & AVX2)
        const __m512i zero   = _mm512_setzero_si512();
        const __m512i max_qa = _mm512_set1_epi16(static_cast<int16_t>(kQA));
        __m512i sum0 = zero;
        __m512i sum1 = zero;
        __m512i sum2 = zero;
        __m512i sum3 = zero;

        for (size_t i = 0; i < kFtHalfDims; i += 64) {
            const __m512i u0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const __m512i*>(&us_acc[i])), zero), max_qa);
            const __m512i u1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const __m512i*>(&us_acc[i + 32])), zero), max_qa);
            const __m512i t0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const __m512i*>(&them_acc[i])), zero), max_qa);
            const __m512i t1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(reinterpret_cast<const __m512i*>(&them_acc[i + 32])), zero), max_qa);

            const __m512i uw0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&us_w[i]));
            const __m512i uw1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&us_w[i + 32]));
            const __m512i tw0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&them_w[i]));
            const __m512i tw1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&them_w[i + 32]));

            sum0 = _mm512_add_epi32(sum0, _mm512_madd_epi16(_mm512_mullo_epi16(u0, uw0), u0));
            sum1 = _mm512_add_epi32(sum1, _mm512_madd_epi16(_mm512_mullo_epi16(u1, uw1), u1));
            sum2 = _mm512_add_epi32(sum2, _mm512_madd_epi16(_mm512_mullo_epi16(t0, tw0), t0));
            sum3 = _mm512_add_epi32(sum3, _mm512_madd_epi16(_mm512_mullo_epi16(t1, tw1), t1));
        }

        auto hsum_epi32_512_to_i64 = [](__m512i v) noexcept -> int64_t {
            const __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v));
            const __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v, 1));
            const __m512i s8 = _mm512_add_epi64(lo, hi);
            const __m256i s4 = _mm256_add_epi64(_mm512_castsi512_si256(s8), _mm512_extracti64x4_epi64(s8, 1));
            const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
            const __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
#if defined(__x86_64__) || defined(_M_X64)
            return static_cast<int64_t>(_mm_cvtsi128_si64(s1));
#else
            alignas(16) int64_t out[2];
            _mm_store_si128(reinterpret_cast<__m128i*>(out), s1);
            return out[0];
#endif
        };

        sum = hsum_epi32_512_to_i64(sum0) + hsum_epi32_512_to_i64(sum1)
            + hsum_epi32_512_to_i64(sum2) + hsum_epi32_512_to_i64(sum3);
#elif defined(__AVX2__)
        // 4 independent int32 vector accumulators reduce to int64_t (prevents int32 saturation and maximizes ILP)
        const __m256i zero   = _mm256_setzero_si256();
        const __m256i max_qa = _mm256_set1_epi16(static_cast<int16_t>(kQA));
        __m256i sum0 = zero;
        __m256i sum1 = zero;
        __m256i sum2 = zero;
        __m256i sum3 = zero;

        for (size_t i = 0; i < kFtHalfDims; i += 32) {
            const __m256i u0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&us_acc[i])), zero), max_qa);
            const __m256i u1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&us_acc[i + 16])), zero), max_qa);
            const __m256i t0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&them_acc[i])), zero), max_qa);
            const __m256i t1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&them_acc[i + 16])), zero), max_qa);

            const __m256i uw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&us_w[i]));
            const __m256i uw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&us_w[i + 16]));
            const __m256i tw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&them_w[i]));
            const __m256i tw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&them_w[i + 16]));

            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_mullo_epi16(u0, uw0), u0));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_mullo_epi16(u1, uw1), u1));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_mullo_epi16(t0, tw0), t0));
            sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_mullo_epi16(t1, tw1), t1));
        }

        auto hsum_epi32_to_i64 = [](__m256i v) noexcept -> int64_t {
            const __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v));
            const __m256i hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1));
            const __m256i s4 = _mm256_add_epi64(lo, hi);
            const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
            const __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
#if defined(__x86_64__) || defined(_M_X64)
            return static_cast<int64_t>(_mm_cvtsi128_si64(s1));
#else
            alignas(16) int64_t out[2];
            _mm_store_si128(reinterpret_cast<__m128i*>(out), s1);
            return out[0];
#endif
        };

        sum = hsum_epi32_to_i64(sum0) + hsum_epi32_to_i64(sum1)
            + hsum_epi32_to_i64(sum2) + hsum_epi32_to_i64(sum3);
#elif defined(__ARM_NEON) || defined(__aarch64__)
        // 4 independent int32x4_t accumulators reduce to int64_t (bit-exact with scalar, AVX2, and AVX-512)
        const int16x8_t zero   = vdupq_n_s16(0);
        const int16x8_t max_qa = vdupq_n_s16(static_cast<int16_t>(kQA));
        int32x4_t sum0 = vdupq_n_s32(0);
        int32x4_t sum1 = vdupq_n_s32(0);
        int32x4_t sum2 = vdupq_n_s32(0);
        int32x4_t sum3 = vdupq_n_s32(0);

        for (size_t i = 0; i < kFtHalfDims; i += 16) {
            const int16x8_t u0 = vminq_s16(vmaxq_s16(vld1q_s16(&us_acc[i]), zero), max_qa);
            const int16x8_t u1 = vminq_s16(vmaxq_s16(vld1q_s16(&us_acc[i + 8]), zero), max_qa);
            const int16x8_t t0 = vminq_s16(vmaxq_s16(vld1q_s16(&them_acc[i]), zero), max_qa);
            const int16x8_t t1 = vminq_s16(vmaxq_s16(vld1q_s16(&them_acc[i + 8]), zero), max_qa);

            const int16x8_t pu0 = vmulq_s16(u0, vld1q_s16(&us_w[i]));
            const int16x8_t pu1 = vmulq_s16(u1, vld1q_s16(&us_w[i + 8]));
            const int16x8_t pt0 = vmulq_s16(t0, vld1q_s16(&them_w[i]));
            const int16x8_t pt1 = vmulq_s16(t1, vld1q_s16(&them_w[i + 8]));

            sum0 = vmlal_s16(sum0, vget_low_s16(pu0),  vget_low_s16(u0));
            sum1 = vmlal_s16(sum1, vget_high_s16(pu0), vget_high_s16(u0));
            sum0 = vmlal_s16(sum0, vget_low_s16(pu1),  vget_low_s16(u1));
            sum1 = vmlal_s16(sum1, vget_high_s16(pu1), vget_high_s16(u1));

            sum2 = vmlal_s16(sum2, vget_low_s16(pt0),  vget_low_s16(t0));
            sum3 = vmlal_s16(sum3, vget_high_s16(pt0), vget_high_s16(t0));
            sum2 = vmlal_s16(sum2, vget_low_s16(pt1),  vget_low_s16(t1));
            sum3 = vmlal_s16(sum3, vget_high_s16(pt1), vget_high_s16(t1));
        }

        auto hsum_s32_to_i64 = [](int32x4_t v) noexcept -> int64_t {
            const int64x2_t s2 = vpaddlq_s32(v);
            return static_cast<int64_t>(vgetq_lane_s64(s2, 0)) +
                   static_cast<int64_t>(vgetq_lane_s64(s2, 1));
        };

        sum = hsum_s32_to_i64(sum0) + hsum_s32_to_i64(sum1)
            + hsum_s32_to_i64(sum2) + hsum_s32_to_i64(sum3);
#else
        for (size_t i = 0; i < kFtHalfDims; ++i) {
            const int64_t u = static_cast<int64_t>(std::clamp<int32_t>(us_acc[i],   0, kQA));
            const int64_t t = static_cast<int64_t>(std::clamp<int32_t>(them_acc[i], 0, kQA));
            sum += u * u * static_cast<int64_t>(us_w[i]);
            sum += t * t * static_cast<int64_t>(them_w[i]);
        }
#endif

        int cp = static_cast<int>(
            ((sum / static_cast<int64_t>(kQA)) + static_cast<int64_t>(params_->out_biases[static_cast<size_t>(bucket)]))
            * kEvalScale / (static_cast<int64_t>(kQA) * static_cast<int64_t>(kQB)));

        // Endgame scale factor adjustment
        const int scale = calculate_endgame_scale_factor(pos);
        if (scale < 64) {
            cp = (cp * scale) / 64;
        }

        // 50-move smooth damping is applied in search.hpp after extracting raw_eval to avoid polluting TT static eval cache
        return cp;
    }

    [[nodiscard]] const NetworkParameters& parameters() const noexcept { return *params_; }
    [[nodiscard]] bool is_network_loaded() const noexcept { return network_loaded_; }

    // Deep-copy read-only network parameters on the calling thread's local NUMA node (First-Touch)
    [[nodiscard]] std::shared_ptr<Evaluator> clone() const {
        auto copy = std::make_shared<Evaluator>();
        *copy->params_        = *params_;
        copy->network_loaded_ = network_loaded_;
        copy->network_id_     = network_id_;
        return copy;
    }

    // Zero-copy single-pass vectorized fused kernel: reads baseline from src, applies PSQ + Threat deltas, and writes directly to dst
    void apply_delta_perspective(
        Color perspective,
        Square ksq,
        int bucket,
        const DirtyFeatures& df,
        const std::array<int16_t, kFtHalfDims>& src,
        std::array<int16_t, kFtHalfDims>& dst) const noexcept
    {
        // Fast paths when no slider threats changed (very common for pawn/knight/king moves)
        if (df.num_rem_threats == 0 && df.num_add_threats == 0) {
            if (df.num_removed == 1 && df.num_added == 1) {
                const int feat_rem0 = bullet_feature_index(perspective, ksq, bucket, df.removed[0].piece, df.removed[0].sq);
                const int16_t* w_rem0 = &params_->psq_ft_weights[static_cast<size_t>(feat_rem0) * kFtHalfDims];
                const int feat_add0 = bullet_feature_index(perspective, ksq, bucket, df.added[0].piece, df.added[0].sq);
                const int16_t* w_add0 = &params_->psq_ft_weights[static_cast<size_t>(feat_add0) * kFtHalfDims];

#if defined(__AVX512F__) && defined(__AVX512BW__)
                for (size_t i = 0; i < kFtHalfDims; i += 256) {
                    __m512i s0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i]));
                    __m512i s1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 32]));
                    __m512i s2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 64]));
                    __m512i s3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 96]));
                    __m512i s4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 128]));
                    __m512i s5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 160]));
                    __m512i s6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 192]));
                    __m512i s7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 224]));
                    s0 = _mm512_sub_epi16(s0, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i])));
                    s1 = _mm512_sub_epi16(s1, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 32])));
                    s2 = _mm512_sub_epi16(s2, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 64])));
                    s3 = _mm512_sub_epi16(s3, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 96])));
                    s4 = _mm512_sub_epi16(s4, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 128])));
                    s5 = _mm512_sub_epi16(s5, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 160])));
                    s6 = _mm512_sub_epi16(s6, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 192])));
                    s7 = _mm512_sub_epi16(s7, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 224])));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i]),       _mm512_add_epi16(s0, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i]))));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 32]),  _mm512_add_epi16(s1, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 32]))));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 64]),  _mm512_add_epi16(s2, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 64]))));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 96]),  _mm512_add_epi16(s3, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 96]))));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 128]), _mm512_add_epi16(s4, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 128]))));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 160]), _mm512_add_epi16(s5, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 160]))));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 192]), _mm512_add_epi16(s6, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 192]))));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 224]), _mm512_add_epi16(s7, _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 224]))));
                }
#elif defined(__AVX2__)
                for (size_t i = 0; i < kFtHalfDims; i += 128) {
                    __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i]));
                    __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 16]));
                    __m256i s2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 32]));
                    __m256i s3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 48]));
                    __m256i s4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 64]));
                    __m256i s5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 80]));
                    __m256i s6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 96]));
                    __m256i s7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 112]));
                    s0 = _mm256_sub_epi16(s0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i])));
                    s1 = _mm256_sub_epi16(s1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 16])));
                    s2 = _mm256_sub_epi16(s2, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 32])));
                    s3 = _mm256_sub_epi16(s3, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 48])));
                    s4 = _mm256_sub_epi16(s4, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 64])));
                    s5 = _mm256_sub_epi16(s5, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 80])));
                    s6 = _mm256_sub_epi16(s6, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 96])));
                    s7 = _mm256_sub_epi16(s7, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 112])));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]),       _mm256_add_epi16(s0, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i]))));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]),  _mm256_add_epi16(s1, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 16]))));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 32]),  _mm256_add_epi16(s2, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 32]))));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 48]),  _mm256_add_epi16(s3, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 48]))));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 64]),  _mm256_add_epi16(s4, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 64]))));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 80]),  _mm256_add_epi16(s5, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 80]))));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 96]),  _mm256_add_epi16(s6, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 96]))));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 112]), _mm256_add_epi16(s7, _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 112]))));
                }
#elif defined(__ARM_NEON) || defined(__aarch64__)
                for (size_t i = 0; i < kFtHalfDims; i += 64) {
                    int16x8_t s0 = vsubq_s16(vld1q_s16(&src[i]),      vld1q_s16(&w_rem0[i]));
                    int16x8_t s1 = vsubq_s16(vld1q_s16(&src[i + 8]),  vld1q_s16(&w_rem0[i + 8]));
                    int16x8_t s2 = vsubq_s16(vld1q_s16(&src[i + 16]), vld1q_s16(&w_rem0[i + 16]));
                    int16x8_t s3 = vsubq_s16(vld1q_s16(&src[i + 24]), vld1q_s16(&w_rem0[i + 24]));
                    int16x8_t s4 = vsubq_s16(vld1q_s16(&src[i + 32]), vld1q_s16(&w_rem0[i + 32]));
                    int16x8_t s5 = vsubq_s16(vld1q_s16(&src[i + 40]), vld1q_s16(&w_rem0[i + 40]));
                    int16x8_t s6 = vsubq_s16(vld1q_s16(&src[i + 48]), vld1q_s16(&w_rem0[i + 48]));
                    int16x8_t s7 = vsubq_s16(vld1q_s16(&src[i + 56]), vld1q_s16(&w_rem0[i + 56]));
                    vst1q_s16(&dst[i],      vaddq_s16(s0, vld1q_s16(&w_add0[i])));
                    vst1q_s16(&dst[i + 8],  vaddq_s16(s1, vld1q_s16(&w_add0[i + 8])));
                    vst1q_s16(&dst[i + 16], vaddq_s16(s2, vld1q_s16(&w_add0[i + 16])));
                    vst1q_s16(&dst[i + 24], vaddq_s16(s3, vld1q_s16(&w_add0[i + 24])));
                    vst1q_s16(&dst[i + 32], vaddq_s16(s4, vld1q_s16(&w_add0[i + 32])));
                    vst1q_s16(&dst[i + 40], vaddq_s16(s5, vld1q_s16(&w_add0[i + 40])));
                    vst1q_s16(&dst[i + 48], vaddq_s16(s6, vld1q_s16(&w_add0[i + 48])));
                    vst1q_s16(&dst[i + 56], vaddq_s16(s7, vld1q_s16(&w_add0[i + 56])));
                }
#else
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    dst[i] = static_cast<int16_t>(src[i] - w_rem0[i] + w_add0[i]);
                }
#endif
                return;
            }

            if (df.num_removed == 2 && df.num_added == 1) {
                const int feat_rem0 = bullet_feature_index(perspective, ksq, bucket, df.removed[0].piece, df.removed[0].sq);
                const int16_t* w_rem0 = &params_->psq_ft_weights[static_cast<size_t>(feat_rem0) * kFtHalfDims];
                const int feat_rem1 = bullet_feature_index(perspective, ksq, bucket, df.removed[1].piece, df.removed[1].sq);
                const int16_t* w_rem1 = &params_->psq_ft_weights[static_cast<size_t>(feat_rem1) * kFtHalfDims];
                const int feat_add0 = bullet_feature_index(perspective, ksq, bucket, df.added[0].piece, df.added[0].sq);
                const int16_t* w_add0 = &params_->psq_ft_weights[static_cast<size_t>(feat_add0) * kFtHalfDims];

#if defined(__AVX512F__) && defined(__AVX512BW__)
                for (size_t i = 0; i < kFtHalfDims; i += 128) {
                    __m512i s0  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i]));
                    __m512i s1  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 32]));
                    __m512i s2  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 64]));
                    __m512i s3  = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 96]));
                    __m512i r00 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i]));
                    __m512i r01 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 32]));
                    __m512i r02 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 64]));
                    __m512i r03 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem0[i + 96]));
                    __m512i r10 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem1[i]));
                    __m512i r11 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem1[i + 32]));
                    __m512i r12 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem1[i + 64]));
                    __m512i r13 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_rem1[i + 96]));
                    __m512i a00 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i]));
                    __m512i a01 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 32]));
                    __m512i a02 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 64]));
                    __m512i a03 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&w_add0[i + 96]));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i]),      _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(s0, r00), r10), a00));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 32]), _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(s1, r01), r11), a01));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 64]), _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(s2, r02), r12), a02));
                    _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 96]), _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(s3, r03), r13), a03));
                }
#elif defined(__AVX2__)
                for (size_t i = 0; i < kFtHalfDims; i += 64) {
                    __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i]));
                    __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 16]));
                    __m256i s2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 32]));
                    __m256i s3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 48]));
                    __m256i r00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i]));
                    __m256i r01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 16]));
                    __m256i r02 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 32]));
                    __m256i r03 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem0[i + 48]));
                    __m256i r10 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem1[i]));
                    __m256i r11 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem1[i + 16]));
                    __m256i r12 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem1[i + 32]));
                    __m256i r13 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_rem1[i + 48]));
                    __m256i a00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i]));
                    __m256i a01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 16]));
                    __m256i a02 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 32]));
                    __m256i a03 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w_add0[i + 48]));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]),      _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s0, r00), r10), a00));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s1, r01), r11), a01));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 32]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s2, r02), r12), a02));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 48]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s3, r03), r13), a03));
                }
#elif defined(__ARM_NEON) || defined(__aarch64__)
                for (size_t i = 0; i < kFtHalfDims; i += 32) {
                    int16x8_t s0 = vsubq_s16(vsubq_s16(vld1q_s16(&src[i]),      vld1q_s16(&w_rem0[i])),      vld1q_s16(&w_rem1[i]));
                    int16x8_t s1 = vsubq_s16(vsubq_s16(vld1q_s16(&src[i + 8]),  vld1q_s16(&w_rem0[i + 8])),  vld1q_s16(&w_rem1[i + 8]));
                    int16x8_t s2 = vsubq_s16(vsubq_s16(vld1q_s16(&src[i + 16]), vld1q_s16(&w_rem0[i + 16])), vld1q_s16(&w_rem1[i + 16]));
                    int16x8_t s3 = vsubq_s16(vsubq_s16(vld1q_s16(&src[i + 24]), vld1q_s16(&w_rem0[i + 24])), vld1q_s16(&w_rem1[i + 24]));
                    vst1q_s16(&dst[i],      vaddq_s16(s0, vld1q_s16(&w_add0[i])));
                    vst1q_s16(&dst[i + 8],  vaddq_s16(s1, vld1q_s16(&w_add0[i + 8])));
                    vst1q_s16(&dst[i + 16], vaddq_s16(s2, vld1q_s16(&w_add0[i + 16])));
                    vst1q_s16(&dst[i + 24], vaddq_s16(s3, vld1q_s16(&w_add0[i + 24])));
                }
#else
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    dst[i] = static_cast<int16_t>(src[i] - w_rem0[i] - w_rem1[i] + w_add0[i]);
                }
#endif
                return;
            }
        }

        // General single-pass register-blocked fused kernel (PSQ + Slider Threats combined)
        const int16_t* rem_rows[DirtyFeatures::kMaxChanged + DirtyFeatures::kMaxThreatChanged];
        const int16_t* add_rows[DirtyFeatures::kMaxChanged + DirtyFeatures::kMaxThreatChanged];
        size_t num_rem = 0;
        size_t num_add = 0;

        for (size_t r = 0; r < df.num_removed; ++r) {
            const int feat_idx = bullet_feature_index(perspective, ksq, bucket, df.removed[r].piece, df.removed[r].sq);
            rem_rows[num_rem++] = &params_->psq_ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
        }
        for (size_t t = 0; t < df.num_rem_threats; ++t) {
            const ThreatDelta td = df.rem_threats[t];
            const int t_idx = threat_feature_index(perspective, ksq, td.att_color(), td.att_slot(), td.from_sq(), td.tgt_slot(), td.to_sq());
            rem_rows[num_rem++] = &params_->threat_ft_weights[static_cast<size_t>(t_idx) * kFtHalfDims];
        }
        for (size_t a = 0; a < df.num_added; ++a) {
            const int feat_idx = bullet_feature_index(perspective, ksq, bucket, df.added[a].piece, df.added[a].sq);
            add_rows[num_add++] = &params_->psq_ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
        }
        for (size_t t = 0; t < df.num_add_threats; ++t) {
            const ThreatDelta td = df.add_threats[t];
            const int t_idx = threat_feature_index(perspective, ksq, td.att_color(), td.att_slot(), td.from_sq(), td.tgt_slot(), td.to_sq());
            add_rows[num_add++] = &params_->threat_ft_weights[static_cast<size_t>(t_idx) * kFtHalfDims];
        }

#if defined(__AVX512F__) && defined(__AVX512BW__)
        // Prefetch first 512B block (8 cache lines) of threat weight rows
        for (size_t r = df.num_removed; r < num_rem; ++r) {
            const char* p = reinterpret_cast<const char*>(rem_rows[r]);
            _mm_prefetch(p,       _MM_HINT_T0);
            _mm_prefetch(p + 64,  _MM_HINT_T0);
            _mm_prefetch(p + 128, _MM_HINT_T0);
            _mm_prefetch(p + 192, _MM_HINT_T0);
            _mm_prefetch(p + 256, _MM_HINT_T0);
            _mm_prefetch(p + 320, _MM_HINT_T0);
            _mm_prefetch(p + 384, _MM_HINT_T0);
            _mm_prefetch(p + 448, _MM_HINT_T0);
        }
        for (size_t a = df.num_added; a < num_add; ++a) {
            const char* p = reinterpret_cast<const char*>(add_rows[a]);
            _mm_prefetch(p,       _MM_HINT_T0);
            _mm_prefetch(p + 64,  _MM_HINT_T0);
            _mm_prefetch(p + 128, _MM_HINT_T0);
            _mm_prefetch(p + 192, _MM_HINT_T0);
            _mm_prefetch(p + 256, _MM_HINT_T0);
            _mm_prefetch(p + 320, _MM_HINT_T0);
            _mm_prefetch(p + 384, _MM_HINT_T0);
            _mm_prefetch(p + 448, _MM_HINT_T0);
        }

        // 8-ZMM register-blocked single pass (256 int16 = 512 bytes per iteration) with next-block pipelined prefetch
        for (size_t i = 0; i < kFtHalfDims; i += 256) {
            if (i + 256 < kFtHalfDims) {
                for (size_t r = df.num_removed; r < num_rem; ++r) {
                    const char* p = reinterpret_cast<const char*>(rem_rows[r] + i + 256);
                    _mm_prefetch(p,       _MM_HINT_T0);
                    _mm_prefetch(p + 64,  _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                    _mm_prefetch(p + 384, _MM_HINT_T0);
                    _mm_prefetch(p + 448, _MM_HINT_T0);
                }
                for (size_t a = df.num_added; a < num_add; ++a) {
                    const char* p = reinterpret_cast<const char*>(add_rows[a] + i + 256);
                    _mm_prefetch(p,       _MM_HINT_T0);
                    _mm_prefetch(p + 64,  _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                    _mm_prefetch(p + 256, _MM_HINT_T0);
                    _mm_prefetch(p + 320, _MM_HINT_T0);
                    _mm_prefetch(p + 384, _MM_HINT_T0);
                    _mm_prefetch(p + 448, _MM_HINT_T0);
                }
            }
            __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i]));
            __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 32]));
            __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 64]));
            __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 96]));
            __m512i a4 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 128]));
            __m512i a5 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 160]));
            __m512i a6 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 192]));
            __m512i a7 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&src[i + 224]));
            for (size_t r = 0; r < num_rem; ++r) {
                const int16_t* w = rem_rows[r] + i;
                a0 = _mm512_sub_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                a1 = _mm512_sub_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                a2 = _mm512_sub_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                a3 = _mm512_sub_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
                a4 = _mm512_sub_epi16(a4, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 128)));
                a5 = _mm512_sub_epi16(a5, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 160)));
                a6 = _mm512_sub_epi16(a6, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 192)));
                a7 = _mm512_sub_epi16(a7, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 224)));
            }
            for (size_t a = 0; a < num_add; ++a) {
                const int16_t* w = add_rows[a] + i;
                a0 = _mm512_add_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                a1 = _mm512_add_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                a2 = _mm512_add_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                a3 = _mm512_add_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
                a4 = _mm512_add_epi16(a4, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 128)));
                a5 = _mm512_add_epi16(a5, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 160)));
                a6 = _mm512_add_epi16(a6, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 192)));
                a7 = _mm512_add_epi16(a7, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 224)));
            }
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i]),       a0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 32]),  a1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 64]),  a2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 96]),  a3);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 128]), a4);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 160]), a5);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 192]), a6);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&dst[i + 224]), a7);
        }
#elif defined(__AVX2__)
        // Prefetch first 256B block (4 cache lines) of threat weight rows (45.5 MiB table often misses 16 MiB L3)
        for (size_t r = df.num_removed; r < num_rem; ++r) {
            const char* p = reinterpret_cast<const char*>(rem_rows[r]);
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p + 64, _MM_HINT_T0);
            _mm_prefetch(p + 128, _MM_HINT_T0);
            _mm_prefetch(p + 192, _MM_HINT_T0);
        }
        for (size_t a = df.num_added; a < num_add; ++a) {
            const char* p = reinterpret_cast<const char*>(add_rows[a]);
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p + 64, _MM_HINT_T0);
            _mm_prefetch(p + 128, _MM_HINT_T0);
            _mm_prefetch(p + 192, _MM_HINT_T0);
        }

        // 8-YMM register-blocked single pass (128 int16 = 256 bytes per iteration) with next-block pipelined prefetch
        for (size_t i = 0; i < kFtHalfDims; i += 128) {
            if (i + 128 < kFtHalfDims) {
                for (size_t r = df.num_removed; r < num_rem; ++r) {
                    const char* p = reinterpret_cast<const char*>(rem_rows[r] + i + 128);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                }
                for (size_t a = df.num_added; a < num_add; ++a) {
                    const char* p = reinterpret_cast<const char*>(add_rows[a] + i + 128);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p + 64, _MM_HINT_T0);
                    _mm_prefetch(p + 128, _MM_HINT_T0);
                    _mm_prefetch(p + 192, _MM_HINT_T0);
                }
            }
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i]));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 16]));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 32]));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 48]));
            __m256i a4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 64]));
            __m256i a5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 80]));
            __m256i a6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 96]));
            __m256i a7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 112]));
            for (size_t r = 0; r < num_rem; ++r) {
                const int16_t* w = rem_rows[r] + i;
                a0 = _mm256_sub_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_sub_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                a2 = _mm256_sub_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                a3 = _mm256_sub_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
                a4 = _mm256_sub_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
                a5 = _mm256_sub_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
                a6 = _mm256_sub_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
                a7 = _mm256_sub_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
            }
            for (size_t a = 0; a < num_add; ++a) {
                const int16_t* w = add_rows[a] + i;
                a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
                a4 = _mm256_add_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
                a5 = _mm256_add_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
                a6 = _mm256_add_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
                a7 = _mm256_add_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]),       a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]),  a1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 32]),  a2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 48]),  a3);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 64]),  a4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 80]),  a5);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 96]),  a6);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 112]), a7);
        }
#elif defined(__ARM_NEON) || defined(__aarch64__)
#if defined(__GNUC__) || defined(__clang__)
        for (size_t r = df.num_removed; r < num_rem; ++r) {
            const char* p = reinterpret_cast<const char*>(rem_rows[r]);
            __builtin_prefetch(p,      0, 3);
            __builtin_prefetch(p + 64, 0, 3);
        }
        for (size_t a = df.num_added; a < num_add; ++a) {
            const char* p = reinterpret_cast<const char*>(add_rows[a]);
            __builtin_prefetch(p,      0, 3);
            __builtin_prefetch(p + 64, 0, 3);
        }
#endif
        // 8-NEON-register blocked single pass (64 int16 = 128 bytes per iteration) with pipelined prefetch
        for (size_t i = 0; i < kFtHalfDims; i += 64) {
#if defined(__GNUC__) || defined(__clang__)
            if (i + 64 < kFtHalfDims) {
                for (size_t r = df.num_removed; r < num_rem; ++r) {
                    const char* p = reinterpret_cast<const char*>(rem_rows[r] + i + 64);
                    __builtin_prefetch(p,      0, 3);
                    __builtin_prefetch(p + 64, 0, 3);
                }
                for (size_t a = df.num_added; a < num_add; ++a) {
                    const char* p = reinterpret_cast<const char*>(add_rows[a] + i + 64);
                    __builtin_prefetch(p,      0, 3);
                    __builtin_prefetch(p + 64, 0, 3);
                }
            }
#endif
            int16x8_t a0 = vld1q_s16(&src[i]);
            int16x8_t a1 = vld1q_s16(&src[i + 8]);
            int16x8_t a2 = vld1q_s16(&src[i + 16]);
            int16x8_t a3 = vld1q_s16(&src[i + 24]);
            int16x8_t a4 = vld1q_s16(&src[i + 32]);
            int16x8_t a5 = vld1q_s16(&src[i + 40]);
            int16x8_t a6 = vld1q_s16(&src[i + 48]);
            int16x8_t a7 = vld1q_s16(&src[i + 56]);
            for (size_t r = 0; r < num_rem; ++r) {
                const int16_t* w = rem_rows[r] + i;
                a0 = vsubq_s16(a0, vld1q_s16(w));
                a1 = vsubq_s16(a1, vld1q_s16(w + 8));
                a2 = vsubq_s16(a2, vld1q_s16(w + 16));
                a3 = vsubq_s16(a3, vld1q_s16(w + 24));
                a4 = vsubq_s16(a4, vld1q_s16(w + 32));
                a5 = vsubq_s16(a5, vld1q_s16(w + 40));
                a6 = vsubq_s16(a6, vld1q_s16(w + 48));
                a7 = vsubq_s16(a7, vld1q_s16(w + 56));
            }
            for (size_t a = 0; a < num_add; ++a) {
                const int16_t* w = add_rows[a] + i;
                a0 = vaddq_s16(a0, vld1q_s16(w));
                a1 = vaddq_s16(a1, vld1q_s16(w + 8));
                a2 = vaddq_s16(a2, vld1q_s16(w + 16));
                a3 = vaddq_s16(a3, vld1q_s16(w + 24));
                a4 = vaddq_s16(a4, vld1q_s16(w + 32));
                a5 = vaddq_s16(a5, vld1q_s16(w + 40));
                a6 = vaddq_s16(a6, vld1q_s16(w + 48));
                a7 = vaddq_s16(a7, vld1q_s16(w + 56));
            }
            vst1q_s16(&dst[i],      a0);
            vst1q_s16(&dst[i + 8],  a1);
            vst1q_s16(&dst[i + 16], a2);
            vst1q_s16(&dst[i + 24], a3);
            vst1q_s16(&dst[i + 32], a4);
            vst1q_s16(&dst[i + 40], a5);
            vst1q_s16(&dst[i + 48], a6);
            vst1q_s16(&dst[i + 56], a7);
        }
#else
        dst = src;
        for (size_t r = 0; r < num_rem; ++r) {
            const int16_t* w_row = rem_rows[r];
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                dst[i] = static_cast<int16_t>(dst[i] - w_row[i]);
            }
        }
        for (size_t a = 0; a < num_add; ++a) {
            const int16_t* w_row = add_rows[a];
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                dst[i] = static_cast<int16_t>(dst[i] + w_row[i]);
            }
        }
#endif
    }

    void apply_delta_perspective(
        Color perspective,
        Square ksq,
        int bucket,
        const DirtyFeatures& df,
        std::array<int16_t, kFtHalfDims>& acc_vec,
        bool reverse) const noexcept
    {
        const int16_t* rem_rows[DirtyFeatures::kMaxChanged + DirtyFeatures::kMaxThreatChanged];
        const int16_t* add_rows[DirtyFeatures::kMaxChanged + DirtyFeatures::kMaxThreatChanged];
        size_t num_rem = 0;
        size_t num_add = 0;

        for (size_t r = 0; r < df.num_removed; ++r) {
            const int feat_idx = bullet_feature_index(perspective, ksq, bucket, df.removed[r].piece, df.removed[r].sq);
            rem_rows[num_rem++] = &params_->psq_ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
        }
        for (size_t t = 0; t < df.num_rem_threats; ++t) {
            const ThreatDelta td = df.rem_threats[t];
            const int t_idx = threat_feature_index(perspective, ksq, td.att_color(), td.att_slot(), td.from_sq(), td.tgt_slot(), td.to_sq());
            rem_rows[num_rem++] = &params_->threat_ft_weights[static_cast<size_t>(t_idx) * kFtHalfDims];
        }
        for (size_t a = 0; a < df.num_added; ++a) {
            const int feat_idx = bullet_feature_index(perspective, ksq, bucket, df.added[a].piece, df.added[a].sq);
            add_rows[num_add++] = &params_->psq_ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
        }
        for (size_t t = 0; t < df.num_add_threats; ++t) {
            const ThreatDelta td = df.add_threats[t];
            const int t_idx = threat_feature_index(perspective, ksq, td.att_color(), td.att_slot(), td.from_sq(), td.tgt_slot(), td.to_sq());
            add_rows[num_add++] = &params_->threat_ft_weights[static_cast<size_t>(t_idx) * kFtHalfDims];
        }

        const int16_t** sub_list = reverse ? add_rows : rem_rows;
        const size_t    num_sub  = reverse ? num_add  : num_rem;
        const int16_t** inc_list = reverse ? rem_rows : add_rows;
        const size_t    num_inc  = reverse ? num_rem  : num_add;

#if defined(__AVX512F__) && defined(__AVX512BW__)
        for (size_t i = 0; i < kFtHalfDims; i += 128) {
            __m512i a0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&acc_vec[i]));
            __m512i a1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&acc_vec[i + 32]));
            __m512i a2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&acc_vec[i + 64]));
            __m512i a3 = _mm512_load_si512(reinterpret_cast<const __m512i*>(&acc_vec[i + 96]));
            for (size_t r = 0; r < num_sub; ++r) {
                const int16_t* w = sub_list[r] + i;
                a0 = _mm512_sub_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                a1 = _mm512_sub_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                a2 = _mm512_sub_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                a3 = _mm512_sub_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
            }
            for (size_t a = 0; a < num_inc; ++a) {
                const int16_t* w = inc_list[a] + i;
                a0 = _mm512_add_epi16(a0, _mm512_load_si512(reinterpret_cast<const __m512i*>(w)));
                a1 = _mm512_add_epi16(a1, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 32)));
                a2 = _mm512_add_epi16(a2, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 64)));
                a3 = _mm512_add_epi16(a3, _mm512_load_si512(reinterpret_cast<const __m512i*>(w + 96)));
            }
            _mm512_store_si512(reinterpret_cast<__m512i*>(&acc_vec[i]),      a0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&acc_vec[i + 32]), a1);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&acc_vec[i + 64]), a2);
            _mm512_store_si512(reinterpret_cast<__m512i*>(&acc_vec[i + 96]), a3);
        }
#elif defined(__AVX2__)
        for (size_t i = 0; i < kFtHalfDims; i += 64) {
            __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc_vec[i]));
            __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc_vec[i + 16]));
            __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc_vec[i + 32]));
            __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc_vec[i + 48]));
            for (size_t r = 0; r < num_sub; ++r) {
                const int16_t* w = sub_list[r] + i;
                a0 = _mm256_sub_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_sub_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                a2 = _mm256_sub_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                a3 = _mm256_sub_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
            }
            for (size_t a = 0; a < num_inc; ++a) {
                const int16_t* w = inc_list[a] + i;
                a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
                a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
                a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc_vec[i]),      a0);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc_vec[i + 16]), a1);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc_vec[i + 32]), a2);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc_vec[i + 48]), a3);
        }
#elif defined(__ARM_NEON) || defined(__aarch64__)
        for (size_t i = 0; i < kFtHalfDims; i += 32) {
            int16x8_t a0 = vld1q_s16(&acc_vec[i]);
            int16x8_t a1 = vld1q_s16(&acc_vec[i + 8]);
            int16x8_t a2 = vld1q_s16(&acc_vec[i + 16]);
            int16x8_t a3 = vld1q_s16(&acc_vec[i + 24]);
            for (size_t r = 0; r < num_sub; ++r) {
                const int16_t* w = sub_list[r] + i;
                a0 = vsubq_s16(a0, vld1q_s16(w));
                a1 = vsubq_s16(a1, vld1q_s16(w + 8));
                a2 = vsubq_s16(a2, vld1q_s16(w + 16));
                a3 = vsubq_s16(a3, vld1q_s16(w + 24));
            }
            for (size_t a = 0; a < num_inc; ++a) {
                const int16_t* w = inc_list[a] + i;
                a0 = vaddq_s16(a0, vld1q_s16(w));
                a1 = vaddq_s16(a1, vld1q_s16(w + 8));
                a2 = vaddq_s16(a2, vld1q_s16(w + 16));
                a3 = vaddq_s16(a3, vld1q_s16(w + 24));
            }
            vst1q_s16(&acc_vec[i],      a0);
            vst1q_s16(&acc_vec[i + 8],  a1);
            vst1q_s16(&acc_vec[i + 16], a2);
            vst1q_s16(&acc_vec[i + 24], a3);
        }
#else
        for (size_t r = 0; r < num_sub; ++r) {
            const int16_t* w_row = sub_list[r];
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                acc_vec[i] = static_cast<int16_t>(acc_vec[i] - w_row[i]);
            }
        }
        for (size_t a = 0; a < num_inc; ++a) {
            const int16_t* w_row = inc_list[a];
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                acc_vec[i] = static_cast<int16_t>(acc_vec[i] + w_row[i]);
            }
        }
#endif
    }

private:
    std::unique_ptr<NetworkParameters> params_;
    bool                               network_loaded_ = false;
    uint64_t                           network_id_ = 1ULL;
};

} // namespace valkyrie::nnue

// ============================================================================
// 5. Standalone NNUE Self-Test Entry Point (compiled when VALKYRIE_STAGE3_MAIN is defined)
//    clang++ -std=c++20 -O3 -march=znver3 -Wall -Wextra -Wpedantic -Werror -x c++ -DVALKYRIE_STAGE3_MAIN nnue.hpp -o nnue_test
// ============================================================================
#ifdef VALKYRIE_STAGE3_MAIN
#include <cstdio>
#include <filesystem>
#include <cstdlib>

int main(int argc, char* argv[]) {
    using namespace valkyrie;

    auto require = [](bool cond, const char* msg) {
        if (!cond) {
            std::cerr << "[FAIL] " << msg << "\n";
            std::exit(1);
        }
    };

    if (argc >= 4 && std::string_view(argv[1]) == "--eval-fen") {
        nnue::Evaluator ev;
        require(ev.load_network(argv[2]), "eval-fen load_network failed");
        Position fp;
        require(fp.set_from_fen(argv[3]), "eval-fen FEN parse failed");
        nnue::Accumulator a{};
        ev.refresh_accumulator(fp, a, nullptr);
        std::cout << ev.evaluate(fp, a) << "\n";
        return 0;
    }

    if (argc >= 3 && std::string_view(argv[1]) == "--dump-features") {
        const bool is_960 = (argc >= 4 && std::string_view(argv[3]) == "960");
        Position fp;
        require(fp.set_from_fen(argv[2], is_960), "dump-features FEN parse failed");
        const Color stm = fp.side_to_move();
        const Color ntm = ~stm;
        std::vector<int> stm_feats, ntm_feats;
        nnue::extract_active_features(fp, stm, stm_feats);
        nnue::extract_active_features(fp, ntm, ntm_feats);
        std::sort(stm_feats.begin(), stm_feats.end());
        std::sort(ntm_feats.begin(), ntm_feats.end());
        std::cout << "STM:";
        for (int idx : stm_feats) std::cout << ' ' << idx;
        std::cout << "\nNTM:";
        for (int idx : ntm_feats) std::cout << ' ' << idx;
        std::cout << "\n";
        return 0;
    }

    std::cout << "=== SparkFish C++20 Engine (nnue.hpp) - Parallel PSQ(768x16hm) + SliderThreats(23296) -> 1024x2 -> 1x8 Self-Test ===\n";
    std::cout << "Raw Size    : " << nnue::kRawFileSize << " bytes\n";
    std::cout << "Padded Size : " << nnue::kPaddedFileSize << " bytes (64B Bullet alignment)\n";

    // 0. Verify compile-time ray table against explicit triple-loop enumeration [0..2911]
    {
        int expected_id = 0;
        for (int att = 0; att < 3; ++att) {
            const bool do_orth = (att == 0 || att == 1);
            const bool do_diag = (att == 0 || att == 2);
            for (uint8_t from = 0; from < 64U; ++from) {
                const int fr = static_cast<int>(from >> 3U), ff = static_cast<int>(from & 7U);
                for (uint8_t to = 0; to < 64U; ++to) {
                    if (from == to) continue;
                    const int tr = static_cast<int>(to >> 3U), tf = static_cast<int>(to & 7U);
                    const int dr = tr - fr, df = tf - ff;
                    if ((do_orth && (dr == 0 || df == 0)) || (do_diag && (dr == df || dr == -df))) {
                        require(nnue::slider_ray_id(att, from, to) == expected_id, "slider_ray_id mismatch");
                        ++expected_id;
                    }
                }
            }
        }
        require(expected_id == static_cast<int>(nnue::kNumSliderRays), "ray enumeration count != 2912");
        std::cout << "[PASS] Compile-time {Q,R,B} ray table verified: 2,912 directed rays (1456+896+560) == 23,296 threat dims\n";
    }

    nnue::Evaluator evaluator;

    // 1. Verify save_network + load_network (raw 72,910,864 B) and load_network_from_memory (64B-padded 72,910,912 B)
    const bool use_temp = (argc <= 1);
    const std::string net_path = use_temp
        ? (std::filesystem::temp_directory_path() / "sparkfish_bullet_test.nnue").string()
        : std::string(argv[1]);
    if (use_temp) {
        require(evaluator.save_network(net_path), "save_network failed");
    }
    require(evaluator.load_network(net_path), "load_network failed");
    require(evaluator.is_network_loaded(), "is_network_loaded should be true after load_network");
    std::cout << "[PASS] Raw load_network(\"" << net_path << "\") verified\n";

    if (use_temp) {
        std::ifstream ifs(net_path, std::ios::binary);
        std::vector<uint8_t> padded(nnue::kPaddedFileSize, 0);
        ifs.read(reinterpret_cast<char*>(padded.data()), static_cast<std::streamsize>(nnue::kRawFileSize));
        require(ifs.gcount() == static_cast<std::streamsize>(nnue::kRawFileSize), "temp file raw read mismatch");
        constexpr char kPadTag[] = "bullet";
        for (size_t i = nnue::kRawFileSize; i < nnue::kPaddedFileSize; ++i) {
            padded[i] = static_cast<uint8_t>(kPadTag[(i - nnue::kRawFileSize) % 6U]);
        }
        require(evaluator.load_network_from_memory(padded.data(), padded.size()), "padded 64B load_network_from_memory failed");
        require(!evaluator.load_network_from_memory(padded.data(), nnue::kRawFileSize - 2), "invalid size should be rejected");
        require(evaluator.load_network_from_memory(padded.data(), padded.size()), "reload padded network failed");
        std::error_code ec;
        std::filesystem::remove(net_path, ec);
        std::cout << "[PASS] 64B-padded Bullet load_network_from_memory (" << nnue::kPaddedFileSize << " B) verified\n";
    }

    auto scalar_eval_ref = [&](const Position& p, const nnue::Accumulator& a) -> int {
        const Color us = p.side_to_move();
        const auto& u_acc = a[us];
        const auto& t_acc = a[~us];
        const int ob = nnue::select_output_bucket(p.occupancy().popcount());
        const auto& ow = evaluator.parameters().out_weights[static_cast<size_t>(ob)];
        int64_t sum = 0;
        for (size_t i = 0; i < nnue::kFtHalfDims; ++i) {
            const int64_t u = std::clamp<int32_t>(u_acc[i], 0, nnue::kQA);
            const int64_t t = std::clamp<int32_t>(t_acc[i], 0, nnue::kQA);
            sum += u * u * static_cast<int64_t>(ow[i]);
            sum += t * t * static_cast<int64_t>(ow[i + nnue::kFtHalfDims]);
        }
        int cp = static_cast<int>(
            ((sum / nnue::kQA) + static_cast<int64_t>(evaluator.parameters().out_biases[static_cast<size_t>(ob)]))
            * nnue::kEvalScale / (static_cast<int64_t>(nnue::kQA) * nnue::kQB));
        const int sc = nnue::calculate_endgame_scale_factor(p);
        if (sc < 64) cp = (cp * sc) / 64;
        return cp;
    };

    // 2. Startpos + 1. e4 e5 incremental & undo verification + AVX2 vs scalar reference parity
    Position pos;
    require(pos.set_from_fen(Position::kStartFEN), "startpos FEN parse failed");
    nnue::Accumulator acc{};
    evaluator.refresh_accumulator(pos, acc);
    const int start_cp = evaluator.evaluate(pos, acc);
    require(start_cp == scalar_eval_ref(pos, acc), "AVX2 vs scalar eval mismatch on startpos");
    std::cout << "[PASS] Startpos eval = " << start_cp << " (output bucket = "
              << nnue::select_output_bucket(pos.occupancy().popcount()) << ", AVX2 == scalar)\n";

    StateInfo st1{}, st2{};
    const Move m1(Square::e2, Square::e4, MoveFlag::DoublePawnPush);
    const Move m2(Square::e7, Square::e5, MoveFlag::DoublePawnPush);
    evaluator.make_move_with_nnue(pos, m1, st1, acc);
    evaluator.make_move_with_nnue(pos, m2, st2, acc);
    nnue::Accumulator scratch{};
    evaluator.refresh_accumulator(pos, scratch);
    require(acc.white == scratch.white && acc.black == scratch.black, "1.e4 e5 incremental != full refresh");
    require(evaluator.evaluate(pos, acc) == evaluator.evaluate(pos, scratch), "1.e4 e5 score mismatch");
    evaluator.undo_move_with_nnue(pos, m2, st2, acc);
    evaluator.undo_move_with_nnue(pos, m1, st1, acc);
    require(evaluator.evaluate(pos, acc) == start_cp, "undo did not restore startpos score");
    std::cout << "[PASS] 1. e4 e5 incremental make/undo == full refresh\n";

    // 3. Same-bucket, same-h_flip king move (quiet + capture): MUST take apply_delta_perspective and match full refresh byte-for-byte
    {
        // White King c3 -> d3: rank 2, files 2 & 3 -> both h_flip=0, bucket=9
        require(!nnue::king_bucket_changed(Color::White, Square::c3, Square::d3), "c3->d3 must share bucket & h_flip");
        require(nnue::bullet_king_bucket(Color::White, Square::c3) == 9, "c3 expected bucket 9");
        require(nnue::bullet_king_bucket(Color::White, Square::d3) == 9, "d3 expected bucket 9");
        // Black King f6 -> e6: rel rank 2, files 5 & 4 -> both h_flip=7, bucket=9
        require(!nnue::king_bucket_changed(Color::Black, Square::f6, Square::e6), "f6->e6 must share bucket & h_flip");

        Position kp;
        require(kp.set_from_fen("r1bq1r2/pp2pppp/2n2k2/3p4/3P4/2Kp1N2/PP2PPPP/R1BQ1R2 w - - 0 10"), "same-bucket king FEN failed");
        nnue::FinnyTable ft{};
        nnue::Accumulator parent_acc{}, child_acc{}, in_place_acc{}, full_acc{};
        evaluator.refresh_accumulator(kp, parent_acc, &ft);
        in_place_acc = parent_acc;
        const int orig_eval = evaluator.evaluate(kp, in_place_acc);

        // 3a. Same-bucket, same-h_flip king capture: Kxd3 (c3 -> d3)
        const Move kc_cap(Square::c3, Square::d3, MoveFlag::Capture);
        const Color us = kp.side_to_move();
        const Piece moved = kp.piece_on(Square::c3);
        StateInfo kst{};
        kp.make_move(kc_cap, kst);
        const nnue::DirtyFeatures df = nnue::extract_dirty_features(kp, us, moved, kc_cap, kst);
        require(df.white_king_moved && df.num_removed == 2 && df.num_added == 1, "king capture dirty flags mismatch");
        require(df.removed[0].piece == Piece::WhiteKing && df.removed[0].sq == Square::c3, "king old_sq missing in dirty");
        require(df.added[0].piece == Piece::WhiteKing && df.added[0].sq == Square::d3, "king new_sq missing in dirty");

        evaluator.update_on_make_move(kp, df, in_place_acc);
        evaluator.update_on_make_move(kp, df, parent_acc, child_acc, &ft);
        evaluator.refresh_accumulator(kp, full_acc);

        require(in_place_acc.white == full_acc.white && in_place_acc.black == full_acc.black, "same-bucket king capture in-place acc mismatch");
        require(child_acc.white == full_acc.white && child_acc.black == full_acc.black, "same-bucket king capture parent->child acc mismatch");
        require(in_place_acc.white_king_sq == Square::d3 && child_acc.white_king_sq == Square::d3, "white_king_sq not updated to d3");
        const int inc_eval = evaluator.evaluate(kp, child_acc);
        const int ref_eval = evaluator.evaluate(kp, full_acc);
        require(inc_eval == ref_eval && inc_eval == scalar_eval_ref(kp, full_acc), "same-bucket king capture eval mismatch");

        // 3b. Black same-bucket, same-h_flip quiet king move: Kf6 -> Ke6
        const Move bk_quiet(Square::f6, Square::e6, MoveFlag::Quiet);
        StateInfo bkst{};
        const Piece b_moved = kp.piece_on(Square::f6);
        kp.make_move(bk_quiet, bkst);
        const nnue::DirtyFeatures bdf = nnue::extract_dirty_features(kp, Color::Black, b_moved, bk_quiet, bkst);
        require(bdf.black_king_moved && bdf.removed[0].sq == Square::f6 && bdf.added[0].sq == Square::e6, "black king dirty mismatch");

        nnue::Accumulator child2_acc{}, full2_acc{};
        evaluator.update_on_make_move(kp, bdf, child_acc, child2_acc, &ft);
        evaluator.update_on_make_move(kp, bdf, in_place_acc);
        evaluator.refresh_accumulator(kp, full2_acc);
        require(child2_acc.white == full2_acc.white && child2_acc.black == full2_acc.black, "black same-bucket king move acc mismatch");
        require(in_place_acc.white == full2_acc.white && in_place_acc.black == full2_acc.black, "black same-bucket in-place acc mismatch");
        require(evaluator.evaluate(kp, child2_acc) == evaluator.evaluate(kp, full2_acc), "black same-bucket eval mismatch");

        // Undo both king moves and confirm exact restoration
        kp.undo_move(bk_quiet, bkst);
        evaluator.update_on_undo_move(kp, bdf, in_place_acc);
        kp.undo_move(kc_cap, kst);
        evaluator.update_on_undo_move(kp, df, in_place_acc);
        require(in_place_acc.white == parent_acc.white && in_place_acc.black == parent_acc.black, "same-bucket king undo acc mismatch");
        require(evaluator.evaluate(kp, in_place_acc) == orig_eval, "same-bucket king undo score mismatch");
        std::cout << "[PASS] Same-bucket, same-h_flip king move (Kc3xd3 & Kf6-e6) incremental == full refresh (bit-exact & score-exact)\n";
    }

    // 4. King crossing d/e file boundary (h_flip toggle: 0 <-> 7) & FinnyTable vs scratch full refresh
    {
        require(nnue::king_bucket_changed(Color::White, Square::d1, Square::e1), "d1->e1 must trigger h_flip change");
        require(nnue::bullet_king_bucket(Color::White, Square::d1) == nnue::bullet_king_bucket(Color::White, Square::e1), "d1 & e1 share bucket 3");
        require(nnue::king_bucket_changed(Color::White, Square::e1, Square::f2), "e1->f2 must trigger bucket change");

        Position dp;
        require(dp.set_from_fen("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"), "cross-file FEN failed");
        nnue::FinnyTable ft{};
        nnue::Accumulator acc_ft{}, acc_noft{}, child_ft{};
        evaluator.refresh_accumulator(dp, acc_ft, &ft);
        evaluator.refresh_accumulator(dp, acc_noft, nullptr);
        require(acc_ft.white == acc_noft.white && acc_ft.black == acc_noft.black, "initial FinnyTable != scratch");

        // White kingside castling (e1 -> g1, bucket 3 -> 1)
        const Move castle(Square::e1, Square::h1, MoveFlag::KingCastle);
        StateInfo cst{};
        const Piece k_moved = dp.piece_on(Square::e1);
        dp.make_move(castle, cst);
        const nnue::DirtyFeatures cdf = nnue::extract_dirty_features(dp, Color::White, k_moved, castle, cst);
        evaluator.update_on_make_move(dp, cdf, acc_ft, child_ft, &ft);
        evaluator.refresh_accumulator(dp, acc_noft, nullptr);
        require(child_ft.white == acc_noft.white && child_ft.black == acc_noft.black, "castling FinnyTable != scratch");
        require(evaluator.evaluate(dp, child_ft) == evaluator.evaluate(dp, acc_noft), "castling score mismatch");

        // Direct d/e file crossing: Kd1 -> Ke1 -> Kd1 with FinnyTable reuse
        Position ep;
        require(ep.set_from_fen("4k3/pp3ppp/2n5/3p4/3P4/2N5/PP3PPP/3K4 w - - 0 1"), "d1->e1 FEN failed");
        nnue::Accumulator a0{}, a1{}, a2{}, ref1{}, ref2{};
        evaluator.refresh_accumulator(ep, a0, &ft);
        StateInfo s1{}, s2{};
        const Move k_de(Square::d1, Square::e1, MoveFlag::Quiet);
        ep.make_move(k_de, s1);
        evaluator.update_on_make_move(ep, nnue::extract_dirty_features(ep, Color::White, Piece::WhiteKing, k_de, s1), a0, a1, &ft);
        evaluator.refresh_accumulator(ep, ref1, nullptr);
        require(a1.white == ref1.white && a1.black == ref1.black, "d1->e1 FinnyTable != scratch");
        require(evaluator.evaluate(ep, a1) == evaluator.evaluate(ep, ref1), "d1->e1 score mismatch");

        // Black dummy move then White Ke1 -> Kd1 back across d/e file
        const Move bk(Square::e8, Square::d8, MoveFlag::Quiet);
        ep.make_move(bk, s2);
        evaluator.update_on_make_move(ep, nnue::extract_dirty_features(ep, Color::Black, Piece::BlackKing, bk, s2), a1, a2, &ft);
        evaluator.refresh_accumulator(ep, ref2, nullptr);
        require(a2.white == ref2.white && a2.black == ref2.black, "e8->d8 FinnyTable != scratch");
        require(evaluator.evaluate(ep, a2) == evaluator.evaluate(ep, ref2), "e8->d8 score mismatch");
        std::cout << "[PASS] King d/e file mirror crossing (d1->e1 & e8->d8) & castling FinnyTable == full refresh\n";
    }

    // 5. Exhaustive legal-move sweep across tactical FENs:
    //    covers captures, promotions (Q/R/B/N), en passant opening rays, discovered attacks,
    //    ray blocking, same-type recaptures, castling, Chess960 stay/swap castling, and d/e king crossing.
    {
        struct TestCase { const char* name; const char* fen; bool chess960; };
        constexpr TestCase kCases[] = {
            {"kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", false},
            {"en_passant_discovered_ray", "4k3/8/8/1r1pP2N/2b5/8/4Q3/R3K2R w KQ d6 0 1", false},
            {"promotions_and_recaptures", "1n1r2k1/2P3P1/8/1b3q2/8/1B3Q2/2p3p1/1N1R2K1 w - - 0 1", false},
            {"discovered_blocking_crossfire", "r2q1rk1/1b2bppp/p2p1n2/1pp1n3/3NP3/1BN1BQ2/PPP2PPP/R3R1K1 w - - 0 1", false},
            {"chess960_stay_and_swap", "1r1k3r/2q2n2/8/3b4/3B4/8/2Q2N2/1R1K2R1 w BGbg - 0 1", true},
            {"chess960_stay_g1h1", "4k2r/2q2n2/8/3b4/3B4/8/2Q2N2/4b1KR w Hh - 0 1", true},
            {"chess960_swap_f1g1", "4k2r/2q2n2/8/3b4/3B4/8/2Q2N2/3b1KR1 w Gh - 0 1", true},
        };

        nnue::FinnyTable ft{};
        size_t total_moves_checked = 0;
        for (const auto& tc : kCases) {
            Position p;
            require(p.set_from_fen(tc.fen, tc.chess960), tc.name);
            nnue::Accumulator root_acc{}, root_ref{};
            evaluator.refresh_accumulator(p, root_acc, &ft);
            evaluator.refresh_accumulator(p, root_ref, nullptr);
            require(root_acc.white == root_ref.white && root_acc.black == root_ref.black, "root Finny != full");

            MoveList moves;
            generate_legal_moves(p, moves);
            for (Move m : moves) {
                const Color us = p.side_to_move();
                const Piece moved = p.piece_on(m.from_sq());
                StateInfo st{};
                p.make_move(m, st);
                const nnue::DirtyFeatures df = nnue::extract_dirty_features(p, us, moved, m, st);

                nnue::Accumulator child_acc{}, inplace_acc = root_acc, full_acc{};
                evaluator.update_on_make_move(p, df, root_acc, child_acc, &ft);
                evaluator.update_on_make_move(p, df, inplace_acc);
                evaluator.refresh_accumulator(p, full_acc, nullptr);

                require(child_acc.white == full_acc.white && child_acc.black == full_acc.black, tc.name);
                require(inplace_acc.white == full_acc.white && inplace_acc.black == full_acc.black, tc.name);
                require(evaluator.evaluate(p, child_acc) == evaluator.evaluate(p, full_acc), tc.name);

                // Undo and confirm exact bit-level restoration
                p.undo_move(m, st);
                evaluator.update_on_undo_move(p, df, inplace_acc);
                require(inplace_acc.white == root_ref.white && inplace_acc.black == root_ref.black, tc.name);
                ++total_moves_checked;
            }
        }
        std::cout << "[PASS] Exhaustive 1-ply sweep (" << total_moves_checked
                  << " legal moves incl. EP/promo/discovered/blocking/960): bit-exact\n";
    }

    // 6. Multi-ply lazy accumulator catch-up simulation (replaying saved DirtyFeatures when pos is already 4 plies ahead)
    {
        Position p;
        require(p.set_from_fen("r2q1rk1/1b2bppp/p2p1n2/1pp1n3/3NP3/1BN1BQ2/PPP2PPP/R3R1K1 w - - 0 1"), "lazy FEN failed");
        nnue::FinnyTable ft{};
        nnue::Accumulator stack[5]{};
        nnue::DirtyFeatures dfs[4]{};
        StateInfo sts[4]{};
        Move chosen[4]{};

        evaluator.refresh_accumulator(p, stack[0], &ft);
        for (int ply = 0; ply < 4; ++ply) {
            MoveList leg;
            generate_legal_moves(p, leg);
            require(!leg.empty(), "lazy test had no legal moves");
            // Pick a non-king move with interesting piece interaction (mid-list)
            Move m = leg[leg.size() / 2];
            for (Move cand : leg) {
                if (piece_type(p.piece_on(cand.from_sq())) != PieceType::King) {
                    m = cand;
                    if (cand.is_capture()) break;
                }
            }
            chosen[ply] = m;
            const Color us = p.side_to_move();
            const Piece moved = p.piece_on(m.from_sq());
            p.make_move(m, sts[ply]);
            dfs[ply] = nnue::extract_dirty_features(p, us, moved, m, sts[ply]);
        }
        // Now p is ALREADY at ply 4; replay stack[0] -> stack[1] -> stack[2] -> stack[3] -> stack[4]
        for (int ply = 0; ply < 4; ++ply) {
            evaluator.update_on_make_move(p, dfs[ply], stack[ply], stack[ply + 1], &ft);
        }
        nnue::Accumulator full_end{};
        evaluator.refresh_accumulator(p, full_end, nullptr);
        require(stack[4].white == full_end.white && stack[4].black == full_end.black, "4-ply lazy catch-up != full refresh");
        require(evaluator.evaluate(p, stack[4]) == evaluator.evaluate(p, full_end), "4-ply lazy catch-up score mismatch");
        std::cout << "[PASS] 4-ply lazy accumulator catch-up (replaying saved DirtyFeatures at final pos) == full refresh\n";
    }

    std::cout << "=== All Parallel PSQ + SliderThreats NNUE Self-Tests Passed! ===\n";
    return 0;
}
#endif