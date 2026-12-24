/**
 * @file movegen.hpp
 * @version SparkFish 4.1 Alpha
 * @brief SparkFish C++20 Chess Engine - Precomputed Attack Tables,
 *        Fancy Magic Bitboards (with optional BMI2 PEXT hardware acceleration),
 *        Pseudo-Legal Move Generator, Pin/En-Passant-Aware Legal Check, and Perft Suite.
 * @standard C++20 (-std=c++20 / /std:c++20)
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#pragma once

#include "position.hpp"

#include <chrono>

#if (defined(__BMI2__) || defined(VALKYRIE_FORCE_PEXT) || (defined(_MSC_VER) && defined(__AVX2__))) && !defined(VALKYRIE_NO_PEXT)
#include <immintrin.h>
#define VALKYRIE_USE_PEXT 1
#else
#define VALKYRIE_USE_PEXT 0
#endif

namespace valkyrie {

// ============================================================================
// 1. Precomputed Leaper Attack Tables (Pawn, Knight, King: compile-time consteval)
// ============================================================================

namespace attacks {

struct LeaperTables {
    std::array<std::array<Bitboard, 64>, 2> pawn{};   // [Color][Square]
    std::array<Bitboard, 64>                knight{}; // [Square]
    std::array<Bitboard, 64>                king{};   // [Square]
};

[[nodiscard]] consteval LeaperTables generate_leaper_tables() noexcept {
    LeaperTables tbl{};
    for (uint8_t s = 0; s < 64U; ++s) {
        const Square sq = static_cast<Square>(s);
        const Bitboard b = Bitboard::from_square(sq);

        // White pawn attacks (NorthEast | NorthWest) and Black pawn attacks (SouthEast | SouthWest)
        tbl.pawn[static_cast<size_t>(Color::White)][s] =
            b.shift<Direction::NorthEast>() | b.shift<Direction::NorthWest>();
        tbl.pawn[static_cast<size_t>(Color::Black)][s] =
            b.shift<Direction::SouthEast>() | b.shift<Direction::SouthWest>();

        // 8 knight jump directions
        uint64_t n_bits = 0ULL;
        const uint64_t raw = b.raw();
        n_bits |= (raw & Bitboard::kNotFileH)  << 17U; // NNE
        n_bits |= (raw & Bitboard::kNotFileGH) << 10U; // ENE
        n_bits |= (raw & Bitboard::kNotFileGH) >>  6U; // ESE
        n_bits |= (raw & Bitboard::kNotFileH)  >> 15U; // SSE
        n_bits |= (raw & Bitboard::kNotFileA)  << 15U; // NNW
        n_bits |= (raw & Bitboard::kNotFileAB) <<  6U; // WNW
        n_bits |= (raw & Bitboard::kNotFileAB) >> 10U; // WSW
        n_bits |= (raw & Bitboard::kNotFileA)  >> 17U; // SSW
        tbl.knight[s] = Bitboard(n_bits);

        // 8 adjacent king directions
        const Bitboard ew = b | b.shift<Direction::East>() | b.shift<Direction::West>();
        const Bitboard k_bb = ew | ew.shift<Direction::North>() | ew.shift<Direction::South>();
        tbl.king[s] = k_bb & ~b;
    }
    return tbl;
}

inline constexpr LeaperTables kLeapers = generate_leaper_tables();

[[nodiscard]] constexpr Bitboard pawn_attacks(Color c, Square sq) noexcept {
    assert(c != Color::None && sq_index(sq) < 64U);
    return kLeapers.pawn[static_cast<size_t>(c)][sq_index(sq)];
}

[[nodiscard]] constexpr Bitboard knight_attacks(Square sq) noexcept {
    assert(sq_index(sq) < 64U);
    return kLeapers.knight[sq_index(sq)];
}

[[nodiscard]] constexpr Bitboard king_attacks(Square sq) noexcept {
    assert(sq_index(sq) < 64U);
    return kLeapers.king[sq_index(sq)];
}

// ============================================================================
// 2. Slider Attack Tables (Fancy Magic Bitboards with optional BMI2 PEXT acceleration)
// ============================================================================

// Compute bishop or rook ray attacks on the fly for a given occupancy bitboard
[[nodiscard]] constexpr Bitboard sliding_attacks_on_the_fly(
    Square sq, Bitboard occ, bool is_bishop) noexcept
{
    Bitboard result(0ULL);
    const int r0 = static_cast<int>(rank_of(sq));
    const int f0 = static_cast<int>(file_of(sq));

    constexpr int kRookDirs[4][2]   = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    constexpr int kBishopDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    const auto& dirs = is_bishop ? kBishopDirs : kRookDirs;

    for (int d = 0; d < 4; ++d) {
        int r = r0 + dirs[d][0];
        int f = f0 + dirs[d][1];
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            const Square target = make_square(static_cast<uint8_t>(f), static_cast<uint8_t>(r));
            result.set(target);
            if (occ.test(target)) break; // Stop ray at first blocker
            r += dirs[d][0];
            f += dirs[d][1];
        }
    }
    return result;
}

// Compute relevant inner occupancy mask for bishop or rook (excluding outer board edges)
[[nodiscard]] constexpr Bitboard compute_relevant_mask(Square sq, bool is_bishop) noexcept {
    Bitboard mask(0ULL);
    const int r0 = static_cast<int>(rank_of(sq));
    const int f0 = static_cast<int>(file_of(sq));

    if (is_bishop) {
        constexpr int kDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
        for (int d = 0; d < 4; ++d) {
            int r = r0 + kDirs[d][0];
            int f = f0 + kDirs[d][1];
            while (r >= 1 && r <= 6 && f >= 1 && f <= 6) {
                mask.set(make_square(static_cast<uint8_t>(f), static_cast<uint8_t>(r)));
                r += kDirs[d][0];
                f += kDirs[d][1];
            }
        }
    } else {
        for (int r = r0 + 1; r <= 6; ++r) mask.set(make_square(static_cast<uint8_t>(f0), static_cast<uint8_t>(r)));
        for (int r = r0 - 1; r >= 1; --r) mask.set(make_square(static_cast<uint8_t>(f0), static_cast<uint8_t>(r)));
        for (int f = f0 + 1; f <= 6; ++f) mask.set(make_square(static_cast<uint8_t>(f), static_cast<uint8_t>(r0)));
        for (int f = f0 - 1; f >= 1; --f) mask.set(make_square(static_cast<uint8_t>(f), static_cast<uint8_t>(r0)));
    }
    return mask;
}

struct MagicEntry {
    const Bitboard* attacks = nullptr;
    uint64_t        mask    = 0ULL;
    uint64_t        magic   = 0ULL;
    uint32_t        shift   = 0U;

    [[nodiscard]] inline uint32_t index(Bitboard occ) const noexcept {
#if VALKYRIE_USE_PEXT
        return static_cast<uint32_t>(_pext_u64(occ.raw(), mask));
#else
        return static_cast<uint32_t>(((occ.raw() & mask) * magic) >> shift);
#endif
    }
};

// Fancy Magic Bitboard manager: finds collision-free magic multipliers at construction using a deterministic sparse PRNG
// (Rook table = 102,400 entries; Bishop table = 5,248 entries)
class SliderAttackTables {
public:
    static constexpr size_t kRookTableSize   = 102400;
    static constexpr size_t kBishopTableSize = 5248;

    SliderAttackTables() noexcept {
        init_slider(true,  bishop_magics_, bishop_table_);
        init_slider(false, rook_magics_,   rook_table_);
    }

    [[nodiscard]] inline Bitboard bishop_attacks(Square sq, Bitboard occ) const noexcept {
        assert(sq_index(sq) < 64U);
        const auto& m = bishop_magics_[sq_index(sq)];
        return m.attacks[m.index(occ)];
    }

    [[nodiscard]] inline Bitboard rook_attacks(Square sq, Bitboard occ) const noexcept {
        assert(sq_index(sq) < 64U);
        const auto& m = rook_magics_[sq_index(sq)];
        return m.attacks[m.index(occ)];
    }

    [[nodiscard]] inline Bitboard queen_attacks(Square sq, Bitboard occ) const noexcept {
        return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
    }

    [[nodiscard]] const MagicEntry& bishop_entry(Square sq) const noexcept {
        return bishop_magics_[sq_index(sq)];
    }

    [[nodiscard]] const MagicEntry& rook_entry(Square sq) const noexcept {
        return rook_magics_[sq_index(sq)];
    }

private:
    std::array<MagicEntry, 64>              bishop_magics_{};
    std::array<MagicEntry, 64>              rook_magics_{};
    std::array<Bitboard, kBishopTableSize>  bishop_table_{};
    std::array<Bitboard, kRookTableSize>    rook_table_{};

    static constexpr uint64_t next_prng(uint64_t& state) noexcept {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        return state * 2685821657736338717ULL;
    }

    static constexpr uint64_t sparse_magic_candidate(uint64_t& state) noexcept {
        return next_prng(state) & next_prng(state) & next_prng(state);
    }

    template <size_t TableSize>
    static void init_slider(
        bool is_bishop,
        std::array<MagicEntry, 64>& entries,
        std::array<Bitboard, TableSize>& table) noexcept
    {
        size_t offset = 0;
        uint64_t rng_state = is_bishop ? 0xB1540B5EE1234567ULL : 0x52004B5EE7654321ULL;

        std::array<Bitboard, 4096> occ_subsets{};
        std::array<Bitboard, 4096> ref_attacks{};
        std::array<uint32_t, 4096> epoch_seen{};
        uint32_t current_epoch = 0;

        for (uint8_t s = 0; s < 64U; ++s) {
            const Square sq = static_cast<Square>(s);
            const Bitboard mask_bb = compute_relevant_mask(sq, is_bishop);
            const uint64_t mask = mask_bb.raw();
            const int bits = mask_bb.popcount();
            const uint32_t shift = static_cast<uint32_t>(64 - bits);
            const size_t num_subsets = 1ULL << bits;

            // Enumerate all 2^bits occupancy subsets of mask using Carry-Rippler
            uint64_t subset = 0ULL;
            for (size_t i = 0; i < num_subsets; ++i) {
                occ_subsets[i] = Bitboard(subset);
                ref_attacks[i] = sliding_attacks_on_the_fly(sq, Bitboard(subset), is_bishop);
                subset = (subset - mask) & mask;
            }

            Bitboard* sq_table = table.data() + offset;
            offset += num_subsets;

#if VALKYRIE_USE_PEXT
            entries[s] = MagicEntry{sq_table, mask, 0ULL, shift};
            for (size_t i = 0; i < num_subsets; ++i) {
                const uint32_t idx = static_cast<uint32_t>(_pext_u64(occ_subsets[i].raw(), mask));
                sq_table[idx] = ref_attacks[i];
            }
#else
            // Search for a 64-bit magic multiplier without destructive collisions
            uint64_t magic = 0ULL;
            bool found = false;
            while (!found) {
                magic = sparse_magic_candidate(rng_state);
                if (std::popcount((mask * magic) & 0xFF00000000000000ULL) < 6) {
                    continue;
                }
                ++current_epoch;
                found = true;
                for (size_t i = 0; i < num_subsets; ++i) {
                    const uint32_t idx = static_cast<uint32_t>((occ_subsets[i].raw() * magic) >> shift);
                    if (epoch_seen[idx] < current_epoch) {
                        epoch_seen[idx] = current_epoch;
                        sq_table[idx]   = ref_attacks[i];
                    } else if (sq_table[idx] != ref_attacks[i]) {
                        found = false;
                        break;
                    }
                }
            }
            entries[s] = MagicEntry{sq_table, mask, magic, shift};
#endif
        }
        assert(offset == TableSize);
    }
};

inline const SliderAttackTables kSliders{};

[[nodiscard]] inline Bitboard bishop_attacks(Square sq, Bitboard occ) noexcept {
    return kSliders.bishop_attacks(sq, occ);
}

[[nodiscard]] inline Bitboard rook_attacks(Square sq, Bitboard occ) noexcept {
    return kSliders.rook_attacks(sq, occ);
}

[[nodiscard]] inline Bitboard queen_attacks(Square sq, Bitboard occ) noexcept {
    return kSliders.queen_attacks(sq, occ);
}

struct LineTables {
    std::array<std::array<Bitboard, 64>, 64> line{};
    std::array<std::array<Bitboard, 64>, 64> between{};
};

[[nodiscard]] consteval LineTables generate_line_tables() noexcept {
    LineTables tbl{};
    for (uint8_t s1 = 0; s1 < 64U; ++s1) {
        const Square sq1 = static_cast<Square>(s1);
        const int r1 = static_cast<int>(rank_of(sq1));
        const int f1 = static_cast<int>(file_of(sq1));
        for (uint8_t s2 = 0; s2 < 64U; ++s2) {
            if (s1 == s2) continue;
            const Square sq2 = static_cast<Square>(s2);
            const int r2 = static_cast<int>(rank_of(sq2));
            const int f2 = static_cast<int>(file_of(sq2));
            const int dr = r2 - r1;
            const int df = f2 - f1;
            int step_r = 0, step_f = 0;
            if (dr == 0) {
                step_f = (df > 0) ? 1 : -1;
            }
            else if (df == 0) {
                step_r = (dr > 0) ? 1 : -1;
            }
            else if (dr == df || dr == -df) {
                step_r = (dr > 0) ? 1 : -1;
                step_f = (df > 0) ? 1 : -1;
            }
            else {
                continue;
            }

            Bitboard line_bb(0ULL);
            for (int r = r1, f = f1; r >= 0 && r < 8 && f >= 0 && f < 8; r += step_r, f += step_f) {
                line_bb.set(make_square(static_cast<uint8_t>(f), static_cast<uint8_t>(r)));
            }
            for (int r = r1 - step_r, f = f1 - step_f; r >= 0 && r < 8 && f >= 0 && f < 8; r -= step_r, f -= step_f) {
                line_bb.set(make_square(static_cast<uint8_t>(f), static_cast<uint8_t>(r)));
            }
            tbl.line[s1][s2] = line_bb;

            Bitboard between_bb(0ULL);
            for (int r = r1 + step_r, f = f1 + step_f; r != r2 || f != f2; r += step_r, f += step_f) {
                between_bb.set(make_square(static_cast<uint8_t>(f), static_cast<uint8_t>(r)));
            }
            tbl.between[s1][s2] = between_bb;
        }
    }
    return tbl;
}

inline constexpr LineTables kLines = generate_line_tables();

[[nodiscard]] constexpr Bitboard line_bb(Square s1, Square s2) noexcept {
    return kLines.line[sq_index(s1)][sq_index(s2)];
}

[[nodiscard]] constexpr Bitboard between_bb(Square s1, Square s2) noexcept {
    return kLines.between[sq_index(s1)][sq_index(s2)];
}

[[nodiscard]] constexpr bool aligned(Square s1, Square s2, Square s3) noexcept {
    return line_bb(s1, s2).test(s3);
}

} // namespace attacks

// ============================================================================
// 3. Square Attack Detection & King Safety Checks
// ============================================================================

// Return true if square sq is attacked by attacker_color under occupancy occ
[[nodiscard]] inline bool is_square_attacked(
    const Position& pos, Square sq, Color attacker_color, Bitboard occ) noexcept
{
    assert(sq_index(sq) < 64U && attacker_color != Color::None);

    // 1. Pawn attacks: reverse-lookup enemy pawns using defender pawn attack mask
    const Color defender_color = ~attacker_color;
    if ((attacks::pawn_attacks(defender_color, sq) & pos.pieces(attacker_color, PieceType::Pawn)).any()) {
        return true;
    }

    // 2. Knight attacks
    if ((attacks::knight_attacks(sq) & pos.pieces(attacker_color, PieceType::Knight)).any()) {
        return true;
    }

    // 3. King attacks
    if ((attacks::king_attacks(sq) & pos.pieces(attacker_color, PieceType::King)).any()) {
        return true;
    }

    // 4. Bishop / Queen diagonal attacks (skip lookup when attacker has no diagonal sliders)
    const Bitboard diag_sliders =
        pos.pieces(attacker_color, PieceType::Bishop) |
        pos.pieces(attacker_color, PieceType::Queen);
    if (diag_sliders.any() && (attacks::bishop_attacks(sq, occ) & diag_sliders).any()) {
        return true;
    }

    // 5. Rook / Queen orthogonal attacks (skip lookup when attacker has no orthogonal sliders)
    const Bitboard orth_sliders =
        pos.pieces(attacker_color, PieceType::Rook) |
        pos.pieces(attacker_color, PieceType::Queen);
    if (orth_sliders.any() && (attacks::rook_attacks(sq, occ) & orth_sliders).any()) {
        return true;
    }

    return false;
}

[[nodiscard]] inline bool is_square_attacked(
    const Position& pos, Square sq, Color attacker_color) noexcept
{
    return is_square_attacked(pos, sq, attacker_color, pos.occupancy());
}

[[nodiscard]] inline bool in_check(const Position& pos, Color side) noexcept {
    const Bitboard k_bb = pos.pieces(side, PieceType::King);
    if (k_bb.empty()) return false;
    return is_square_attacked(pos, k_bb.lsb(), ~side, pos.occupancy());
}

[[nodiscard]] inline bool in_check(const Position& pos) noexcept {
    return in_check(pos, pos.side_to_move());
}

// Tiered enemy attack bitboards computed in a single pass per node (used by threat-aware history & quiet ordering)
struct ThreatInfo {
    Bitboard all{0ULL};
    Bitboard by_pawn{0ULL};
    Bitboard by_minor{0ULL};
    Bitboard by_rook{0ULL};
};

[[nodiscard]] inline ThreatInfo compute_threat_info(const Position& pos, Color attacker) noexcept {
    ThreatInfo ti{};
    const Bitboard occ = pos.occupancy();
    const Bitboard pawns = pos.pieces(attacker, PieceType::Pawn);
    ti.by_pawn = (attacker == Color::White)
        ? (pawns.shift<Direction::NorthEast>() | pawns.shift<Direction::NorthWest>())
        : (pawns.shift<Direction::SouthEast>() | pawns.shift<Direction::SouthWest>());

    Bitboard minors = ti.by_pawn;
    for (Square sq : pos.pieces(attacker, PieceType::Knight)) {
        minors |= attacks::knight_attacks(sq);
    }
    for (Square sq : pos.pieces(attacker, PieceType::Bishop)) {
        minors |= attacks::bishop_attacks(sq, occ);
    }
    ti.by_minor = minors;

    Bitboard rooks = minors;
    for (Square sq : pos.pieces(attacker, PieceType::Rook)) {
        rooks |= attacks::rook_attacks(sq, occ);
    }
    ti.by_rook = rooks;

    Bitboard all = rooks;
    for (Square sq : pos.pieces(attacker, PieceType::Queen)) {
        all |= attacks::queen_attacks(sq, occ);
    }
    const Bitboard k_bb = pos.pieces(attacker, PieceType::King);
    if (k_bb.any()) {
        all |= attacks::king_attacks(k_bb.lsb());
    }
    ti.all = all;
    return ti;
}

// Compute the bitboard of all squares attacked by attacker
[[nodiscard]] inline Bitboard compute_attacked_squares(const Position& pos, Color attacker) noexcept {
    return compute_threat_info(pos, attacker).all;
}

// ============================================================================
// 4. Fixed-Capacity Stack MoveList (zero heap allocation, up to 256 moves)
// ============================================================================

class MoveList {
public:
    static constexpr size_t kMaxMoves = 256;

    // Uninitialized storage constructor: avoids 512-byte memset; elements are only read within [0, size_)
    MoveList() noexcept : size_(0) {}

    void push_back(Move m) noexcept {
        assert(size_ < kMaxMoves);
        moves_[size_++] = m;
    }

    void emplace_back(Square from, Square to, MoveFlag flags = MoveFlag::Quiet) noexcept {
        assert(size_ < kMaxMoves);
        moves_[size_++] = Move(from, to, flags);
    }

    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    void clear() noexcept { size_ = 0; }

    [[nodiscard]] Move operator[](size_t idx) const noexcept {
        assert(idx < size_);
        return moves_[idx];
    }

    [[nodiscard]] Move& operator[](size_t idx) noexcept {
        assert(idx < size_);
        return moves_[idx];
    }

    [[nodiscard]] const Move* begin() const noexcept { return moves_.data(); }
    [[nodiscard]] const Move* end() const noexcept { return moves_.data() + size_; }
    [[nodiscard]] Move* begin() noexcept { return moves_.data(); }
    [[nodiscard]] Move* end() noexcept { return moves_.data() + size_; }

private:
    union {
        std::array<Move, kMaxMoves> moves_;
    };
    size_t size_ = 0;
};

// ============================================================================
// 5. Pseudo-Legal Move Generators & Legality Verification (is_legal)
// ============================================================================

inline void push_promotions(MoveList& list, Square from, Square to, bool is_capture) noexcept {
    if (is_capture) {
        list.emplace_back(from, to, MoveFlag::PromoCaptureQueen);
        list.emplace_back(from, to, MoveFlag::PromoCaptureRook);
        list.emplace_back(from, to, MoveFlag::PromoCaptureBishop);
        list.emplace_back(from, to, MoveFlag::PromoCaptureKnight);
    } else {
        list.emplace_back(from, to, MoveFlag::PromoQueen);
        list.emplace_back(from, to, MoveFlag::PromoRook);
        list.emplace_back(from, to, MoveFlag::PromoBishop);
        list.emplace_back(from, to, MoveFlag::PromoKnight);
    }
}

// Generate all pseudo-legal moves for the side to move (quiets, double pushes, captures, promotions, en passant, castling)
inline void generate_pseudo_legal_moves(const Position& pos, MoveList& list) noexcept {
    list.clear();

    const Color    us       = pos.side_to_move();
    const Color    them     = ~us;
    const Bitboard our_bb   = pos.pieces(us);
    const Bitboard their_all_bb = pos.pieces(them);
    const Bitboard their_bb     = their_all_bb & ~pos.pieces(them, PieceType::King); // Never generate king captures
    const Bitboard occ_bb       = our_bb | their_all_bb;
    const Bitboard empty_bb = ~occ_bb;

    // ------------------------------------------------------------------------
    // 1. Pawns (single/double pushes, diagonal captures, promotions, en passant)
    // ------------------------------------------------------------------------
    const Bitboard pawns = pos.pieces(us, PieceType::Pawn);
    if (us == Color::White) {
        const Bitboard promo_pawns     = pawns & Bitboard(0x00FF000000000000ULL); // Rank 7
        const Bitboard non_promo_pawns = pawns & ~Bitboard(0x00FF000000000000ULL);

        // 1a. Non-promoting White pawn single and double pushes
        const Bitboard single_push = non_promo_pawns.shift<Direction::North>() & empty_bb;
        const Bitboard double_push = (single_push & Bitboard(Bitboard::kRank1 << 16U)).shift<Direction::North>() & empty_bb;

        for (Square to : single_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 8U), to, MoveFlag::Quiet);
        }
        for (Square to : double_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 16U), to, MoveFlag::DoublePawnPush);
        }

        // 1b. Non-promoting White pawn captures
        const Bitboard cap_nw = non_promo_pawns.shift<Direction::NorthWest>() & their_bb;
        const Bitboard cap_ne = non_promo_pawns.shift<Direction::NorthEast>() & their_bb;
        for (Square to : cap_nw) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 7U), to, MoveFlag::Capture);
        }
        for (Square to : cap_ne) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 9U), to, MoveFlag::Capture);
        }

        // 1c. White pawn promotions from rank 7 (pushes and captures)
        if (promo_pawns.any()) {
            const Bitboard promo_push = promo_pawns.shift<Direction::North>() & empty_bb;
            const Bitboard promo_nw   = promo_pawns.shift<Direction::NorthWest>() & their_bb;
            const Bitboard promo_ne   = promo_pawns.shift<Direction::NorthEast>() & their_bb;

            for (Square to : promo_push) {
                push_promotions(list, static_cast<Square>(sq_index(to) - 8U), to, false);
            }
            for (Square to : promo_nw) {
                push_promotions(list, static_cast<Square>(sq_index(to) - 7U), to, true);
            }
            for (Square to : promo_ne) {
                push_promotions(list, static_cast<Square>(sq_index(to) - 9U), to, true);
            }
        }

        // 1d. White en passant captures
        const Square ep_sq = pos.ep_square();
        if (ep_sq != Square::None) {
            const Bitboard ep_attackers = attacks::pawn_attacks(Color::Black, ep_sq) & non_promo_pawns;
            for (Square from : ep_attackers) {
                list.emplace_back(from, ep_sq, MoveFlag::EnPassantCapture);
            }
        }
    } else {
        const Bitboard promo_pawns     = pawns & Bitboard(0x000000000000FF00ULL); // Rank 2
        const Bitboard non_promo_pawns = pawns & ~Bitboard(0x000000000000FF00ULL);

        // 1a. Non-promoting Black pawn single and double pushes
        const Bitboard single_push = non_promo_pawns.shift<Direction::South>() & empty_bb;
        const Bitboard double_push = (single_push & Bitboard(Bitboard::kRank1 << 40U)).shift<Direction::South>() & empty_bb;

        for (Square to : single_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 8U), to, MoveFlag::Quiet);
        }
        for (Square to : double_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 16U), to, MoveFlag::DoublePawnPush);
        }

        // 1b. Non-promoting Black pawn captures
        const Bitboard cap_sw = non_promo_pawns.shift<Direction::SouthWest>() & their_bb;
        const Bitboard cap_se = non_promo_pawns.shift<Direction::SouthEast>() & their_bb;
        for (Square to : cap_sw) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 9U), to, MoveFlag::Capture);
        }
        for (Square to : cap_se) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 7U), to, MoveFlag::Capture);
        }

        // 1c. Black pawn promotions from rank 2 (pushes and captures)
        if (promo_pawns.any()) {
            const Bitboard promo_push = promo_pawns.shift<Direction::South>() & empty_bb;
            const Bitboard promo_sw   = promo_pawns.shift<Direction::SouthWest>() & their_bb;
            const Bitboard promo_se   = promo_pawns.shift<Direction::SouthEast>() & their_bb;

            for (Square to : promo_push) {
                push_promotions(list, static_cast<Square>(sq_index(to) + 8U), to, false);
            }
            for (Square to : promo_sw) {
                push_promotions(list, static_cast<Square>(sq_index(to) + 9U), to, true);
            }
            for (Square to : promo_se) {
                push_promotions(list, static_cast<Square>(sq_index(to) + 7U), to, true);
            }
        }

        // 1d. Black en passant captures
        const Square ep_sq = pos.ep_square();
        if (ep_sq != Square::None) {
            const Bitboard ep_attackers = attacks::pawn_attacks(Color::White, ep_sq) & non_promo_pawns;
            for (Square from : ep_attackers) {
                list.emplace_back(from, ep_sq, MoveFlag::EnPassantCapture);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Knights
    // ------------------------------------------------------------------------
    for (Square from : pos.pieces(us, PieceType::Knight)) {
        const Bitboard atk = attacks::knight_attacks(from);
        for (Square to : (atk & their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
        for (Square to : (atk & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }

    // ------------------------------------------------------------------------
    // 3. Bishops
    // ------------------------------------------------------------------------
    for (Square from : pos.pieces(us, PieceType::Bishop)) {
        const Bitboard atk = attacks::bishop_attacks(from, occ_bb);
        for (Square to : (atk & their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
        for (Square to : (atk & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }

    // ------------------------------------------------------------------------
    // 4. Rooks
    // ------------------------------------------------------------------------
    for (Square from : pos.pieces(us, PieceType::Rook)) {
        const Bitboard atk = attacks::rook_attacks(from, occ_bb);
        for (Square to : (atk & their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
        for (Square to : (atk & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }

    // ------------------------------------------------------------------------
    // 5. Queens
    // ------------------------------------------------------------------------
    for (Square from : pos.pieces(us, PieceType::Queen)) {
        const Bitboard atk = attacks::queen_attacks(from, occ_bb);
        for (Square to : (atk & their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
        for (Square to : (atk & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }

    // ------------------------------------------------------------------------
    // 6. King & Castling
    // ------------------------------------------------------------------------
    const Bitboard king_bb = pos.pieces(us, PieceType::King);
    if (king_bb.any()) {
        const Square ksq = king_bb.lsb();
        const Bitboard k_atk = attacks::king_attacks(ksq);
        for (Square to : (k_atk & their_bb)) {
            list.emplace_back(ksq, to, MoveFlag::Capture);
        }
        for (Square to : (k_atk & empty_bb)) {
            list.emplace_back(ksq, to, MoveFlag::Quiet);
        }

        // Castling generation (short-circuits when no rights exist; uses precomputed castling_path_ for both standard and Chess960)
        const CastlingRights cr = pos.castling_rights();
        if (cr != CastlingRights::None) {
            const CastlingRights ks_flag = (us == Color::White) ? CastlingRights::WhiteKingside : CastlingRights::BlackKingside;
            const CastlingRights qs_flag = (us == Color::White) ? CastlingRights::WhiteQueenside : CastlingRights::BlackQueenside;

            if ((cr & ks_flag) != CastlingRights::None) {
                const size_t idx = Position::castling_index(us, true);
                const Square r_sq = pos.castling_rook_sq(idx);
                if (r_sq != Square::None && (occ_bb & pos.castling_path(idx)).empty()) {
                    list.emplace_back(ksq, r_sq, MoveFlag::KingCastle);
                }
            }
            if ((cr & qs_flag) != CastlingRights::None) {
                const size_t idx = Position::castling_index(us, false);
                const Square r_sq = pos.castling_rook_sq(idx);
                if (r_sq != Square::None && (occ_bb & pos.castling_path(idx)).empty()) {
                    list.emplace_back(ksq, r_sq, MoveFlag::QueenCastle);
                }
            }
        }
    }
}

// Specialized capture and promotion generator (matches the move ordering of generate_pseudo_legal_moves)
inline void generate_captures(const Position& pos, MoveList& list) noexcept {
    list.clear();

    const Color    us = pos.side_to_move();
    const Color    them = ~us;
    const Bitboard our_bb = pos.pieces(us);
    const Bitboard their_all_bb = pos.pieces(them);
    const Bitboard their_bb = their_all_bb & ~pos.pieces(them, PieceType::King);
    const Bitboard occ_bb = our_bb | their_all_bb;
    const Bitboard empty_bb = ~occ_bb;

    const Bitboard pawns = pos.pieces(us, PieceType::Pawn);
    if (us == Color::White) {
        const Bitboard promo_pawns = pawns & Bitboard(0x00FF000000000000ULL);
        const Bitboard non_promo_pawns = pawns & ~Bitboard(0x00FF000000000000ULL);

        const Bitboard cap_nw = non_promo_pawns.shift<Direction::NorthWest>() & their_bb;
        const Bitboard cap_ne = non_promo_pawns.shift<Direction::NorthEast>() & their_bb;
        for (Square to : cap_nw) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 7U), to, MoveFlag::Capture);
        }
        for (Square to : cap_ne) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 9U), to, MoveFlag::Capture);
        }

        if (promo_pawns.any()) {
            const Bitboard promo_push = promo_pawns.shift<Direction::North>() & empty_bb;
            const Bitboard promo_nw = promo_pawns.shift<Direction::NorthWest>() & their_bb;
            const Bitboard promo_ne = promo_pawns.shift<Direction::NorthEast>() & their_bb;

            for (Square to : promo_push) {
                push_promotions(list, static_cast<Square>(sq_index(to) - 8U), to, false);
            }
            for (Square to : promo_nw) {
                push_promotions(list, static_cast<Square>(sq_index(to) - 7U), to, true);
            }
            for (Square to : promo_ne) {
                push_promotions(list, static_cast<Square>(sq_index(to) - 9U), to, true);
            }
        }

        const Square ep_sq = pos.ep_square();
        if (ep_sq != Square::None) {
            const Bitboard ep_attackers = attacks::pawn_attacks(Color::Black, ep_sq) & non_promo_pawns;
            for (Square from : ep_attackers) {
                list.emplace_back(from, ep_sq, MoveFlag::EnPassantCapture);
            }
        }
    }
    else {
        const Bitboard promo_pawns = pawns & Bitboard(0x000000000000FF00ULL);
        const Bitboard non_promo_pawns = pawns & ~Bitboard(0x000000000000FF00ULL);

        const Bitboard cap_sw = non_promo_pawns.shift<Direction::SouthWest>() & their_bb;
        const Bitboard cap_se = non_promo_pawns.shift<Direction::SouthEast>() & their_bb;
        for (Square to : cap_sw) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 9U), to, MoveFlag::Capture);
        }
        for (Square to : cap_se) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 7U), to, MoveFlag::Capture);
        }

        if (promo_pawns.any()) {
            const Bitboard promo_push = promo_pawns.shift<Direction::South>() & empty_bb;
            const Bitboard promo_sw = promo_pawns.shift<Direction::SouthWest>() & their_bb;
            const Bitboard promo_se = promo_pawns.shift<Direction::SouthEast>() & their_bb;

            for (Square to : promo_push) {
                push_promotions(list, static_cast<Square>(sq_index(to) + 8U), to, false);
            }
            for (Square to : promo_sw) {
                push_promotions(list, static_cast<Square>(sq_index(to) + 9U), to, true);
            }
            for (Square to : promo_se) {
                push_promotions(list, static_cast<Square>(sq_index(to) + 7U), to, true);
            }
        }

        const Square ep_sq = pos.ep_square();
        if (ep_sq != Square::None) {
            const Bitboard ep_attackers = attacks::pawn_attacks(Color::White, ep_sq) & non_promo_pawns;
            for (Square from : ep_attackers) {
                list.emplace_back(from, ep_sq, MoveFlag::EnPassantCapture);
            }
        }
    }

    for (Square from : pos.pieces(us, PieceType::Knight)) {
        for (Square to : (attacks::knight_attacks(from)& their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
    }
    for (Square from : pos.pieces(us, PieceType::Bishop)) {
        for (Square to : (attacks::bishop_attacks(from, occ_bb)& their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
    }
    for (Square from : pos.pieces(us, PieceType::Rook)) {
        for (Square to : (attacks::rook_attacks(from, occ_bb)& their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
    }
    for (Square from : pos.pieces(us, PieceType::Queen)) {
        for (Square to : (attacks::queen_attacks(from, occ_bb)& their_bb)) {
            list.emplace_back(from, to, MoveFlag::Capture);
        }
    }

    const Bitboard king_bb = pos.pieces(us, PieceType::King);
    if (king_bb.any()) {
        const Square ksq = king_bb.lsb();
        for (Square to : (attacks::king_attacks(ksq)& their_bb)) {
            list.emplace_back(ksq, to, MoveFlag::Capture);
        }
    }
}

// Specialized quiet-move generator (non-capture, non-promotion moves; matches generate_pseudo_legal_moves ordering)
inline void generate_quiets(const Position& pos, MoveList& list) noexcept {
    list.clear();

    const Color    us       = pos.side_to_move();
    const Bitboard occ_bb   = pos.occupancy();
    const Bitboard empty_bb = ~occ_bb;

    const Bitboard pawns = pos.pieces(us, PieceType::Pawn);
    if (us == Color::White) {
        const Bitboard non_promo_pawns = pawns & ~Bitboard(0x00FF000000000000ULL);
        const Bitboard single_push = non_promo_pawns.shift<Direction::North>() & empty_bb;
        const Bitboard double_push = (single_push & Bitboard(Bitboard::kRank1 << 16U)).shift<Direction::North>() & empty_bb;

        for (Square to : single_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 8U), to, MoveFlag::Quiet);
        }
        for (Square to : double_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) - 16U), to, MoveFlag::DoublePawnPush);
        }
    } else {
        const Bitboard non_promo_pawns = pawns & ~Bitboard(0x000000000000FF00ULL);
        const Bitboard single_push = non_promo_pawns.shift<Direction::South>() & empty_bb;
        const Bitboard double_push = (single_push & Bitboard(Bitboard::kRank1 << 40U)).shift<Direction::South>() & empty_bb;

        for (Square to : single_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 8U), to, MoveFlag::Quiet);
        }
        for (Square to : double_push) {
            list.emplace_back(static_cast<Square>(sq_index(to) + 16U), to, MoveFlag::DoublePawnPush);
        }
    }

    for (Square from : pos.pieces(us, PieceType::Knight)) {
        for (Square to : (attacks::knight_attacks(from) & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }
    for (Square from : pos.pieces(us, PieceType::Bishop)) {
        for (Square to : (attacks::bishop_attacks(from, occ_bb) & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }
    for (Square from : pos.pieces(us, PieceType::Rook)) {
        for (Square to : (attacks::rook_attacks(from, occ_bb) & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }
    for (Square from : pos.pieces(us, PieceType::Queen)) {
        for (Square to : (attacks::queen_attacks(from, occ_bb) & empty_bb)) {
            list.emplace_back(from, to, MoveFlag::Quiet);
        }
    }

    const Bitboard king_bb = pos.pieces(us, PieceType::King);
    if (king_bb.any()) {
        const Square ksq = king_bb.lsb();
        for (Square to : (attacks::king_attacks(ksq) & empty_bb)) {
            list.emplace_back(ksq, to, MoveFlag::Quiet);
        }

        const CastlingRights cr = pos.castling_rights();
        if (cr != CastlingRights::None) {
            const CastlingRights ks_flag = (us == Color::White) ? CastlingRights::WhiteKingside : CastlingRights::BlackKingside;
            const CastlingRights qs_flag = (us == Color::White) ? CastlingRights::WhiteQueenside : CastlingRights::BlackQueenside;

            if ((cr & ks_flag) != CastlingRights::None) {
                const size_t idx = Position::castling_index(us, true);
                const Square r_sq = pos.castling_rook_sq(idx);
                if (r_sq != Square::None && (occ_bb & pos.castling_path(idx)).empty()) {
                    list.emplace_back(ksq, r_sq, MoveFlag::KingCastle);
                }
            }
            if ((cr & qs_flag) != CastlingRights::None) {
                const size_t idx = Position::castling_index(us, false);
                const Square r_sq = pos.castling_rook_sq(idx);
                if (r_sq != Square::None && (occ_bb & pos.castling_path(idx)).empty()) {
                    list.emplace_back(ksq, r_sq, MoveFlag::QueenCastle);
                }
            }
        }
    }
}

// O(1) pseudo-legal quiet move validator (allows killer/countermove probing before full quiet generation)
[[nodiscard]] inline bool is_pseudo_legal_quiet(const Position& pos, Move m) noexcept {
    if (m.is_none() || m.is_capture() || m.is_promotion()) return false;
    const Color  us   = pos.side_to_move();
    const Square from = m.from_sq();
    const Square to   = m.to_sq();
    const Piece  p    = pos.piece_on(from);
    if (p == Piece::None || piece_color(p) != us) return false;

    const MoveFlag fl = m.flags();
    if (fl == MoveFlag::KingCastle || fl == MoveFlag::QueenCastle) {
        if (piece_type(p) != PieceType::King) return false;
        const bool ks = (fl == MoveFlag::KingCastle);
        const CastlingRights req = (us == Color::White)
            ? (ks ? CastlingRights::WhiteKingside : CastlingRights::WhiteQueenside)
            : (ks ? CastlingRights::BlackKingside : CastlingRights::BlackQueenside);
        if ((pos.castling_rights() & req) == CastlingRights::None) return false;
        const size_t idx = Position::castling_index(us, ks);
        return to == pos.castling_rook_sq(idx) &&
               pos.piece_on(to) == make_piece(us, PieceType::Rook) &&
               (pos.occupancy() & pos.castling_path(idx)).empty();
    }

    if (pos.piece_on(to) != Piece::None) return false;

    const PieceType pt = piece_type(p);
    if (pt == PieceType::Pawn) {
        const uint8_t fi = sq_index(from);
        const uint8_t ti = sq_index(to);
        if (us == Color::White) {
            if (rank_of(from) >= 6U) return false; // Rank 7 pawns must promote
            if (fl == MoveFlag::Quiet) return ti == fi + 8U;
            if (fl == MoveFlag::DoublePawnPush) {
                return rank_of(from) == 1U && ti == fi + 16U &&
                       pos.piece_on(static_cast<Square>(fi + 8U)) == Piece::None;
            }
            return false;
        } else {
            if (rank_of(from) <= 1U) return false; // Rank 2 pawns must promote
            if (fl == MoveFlag::Quiet) return ti + 8U == fi;
            if (fl == MoveFlag::DoublePawnPush) {
                return rank_of(from) == 6U && ti + 16U == fi &&
                       pos.piece_on(static_cast<Square>(fi - 8U)) == Piece::None;
            }
            return false;
        }
    }

    if (fl != MoveFlag::Quiet) return false;
    switch (pt) {
        case PieceType::Knight: return attacks::knight_attacks(from).test(to);
        case PieceType::Bishop: return attacks::bishop_attacks(from, pos.occupancy()).test(to);
        case PieceType::Rook:   return attacks::rook_attacks(from, pos.occupancy()).test(to);
        case PieceType::Queen:  return attacks::queen_attacks(from, pos.occupancy()).test(to);
        case PieceType::King:   return attacks::king_attacks(from).test(to);
        default:                return false;
    }
}

// Compute the bitboard of friendly pieces absolutely pinned to our king (computed once per node)
[[nodiscard]] inline Bitboard compute_pinned(const Position& pos, Color us) noexcept {
    const Color them = ~us;
    const Bitboard king_bb = pos.pieces(us, PieceType::King);
    if (king_bb.empty()) return Bitboard(0ULL);
    const Square ksq = king_bb.lsb();
    const Bitboard occ = pos.occupancy();
    const Bitboard our_bb = pos.pieces(us);

    const Bitboard diag_sliders = pos.pieces(them, PieceType::Bishop) | pos.pieces(them, PieceType::Queen);
    const Bitboard orth_sliders = pos.pieces(them, PieceType::Rook) | pos.pieces(them, PieceType::Queen);

    const Bitboard snipers =
        (attacks::bishop_attacks(ksq, Bitboard(0ULL)) & diag_sliders) |
        (attacks::rook_attacks(ksq, Bitboard(0ULL)) & orth_sliders);

    Bitboard pinned(0ULL);
    for (Square sniper_sq : snipers) {
        const Bitboard between = attacks::between_bb(ksq, sniper_sq) & occ;
        if (between.popcount() == 1) {
            pinned |= (between & our_bb);
        }
    }
    return pinned;
}

// Full legality check without copying Position: verifies king safety via bitboard occupancy updates
[[nodiscard]] inline bool is_legal(const Position& pos, Move m) noexcept {
    if (m.is_none()) return false;
    // Disallow capturing the opponent king
    if (pos.piece_on(m.to_sq()) == make_piece(~pos.side_to_move(), PieceType::King)) return false;

    const Color    us     = pos.side_to_move();
    const Color    them   = ~us;
    const Square   from   = m.from_sq();
    const Square   to     = m.to_sq();
    const MoveFlag fl     = m.flags();
    const Bitboard occ_bb = pos.occupancy();

    const Bitboard king_bb = pos.pieces(us, PieceType::King);
    if (king_bb.empty()) return false;
    const Square ksq = king_bb.lsb();

    // 1. Castling legality (standard FIDE and Chess960):
    //    (a) King origin, transit squares, and destination must not be attacked before castling;
    //    (b) After moving both king and rook, king destination must not be attacked (guards against Chess960 back-rank pins).
    if (fl == MoveFlag::KingCastle || fl == MoveFlag::QueenCastle) {
        const bool ks = (fl == MoveFlag::KingCastle);
        const uint8_t r_rank = (us == Color::White) ? 0U : 7U;
        const Square k_to = ks
            ? (us == Color::White ? Square::g1 : Square::g8)
            : (us == Color::White ? Square::c1 : Square::c8);
        const Square r_to = ks
            ? (us == Color::White ? Square::f1 : Square::f8)
            : (us == Color::White ? Square::d1 : Square::d8);
        const Square r_from = to;

        const uint8_t f0 = std::min(file_of(ksq), file_of(k_to));
        const uint8_t f1 = std::max(file_of(ksq), file_of(k_to));
        for (uint8_t f = f0; f <= f1; ++f) {
            if (is_square_attacked(pos, make_square(f, r_rank), them, occ_bb)) {
                return false;
            }
        }

        Bitboard occ_after = occ_bb;
        occ_after.clear(ksq);
        occ_after.clear(r_from);
        occ_after.set(k_to);
        occ_after.set(r_to);
        if (is_square_attacked(pos, k_to, them, occ_after)) {
            return false;
        }
        return true;
    }

    // 2. En passant legality: update occupancy for both removed pawns and destination square (guards against horizontal discovered checks)
    if (fl == MoveFlag::EnPassantCapture) {
        const Square cap_sq = (us == Color::White)
            ? static_cast<Square>(sq_index(to) - 8U)
            : static_cast<Square>(sq_index(to) + 8U);

        Bitboard occ_after = occ_bb;
        occ_after.clear(from);
        occ_after.clear(cap_sq);
        occ_after.set(to);

        const Bitboard diag_sliders =
            pos.pieces(them, PieceType::Bishop) |
            pos.pieces(them, PieceType::Queen);
        const Bitboard orth_sliders =
            pos.pieces(them, PieceType::Rook) |
            pos.pieces(them, PieceType::Queen);

        if ((attacks::bishop_attacks(ksq, occ_after) & diag_sliders).any()) return false;
        if ((attacks::rook_attacks(ksq, occ_after)   & orth_sliders).any()) return false;
        if ((attacks::knight_attacks(ksq) & pos.pieces(them, PieceType::Knight)).any()) return false;
        if ((attacks::pawn_attacks(us, ksq) & (pos.pieces(them, PieceType::Pawn) & ~Bitboard::from_square(cap_sq))).any()) return false;
        if ((attacks::king_attacks(ksq) & pos.pieces(them, PieceType::King)).any()) return false;
        return true;
    }

    // 3. King move legality: remove king from its origin square first (prevents stepping back along a checking ray) and test destination square
    if (from == ksq) {
        Bitboard occ_without_king = occ_bb;
        occ_without_king.clear(ksq);
        occ_without_king.set(to);

        // Exclude any enemy piece captured on destination square
        const Bitboard to_mask = ~Bitboard::from_square(to);

        if ((attacks::pawn_attacks(us, to) & pos.pieces(them, PieceType::Pawn) & to_mask).any()) return false;
        if ((attacks::knight_attacks(to)   & pos.pieces(them, PieceType::Knight) & to_mask).any()) return false;
        if ((attacks::king_attacks(to)     & pos.pieces(them, PieceType::King) & to_mask).any()) return false;

        const Bitboard diag_sliders =
            (pos.pieces(them, PieceType::Bishop) | pos.pieces(them, PieceType::Queen)) & to_mask;
        if ((attacks::bishop_attacks(to, occ_without_king) & diag_sliders).any()) return false;

        const Bitboard orth_sliders =
            (pos.pieces(them, PieceType::Rook) | pos.pieces(them, PieceType::Queen)) & to_mask;
        if ((attacks::rook_attacks(to, occ_without_king) & orth_sliders).any()) return false;

        return true;
    }

    // 4. Non-king piece moves: update occupancy and exclude any captured piece on destination, then check if ksq is attacked
    Bitboard occ_after = occ_bb;
    occ_after.clear(from);
    occ_after.set(to);
    const Bitboard to_mask = ~Bitboard::from_square(to);

    const Bitboard diag_sliders =
        (pos.pieces(them, PieceType::Bishop) | pos.pieces(them, PieceType::Queen)) & to_mask;
    if ((attacks::bishop_attacks(ksq, occ_after) & diag_sliders).any()) return false;

    const Bitboard orth_sliders =
        (pos.pieces(them, PieceType::Rook) | pos.pieces(them, PieceType::Queen)) & to_mask;
    if ((attacks::rook_attacks(ksq, occ_after) & orth_sliders).any()) return false;

    if ((attacks::knight_attacks(ksq) & pos.pieces(them, PieceType::Knight) & to_mask).any()) return false;
    if ((attacks::pawn_attacks(us, ksq) & pos.pieces(them, PieceType::Pawn) & to_mask).any()) return false;

    return true;
}

// Fast legality check using precomputed pinned mask: O(1) for non-king, non-EP, non-castling moves when not in check
[[nodiscard]] inline bool is_legal(const Position& pos, Move m, Bitboard pinned, bool is_in_check) noexcept {
    if (is_in_check) return is_legal(pos, m);
    if (m.is_none()) return false;

    const Color us = pos.side_to_move();
    if (pos.piece_on(m.to_sq()) == make_piece(~us, PieceType::King)) return false;

    const Bitboard king_bb = pos.pieces(us, PieceType::King);
    if (king_bb.empty()) return false;
    const Square ksq = king_bb.lsb();
    const Square from = m.from_sq();
    const MoveFlag fl = m.flags();

    if (from == ksq || fl == MoveFlag::EnPassantCapture ||
        fl == MoveFlag::KingCastle || fl == MoveFlag::QueenCastle)
    {
        return is_legal(pos, m);
    }

    if (!pinned.test(from)) return true;
    return attacks::aligned(from, m.to_sq(), ksq);
}

// Convenience wrapper: generate all strictly legal moves
inline void generate_legal_moves(const Position& pos, MoveList& legal_list) noexcept {
    MoveList pseudo;
    generate_pseudo_legal_moves(pos, pseudo);
    legal_list.clear();
    for (Move m : pseudo) {
        if (is_legal(pos, m)) {
            legal_list.push_back(m);
        }
    }
}

// ============================================================================
// 6. Perft Move-Generation Correctness & Speed Suite (with per-move Divide)
// ============================================================================

[[nodiscard]] inline uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) return 1ULL;

    MoveList moves;
    generate_pseudo_legal_moves(pos, moves);

    if (depth == 1) {
        uint64_t count = 0ULL;
        for (Move m : moves) {
            if (is_legal(pos, m)) {
                ++count;
            }
        }
        return count;
    }

    uint64_t nodes = 0ULL;
    StateInfo st{};
    for (Move m : moves) {
        if (!is_legal(pos, m)) continue;
        pos.make_move(m, st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m, st);
    }
    return nodes;
}

struct PerftDivideEntry {
    Move     move{};
    uint64_t nodes = 0ULL;
};

[[nodiscard]] inline std::vector<PerftDivideEntry> perft_divide(Position& pos, int depth) {
    std::vector<PerftDivideEntry> result;
    if (depth <= 0) return result;

    MoveList moves;
    generate_pseudo_legal_moves(pos, moves);
    result.reserve(moves.size());

    StateInfo st{};
    for (Move m : moves) {
        if (!is_legal(pos, m)) continue;
        pos.make_move(m, st);
        const uint64_t branch_nodes = (depth == 1) ? 1ULL : perft(pos, depth - 1);
        pos.undo_move(m, st);
        result.push_back(PerftDivideEntry{m, branch_nodes});
    }
    return result;
}

} // namespace valkyrie

// ============================================================================
// 7. Standalone Perft Verification Entry Point (define VALKYRIE_STAGE2_MAIN to build standalone)
//    g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Werror -x c++ -DVALKYRIE_STAGE2_MAIN movegen.hpp -o perft_test
// ============================================================================
#ifdef VALKYRIE_STAGE2_MAIN
int main() {
    using namespace valkyrie;

    struct PerftCase {
        std::string_view name;
        std::string_view fen;
        int              depth;
        uint64_t         expected_nodes;
    };

    constexpr std::array<PerftCase, 7> kSuite = {{
        {"Startpos (Depth 1)", Position::kStartFEN, 1, 20ULL},
        {"Startpos (Depth 2)", Position::kStartFEN, 2, 400ULL},
        {"Startpos (Depth 3)", Position::kStartFEN, 3, 8902ULL},
        {"Startpos (Depth 4)", Position::kStartFEN, 4, 197281ULL},
        {"Startpos (Depth 5)", Position::kStartFEN, 5, 4865609ULL},
        {"Kiwipete (Depth 4)", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
        {"Position 3 EP/Pin (Depth 5)", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL}
    }};

    std::cout << "=== SparkFish 4.1 Alpha (movegen.hpp) - Stage 2 Perft Verification Suite ===\n";
    Position pos;
    for (const auto& tc : kSuite) {
        const bool ok = pos.set_from_fen(tc.fen);
        assert(ok);

        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t nodes = perft(pos, tc.depth);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double mnps = (ms > 0.0) ? (static_cast<double>(nodes) / (ms * 1000.0)) : 0.0;

        std::cout << std::left << std::setw(28) << tc.name
                  << " | nodes = " << std::right << std::setw(9) << nodes
                  << " | expected = " << std::setw(9) << tc.expected_nodes
                  << " | " << std::fixed << std::setprecision(2) << std::setw(7) << ms << " ms ("
                  << mnps << " MNPS) "
                  << (nodes == tc.expected_nodes ? "[PASS]" : "[FAIL]") << "\n";
        assert(nodes == tc.expected_nodes);
    }

    std::cout << "All Perft tests passed.\n";
    return 0;
}
#endif