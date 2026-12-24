/**
 * @file position.hpp
 * @version SparkFish 4.1 Alpha
 * @brief SparkFish C++20 Chess Engine - Core Types, Bitboard, 16-bit Move,
 *        (768x16hm PSQ + 23,296 Slider Threats)->1024x2->1x8 Bullet NNUE Indexing, StateInfo & Make/Undo Position Core.
 * @standard C++20 (-std=c++20 / /std:c++20)
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#if defined(_MSC_VER)
#include <cstdlib> // for _byteswap_uint64
#endif

namespace valkyrie {

// ============================================================================
// 0. C++20 64-bit Byte-Swap Helper (replaces C++23 std::byteswap)
// ============================================================================

[[nodiscard]] constexpr uint64_t bswap64(uint64_t x) noexcept {
    if (std::is_constant_evaluated()) {
        return ((x & 0x00000000000000FFULL) << 56U) |
               ((x & 0x000000000000FF00ULL) << 40U) |
               ((x & 0x0000000000FF0000ULL) << 24U) |
               ((x & 0x00000000FF000000ULL) <<  8U) |
               ((x & 0x000000FF00000000ULL) >>  8U) |
               ((x & 0x0000FF0000000000ULL) >> 24U) |
               ((x & 0x00FF000000000000ULL) >> 40U) |
               ((x & 0xFF00000000000000ULL) >> 56U);
    } else {
#if defined(_MSC_VER)
        return _byteswap_uint64(x);
#elif defined(__GNUC__) || defined(__clang__)
        return __builtin_bswap64(x);
#else
        return ((x & 0x00000000000000FFULL) << 56U) |
               ((x & 0x000000000000FF00ULL) << 40U) |
               ((x & 0x0000000000FF0000ULL) << 24U) |
               ((x & 0x00000000FF000000ULL) <<  8U) |
               ((x & 0x000000FF00000000ULL) >>  8U) |
               ((x & 0x0000FF0000000000ULL) >> 24U) |
               ((x & 0x00FF000000000000ULL) >> 40U) |
               ((x & 0xFF00000000000000ULL) >> 56U);
#endif
    }
}

// ============================================================================
// 1. Core Enums & Constants (Color, PieceType, Square, CastlingRights)
// ============================================================================

enum class Color : uint8_t {
    White = 0,
    Black = 1,
    None  = 2
};

[[nodiscard]] constexpr Color operator~(Color c) noexcept {
    return (c == Color::White) ? Color::Black : (c == Color::Black ? Color::White : Color::None);
}

enum class PieceType : uint8_t {
    Pawn   = 0,
    Knight = 1,
    Bishop = 2,
    Rook   = 3,
    Queen  = 4,
    King   = 5,
    None   = 6
};

// 12 concrete piece codes (0..5: White P,N,B,R,Q,K; 6..11: Black p,n,b,r,q,k; 12: None)
enum class Piece : uint8_t {
    WhitePawn = 0, WhiteKnight = 1, WhiteBishop = 2, WhiteRook = 3, WhiteQueen = 4, WhiteKing = 5,
    BlackPawn = 6, BlackKnight = 7, BlackBishop = 8, BlackRook = 9, BlackQueen = 10, BlackKing = 11,
    None = 12
};

[[nodiscard]] constexpr Piece make_piece(Color c, PieceType pt) noexcept {
    if (c == Color::None || pt == PieceType::None) return Piece::None;
    return static_cast<Piece>(static_cast<uint8_t>(c) * 6U + static_cast<uint8_t>(pt));
}

inline constexpr std::array<Color, 13> kPieceColorTable = {
    Color::White, Color::White, Color::White, Color::White, Color::White, Color::White,
    Color::Black, Color::Black, Color::Black, Color::Black, Color::Black, Color::Black,
    Color::None
};

inline constexpr std::array<PieceType, 13> kPieceTypeTable = {
    PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King,
    PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen, PieceType::King,
    PieceType::None
};

[[nodiscard]] constexpr Color piece_color(Piece p) noexcept {
    return kPieceColorTable[static_cast<size_t>(p)];
}

[[nodiscard]] constexpr PieceType piece_type(Piece p) noexcept {
    return kPieceTypeTable[static_cast<size_t>(p)];
}

[[nodiscard]] constexpr char piece_to_char(Piece p) noexcept {
    constexpr std::string_view kChars = "PNBRQKpnbrqk.";
    const auto idx = static_cast<size_t>(p);
    return (idx < kChars.size()) ? kChars[idx] : '.';
}

[[nodiscard]] constexpr Piece char_to_piece(char ch) noexcept {
    constexpr std::string_view kChars = "PNBRQKpnbrqk";
    const auto pos = kChars.find(ch);
    return (pos != std::string_view::npos) ? static_cast<Piece>(pos) : Piece::None;
}

// Square: Little-Endian Rank-File Mapping (LERF: a1=0, h1=7, a8=56, h8=63)
enum class Square : uint8_t {
    a1 = 0,  b1, c1, d1, e1, f1, g1, h1,
    a2 = 8,  b2, c2, d2, e2, f2, g2, h2,
    a3 = 16, b3, c3, d3, e3, f3, g3, h3,
    a4 = 24, b4, c4, d4, e4, f4, g4, h4,
    a5 = 32, b5, c5, d5, e5, f5, g5, h5,
    a6 = 40, b6, c6, d6, e6, f6, g6, h6,
    a7 = 48, b7, c7, d7, e7, f7, g7, h7,
    a8 = 56, b8, c8, d8, e8, f8, g8, h8,
    None = 64
};

[[nodiscard]] constexpr uint8_t sq_index(Square s) noexcept {
    return static_cast<uint8_t>(s);
}

[[nodiscard]] constexpr uint8_t file_of(Square s) noexcept {
    return static_cast<uint8_t>(s) & 7U;
}

[[nodiscard]] constexpr uint8_t rank_of(Square s) noexcept {
    return static_cast<uint8_t>(s) >> 3U;
}

[[nodiscard]] constexpr Square make_square(uint8_t file, uint8_t rank) noexcept {
    return static_cast<Square>((rank << 3U) | (file & 7U));
}

// Vertical flip (sq ^ 56): mirrors ranks for Black/White perspective normalization in NNUE
[[nodiscard]] constexpr Square flip_vertical(Square s) noexcept {
    return (s == Square::None) ? Square::None : static_cast<Square>(static_cast<uint8_t>(s) ^ 56U);
}

// Horizontal flip (sq ^ 7): mirrors files for NNUE king-bucket horizontal symmetry
[[nodiscard]] constexpr Square flip_horizontal(Square s) noexcept {
    return (s == Square::None) ? Square::None : static_cast<Square>(static_cast<uint8_t>(s) ^ 7U);
}

[[nodiscard]] inline std::string square_to_string(Square s) {
    if (s == Square::None || sq_index(s) >= 64U) return "-";
    std::string out(2, ' ');
    out[0] = static_cast<char>('a' + file_of(s));
    out[1] = static_cast<char>('1' + rank_of(s));
    return out;
}

[[nodiscard]] constexpr Square string_to_square(std::string_view sv) noexcept {
    if (sv.size() < 2) return Square::None;
    const char f = sv[0];
    const char r = sv[1];
    if (f < 'a' || f > 'h' || r < '1' || r > '8') return Square::None;
    return make_square(static_cast<uint8_t>(f - 'a'), static_cast<uint8_t>(r - '1'));
}

// Board ray/step direction offsets
enum class Direction : int8_t {
    North      =  8,
    South      = -8,
    East       =  1,
    West       = -1,
    NorthEast  =  9,
    NorthWest  =  7,
    SouthEast  = -7,
    SouthWest  = -9,
    NorthNorth = 16,
    SouthSouth = -16
};

// Castling rights bitmask (4-bit)
enum class CastlingRights : uint8_t {
    None            = 0,
    WhiteKingside   = 1 << 0, // K (0b0001)
    WhiteQueenside  = 1 << 1, // Q (0b0010)
    BlackKingside   = 1 << 2, // k (0b0100)
    BlackQueenside  = 1 << 3, // q (0b1000)
    WhiteBoth       = WhiteKingside | WhiteQueenside,
    BlackBoth       = BlackKingside | BlackQueenside,
    All             = WhiteBoth | BlackBoth
};

[[nodiscard]] constexpr CastlingRights operator|(CastlingRights a, CastlingRights b) noexcept {
    return static_cast<CastlingRights>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}
[[nodiscard]] constexpr CastlingRights operator&(CastlingRights a, CastlingRights b) noexcept {
    return static_cast<CastlingRights>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}
[[nodiscard]] constexpr CastlingRights operator~(CastlingRights a) noexcept {
    return static_cast<CastlingRights>(~static_cast<uint8_t>(a) & 0x0FU);
}
constexpr CastlingRights& operator|=(CastlingRights& a, CastlingRights b) noexcept {
    a = a | b;
    return a;
}
constexpr CastlingRights& operator&=(CastlingRights& a, CastlingRights b) noexcept {
    a = a & b;
    return a;
}

// ============================================================================
// 2. Bitboard Wrapper (zero-overhead uint64_t + C++20 <bit> / portable bswap64)
// ============================================================================

class Bitboard {
public:
    static constexpr uint64_t kFileA = 0x0101010101010101ULL;
    static constexpr uint64_t kFileB = kFileA << 1U;
    static constexpr uint64_t kFileG = kFileA << 6U;
    static constexpr uint64_t kFileH = kFileA << 7U;
    static constexpr uint64_t kNotFileA  = ~kFileA;
    static constexpr uint64_t kNotFileH  = ~kFileH;
    static constexpr uint64_t kNotFileAB = ~(kFileA | kFileB);
    static constexpr uint64_t kNotFileGH = ~(kFileG | kFileH);

    static constexpr uint64_t kRank1 = 0x00000000000000FFULL;
    static constexpr uint64_t kRank4 = kRank1 << (8U * 3U);
    static constexpr uint64_t kRank5 = kRank1 << (8U * 4U);
    static constexpr uint64_t kRank8 = kRank1 << (8U * 7U);

    constexpr Bitboard() noexcept : bits_(0ULL) {}
    constexpr explicit Bitboard(uint64_t raw) noexcept : bits_(raw) {}

    [[nodiscard]] static constexpr Bitboard from_square(Square s) noexcept {
        return (sq_index(s) < 64U) ? Bitboard(1ULL << sq_index(s)) : Bitboard(0ULL);
    }

    [[nodiscard]] constexpr uint64_t raw() const noexcept { return bits_; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return bits_ != 0ULL; }
    [[nodiscard]] constexpr bool empty() const noexcept { return bits_ == 0ULL; }
    [[nodiscard]] constexpr bool any() const noexcept { return bits_ != 0ULL; }

    // Bit manipulation
    constexpr void set(Square s) noexcept {
        assert(sq_index(s) < 64U);
        bits_ |= (1ULL << sq_index(s));
    }

    constexpr void clear(Square s) noexcept {
        assert(sq_index(s) < 64U);
        bits_ &= ~(1ULL << sq_index(s));
    }

    constexpr void toggle(Square s) noexcept {
        assert(sq_index(s) < 64U);
        bits_ ^= (1ULL << sq_index(s));
    }

    [[nodiscard]] constexpr bool test(Square s) const noexcept {
        assert(sq_index(s) < 64U);
        return (bits_ & (1ULL << sq_index(s))) != 0ULL;
    }

    // C++20 <bit> hardware bit operations: popcount / countr_zero / countl_zero
    [[nodiscard]] constexpr int popcount() const noexcept {
        return std::popcount(bits_);
    }

    [[nodiscard]] constexpr Square lsb() const noexcept {
        assert(bits_ != 0ULL);
        return static_cast<Square>(std::countr_zero(bits_));
    }

    [[nodiscard]] constexpr Square msb() const noexcept {
        assert(bits_ != 0ULL);
        return static_cast<Square>(63 - std::countl_zero(bits_));
    }

    constexpr Square pop_lsb() noexcept {
        assert(bits_ != 0ULL);
        const auto s = lsb();
        bits_ &= (bits_ - 1ULL);
        return s;
    }

    // Vertically flip the entire bitboard (a1 <-> a8) using portable bswap64
    [[nodiscard]] constexpr Bitboard flip_vertical() const noexcept {
        return Bitboard(bswap64(bits_));
    }

    // Compile-time directional shift with file A/H wrap-around masking
    template <Direction Dir>
    [[nodiscard]] constexpr Bitboard shift() const noexcept {
        if constexpr (Dir == Direction::North)           return Bitboard(bits_ << 8U);
        else if constexpr (Dir == Direction::South)      return Bitboard(bits_ >> 8U);
        else if constexpr (Dir == Direction::NorthNorth) return Bitboard(bits_ << 16U);
        else if constexpr (Dir == Direction::SouthSouth) return Bitboard(bits_ >> 16U);
        else if constexpr (Dir == Direction::East)       return Bitboard((bits_ & kNotFileH) << 1U);
        else if constexpr (Dir == Direction::West)       return Bitboard((bits_ & kNotFileA) >> 1U);
        else if constexpr (Dir == Direction::NorthEast)  return Bitboard((bits_ & kNotFileH) << 9U);
        else if constexpr (Dir == Direction::NorthWest)  return Bitboard((bits_ & kNotFileA) << 7U);
        else if constexpr (Dir == Direction::SouthEast)  return Bitboard((bits_ & kNotFileH) >> 7U);
        else if constexpr (Dir == Direction::SouthWest)  return Bitboard((bits_ & kNotFileA) >> 9U);
        else return Bitboard(0ULL);
    }

    // Runtime directional shift
    [[nodiscard]] constexpr Bitboard shifted(Direction dir) const noexcept {
        switch (dir) {
            case Direction::North:      return shift<Direction::North>();
            case Direction::South:      return shift<Direction::South>();
            case Direction::East:       return shift<Direction::East>();
            case Direction::West:       return shift<Direction::West>();
            case Direction::NorthEast:  return shift<Direction::NorthEast>();
            case Direction::NorthWest:  return shift<Direction::NorthWest>();
            case Direction::SouthEast:  return shift<Direction::SouthEast>();
            case Direction::SouthWest:  return shift<Direction::SouthWest>();
            case Direction::NorthNorth: return shift<Direction::NorthNorth>();
            case Direction::SouthSouth: return shift<Direction::SouthSouth>();
        }
        return Bitboard(0ULL);
    }

    // Range-based for-loop iterator: for (Square sq : bb) { ... }
    class Iterator {
    public:
        constexpr explicit Iterator(uint64_t b) noexcept : bits_(b) {}
        [[nodiscard]] constexpr Square operator*() const noexcept {
            return static_cast<Square>(std::countr_zero(bits_));
        }
        constexpr Iterator& operator++() noexcept {
            bits_ &= (bits_ - 1ULL);
            return *this;
        }
        [[nodiscard]] constexpr bool operator!=(const Iterator& other) const noexcept {
            return bits_ != other.bits_;
        }
    private:
        uint64_t bits_;
    };

    [[nodiscard]] constexpr Iterator begin() const noexcept { return Iterator(bits_); }
    [[nodiscard]] constexpr Iterator end() const noexcept { return Iterator(0ULL); }

    // Bitwise operators
    [[nodiscard]] constexpr Bitboard operator|(Bitboard rhs) const noexcept { return Bitboard(bits_ | rhs.bits_); }
    [[nodiscard]] constexpr Bitboard operator&(Bitboard rhs) const noexcept { return Bitboard(bits_ & rhs.bits_); }
    [[nodiscard]] constexpr Bitboard operator^(Bitboard rhs) const noexcept { return Bitboard(bits_ ^ rhs.bits_); }
    [[nodiscard]] constexpr Bitboard operator~() const noexcept { return Bitboard(~bits_); }
    constexpr Bitboard& operator|=(Bitboard rhs) noexcept { bits_ |= rhs.bits_; return *this; }
    constexpr Bitboard& operator&=(Bitboard rhs) noexcept { bits_ &= rhs.bits_; return *this; }
    constexpr Bitboard& operator^=(Bitboard rhs) noexcept { bits_ ^= rhs.bits_; return *this; }

    [[nodiscard]] constexpr bool operator==(const Bitboard& rhs) const noexcept {
        return bits_ == rhs.bits_;
    }
    [[nodiscard]] constexpr bool operator!=(const Bitboard& rhs) const noexcept {
        return bits_ != rhs.bits_;
    }

private:
    uint64_t bits_;
};

// ============================================================================
// 3. Compact 16-bit Move Representation (from_sq:6, to_sq:6, flags:4)
// ============================================================================
// Bit Layout:
//   bits [ 0.. 5] : from_sq (0..63)
//   bits [ 6..11] : to_sq   (0..63)
//   bits [12..15] : MoveFlag (4 bits: Quiet, DoublePawnPush, Castling, EnPassant, Promotions)

enum class MoveFlag : uint8_t {
    Quiet              = 0b0000, // 0: Quiet move
    DoublePawnPush     = 0b0001, // 1: Double pawn push
    KingCastle         = 0b0010, // 2: Kingside castling (O-O)
    QueenCastle        = 0b0011, // 3: Queenside castling (O-O-O)
    Capture            = 0b0100, // 4: Normal capture
    EnPassantCapture   = 0b0101, // 5: En passant capture
    PromoKnight        = 0b1000, // 8: Quiet knight promotion
    PromoBishop        = 0b1001, // 9: Quiet bishop promotion
    PromoRook          = 0b1010, // 10: Quiet rook promotion
    PromoQueen         = 0b1011, // 11: Quiet queen promotion
    PromoCaptureKnight = 0b1100, // 12: Capture with knight promotion
    PromoCaptureBishop = 0b1101, // 13: Capture with bishop promotion
    PromoCaptureRook   = 0b1110, // 14: Capture with rook promotion
    PromoCaptureQueen  = 0b1111  // 15: Capture with queen promotion
};

struct Move {
    uint16_t data_ = 0;

    constexpr Move() noexcept = default;
    constexpr explicit Move(uint16_t raw) noexcept : data_(raw) {}

    constexpr Move(Square from, Square to, MoveFlag flags = MoveFlag::Quiet) noexcept
        : data_(static_cast<uint16_t>(
              (static_cast<uint16_t>(from) & 0x3FU) |
              ((static_cast<uint16_t>(to) & 0x3FU) << 6U) |
              ((static_cast<uint16_t>(flags) & 0x0FU) << 12U))) {}

    [[nodiscard]] static constexpr Move null() noexcept { return Move(0); }

    [[nodiscard]] constexpr bool is_none() const noexcept { return data_ == 0; }
    [[nodiscard]] constexpr uint16_t raw() const noexcept { return data_; }

    [[nodiscard]] constexpr Square from_sq() const noexcept {
        return static_cast<Square>(data_ & 0x3FU);
    }

    [[nodiscard]] constexpr Square to_sq() const noexcept {
        return static_cast<Square>((data_ >> 6U) & 0x3FU);
    }

    [[nodiscard]] constexpr MoveFlag flags() const noexcept {
        return static_cast<MoveFlag>((data_ >> 12U) & 0x0FU);
    }

    [[nodiscard]] constexpr bool is_capture() const noexcept {
        return (static_cast<uint8_t>(flags()) & 0b0100U) != 0U;
    }

    [[nodiscard]] constexpr bool is_promotion() const noexcept {
        return (static_cast<uint8_t>(flags()) & 0b1000U) != 0U;
    }

    [[nodiscard]] constexpr bool is_en_passant() const noexcept {
        return flags() == MoveFlag::EnPassantCapture;
    }

    [[nodiscard]] constexpr bool is_castling() const noexcept {
        const auto f = flags();
        return f == MoveFlag::KingCastle || f == MoveFlag::QueenCastle;
    }

    [[nodiscard]] constexpr bool is_double_pawn_push() const noexcept {
        return flags() == MoveFlag::DoublePawnPush;
    }

    [[nodiscard]] constexpr PieceType promotion_type() const noexcept {
        if (!is_promotion()) return PieceType::None;
        // Low 2 bits (0..3) map to Knight(1), Bishop(2), Rook(3), Queen(4)
        return static_cast<PieceType>(((static_cast<uint8_t>(flags()) & 0b0011U) + 1U));
    }

    [[nodiscard]] inline std::string to_uci(bool chess960 = false) const {
        if (is_none()) return "0000";
        const Square from = from_sq();
        Square to = to_sq();
        if (!chess960 && is_castling()) {
            const bool is_white = (rank_of(from) == 0U);
            to = (flags() == MoveFlag::KingCastle)
                ? (is_white ? Square::g1 : Square::g8)
                : (is_white ? Square::c1 : Square::c8);
        }
        std::string s = square_to_string(from) + square_to_string(to);
        if (is_promotion()) {
            constexpr char kPromoChars[] = {' ', 'n', 'b', 'r', 'q'};
            s.push_back(kPromoChars[static_cast<uint8_t>(promotion_type())]);
        }
        return s;
    }

    [[nodiscard]] constexpr bool operator==(const Move& rhs) const noexcept {
        return data_ == rhs.data_;
    }
    [[nodiscard]] constexpr bool operator!=(const Move& rhs) const noexcept {
        return data_ != rhs.data_;
    }
};

// ============================================================================
// 4. Zobrist Hash Tables (compile-time SplitMix64 generation, zero runtime init cost)
// ============================================================================

namespace zobrist {

struct Table {
    std::array<std::array<uint64_t, 64>, 12> piece_sq{};
    std::array<uint64_t, 16> castling{};
    std::array<uint64_t, 8>  ep_file{};
    uint64_t side_to_move{};
};

[[nodiscard]] consteval uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

[[nodiscard]] consteval Table generate_table() noexcept {
    Table t{};
    uint64_t seed = 0x56414C4B59524945ULL; // "VALKYRIE" ASCII hex seed
    for (size_t p = 0; p < 12; ++p) {
        for (size_t sq = 0; sq < 64; ++sq) {
            t.piece_sq[p][sq] = splitmix64_next(seed);
        }
    }
    for (size_t c = 0; c < 16; ++c) {
        t.castling[c] = splitmix64_next(seed);
    }
    for (size_t f = 0; f < 8; ++f) {
        t.ep_file[f] = splitmix64_next(seed);
    }
    t.side_to_move = splitmix64_next(seed);
    return t;
}

inline constexpr Table kKeys = generate_table();

} // namespace zobrist

// ============================================================================
// 5. K32H3 NNUE Feature Indexing (67,584 dims: 96 buckets x 11 planes x 64 squares)
// ============================================================================
// Specification:
//   - 32 horizontally mirrored king buckets x 3 state blocks (0: no queens/rooks, 1: rooks or own queen only, 2: enemy queen) = 96 buckets
//   - 11 piece planes per bucket (11 * 64 = 704 dims), total = 96 * 704 = 67,584
//   - Planes 0..9 (non-king pieces): p_idx = static_cast<int>(type) * 2 + (color != perspective)
//   - Plane 10 (king plane):         both friendly and enemy kings map to p_idx = 10
//   - Orientation: flip vertically (^ 56) for Black perspective; flip horizontally (^ 7) when perspective king is on files a-d

namespace nnue {

    inline constexpr int kNumKingBuckets = 32;
    inline constexpr int kNumStates = 3;
    inline constexpr int kNumBuckets = kNumKingBuckets * kNumStates; // 96
    inline constexpr int kNumPlanes = 11;
    inline constexpr int kBucketStride = kNumPlanes * 64;              // 704
    inline constexpr int kK32H3Dims = kNumBuckets * kBucketStride;  // 67,584
    inline constexpr int kHalfKAv2Dims = kK32H3Dims;                   // Legacy alias for compatibility

    inline constexpr std::array<int, 64> kK32H3KingBuckets = {
        -1, -1, -1, -1, 31, 30, 29, 28,
        -1, -1, -1, -1, 27, 26, 25, 24,
        -1, -1, -1, -1, 23, 22, 21, 20,
        -1, -1, -1, -1, 19, 18, 17, 16,
        -1, -1, -1, -1, 15, 14, 13, 12,
        -1, -1, -1, -1, 11, 10,  9,  8,
        -1, -1, -1, -1,  7,  6,  5,  4,
        -1, -1, -1, -1,  3,  2,  1,  0
    };

    struct FeaturePair {
        Square sq;
        Piece  piece;
        int    white_plane;
        int    black_plane;
        int    white_feature_idx;
        int    black_feature_idx;
    };

    [[nodiscard]] constexpr int k32h3_orient_sq(Color perspective, Square sq, Square king_sq) noexcept {
        uint8_t idx = static_cast<uint8_t>(sq_index(sq));
        if (perspective == Color::Black) {
            idx ^= 56U;
        }
        if (file_of(king_sq) < 4U) {
            idx ^= 7U;
        }
        return static_cast<int>(idx);
    }

    [[nodiscard]] constexpr int k32h3_bucket(Color perspective, Square king_sq, int state_block) noexcept {
        assert(king_sq != Square::None && state_block >= 0 && state_block < kNumStates);
        const int kb = kK32H3KingBuckets[static_cast<size_t>(k32h3_orient_sq(perspective, king_sq, king_sq))];
        assert(kb >= 0 && kb < kNumKingBuckets);
        return state_block * kNumKingBuckets + kb;
    }

    inline constexpr std::array<std::array<int, 12>, 2> kHalfKAv2PlaneTable = {{
        // perspective == White: own(W)=0,2,4,6,8,10  enemy(B)=1,3,5,7,9,10
        { 0, 2, 4, 6, 8, 10,  1, 3, 5, 7, 9, 10 },
        // perspective == Black: enemy(W)=1,3,5,7,9,10  own(B)=0,2,4,6,8,10
        { 1, 3, 5, 7, 9, 10,  0, 2, 4, 6, 8, 10 }
    }};

    [[nodiscard]] constexpr int halfkav2_plane(Color perspective, Piece p) noexcept {
        return kHalfKAv2PlaneTable[static_cast<size_t>(perspective)][static_cast<size_t>(p)];
    }

    [[nodiscard]] constexpr int k32h3_index(Color perspective, Square king_sq, int bucket, Piece p, Square sq) noexcept {
        assert(p != Piece::None && king_sq != Square::None && sq != Square::None);
        assert(bucket >= 0 && bucket < kNumBuckets);

        const int norm_sq = k32h3_orient_sq(perspective, sq, king_sq);
        const int p_idx = halfkav2_plane(perspective, p);
        const int idx = norm_sq + (p_idx << 6) + bucket * kBucketStride;

        assert(idx >= 0 && idx < kK32H3Dims);
        return idx;
    }

} // namespace nnue

// ============================================================================
// 6. StateInfo Irreversible State Snapshot (supports zero-copy O(1) make_move / undo_move)
// ============================================================================

struct StateInfo {
    CastlingRights castling        = CastlingRights::None;
    Square         ep_square       = Square::None;
    uint16_t       halfmove_clock  = 0;
    uint16_t       plies_from_null = 0;
    Piece          captured_piece  = Piece::None;
    uint64_t       zobrist_key     = 0ULL;
    uint64_t       pawn_key        = 0ULL;
    uint64_t       non_pawn_key[2] = { 0ULL, 0ULL };
};

// ============================================================================
// 7. Position Class (12 piece bitboards + 2 color occupancies + FEN + Make/Undo + Zobrist)
// ============================================================================

class Position {
public:
    static constexpr std::string_view kStartFEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    Position() noexcept {
        clear();
    }

    static constexpr size_t castling_index(Color c, bool kingside) noexcept {
        return (c == Color::White ? 0U : 2U) + (kingside ? 0U : 1U);
    }

    // Reset to an empty board (initialized with castling[0] Zobrist baseline so zobrist_key_ == compute_zobrist_from_scratch() holds)
    void clear() noexcept {
        piece_bbs_.fill(Bitboard(0ULL));
        color_bbs_.fill(Bitboard(0ULL));
        mailbox_.fill(Piece::None);
        side_to_move_ = Color::White;
        castling_     = CastlingRights::None;
        chess960_     = false;
        castling_rook_sq_.fill(Square::None);
        castling_path_.fill(Bitboard(0ULL));
        castling_mask_.fill(0x0FU);
        ep_square_       = Square::None;
        halfmove_clk_    = 0;
        plies_from_null_ = 0;
        fullmove_num_    = 1;
        zobrist_key_ = zobrist::kKeys.castling[0];
        pawn_key_ = 0ULL;
        non_pawn_key_.fill(0ULL);
        history_size_ = 0;
    }

    // Parse standard FEN / X-FEN / Shredder-FEN; returns true on success, or false leaving the current position unchanged
    [[nodiscard]] bool set_from_fen(std::string_view fen_str, bool is_chess960 = false) {
        Position temp;
        // Zero zobrist_key_ first so pieces, side to move, castling rights, and en passant are XORed cleanly without duplicating kKeys.castling[0]
        temp.zobrist_key_ = 0ULL;
        temp.chess960_ = is_chess960;

        std::string fen_copy(fen_str);
        std::istringstream iss(fen_copy);

        std::string board_part, side_part, castle_part, ep_part;
        if (!(iss >> board_part >> side_part >> castle_part >> ep_part)) {
            return false;
        }

        // 1. Parse piece placement (from a8 to h1)
        int rank = 7;
        int file = 0;
        for (char ch : board_part) {
            if (ch == '/') {
                if (file != 8 || rank <= 0) return false;
                --rank;
                file = 0;
            } else if (ch >= '1' && ch <= '8') {
                file += (ch - '0');
                if (file > 8) return false;
            } else {
                const Piece p = char_to_piece(ch);
                if (p == Piece::None || file >= 8 || rank < 0) return false;
                temp.put_piece(p, make_square(static_cast<uint8_t>(file), static_cast<uint8_t>(rank)));
                ++file;
            }
        }
        if (rank != 0 || file != 8) return false;

        // 2. Parse side to move
        if (side_part == "w") {
            temp.side_to_move_ = Color::White;
        } else if (side_part == "b") {
            temp.side_to_move_ = Color::Black;
            temp.zobrist_key_ ^= zobrist::kKeys.side_to_move;
        } else {
            return false;
        }

        // 3. Parse castling rights (supports standard FEN/X-FEN KQkq and Shredder-FEN A-H / a-h)
        temp.castling_ = CastlingRights::None;
        temp.castling_rook_sq_.fill(Square::None);
        temp.castling_path_.fill(Bitboard(0ULL));
        temp.castling_mask_.fill(0x0FU);

        auto register_castling_right = [&](Color c, bool kingside, Square ksq, Square rsq) noexcept {
            const size_t idx = castling_index(c, kingside);
            const CastlingRights flag = (c == Color::White)
                ? (kingside ? CastlingRights::WhiteKingside : CastlingRights::WhiteQueenside)
                : (kingside ? CastlingRights::BlackKingside : CastlingRights::BlackQueenside);
            const CastlingRights both = (c == Color::White) ? CastlingRights::WhiteBoth : CastlingRights::BlackBoth;
            const uint8_t r_rank = (c == Color::White) ? 0U : 7U;
            const Square k_to = kingside
                ? (c == Color::White ? Square::g1 : Square::g8)
                : (c == Color::White ? Square::c1 : Square::c8);
            const Square r_to = kingside
                ? (c == Color::White ? Square::f1 : Square::f8)
                : (c == Color::White ? Square::d1 : Square::d8);

            temp.castling_ |= flag;
            temp.castling_rook_sq_[idx] = rsq;
            temp.castling_mask_[sq_index(ksq)] &= static_cast<uint8_t>(~static_cast<uint8_t>(both));
            temp.castling_mask_[sq_index(rsq)] &= static_cast<uint8_t>(~static_cast<uint8_t>(flag));

            Bitboard path(0ULL);
            const uint8_t kf0 = std::min(file_of(ksq), file_of(k_to));
            const uint8_t kf1 = std::max(file_of(ksq), file_of(k_to));
            for (uint8_t f = kf0; f <= kf1; ++f) path.set(make_square(f, r_rank));
            const uint8_t rf0 = std::min(file_of(rsq), file_of(r_to));
            const uint8_t rf1 = std::max(file_of(rsq), file_of(r_to));
            for (uint8_t f = rf0; f <= rf1; ++f) path.set(make_square(f, r_rank));
            path.clear(ksq);
            path.clear(rsq);
            temp.castling_path_[idx] = path;

            const Square std_ksq = (c == Color::White) ? Square::e1 : Square::e8;
            const Square std_rsq = kingside
                ? (c == Color::White ? Square::h1 : Square::h8)
                : (c == Color::White ? Square::a1 : Square::a8);
            if (ksq != std_ksq || rsq != std_rsq) {
                temp.chess960_ = true;
            }
        };

        auto find_outer_rook = [&](Color c, Square ksq, bool kingside) noexcept -> Square {
            const uint8_t r_rank = (c == Color::White) ? 0U : 7U;
            const Piece target_rook = make_piece(c, PieceType::Rook);
            if (kingside) {
                for (int f = 7; f > static_cast<int>(file_of(ksq)); --f) {
                    const Square s = make_square(static_cast<uint8_t>(f), r_rank);
                    if (temp.piece_on(s) == target_rook) return s;
                }
            } else {
                for (int f = 0; f < static_cast<int>(file_of(ksq)); ++f) {
                    const Square s = make_square(static_cast<uint8_t>(f), r_rank);
                    if (temp.piece_on(s) == target_rook) return s;
                }
            }
            return Square::None;
        };

        const Square w_ksq = temp.pieces(Color::White, PieceType::King).any()
            ? temp.pieces(Color::White, PieceType::King).lsb()
            : Square::None;
        const Square b_ksq = temp.pieces(Color::Black, PieceType::King).any()
            ? temp.pieces(Color::Black, PieceType::King).lsb()
            : Square::None;

        if (castle_part != "-") {
            for (char ch : castle_part) {
                if (ch == 'K') {
                    if (w_ksq != Square::None && rank_of(w_ksq) == 0U) {
                        const Square rsq = find_outer_rook(Color::White, w_ksq, true);
                        if (rsq != Square::None) register_castling_right(Color::White, true, w_ksq, rsq);
                    }
                } else if (ch == 'Q') {
                    if (w_ksq != Square::None && rank_of(w_ksq) == 0U) {
                        const Square rsq = find_outer_rook(Color::White, w_ksq, false);
                        if (rsq != Square::None) register_castling_right(Color::White, false, w_ksq, rsq);
                    }
                } else if (ch == 'k') {
                    if (b_ksq != Square::None && rank_of(b_ksq) == 7U) {
                        const Square rsq = find_outer_rook(Color::Black, b_ksq, true);
                        if (rsq != Square::None) register_castling_right(Color::Black, true, b_ksq, rsq);
                    }
                } else if (ch == 'q') {
                    if (b_ksq != Square::None && rank_of(b_ksq) == 7U) {
                        const Square rsq = find_outer_rook(Color::Black, b_ksq, false);
                        if (rsq != Square::None) register_castling_right(Color::Black, false, b_ksq, rsq);
                    }
                } else if (ch >= 'A' && ch <= 'H') {
                    const Square rsq = make_square(static_cast<uint8_t>(ch - 'A'), 0U);
                    if (w_ksq != Square::None && rank_of(w_ksq) == 0U &&
                        temp.piece_on(rsq) == Piece::WhiteRook && rsq != w_ksq)
                    {
                        register_castling_right(Color::White, file_of(rsq) > file_of(w_ksq), w_ksq, rsq);
                    }
                } else if (ch >= 'a' && ch <= 'h') {
                    const Square rsq = make_square(static_cast<uint8_t>(ch - 'a'), 7U);
                    if (b_ksq != Square::None && rank_of(b_ksq) == 7U &&
                        temp.piece_on(rsq) == Piece::BlackRook && rsq != b_ksq)
                    {
                        register_castling_right(Color::Black, file_of(rsq) > file_of(b_ksq), b_ksq, rsq);
                    }
                } else {
                    return false;
                }
            }
        }
        temp.zobrist_key_ ^= zobrist::kKeys.castling[static_cast<uint8_t>(temp.castling_)];

        // 4. Parse en passant target square
        if (ep_part == "-") {
            temp.ep_square_ = Square::None;
        } else {
            const Square ep = string_to_square(ep_part);
            if (ep == Square::None || (rank_of(ep) != 2U && rank_of(ep) != 5U)) return false;
            temp.ep_square_ = ep;
            temp.zobrist_key_ ^= zobrist::kKeys.ep_file[file_of(ep)];
        }

        // 5. Parse halfmove clock and fullmove number (optional; default to 0 and 1 if omitted)
        int hm = 0, fm = 1;
        if (iss >> hm) {
            temp.halfmove_clk_ = static_cast<uint16_t>(std::max(0, hm));
            temp.plies_from_null_ = temp.halfmove_clk_;
            if (iss >> fm) {
                temp.fullmove_num_ = static_cast<uint16_t>(std::max(1, fm));
            }
        }

        assert(temp.zobrist_key_ == temp.compute_zobrist_from_scratch());
        *this = std::move(temp);
        return true;
    }

    // Export FEN string (uses Shredder-FEN castling notation in Chess960 mode)
    [[nodiscard]] std::string to_fen() const {
        std::ostringstream oss;
        for (int rank = 7; rank >= 0; --rank) {
            int empty_cnt = 0;
            for (int file = 0; file < 8; ++file) {
                const Piece p = piece_on(make_square(static_cast<uint8_t>(file), static_cast<uint8_t>(rank)));
                if (p == Piece::None) {
                    ++empty_cnt;
                } else {
                    if (empty_cnt > 0) {
                        oss << empty_cnt;
                        empty_cnt = 0;
                    }
                    oss << piece_to_char(p);
                }
            }
            if (empty_cnt > 0) oss << empty_cnt;
            if (rank > 0) oss << '/';
        }

        oss << ' ' << (side_to_move_ == Color::White ? 'w' : 'b') << ' ';

        if (castling_ == CastlingRights::None) {
            oss << '-';
        } else if (chess960_) {
            if ((castling_ & CastlingRights::WhiteKingside)  != CastlingRights::None)
                oss << static_cast<char>('A' + file_of(castling_rook_sq_[0]));
            if ((castling_ & CastlingRights::WhiteQueenside) != CastlingRights::None)
                oss << static_cast<char>('A' + file_of(castling_rook_sq_[1]));
            if ((castling_ & CastlingRights::BlackKingside)  != CastlingRights::None)
                oss << static_cast<char>('a' + file_of(castling_rook_sq_[2]));
            if ((castling_ & CastlingRights::BlackQueenside) != CastlingRights::None)
                oss << static_cast<char>('a' + file_of(castling_rook_sq_[3]));
        } else {
            if ((castling_ & CastlingRights::WhiteKingside)  != CastlingRights::None) oss << 'K';
            if ((castling_ & CastlingRights::WhiteQueenside) != CastlingRights::None) oss << 'Q';
            if ((castling_ & CastlingRights::BlackKingside)  != CastlingRights::None) oss << 'k';
            if ((castling_ & CastlingRights::BlackQueenside) != CastlingRights::None) oss << 'q';
        }

        oss << ' ' << square_to_string(ep_square_)
            << ' ' << halfmove_clk_
            << ' ' << fullmove_num_;
        return oss.str();
    }

    // Place a piece on square s and incrementally update bitboards and Zobrist keys
    constexpr void put_piece(Piece p, Square s) noexcept {
        assert(p != Piece::None && sq_index(s) < 64U);
        const auto p_idx = static_cast<size_t>(p);
        const auto c_idx = static_cast<size_t>(piece_color(p));
        piece_bbs_[p_idx].set(s);
        color_bbs_[c_idx].set(s);
        mailbox_[sq_index(s)] = p;
        const uint64_t key = zobrist::kKeys.piece_sq[p_idx][sq_index(s)];
        zobrist_key_ ^= key;
        if (piece_type(p) == PieceType::Pawn) {
            pawn_key_ ^= key;
        }
        else {
            non_pawn_key_[c_idx] ^= key;
        }
    }

    // Remove the piece on square s and incrementally update bitboards and Zobrist keys
    constexpr void remove_piece(Square s) noexcept {
        assert(sq_index(s) < 64U);
        const Piece p = mailbox_[sq_index(s)];
        if (p == Piece::None) return;
        const auto p_idx = static_cast<size_t>(p);
        const auto c_idx = static_cast<size_t>(piece_color(p));
        piece_bbs_[p_idx].clear(s);
        color_bbs_[c_idx].clear(s);
        mailbox_[sq_index(s)] = Piece::None;
        const uint64_t key = zobrist::kKeys.piece_sq[p_idx][sq_index(s)];
        zobrist_key_ ^= key;
        if (piece_type(p) == PieceType::Pawn) {
            pawn_key_ ^= key;
        }
        else {
            non_pawn_key_[c_idx] ^= key;
        }
    }

    // Move a piece via a single combined XOR on bitboards and Zobrist keys (avoids separate remove + put)
    constexpr void move_piece(Square from, Square to, Piece p) noexcept {
        assert(p != Piece::None && sq_index(from) < 64U && sq_index(to) < 64U);
        const auto p_idx = static_cast<size_t>(p);
        const auto c_idx = static_cast<size_t>(piece_color(p));
        const Bitboard from_to = Bitboard::from_square(from) | Bitboard::from_square(to);
        piece_bbs_[p_idx] ^= from_to;
        color_bbs_[c_idx] ^= from_to;
        mailbox_[sq_index(from)] = Piece::None;
        mailbox_[sq_index(to)]   = p;
        const uint64_t delta_key = zobrist::kKeys.piece_sq[p_idx][sq_index(from)] ^
                                   zobrist::kKeys.piece_sq[p_idx][sq_index(to)];
        zobrist_key_ ^= delta_key;
        if (piece_type(p) == PieceType::Pawn) {
            pawn_key_ ^= delta_key;
        } else {
            non_pawn_key_[c_idx] ^= delta_key;
        }
    }

    // Bitboard-only helpers for undo_move (no Zobrist updates; hashes are restored directly from StateInfo)
    constexpr void put_piece_no_hash(Piece p, Square s) noexcept {
        const auto p_idx = static_cast<size_t>(p);
        const auto c_idx = static_cast<size_t>(piece_color(p));
        piece_bbs_[p_idx].set(s);
        color_bbs_[c_idx].set(s);
        mailbox_[sq_index(s)] = p;
    }

    constexpr void remove_piece_no_hash(Piece p, Square s) noexcept {
        const auto p_idx = static_cast<size_t>(p);
        const auto c_idx = static_cast<size_t>(piece_color(p));
        piece_bbs_[p_idx].clear(s);
        color_bbs_[c_idx].clear(s);
        mailbox_[sq_index(s)] = Piece::None;
    }

    constexpr void move_piece_no_hash(Square from, Square to, Piece p) noexcept {
        const auto p_idx = static_cast<size_t>(p);
        const auto c_idx = static_cast<size_t>(piece_color(p));
        const Bitboard from_to = Bitboard::from_square(from) | Bitboard::from_square(to);
        piece_bbs_[p_idx] ^= from_to;
        color_bbs_[c_idx] ^= from_to;
        mailbox_[sq_index(from)] = Piece::None;
        mailbox_[sq_index(to)]   = p;
    }

    // Native null-move make/undo for Null Move Pruning (avoids sentinel dummy moves)
    void make_null_move(StateInfo& st) noexcept {
        st.castling        = castling_;
        st.ep_square       = ep_square_;
        st.halfmove_clock  = halfmove_clk_;
        st.plies_from_null = plies_from_null_;
        st.captured_piece  = Piece::None;
        st.zobrist_key     = zobrist_key_;
        if (history_size_ < kMaxHistory) {
            history_keys_[history_size_] = zobrist_key_;
        }
        ++history_size_;

        if (ep_square_ != Square::None) {
            zobrist_key_ ^= zobrist::kKeys.ep_file[file_of(ep_square_)];
            ep_square_ = Square::None;
        }

        ++halfmove_clk_;
        plies_from_null_ = 0;
        side_to_move_ = ~side_to_move_;
        zobrist_key_ ^= zobrist::kKeys.side_to_move;
    }

    void undo_null_move(const StateInfo& st) noexcept {
        side_to_move_    = ~side_to_move_;
        castling_        = st.castling;
        ep_square_       = st.ep_square;
        halfmove_clk_    = st.halfmove_clock;
        plies_from_null_ = st.plies_from_null;
        zobrist_key_     = st.zobrist_key;
        if (history_size_ > 0) {
            --history_size_;
        }
    }

    // Execute a move, saving irreversible state in st and incrementally updating bitboards and Zobrist keys
    void make_move(Move m, StateInfo& st) {
        assert(!m.is_none());

        // 1. Save irreversible state and hash keys to StateInfo
        st.castling        = castling_;
        st.ep_square       = ep_square_;
        st.halfmove_clock  = halfmove_clk_;
        st.plies_from_null = plies_from_null_;
        st.captured_piece  = Piece::None;
        st.zobrist_key     = zobrist_key_;
        st.pawn_key        = pawn_key_;
        st.non_pawn_key[0] = non_pawn_key_[0];
        st.non_pawn_key[1] = non_pawn_key_[1];

        if (history_size_ < kMaxHistory) {
            history_keys_[history_size_] = zobrist_key_;
        }
        ++history_size_;

        const Square   from  = m.from_sq();
        const Square   to    = m.to_sq();
        const MoveFlag fl    = m.flags();
        const Piece    moved = piece_on(from);
        const Color    us    = side_to_move_;
        const Color    them  = ~us;

        assert(moved != Piece::None && piece_color(moved) == us);

        // 2. Clear previous en passant square from Zobrist key
        if (ep_square_ != Square::None) {
            zobrist_key_ ^= zobrist::kKeys.ep_file[file_of(ep_square_)];
            ep_square_ = Square::None;
        }

        // 3. Update halfmove clock, plies from null, and fullmove number
        if (piece_type(moved) == PieceType::Pawn || m.is_capture()) {
            halfmove_clk_ = 0;
        } else {
            ++halfmove_clk_;
        }
        ++plies_from_null_;
        if (us == Color::Black) {
            ++fullmove_num_;
        }

        // 4. Handle captures (en passant, normal, and promotion captures)
        if (fl == MoveFlag::EnPassantCapture) {
            const Square cap_sq = (us == Color::White)
                ? static_cast<Square>(sq_index(to) - 8U)
                : static_cast<Square>(sq_index(to) + 8U);
            st.captured_piece = piece_on(cap_sq);
            assert(st.captured_piece == make_piece(them, PieceType::Pawn));
            remove_piece(cap_sq);
        } else if (m.is_capture()) {
            st.captured_piece = piece_on(to);
            assert(st.captured_piece != Piece::None && piece_color(st.captured_piece) == them);
            remove_piece(to);
        }

        // 5. Move piece (castling uses King-captures-Rook encoding; remove both then place both to handle Chess960 stay/swap cases)
        if (fl == MoveFlag::KingCastle || fl == MoveFlag::QueenCastle) {
            const bool ks = (fl == MoveFlag::KingCastle);
            const Square k_to = ks
                ? (us == Color::White ? Square::g1 : Square::g8)
                : (us == Color::White ? Square::c1 : Square::c8);
            const Square r_to = ks
                ? (us == Color::White ? Square::f1 : Square::f8)
                : (us == Color::White ? Square::d1 : Square::d8);
            const Square r_from = to;
            const Piece rook = make_piece(us, PieceType::Rook);
            assert(piece_type(moved) == PieceType::King && piece_on(r_from) == rook);
            remove_piece(from);
            remove_piece(r_from);
            put_piece(moved, k_to);
            put_piece(rook, r_to);
        } else if (m.is_promotion()) {
            remove_piece(from);
            put_piece(make_piece(us, m.promotion_type()), to);
        } else {
            move_piece(from, to, moved);
        }

        // 6. Set en passant target square on double pawn push
        if (fl == MoveFlag::DoublePawnPush) {
            ep_square_ = (us == Color::White)
                ? static_cast<Square>(sq_index(from) + 8U)
                : static_cast<Square>(sq_index(from) - 8U);
            zobrist_key_ ^= zobrist::kKeys.ep_file[file_of(ep_square_)];
        }

        // 7. Update castling rights and Zobrist key (short-circuit when no rights remain)
        if (castling_ != CastlingRights::None) {
            const CastlingRights new_cr = static_cast<CastlingRights>(
                static_cast<uint8_t>(castling_) & castling_mask_[sq_index(from)] & castling_mask_[sq_index(to)]);
            if (new_cr != castling_) {
                zobrist_key_ ^= zobrist::kKeys.castling[static_cast<uint8_t>(castling_)] ^
                                zobrist::kKeys.castling[static_cast<uint8_t>(new_cr)];
                castling_ = new_cr;
            }
        }

        // 8. Toggle side to move
        side_to_move_ = them;
        zobrist_key_ ^= zobrist::kKeys.side_to_move;

        assert(zobrist_key_ == compute_zobrist_from_scratch());
    }

    // Undo a move without recomputing hashes (restores all hash keys directly from StateInfo)
    void undo_move(Move m, const StateInfo& st) noexcept {
        assert(!m.is_none());

        // 1. Restore side to move (revert from opponent back to mover)
        const Color us = ~side_to_move_;
        side_to_move_  = us;

        if (us == Color::Black) {
            --fullmove_num_;
        }

        const Square   from = m.from_sq();
        const Square   to   = m.to_sq();
        const MoveFlag fl   = m.flags();

        // 2. Undo castling: remove king and rook from destination squares, then restore to origin squares (handles Chess960 overlap/swap)
        if (fl == MoveFlag::KingCastle || fl == MoveFlag::QueenCastle) {
            const bool ks = (fl == MoveFlag::KingCastle);
            const Square k_to = ks
                ? (us == Color::White ? Square::g1 : Square::g8)
                : (us == Color::White ? Square::c1 : Square::c8);
            const Square r_to = ks
                ? (us == Color::White ? Square::f1 : Square::f8)
                : (us == Color::White ? Square::d1 : Square::d8);
            const Square r_from = to;
            const Piece king = make_piece(us, PieceType::King);
            const Piece rook = make_piece(us, PieceType::Rook);
            remove_piece_no_hash(king, k_to);
            remove_piece_no_hash(rook, r_to);
            put_piece_no_hash(king, from);
            put_piece_no_hash(rook, r_from);
        } else {
            // 3. Move piece back from destination to origin (demoting promotions back to pawn)
            const Piece moved_on_to = mailbox_[sq_index(to)];
            if (m.is_promotion()) {
                remove_piece_no_hash(moved_on_to, to);
                put_piece_no_hash(make_piece(us, PieceType::Pawn), from);
            } else {
                move_piece_no_hash(to, from, moved_on_to);
            }

            // 4. Restore captured piece (en passant or normal capture)
            if (fl == MoveFlag::EnPassantCapture) {
                const Square cap_sq = (us == Color::White)
                    ? static_cast<Square>(sq_index(to) - 8U)
                    : static_cast<Square>(sq_index(to) + 8U);
                assert(st.captured_piece != Piece::None);
                put_piece_no_hash(st.captured_piece, cap_sq);
            } else if (st.captured_piece != Piece::None) {
                put_piece_no_hash(st.captured_piece, to);
            }
        }

        // 5. Restore irreversible state and all Zobrist / pawn / non-pawn hash keys from StateInfo in O(1)
        castling_        = st.castling;
        ep_square_       = st.ep_square;
        halfmove_clk_    = st.halfmove_clock;
        plies_from_null_ = st.plies_from_null;
        zobrist_key_     = st.zobrist_key;
        pawn_key_        = st.pawn_key;
        non_pawn_key_[0] = st.non_pawn_key[0];
        non_pawn_key_[1] = st.non_pawn_key[1];

        if (history_size_ > 0) {
            --history_size_;
        }

        assert(zobrist_key_ == compute_zobrist_from_scratch());
    }

    // Recompute the full Zobrist key from scratch (for debugging and invariant checks)
    [[nodiscard]] uint64_t compute_zobrist_from_scratch() const noexcept {
        uint64_t h = 0ULL;
        for (size_t p = 0; p < 12; ++p) {
            for (Square s : piece_bbs_[p]) {
                h ^= zobrist::kKeys.piece_sq[p][sq_index(s)];
            }
        }
        h ^= zobrist::kKeys.castling[static_cast<uint8_t>(castling_)];
        if (ep_square_ != Square::None) {
            h ^= zobrist::kKeys.ep_file[file_of(ep_square_)];
        }
        if (side_to_move_ == Color::Black) {
            h ^= zobrist::kKeys.side_to_move;
        }
        return h;
    }

    // FIDE repetition draw detection distinguishing search-tree cycles from game history:
    // 1. Within the search tree (i <= ply), a 2-fold repetition is treated as a draw cycle.
    // 2. In prior game history (i > ply), at least 2 prior occurrences (3-fold total) are required.
    [[nodiscard]] bool is_repetition_draw(int ply) const noexcept {
        const int max_dist = std::min<int>(halfmove_clk_, plies_from_null_);
        if (max_dist < 4) return false;
        const size_t valid_len = std::min(history_size_, kMaxHistory);
        const int end = std::min<int>(max_dist, static_cast<int>(valid_len));
        int past_game_count = 0;
        if (history_size_ <= kMaxHistory) {
            for (int i = 4; i <= end; i += 2) {
                if (history_keys_[history_size_ - static_cast<size_t>(i)] == zobrist_key_) {
                    if (i <= ply) {
                        return true; // Twofold repetition inside the search tree
                    }
                    if (++past_game_count >= 2) {
                        return true; // Seen twice in prior game history -> 3-fold repetition
                    }
                }
            }
        } else {
            for (int i = 4; i <= end; i += 2) {
                const size_t idx = history_size_ - static_cast<size_t>(i);
                if (idx < kMaxHistory && history_keys_[idx] == zobrist_key_) {
                    if (i <= ply) return true;
                    if (++past_game_count >= 2) return true;
                }
            }
        }
        return false;
    }

    [[nodiscard]] int repetition_count() const noexcept {
        int count = 1;
        const size_t valid_len = std::min(history_size_, kMaxHistory);
        for (size_t idx = valid_len; idx > 0; --idx) {
            if (history_keys_[idx - 1] == zobrist_key_) ++count;
        }
        return count;
    }

    // Compute K32H3 state block index for a perspective (0: no queens/rooks, 1: rooks or own queen only, 2: enemy queen)
    [[nodiscard]] constexpr int k32h3_state_block(Color perspective) const noexcept {
        if (pieces(~perspective, PieceType::Queen).any()) {
            return 2;
        }
        if (pieces(Color::White, PieceType::Rook).any() ||
            pieces(Color::Black, PieceType::Rook).any() ||
            pieces(perspective, PieceType::Queen).any()) {
            return 1;
        }
        return 0;
    }

    // Extract active K32H3 NNUE feature indices for the current position (67,584 dims)
    [[nodiscard]] std::vector<nnue::FeaturePair> extract_halfkav2_features() const {
        std::vector<nnue::FeaturePair> features;
        features.reserve(32);
        const Bitboard w_king_bb = pieces(Color::White, PieceType::King);
        const Bitboard b_king_bb = pieces(Color::Black, PieceType::King);
        if (w_king_bb.empty() || b_king_bb.empty()) return features;

        const Square w_ksq = w_king_bb.lsb();
        const Square b_ksq = b_king_bb.lsb();
        const int    w_bucket = nnue::k32h3_bucket(Color::White, w_ksq, k32h3_state_block(Color::White));
        const int    b_bucket = nnue::k32h3_bucket(Color::Black, b_ksq, k32h3_state_block(Color::Black));

        for (Square s : occupancy()) {
            const Piece p = piece_on(s);
            features.push_back(nnue::FeaturePair{
                s,
                p,
                nnue::halfkav2_plane(Color::White, p),
                nnue::halfkav2_plane(Color::Black, p),
                nnue::k32h3_index(Color::White, w_ksq, w_bucket, p, s),
                nnue::k32h3_index(Color::Black, b_ksq, b_bucket, p, s)
                });
        }
        return features;
    }

    // Read-only bitboard and state accessors
    [[nodiscard]] constexpr Bitboard pieces(Piece p) const noexcept {
        return piece_bbs_[static_cast<size_t>(p)];
    }
    [[nodiscard]] constexpr Bitboard pieces(Color c, PieceType pt) const noexcept {
        return piece_bbs_[static_cast<size_t>(make_piece(c, pt))];
    }
    [[nodiscard]] constexpr Bitboard pieces(Color c) const noexcept {
        return color_bbs_[static_cast<size_t>(c)];
    }
    [[nodiscard]] constexpr Bitboard occupancy() const noexcept {
        return color_bbs_[0] | color_bbs_[1];
    }
    [[nodiscard]] constexpr Piece piece_on(Square s) const noexcept {
        return (sq_index(s) < 64U) ? mailbox_[sq_index(s)] : Piece::None;
    }
    [[nodiscard]] constexpr Color side_to_move() const noexcept { return side_to_move_; }
    [[nodiscard]] constexpr CastlingRights castling_rights() const noexcept { return castling_; }
    [[nodiscard]] constexpr bool is_chess960() const noexcept { return chess960_; }
    constexpr void set_chess960(bool enabled) noexcept { chess960_ = enabled; }
    [[nodiscard]] constexpr Square castling_rook_sq(size_t idx) const noexcept { return castling_rook_sq_[idx]; }
    [[nodiscard]] constexpr Bitboard castling_path(size_t idx) const noexcept { return castling_path_[idx]; }
    [[nodiscard]] constexpr Square ep_square() const noexcept { return ep_square_; }
    [[nodiscard]] constexpr uint16_t halfmove_clock() const noexcept { return halfmove_clk_; }
    [[nodiscard]] constexpr uint16_t plies_from_null() const noexcept { return plies_from_null_; }
    [[nodiscard]] constexpr uint16_t fullmove_number() const noexcept { return fullmove_num_; }
    [[nodiscard]] constexpr uint64_t zobrist_key() const noexcept { return zobrist_key_; }
    [[nodiscard]] constexpr uint64_t pawn_key() const noexcept { return pawn_key_; }
    [[nodiscard]] constexpr uint64_t non_pawn_key(Color c) const noexcept {
        return non_pawn_key_[static_cast<size_t>(c)];
    }
    [[nodiscard]] constexpr size_t history_size() const noexcept { return history_size_; }
    [[nodiscard]] constexpr uint64_t history_key_at(size_t idx) const noexcept { return history_keys_[idx]; }
    static constexpr size_t kMaxHistoryCapacity = 1024;

private:
    static constexpr size_t kMaxHistory = 1024;

    std::array<Bitboard, 12> piece_bbs_{};
    std::array<Bitboard, 2>  color_bbs_{};
    std::array<Piece, 64>    mailbox_{};

    Color                   side_to_move_ = Color::White;
    CastlingRights          castling_ = CastlingRights::None;
    Square                  ep_square_ = Square::None;
    bool                    chess960_ = false;
    uint16_t                halfmove_clk_ = 0;
    uint16_t                plies_from_null_ = 0;
    uint16_t                fullmove_num_ = 1;
    uint64_t                zobrist_key_ = 0ULL;
    uint64_t                pawn_key_ = 0ULL;
    std::array<uint64_t, 2> non_pawn_key_{};

    // Castling metadata placed after hot scalars so positions without castling rights avoid cache-line pollution
    std::array<Square, 4>   castling_rook_sq_{ Square::None, Square::None, Square::None, Square::None };
    std::array<Bitboard, 4> castling_path_{};
    std::array<uint8_t, 64> castling_mask_{};

    std::array<uint64_t, kMaxHistory> history_keys_{};
    size_t                            history_size_ = 0;
};

} // namespace valkyrie

// ============================================================================
// 8. Standalone Unit-Test Entry Point (define VALKYRIE_STAGE1_MAIN to build standalone)
//    g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror -x c++ -DVALKYRIE_STAGE1_MAIN position.hpp -o position_test
// ============================================================================
#ifdef VALKYRIE_STAGE1_MAIN
int main() {
    using namespace valkyrie;

    Position pos;
    const bool ok = pos.set_from_fen(Position::kStartFEN);
    assert(ok);
    assert(pos.to_fen() == Position::kStartFEN);
    assert(pos.zobrist_key() == pos.compute_zobrist_from_scratch());

    const uint64_t init_hash = pos.zobrist_key();

    std::cout << "=== SparkFish 4.1 Alpha (position.hpp) - Stage 1 Self-Test ===\n";
    std::cout << "Initial FEN     : " << pos.to_fen() << "\n";
    std::cout << "Zobrist Key     : 0x" << std::hex << std::setw(16) << std::setfill('0')
              << init_hash << " ( scratch match: YES )" << std::dec << "\n";
    std::cout << "HalfKAv2 Dims   : " << nnue::kHalfKAv2Dims << " (96 buckets x 11 planes x 64 sq)\n";

    // Verify make_move / undo_move round-trip reversibility: 1. e2e4 e7e5 2. g1f3
    StateInfo st1{}, st2{}, st3{};
    const Move m1(Square::e2, Square::e4, MoveFlag::DoublePawnPush);
    const Move m2(Square::e7, Square::e5, MoveFlag::DoublePawnPush);
    const Move m3(Square::g1, Square::f3, MoveFlag::Quiet);

    pos.make_move(m1, st1);
    assert(pos.zobrist_key() == pos.compute_zobrist_from_scratch());
    pos.make_move(m2, st2);
    assert(pos.zobrist_key() == pos.compute_zobrist_from_scratch());
    pos.make_move(m3, st3);
    assert(pos.zobrist_key() == pos.compute_zobrist_from_scratch());

    std::cout << "After 3 plies   : " << pos.to_fen() << "\n";

    pos.undo_move(m3, st3);
    pos.undo_move(m2, st2);
    pos.undo_move(m1, st1);

    assert(pos.to_fen() == Position::kStartFEN);
    assert(pos.zobrist_key() == init_hash);
    std::cout << "After 3 undos   : " << pos.to_fen() << " (Hash restored: 0x"
              << std::hex << pos.zobrist_key() << std::dec << ")\n";

    return 0;
}
#endif