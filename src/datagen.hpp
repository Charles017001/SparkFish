/**
 * @file datagen.hpp
 * @version SparkFish 4.1 Alpha
 * @brief SparkFish C++20 Chess Engine - Built-in Multi-Threaded Self-Play Datagen
 *        Standard .binpack (BINP Chunked + Contiguous Movelist Delta-Encoded Bitstream)
 *        with VALUE_NONE (32002) Strict Quiet Filtering, Polyglot (.bin) / PGN Openings,
 *        Detailed Filter Telemetry & Instant Safe Pause/Pack (Ctrl+C / q).
 * @standard C++20 (-std=c++20 / /std:c++20)
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#pragma once

#include "uci.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <conio.h>
#include <io.h>
#endif

namespace valkyrie::datagen {

// ============================================================================
// 1. Global Constants & Graceful Stop Signal (Supports Ctrl+C and Console 'q' Key)
// ============================================================================

inline constexpr int16_t kBinpackValueNone = 32002; // Sentinel value skipped by nnue-pytorch training_data_loader

inline std::atomic<bool> g_stop_requested{ false };

#if defined(_WIN32)
inline BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) noexcept {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
            g_stop_requested.store(true, std::memory_order_release);
            return TRUE;
        default:
            return FALSE;
    }
}
#else
inline void posix_sigint_handler(int) noexcept {
    g_stop_requested.store(true, std::memory_order_release);
}
#endif

// ============================================================================
// 2. Datagen Configuration Struct
// ============================================================================

struct DatagenConfig {
    std::string out_path        = "sparkfish_datagen.binpack";
    std::string book_path       = "";
    std::string pgn_path        = "";
    std::string syzygy_path     = "";   // Empty = auto-detect 'endgame database' / 'syzygy'; "none" = disabled
    std::string eval_file       = "";
    int         threads         = 7;
    uint64_t    nodes_per_move  = 5000;
    int         max_depth       = 32;
    size_t      hash_per_thread = 16;   // MB per worker thread
    uint64_t    max_games       = 0;    // 0 = unlimited until pause
    uint64_t    max_positions   = 0;    // 0 = unlimited until pause
    int         book_min_plies  = 6;
    int         book_max_plies  = 10;
    int         pgn_max_plies   = 16;
    int         random_plies    = 2;
    int         opening_max_eval = 500; // Internal units: shallow post-opening verification filter threshold

    // Strict quiet position filter parameters (filtered plies stay in the move chain with score = 32002 VALUE_NONE)
    int         min_ply         = 16;    // Skip the first 8 full moves (16 plies)
    int         max_score       = 30000; // Retain high evals and Syzygy TB decisive scores (exclude mate scores >= kMateThreshold)
    int         max_eval_diff   = 0;     // 0 = disable |search - static| cutoff
    int         max_rule50      = 89;    // Skip positions with halfmove clock >= 90
    int         min_pieces      = 3;     // Retain 3-piece endgames (2-piece bare kings end via is_insufficient_material)

    // Natural game termination: win/draw adjudication disabled by default (0 = off); games end by checkmate, stalemate, 50-move rule, 3-fold repetition, insufficient material, or Syzygy TB
    int         win_adj_score   = 0;     // 0 = disable score-based win adjudication
    int         win_adj_plies   = 6;
    int         draw_adj_ply    = 0;     // 0 = disable score-based draw adjudication
    int         draw_adj_score  = 10;
    int         draw_adj_plies  = 10;
    int         max_game_plies  = 400;

    uint64_t    seed            = 0;    // 0 = auto-seed from high-resolution clock
    int         report_sec      = 5;
    bool        append          = true; // Append by default to support resuming interrupted runs
};

// ============================================================================
// 3. Standard .binpack Contiguous Movelist Delta Encoder & Thread-Safe Writer
//    Compatible with nnue-pytorch training_data_loader (~2.5-3.5 bytes/ply)
// ============================================================================

struct GamePlyRecord {
    Position pos{};
    Move     move     = Move::null();
    int16_t  score    = kBinpackValueNone; // STM-relative internal search score; filtered plies use 32002 (VALUE_NONE)
    uint16_t ply      = 0;
    bool     is_quiet = false;
};

[[nodiscard]] inline constexpr uint16_t zigzag_encode_i16(int16_t v) noexcept {
    uint16_t u = static_cast<uint16_t>(v);
    if ((u & 0x8000U) != 0U) {
        u ^= 0x7FFFU;
    }
    return static_cast<uint16_t>((u << 1U) | (u >> 15U));
}

[[nodiscard]] inline constexpr size_t used_bits_safe(size_t count) noexcept {
    if (count <= 1U) return 0U;
    return static_cast<size_t>(std::bit_width(count - 1U));
}

inline void write_be16(uint8_t* dst, uint16_t val) noexcept {
    dst[0] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
    dst[1] = static_cast<uint8_t>(val & 0xFFU);
}

inline void write_be64(uint8_t* dst, uint64_t val) noexcept {
    for (int i = 7; i >= 0; --i) {
        dst[7 - i] = static_cast<uint8_t>((val >> (static_cast<unsigned>(i) * 8U)) & 0xFFU);
    }
}

// Effective en passant square per the binpack spec (retained only when a legal en passant capture exists)
[[nodiscard]] inline Square effective_ep_square(const Position& pos) noexcept {
    const Square ep = pos.ep_square();
    if (ep == Square::None) return Square::None;

    const Color us = pos.side_to_move();
    const Bitboard cand_pawns = attacks::pawn_attacks(~us, ep) & pos.pieces(us, PieceType::Pawn);
    if (cand_pawns.empty()) return Square::None;

    // Verify that at least one candidate pawn has a legal en passant capture (not leaving our king in check)
    MoveList legal;
    generate_legal_moves(pos, legal);
    for (size_t i = 0; i < legal.size(); ++i) {
        if (legal[i].is_en_passant()) {
            return ep;
        }
    }
    return Square::None;
}

// Encode the 32-byte chain-head PackedTrainingDataEntry
inline void encode_chain_head(
    const Position& pos,
    Move best_move,
    int16_t score_stm,
    uint16_t ply,
    int16_t result_stm,
    uint8_t out[32]) noexcept
{
    std::memset(out, 0, 32);

    const uint64_t occ = pos.occupancy().raw();
    write_be64(out, occ);

    const CastlingRights cr = pos.castling_rights();
    const Square ep_sq = effective_ep_square(pos);
    int ep_pawn_sq = -1;
    if (ep_sq != Square::None) {
        const uint8_t ep_rank = rank_of(ep_sq);
        if (ep_rank == 2U) {
            const int cand = static_cast<int>(sq_index(ep_sq)) + 8;
            if (pos.piece_on(static_cast<Square>(cand)) == Piece::WhitePawn) ep_pawn_sq = cand;
        } else if (ep_rank == 5U) {
            const int cand = static_cast<int>(sq_index(ep_sq)) - 8;
            if (pos.piece_on(static_cast<Square>(cand)) == Piece::BlackPawn) ep_pawn_sq = cand;
        }
    }

    uint8_t* nibbles = out + 8;
    uint64_t bb = occ;
    size_t idx = 0;
    while (bb != 0ULL) {
        const Square sq = Bitboard(bb).lsb();
        bb &= (bb - 1ULL);

        const int sq_i = static_cast<int>(sq_index(sq));
        const Piece p  = pos.piece_on(sq);

        uint8_t nib = 0;
        if (sq_i == ep_pawn_sq) {
            nib = 12U;
        } else if (p == Piece::WhiteRook &&
                   ((sq == Square::a1 && (cr & CastlingRights::WhiteQueenside) != CastlingRights::None) ||
                    (sq == Square::h1 && (cr & CastlingRights::WhiteKingside)  != CastlingRights::None))) {
            nib = 13U;
        } else if (p == Piece::BlackRook &&
                   ((sq == Square::a8 && (cr & CastlingRights::BlackQueenside) != CastlingRights::None) ||
                    (sq == Square::h8 && (cr & CastlingRights::BlackKingside)  != CastlingRights::None))) {
            nib = 14U;
        } else if (p == Piece::BlackKing && pos.side_to_move() == Color::Black) {
            nib = 15U;
        } else {
            nib = static_cast<uint8_t>(static_cast<uint8_t>(piece_type(p)) * 2U +
                                       (piece_color(p) == Color::Black ? 1U : 0U));
        }

        if (idx < 32U) {
            if ((idx & 1U) == 0U) {
                nibbles[idx >> 1U] = nib;
            } else {
                nibbles[idx >> 1U] |= static_cast<uint8_t>(nib << 4U);
            }
        }
        ++idx;
    }

    uint16_t packed_mv = 0U;
    if (!best_move.is_none()) {
        uint16_t mv_type = 0U;
        uint16_t promo_bits = 0U;
        if (best_move.is_promotion()) {
            mv_type = 1U;
            promo_bits = static_cast<uint16_t>(
                static_cast<uint8_t>(best_move.promotion_type()) - static_cast<uint8_t>(PieceType::Knight)) & 0x3U;
        } else if (best_move.is_castling()) {
            mv_type = 2U;
        } else if (best_move.is_en_passant()) {
            mv_type = 3U;
        }
        const uint16_t from_i = static_cast<uint16_t>(sq_index(best_move.from_sq())) & 0x3FU;
        const uint16_t to_i   = static_cast<uint16_t>(sq_index(best_move.to_sq()))   & 0x3FU;
        packed_mv = static_cast<uint16_t>((mv_type << 14U) | (from_i << 8U) | (to_i << 2U) | promo_bits);
    }
    write_be16(out + 24, packed_mv);
    write_be16(out + 26, zigzag_encode_i16(score_stm));

    const uint16_t clamped_ply = static_cast<uint16_t>(std::min<uint16_t>(ply, 0x3FFFU));
    const uint16_t pr = static_cast<uint16_t>(clamped_ply | (zigzag_encode_i16(result_stm) << 14U));
    write_be16(out + 28, pr);
    write_be16(out + 30, pos.halfmove_clock());
}

// Standard .binpack contiguous movelist bitstream encoder (MSB-first bit packing + 4-bit VLE score delta)
class MovelistBitEncoder {
public:
    static constexpr size_t kScoreVleBlockBits = 4U;

    void reset(int16_t head_score) noexcept {
        bytes_.clear();
        bits_left_  = 0U;
        num_plies_  = 0U;
        last_score_ = static_cast<int16_t>(-static_cast<int>(head_score));
    }

    void append_move_score(const Position& pos, Move m, int16_t score) {
        const Color us = pos.side_to_move();
        const Bitboard our_pieces   = pos.pieces(us);
        const Bitboard their_pieces = pos.pieces(~us);
        const Bitboard occupied     = our_pieces | their_pieces;

        const Square from = m.from_sq();
        const Square to   = m.to_sq();
        const uint64_t before_from = (1ULL << sq_index(from)) - 1ULL;
        const uint8_t piece_id = static_cast<uint8_t>(Bitboard(our_pieces.raw() & before_from).popcount());

        size_t num_moves = 0U;
        uint8_t move_id  = 0U;
        const PieceType pt = piece_type(pos.piece_on(from));

        if (pt == PieceType::Pawn) {
            const uint8_t promo_rank = (us == Color::White) ? 6U : 1U;
            const uint8_t start_rank = (us == Color::White) ? 1U : 6U;
            const int fwd = (us == Color::White) ? 8 : -8;

            const Square ep_sq = effective_ep_square(pos);
            Bitboard targets = their_pieces;
            if (ep_sq != Square::None) {
                targets |= Bitboard::from_square(ep_sq);
            }

            Bitboard dests = attacks::pawn_attacks(us, from) & targets;
            const Square sq_fwd = static_cast<Square>(static_cast<int>(sq_index(from)) + fwd);
            if (!occupied.test(sq_fwd)) {
                dests |= Bitboard::from_square(sq_fwd);
                if (rank_of(from) == start_rank) {
                    const Square sq_fwd2 = static_cast<Square>(static_cast<int>(sq_index(sq_fwd)) + fwd);
                    if (!occupied.test(sq_fwd2)) {
                        dests |= Bitboard::from_square(sq_fwd2);
                    }
                }
            }

            const uint64_t before_to = (1ULL << sq_index(to)) - 1ULL;
            size_t mid = static_cast<size_t>(Bitboard(dests.raw() & before_to).popcount());
            num_moves  = static_cast<size_t>(dests.popcount());
            if (rank_of(from) == promo_rank) {
                const size_t promo_idx = static_cast<size_t>(
                    static_cast<uint8_t>(m.promotion_type()) - static_cast<uint8_t>(PieceType::Knight));
                mid = mid * 4U + promo_idx;
                num_moves *= 4U;
            }
            move_id = static_cast<uint8_t>(mid);
        } else if (pt == PieceType::King) {
            const CastlingRights cr = pos.castling_rights();
            const bool has_long = (us == Color::White)
                ? ((cr & CastlingRights::WhiteQueenside) != CastlingRights::None)
                : ((cr & CastlingRights::BlackQueenside) != CastlingRights::None);
            const bool has_short = (us == Color::White)
                ? ((cr & CastlingRights::WhiteKingside) != CastlingRights::None)
                : ((cr & CastlingRights::BlackKingside) != CastlingRights::None);

            const Bitboard atk = attacks::king_attacks(from) & ~our_pieces;
            const size_t atk_cnt = static_cast<size_t>(atk.popcount());
            num_moves = atk_cnt + (has_long ? 1U : 0U) + (has_short ? 1U : 0U);

            if (m.is_castling()) {
                if (m.flags() == MoveFlag::QueenCastle) {
                    move_id = static_cast<uint8_t>(atk_cnt);
                } else {
                    move_id = static_cast<uint8_t>(atk_cnt + (has_long ? 1U : 0U));
                }
            } else {
                const uint64_t before_to = (1ULL << sq_index(to)) - 1ULL;
                move_id = static_cast<uint8_t>(Bitboard(atk.raw() & before_to).popcount());
            }
        } else {
            Bitboard atk(0ULL);
            switch (pt) {
                case PieceType::Knight: atk = attacks::knight_attacks(from); break;
                case PieceType::Bishop: atk = attacks::bishop_attacks(from, occupied); break;
                case PieceType::Rook:   atk = attacks::rook_attacks(from, occupied); break;
                case PieceType::Queen:  atk = attacks::queen_attacks(from, occupied); break;
                default: break;
            }
            atk = atk & ~our_pieces;
            const uint64_t before_to = (1ULL << sq_index(to)) - 1ULL;
            move_id   = static_cast<uint8_t>(Bitboard(atk.raw() & before_to).popcount());
            num_moves = static_cast<size_t>(atk.popcount());
        }

        const size_t num_pieces = static_cast<size_t>(our_pieces.popcount());
        put_bits_le8(piece_id, used_bits_safe(num_pieces));
        put_bits_le8(move_id, used_bits_safe(num_moves));

        // Exact 16-bit two's-complement wraparound delta (matches binpack decoder uint16/int16 arithmetic)
        const int16_t delta_s16 = static_cast<int16_t>(
            static_cast<uint16_t>(score) - static_cast<uint16_t>(last_score_));
        put_vle16(zigzag_encode_i16(delta_s16), kScoreVleBlockBits);
        last_score_ = static_cast<int16_t>(-static_cast<int>(score));
        ++num_plies_;
    }

    [[nodiscard]] uint16_t num_plies() const noexcept { return num_plies_; }
    [[nodiscard]] const std::vector<uint8_t>& bytes() const noexcept { return bytes_; }

private:
    void put_bits_le8(uint8_t bits, size_t count) {
        if (count == 0U) return;
        if (bits_left_ == 0U) {
            bytes_.push_back(static_cast<uint8_t>(bits << (8U - count)));
            bits_left_ = 8U;
        } else if (count <= bits_left_) {
            bytes_.back() |= static_cast<uint8_t>(bits << (bits_left_ - count));
        } else {
            const size_t spill = count - bits_left_;
            bytes_.back() |= static_cast<uint8_t>(bits >> spill);
            bytes_.push_back(static_cast<uint8_t>(bits << (8U - spill)));
            bits_left_ += 8U;
        }
        bits_left_ -= count;
    }

    void put_vle16(uint16_t v, size_t block_bits) {
        const uint16_t mask = static_cast<uint16_t>((1U << block_bits) - 1U);
        while (true) {
            const uint8_t cont = (v > mask) ? static_cast<uint8_t>(1U << block_bits) : 0U;
            const uint8_t blk  = static_cast<uint8_t>((v & mask) | cont);
            put_bits_le8(blk, block_bits + 1U);
            v >>= block_bits;
            if (v == 0U) break;
        }
    }

    std::vector<uint8_t> bytes_{};
    size_t               bits_left_  = 0U;
    uint16_t             num_plies_  = 0U;
    int16_t              last_score_ = 0;
};

class BinpackWriter {
public:
    static constexpr size_t kChunkBytes    = 1024U * 1024U;      // 1 MiB standard BINP logical chunk
    static constexpr size_t kStreamBufSize = 4U * 1024U * 1024U; // 4 MiB user-space sequential write buffer

    BinpackWriter() : io_buf_(kStreamBufSize) {
        chunk_buf_.reserve(kChunkBytes + 65536U);
    }

    ~BinpackWriter() {
        close();
    }

    [[nodiscard]] bool open(const std::string& path, bool append) {
        std::lock_guard<std::mutex> lk(mtx_);
        path_ = path;
        const std::filesystem::path fp(path);
        if (fp.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(fp.parent_path(), ec);
        }

        const auto mode = std::ios::binary | std::ios::out | (append ? std::ios::app : std::ios::trunc);
        ofs_.rdbuf()->pubsetbuf(io_buf_.data(), static_cast<std::streamsize>(io_buf_.size()));
        ofs_.open(fp, mode);
        if (!ofs_.is_open()) {
            return false;
        }
        std::error_code ec;
        const auto existing = std::filesystem::file_size(fp, ec);
        bytes_written_.store(ec ? 0ULL : static_cast<uint64_t>(existing), std::memory_order_relaxed);
        return true;
    }

    // Encode and write a game as a contiguous delta-compressed move chain ([first_quiet .. last_quiet], with filtered intermediate plies marked VALUE_NONE=32002)
    void write_game_chain(const std::vector<GamePlyRecord>& chain, int white_result) {
        size_t first_q = chain.size();
        size_t last_q  = 0U;
        uint64_t quiet_cnt = 0ULL;
        for (size_t i = 0; i < chain.size(); ++i) {
            if (chain[i].is_quiet) {
                if (first_q == chain.size()) first_q = i;
                last_q = i;
                ++quiet_cnt;
            }
        }
        if (quiet_cnt == 0ULL) return;

        // Encode the full game bitstream outside the mutex to minimize lock contention
        const auto& head = chain[first_q];
        const int16_t head_res = static_cast<int16_t>(
            (head.pos.side_to_move() == Color::White) ? white_result : -white_result);

        uint8_t head_bytes[32]{};
        encode_chain_head(head.pos, head.move, head.score, head.ply, head_res, head_bytes);

        MovelistBitEncoder enc;
        enc.reset(head.score);
        for (size_t i = first_q + 1U; i <= last_q; ++i) {
            enc.append_move_score(chain[i].pos, chain[i].move, chain[i].score);
        }

        const uint16_t num_plies = enc.num_plies();
        const auto& mv_bytes = enc.bytes();
        uint8_t ply_hdr[2]{};
        write_be16(ply_hdr, num_plies);

        const size_t chain_total_bytes = 32U + 2U + mv_bytes.size();
        const uint64_t chain_plies = static_cast<uint64_t>(last_q - first_q + 1U);

        std::lock_guard<std::mutex> lk(mtx_);
        if (!ofs_.is_open()) return;

        if (!chunk_buf_.empty() && chunk_buf_.size() + chain_total_bytes > kChunkBytes) {
            flush_chunk_locked();
        }

        chunk_buf_.insert(chunk_buf_.end(), head_bytes, head_bytes + 32U);
        chunk_buf_.insert(chunk_buf_.end(), ply_hdr, ply_hdr + 2U);
        chunk_buf_.insert(chunk_buf_.end(), mv_bytes.begin(), mv_bytes.end());

        quiet_written_.fetch_add(quiet_cnt, std::memory_order_relaxed);
        chain_plies_written_.fetch_add(chain_plies, std::memory_order_relaxed);
        payload_bytes_written_.fetch_add(static_cast<uint64_t>(chain_total_bytes), std::memory_order_relaxed);

        if (chunk_buf_.size() >= kChunkBytes) {
            flush_chunk_locked();
        }
    }

    // Finalize cleanly: flush remaining buffered bytes as a complete BINP chunk and close the file
    void close() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!ofs_.is_open()) return;
        if (!chunk_buf_.empty()) {
            flush_chunk_locked();
        }
        ofs_.flush();
        ofs_.close();
    }

    [[nodiscard]] uint64_t quiet_written() const noexcept {
        return quiet_written_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t chain_plies_written() const noexcept {
        return chain_plies_written_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t payload_bytes_written() const noexcept {
        return payload_bytes_written_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t bytes_written() const noexcept {
        return bytes_written_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint64_t chunks_written() const noexcept {
        return chunks_written_.load(std::memory_order_relaxed);
    }

private:
    void flush_chunk_locked() {
        const uint32_t sz = static_cast<uint32_t>(chunk_buf_.size());
        uint8_t hdr[8] = {
            'B', 'I', 'N', 'P',
            static_cast<uint8_t>(sz & 0xFFU),
            static_cast<uint8_t>((sz >> 8U) & 0xFFU),
            static_cast<uint8_t>((sz >> 16U) & 0xFFU),
            static_cast<uint8_t>((sz >> 24U) & 0xFFU)
        };
        ofs_.write(reinterpret_cast<const char*>(hdr), 8);
        ofs_.write(reinterpret_cast<const char*>(chunk_buf_.data()), static_cast<std::streamsize>(sz));
        ofs_.flush();
        chunk_buf_.clear();
        bytes_written_.fetch_add(static_cast<uint64_t>(sz) + 8ULL, std::memory_order_relaxed);
        chunks_written_.fetch_add(1ULL, std::memory_order_relaxed);
    }

    std::string            path_{};
    std::vector<char>      io_buf_{};
    std::ofstream          ofs_{};
    std::vector<uint8_t>   chunk_buf_{};
    std::mutex             mtx_{};
    std::atomic<uint64_t>  quiet_written_{ 0 };
    std::atomic<uint64_t>  chain_plies_written_{ 0 };
    std::atomic<uint64_t>  payload_bytes_written_{ 0 };
    std::atomic<uint64_t>  bytes_written_{ 0 };
    std::atomic<uint64_t>  chunks_written_{ 0 };
};

// ============================================================================
// 4. Lightweight PGN Opening Suite Loader (Supports Standard SAN PGN Files)
// ============================================================================

[[nodiscard]] inline Move parse_san_move(const Position& pos, std::string_view raw_tok) noexcept {
    while (!raw_tok.empty() &&
           (raw_tok.back() == '+' || raw_tok.back() == '#' ||
            raw_tok.back() == '!' || raw_tok.back() == '?')) {
        raw_tok.remove_suffix(1);
    }
    if (raw_tok.empty()) return Move::null();

    MoveList legal;
    generate_legal_moves(pos, legal);

    if (raw_tok == "O-O" || raw_tok == "0-0") {
        for (size_t i = 0; i < legal.size(); ++i) {
            if (legal[i].flags() == MoveFlag::KingCastle) return legal[i];
        }
        return Move::null();
    }
    if (raw_tok == "O-O-O" || raw_tok == "0-0-0") {
        for (size_t i = 0; i < legal.size(); ++i) {
            if (legal[i].flags() == MoveFlag::QueenCastle) return legal[i];
        }
        return Move::null();
    }

    PieceType promo_pt = PieceType::None;
    if (raw_tok.size() >= 3 && raw_tok[raw_tok.size() - 2] == '=') {
        const char pc = raw_tok.back();
        if      (pc == 'Q' || pc == 'q') promo_pt = PieceType::Queen;
        else if (pc == 'R' || pc == 'r') promo_pt = PieceType::Rook;
        else if (pc == 'B' || pc == 'b') promo_pt = PieceType::Bishop;
        else if (pc == 'N' || pc == 'n') promo_pt = PieceType::Knight;
        else return Move::null();
        raw_tok.remove_suffix(2);
    }

    if (raw_tok.size() < 2) return Move::null();
    const char to_file_c = raw_tok[raw_tok.size() - 2];
    const char to_rank_c = raw_tok[raw_tok.size() - 1];
    if (to_file_c < 'a' || to_file_c > 'h' || to_rank_c < '1' || to_rank_c > '8') {
        return Move::null();
    }
    const Square to_sq = make_square(static_cast<uint8_t>(to_file_c - 'a'),
                                     static_cast<uint8_t>(to_rank_c - '1'));
    raw_tok.remove_suffix(2);

    if (!raw_tok.empty() && raw_tok.back() == 'x') {
        raw_tok.remove_suffix(1);
    }

    PieceType pt = PieceType::Pawn;
    if (!raw_tok.empty()) {
        const char p0 = raw_tok.front();
        if      (p0 == 'N') { pt = PieceType::Knight; raw_tok.remove_prefix(1); }
        else if (p0 == 'B') { pt = PieceType::Bishop; raw_tok.remove_prefix(1); }
        else if (p0 == 'R') { pt = PieceType::Rook;   raw_tok.remove_prefix(1); }
        else if (p0 == 'Q') { pt = PieceType::Queen;  raw_tok.remove_prefix(1); }
        else if (p0 == 'K') { pt = PieceType::King;   raw_tok.remove_prefix(1); }
    }

    int from_file = -1;
    int from_rank = -1;
    for (char c : raw_tok) {
        if (c >= 'a' && c <= 'h') from_file = c - 'a';
        else if (c >= '1' && c <= '8') from_rank = c - '1';
    }

    for (size_t i = 0; i < legal.size(); ++i) {
        const Move m = legal[i];
        if (m.to_sq() != to_sq) continue;
        if (piece_type(pos.piece_on(m.from_sq())) != pt) continue;
        if (from_file >= 0 && static_cast<int>(file_of(m.from_sq())) != from_file) continue;
        if (from_rank >= 0 && static_cast<int>(rank_of(m.from_sq())) != from_rank) continue;
        if (promo_pt != PieceType::None) {
            if (!m.is_promotion() || m.promotion_type() != promo_pt) continue;
        } else if (m.is_promotion()) {
            continue;
        }
        return m;
    }
    return Move::null();
}

struct PgnOpeningSuite {
    std::vector<std::string> fens{};

    [[nodiscard]] bool load(const std::string& pgn_path, int max_plies) {
        fens.clear();
        std::ifstream in{ std::filesystem::path(pgn_path) };
        if (!in.is_open()) return false;

        std::string line;
        std::string cur_fen = std::string(Position::kStartFEN);
        std::string move_text;
        bool in_game = false;

        auto flush_game = [&]() {
            if (!in_game) return;
            Position pos;
            if (!pos.set_from_fen(cur_fen)) {
                move_text.clear();
                cur_fen = std::string(Position::kStartFEN);
                in_game = false;
                return;
            }
            std::vector<StateInfo> sts(static_cast<size_t>(max_plies) + 8U);
            int plies = 0;

            std::string cleaned;
            cleaned.reserve(move_text.size());
            int brace = 0, paren = 0;
            for (char c : move_text) {
                if (c == '{') { ++brace; continue; }
                if (c == '}') { if (brace > 0) --brace; continue; }
                if (brace > 0) continue;
                if (c == '(') { ++paren; continue; }
                if (c == ')') { if (paren > 0) --paren; continue; }
                if (paren > 0) continue;
                cleaned.push_back(c);
            }

            std::istringstream iss(cleaned);
            std::string tok;
            while (plies < max_plies && (iss >> tok)) {
                if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") break;
                if (tok[0] == '$') continue;
                const auto dot = tok.rfind('.');
                if (dot != std::string::npos) {
                    if (dot + 1 >= tok.size()) continue;
                    tok = tok.substr(dot + 1);
                }
                if (tok.empty()) continue;
                const Move m = parse_san_move(pos, tok);
                if (m.is_none()) break;
                pos.make_move(m, sts[static_cast<size_t>(plies)]);
                ++plies;
            }
            if (plies > 0 || cur_fen != Position::kStartFEN) {
                fens.push_back(pos.to_fen());
            }
            move_text.clear();
            cur_fen = std::string(Position::kStartFEN);
            in_game = false;
        };

        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '[') {
                if (in_game && !move_text.empty()) {
                    flush_game();
                }
                in_game = true;
                if (line.rfind("[FEN \"", 0) == 0) {
                    const auto end_q = line.find("\"]", 6);
                    if (end_q != std::string::npos) {
                        cur_fen = line.substr(6, end_q - 6);
                    }
                }
            } else {
                in_game = true;
                move_text.push_back(' ');
                move_text += line;
            }
        }
        flush_game();
        return !fens.empty();
    }
};

// ============================================================================
// 5. Insufficient Material Draw Helper
// ============================================================================

[[nodiscard]] inline bool is_insufficient_material(const Position& pos) noexcept {
    const int total = pos.occupancy().popcount();
    if (total <= 2) return true;
    if (total == 3) {
        if (pos.pieces(Color::White, PieceType::Knight).any() ||
            pos.pieces(Color::Black, PieceType::Knight).any() ||
            pos.pieces(Color::White, PieceType::Bishop).any() ||
            pos.pieces(Color::Black, PieceType::Bishop).any()) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// 6. Multi-Threaded Self-Play Datagen Runner (DatagenRunner)
// ============================================================================

inline void print_datagen_help() {
    std::cout
        << "SparkFish 4.1 Alpha Built-in Datagen (--datagen)\n"
        << "Usage: SparkFish_AVX2.exe --datagen [options]\n"
        << "Options:\n"
        << "  --out <file.binpack>    Output .binpack file (default: sparkfish_datagen.binpack)\n"
        << "  --book <book.bin>       Polyglot .bin opening book (zero-RAM disk lookup)\n"
        << "  --pgn <suite.pgn>       PGN opening suite (e.g., 8moves_v3.pgn)\n"
        << "  --syzygy <dir|none>     Syzygy TB directory (default: auto-detect 'endgame database')\n"
        << "  --evalfile <net.nnue>   Override embedded NNUE file\n"
        << "  --threads <N>           Worker threads (default: 7)\n"
        << "  --nodes <N>             Fixed search nodes per move (default: 5000)\n"
        << "  --hash <MB>             TT size per worker thread in MB (default: 16)\n"
        << "  --games <N>             Stop after N games (0 = unlimited, default: 0)\n"
        << "  --positions <N>         Stop after N quiet positions (0 = unlimited, default: 0)\n"
        << "  --random-plies <N>      Extra random legal plies after book/PGN (default: 2)\n"
        << "  --max-eval-diff <N>     Optional |search - static| <= N guard (0 = disabled, default: 0)\n"
        << "  --win-adj <N>           Optional win adjudication score (0 = disabled, default: 0)\n"
        << "  --max-score <N>         Max recorded |score| (default: 30000)\n"
        << "  --min-ply <N>           Skip positions with ply < N (default: 16)\n"
        << "  --overwrite             Overwrite output file instead of appending\n"
        << "  --seed <N>              Base RNG seed (0 = auto)\n"
        << "Press Ctrl+C or 'q' at any time to safely finish active games & pack .binpack.\n";
}

inline int run_datagen_cli(int argc, char* argv[]) {
    DatagenConfig cfg{};
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "[datagen] Missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_datagen_help();
            return 0;
        } else if (arg == "--out") {
            cfg.out_path = need_val("--out");
        } else if (arg == "--book") {
            cfg.book_path = need_val("--book");
        } else if (arg == "--pgn") {
            cfg.pgn_path = need_val("--pgn");
        } else if (arg == "--syzygy") {
            cfg.syzygy_path = need_val("--syzygy");
        } else if (arg == "--evalfile") {
            cfg.eval_file = need_val("--evalfile");
        } else if (arg == "--threads") {
            cfg.threads = std::max(1, std::stoi(need_val("--threads")));
        } else if (arg == "--nodes") {
            cfg.nodes_per_move = std::max<uint64_t>(500ULL, std::stoull(need_val("--nodes")));
        } else if (arg == "--hash") {
            cfg.hash_per_thread = std::max<size_t>(1U, std::stoull(need_val("--hash")));
        } else if (arg == "--games") {
            cfg.max_games = std::stoull(need_val("--games"));
        } else if (arg == "--positions") {
            cfg.max_positions = std::stoull(need_val("--positions"));
        } else if (arg == "--random-plies") {
            cfg.random_plies = std::max(0, std::stoi(need_val("--random-plies")));
        } else if (arg == "--max-eval-diff") {
            cfg.max_eval_diff = std::max(0, std::stoi(need_val("--max-eval-diff")));
        } else if (arg == "--win-adj") {
            cfg.win_adj_score = std::max(0, std::stoi(need_val("--win-adj")));
        } else if (arg == "--max-score") {
            cfg.max_score = std::clamp(std::stoi(need_val("--max-score")), 500, search::kMateThreshold - 1);
        } else if (arg == "--min-ply") {
            cfg.min_ply = std::max(0, std::stoi(need_val("--min-ply")));
        } else if (arg == "--seed") {
            cfg.seed = std::stoull(need_val("--seed"));
        } else if (arg == "--report-sec") {
            cfg.report_sec = std::max(1, std::stoi(need_val("--report-sec")));
        } else if (arg == "--overwrite") {
            cfg.append = false;
        } else {
            std::cerr << "[datagen] Unknown option: " << arg << "\n";
            print_datagen_help();
            return 1;
        }
    }

    auto shared_eval = std::make_shared<nnue::Evaluator>();
    std::string loaded_net;
    if (!cfg.eval_file.empty()) {
        if (!shared_eval->load_network(cfg.eval_file)) {
            std::cerr << "[datagen] Failed to load --evalfile: " << cfg.eval_file << "\n";
            return 1;
        }
        loaded_net = cfg.eval_file;
    } else if (shared_eval->load_embedded_network()) {
        loaded_net = "<embedded>";
    } else {
        std::cerr << "[datagen] CRITICAL: Embedded NNUE not found and --evalfile not provided!\n";
        return 1;
    }

    uci::polyglot::OpeningBook poly_book;
    PgnOpeningSuite pgn_suite;
    std::string opening_desc = "Random 8-ply from startpos";

    if (!cfg.book_path.empty()) {
        if (!poly_book.load(cfg.book_path, uci::get_executable_directory())) {
            std::cerr << "[datagen] Failed to load Polyglot book: " << cfg.book_path << "\n";
            return 1;
        }
        opening_desc = "Polyglot .bin (" + std::to_string(poly_book.size()) + " entries) + "
            + std::to_string(cfg.random_plies) + " random plies";
    } else if (!cfg.pgn_path.empty()) {
        std::cout << "[datagen] Loading PGN opening suite: " << cfg.pgn_path << " ..." << std::flush;
        if (!pgn_suite.load(cfg.pgn_path, cfg.pgn_max_plies)) {
            std::cerr << "\n[datagen] Failed to load PGN suite: " << cfg.pgn_path << "\n";
            return 1;
        }
        std::cout << " loaded " << pgn_suite.fens.size() << " openings.\n";
        opening_desc = "PGN (" + std::to_string(pgn_suite.fens.size()) + " openings) + "
            + std::to_string(cfg.random_plies) + " random plies";
    }

    // Load Syzygy tablebases (explicit --syzygy path or auto-detect local 'endgame database' / 'syzygy')
    std::string syzygy_desc = "disabled";
    int tb_limit = 0;
    if (cfg.syzygy_path != "none" && cfg.syzygy_path != "off") {
        if (!cfg.syzygy_path.empty()) {
            if (tb_init(cfg.syzygy_path.c_str()) && TB_LARGEST > 0) {
                tb_limit = static_cast<int>(TB_LARGEST);
                syzygy_desc = std::to_string(tb_limit) + "-men (" + cfg.syzygy_path + ")";
            } else {
                std::cerr << "[datagen] WARNING: Failed to load Syzygy TB from: " << cfg.syzygy_path << "\n";
            }
        } else {
            const std::string exe_dir = uci::get_executable_directory();
            for (const std::string& cand : {
                exe_dir + "endgame database",
                std::string("endgame database"),
                exe_dir + "syzygy",
                std::string("syzygy")
            }) {
                if (tb_init(cand.c_str()) && TB_LARGEST > 0) {
                    tb_limit = static_cast<int>(TB_LARGEST);
                    syzygy_desc = std::to_string(tb_limit) + "-men (" + cand + ")";
                    break;
                }
            }
        }
    }

    BinpackWriter writer;
    if (!writer.open(cfg.out_path, cfg.append)) {
        std::cerr << "[datagen] Failed to open output .binpack: " << cfg.out_path << "\n";
        if (tb_limit > 0) tb_free();
        return 1;
    }

    g_stop_requested.store(false, std::memory_order_release);
#if defined(_WIN32)
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    std::signal(SIGINT, posix_sigint_handler);
#endif

    const uint64_t base_seed = (cfg.seed != 0ULL)
        ? cfg.seed
        : static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());

    std::cout << "=====================================================================\n"
              << "  SparkFish 4.1 Alpha Native Self-Play Datagen (Delta-Chain .binpack)\n"
              << "  NNUE        : " << loaded_net << "\n"
              << "  Syzygy TB   : " << syzygy_desc << "\n"
              << "  Output      : " << cfg.out_path << (cfg.append ? " (append)" : " (overwrite)") << "\n"
              << "  Openings    : " << opening_desc << "\n"
              << "  Threads/Hash: " << cfg.threads << " threads x " << cfg.hash_per_thread << " MB TT\n"
              << "  Search      : " << cfg.nodes_per_move << " nodes/move (score = internal nnue2score=600 STM)\n"
              << "  Quiet Filter: ply>=" << cfg.min_ply
              << ", pieces>=" << cfg.min_pieces
              << ", !check, !cap/promo/gives_check, |score|<=" << cfg.max_score
              << (cfg.win_adj_score > 0 ? (", win_adj>=" + std::to_string(cfg.win_adj_score)) : ", win_adj=off (full playout)")
              << (cfg.draw_adj_ply > 0 ? (", draw_adj>=" + std::to_string(cfg.draw_adj_ply)) : ", draw_adj=off")
              << (cfg.max_eval_diff > 0 ? (", |search-static|<=" + std::to_string(cfg.max_eval_diff)) : ", diff_guard=off")
              << " (filtered -> VALUE_NONE=32002)\n"
              << "  Stop Safely : Press Ctrl+C or 'q' to finish active games & pack .binpack\n"
              << "=====================================================================\n"
              << std::flush;

    std::atomic<uint64_t> games_done{ 0 };
    std::atomic<uint64_t> white_wins{ 0 };
    std::atomic<uint64_t> black_wins{ 0 };
    std::atomic<uint64_t> draws{ 0 };
    std::atomic<uint64_t> total_nodes{ 0 };
    std::atomic<uint64_t> total_plies_searched{ 0 };
    std::atomic<uint64_t> cut_tactical{ 0 }; // ply<min / in_check / cap / promo / gives_check / |sc|>max / rule50 / pieces
    std::atomic<uint64_t> cut_eval_diff{ 0 }; // Quiet positions filtered solely by |search - static| > max_eval_diff
    std::atomic<int>      active_workers{ cfg.threads };

    auto worker_fn = [&](int tid) {
        search::Searcher searcher(cfg.hash_per_thread, shared_eval);
        nnue::Accumulator eval_acc{};
        std::mt19937_64 rng(base_seed ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(tid + 1)));

        std::vector<StateInfo> states(static_cast<size_t>(cfg.max_game_plies) + 64U);
        std::vector<GamePlyRecord> game_chain;
        game_chain.reserve(320);

        search::SearchLimits verify_limits{};
        verify_limits.max_depth          = 12;
        verify_limits.max_nodes          = 2000;
        verify_limits.contempt           = 0;
        verify_limits.syzygy_probe_limit = tb_limit;

        search::SearchLimits move_limits{};
        move_limits.max_depth            = cfg.max_depth;
        move_limits.max_nodes            = cfg.nodes_per_move;
        move_limits.contempt             = 0;
        move_limits.syzygy_probe_limit   = tb_limit;

        while (!g_stop_requested.load(std::memory_order_acquire)) {
            if (cfg.max_games > 0 && games_done.load(std::memory_order_relaxed) >= cfg.max_games) {
                break;
            }
            if (cfg.max_positions > 0 && writer.quiet_written() >= cfg.max_positions) {
                break;
            }

            // A. Generate and verify a balanced, diverse opening position
            Position pos;
            int ply = 0;
            bool opening_ok = false;

            for (int attempt = 0; attempt < 16 && !opening_ok && !g_stop_requested.load(std::memory_order_relaxed); ++attempt) {
                ply = 0;
                if (poly_book.is_loaded()) {
                    (void)pos.set_from_fen(Position::kStartFEN);
                    const int target_book_plies = cfg.book_min_plies +
                        static_cast<int>(rng() % static_cast<uint64_t>(std::max(1, cfg.book_max_plies - cfg.book_min_plies + 1)));
                    for (int p = 0; p < target_book_plies; ++p) {
                        const Move bm = poly_book.probe(pos, false);
                        if (bm.is_none()) break;
                        pos.make_move(bm, states[static_cast<size_t>(ply++)]);
                    }
                    const int extra_rand = cfg.random_plies + std::max(0, 6 - ply);
                    for (int r = 0; r < extra_rand; ++r) {
                        MoveList legal;
                        generate_legal_moves(pos, legal);
                        if (legal.empty()) break;
                        const Move rm = legal[static_cast<size_t>(rng() % legal.size())];
                        pos.make_move(rm, states[static_cast<size_t>(ply++)]);
                    }
                } else if (!pgn_suite.fens.empty()) {
                    const std::string& fen = pgn_suite.fens[static_cast<size_t>(rng() % pgn_suite.fens.size())];
                    if (!pos.set_from_fen(fen)) continue;
                    ply = std::max(0, (static_cast<int>(pos.fullmove_number()) - 1) * 2 +
                                      (pos.side_to_move() == Color::Black ? 1 : 0));
                    for (int r = 0; r < cfg.random_plies; ++r) {
                        MoveList legal;
                        generate_legal_moves(pos, legal);
                        if (legal.empty()) break;
                        const Move rm = legal[static_cast<size_t>(rng() % legal.size())];
                        pos.make_move(rm, states[static_cast<size_t>(ply++)]);
                    }
                } else {
                    (void)pos.set_from_fen(Position::kStartFEN);
                    const int rand_n = 8 + static_cast<int>(rng() & 1ULL);
                    for (int r = 0; r < rand_n; ++r) {
                        MoveList legal;
                        generate_legal_moves(pos, legal);
                        if (legal.empty()) break;
                        const Move rm = legal[static_cast<size_t>(rng() % legal.size())];
                        pos.make_move(rm, states[static_cast<size_t>(ply++)]);
                    }
                }

                MoveList legal;
                generate_legal_moves(pos, legal);
                if (legal.size() < 2) continue;

                searcher.clear_tt();
                searcher.clear_heuristics();
                const auto vst = searcher.search_position(pos, verify_limits, nullptr, true);
                total_nodes.fetch_add(vst.nodes, std::memory_order_relaxed);
                if (std::abs(vst.best_score) <= cfg.opening_max_eval) {
                    opening_ok = true;
                }
            }

            if (!opening_ok) continue;

            // B. Main self-play game loop
            searcher.clear_tt();
            searcher.clear_heuristics();
            game_chain.clear();

            int white_result    = 0;
            bool game_finished  = false;
            int win_adj_side    = 0;
            int win_adj_streak  = 0;
            int draw_adj_streak = 0;

            while (ply < cfg.max_game_plies) {
                MoveList legal;
                generate_legal_moves(pos, legal);
                const bool side_in_check = in_check(pos);

                if (legal.empty()) {
                    white_result = side_in_check
                        ? (pos.side_to_move() == Color::White ? -1 : 1)
                        : 0;
                    game_finished = true;
                    break;
                }
                if (pos.halfmove_clock() >= 100 || pos.repetition_count() >= 3 || is_insufficient_material(pos)) {
                    white_result = 0;
                    game_finished = true;
                    break;
                }

                Move bm = Move::null();
                int  sc = 0;
                bool tb_root_hit = false;

                // When Syzygy tablebases are loaded and piece count is within limit, probe root DTZ (adjudicate TB draws immediately; play optimal DTZ moves in decisive positions)
                if (tb_limit > 0 &&
                    pos.castling_rights() == CastlingRights::None &&
                    pos.occupancy().popcount() <= tb_limit)
                {
                    unsigned tb_results[TB_MAX_MOVES]{};
                    const unsigned ep_sq = (pos.ep_square() != Square::None) ? static_cast<unsigned>(sq_index(pos.ep_square())) : 0U;
                    const unsigned tb_res = tb_probe_root(
                        pos.pieces(Color::White).raw(),
                        pos.pieces(Color::Black).raw(),
                        (pos.pieces(Color::White, PieceType::King)   | pos.pieces(Color::Black, PieceType::King)).raw(),
                        (pos.pieces(Color::White, PieceType::Queen)  | pos.pieces(Color::Black, PieceType::Queen)).raw(),
                        (pos.pieces(Color::White, PieceType::Rook)   | pos.pieces(Color::Black, PieceType::Rook)).raw(),
                        (pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop)).raw(),
                        (pos.pieces(Color::White, PieceType::Knight) | pos.pieces(Color::Black, PieceType::Knight)).raw(),
                        (pos.pieces(Color::White, PieceType::Pawn)   | pos.pieces(Color::Black, PieceType::Pawn)).raw(),
                        static_cast<unsigned>(pos.halfmove_clock()),
                        0U,
                        ep_sq,
                        pos.side_to_move() == Color::White,
                        tb_results);

                    if (tb_res != TB_RESULT_FAILED && tb_res != TB_RESULT_CHECKMATE && tb_res != TB_RESULT_STALEMATE) {
                        const unsigned wdl_val = TB_GET_WDL(tb_res);
                        if (wdl_val == TB_DRAW || wdl_val == TB_CURSED_WIN || wdl_val == TB_BLESSED_LOSS) {
                            white_result = 0;
                            game_finished = true;
                            break;
                        }
                        const Square from_sq = static_cast<Square>(TB_GET_FROM(tb_res));
                        const Square to_sq   = static_cast<Square>(TB_GET_TO(tb_res));
                        const unsigned promo = TB_GET_PROMOTES(tb_res);
                        for (size_t li = 0; li < legal.size(); ++li) {
                            const Move lm = legal[li];
                            if (lm.from_sq() == from_sq && lm.to_sq() == to_sq) {
                                if (promo == 0 && !lm.is_promotion()) { bm = lm; break; }
                                if (promo != 0 && lm.is_promotion()) {
                                    const PieceType pt = lm.promotion_type();
                                    if ((promo == TB_PROMOTES_QUEEN  && pt == PieceType::Queen)  ||
                                        (promo == TB_PROMOTES_ROOK   && pt == PieceType::Rook)   ||
                                        (promo == TB_PROMOTES_BISHOP && pt == PieceType::Bishop) ||
                                        (promo == TB_PROMOTES_KNIGHT && pt == PieceType::Knight))
                                    {
                                        bm = lm; break;
                                    }
                                }
                            }
                        }
                        if (!bm.is_none()) {
                            sc = (wdl_val == TB_WIN) ? search::kTbWinScore : -search::kTbWinScore;
                            total_plies_searched.fetch_add(1ULL, std::memory_order_relaxed);
                            tb_root_hit = true;
                        }
                    }
                }

                if (!tb_root_hit) {
                    const auto st = searcher.search_position(pos, move_limits, nullptr, true);
                    total_nodes.fetch_add(st.nodes, std::memory_order_relaxed);
                    total_plies_searched.fetch_add(1ULL, std::memory_order_relaxed);
                    bm = st.best_move;
                    if (bm.is_none()) bm = legal[0];
                    sc = st.best_score;
                }

                // Strict quiet position filter (track basic tactical filtering separately from |search - static| filtering)
                bool pass_basic = (ply >= cfg.min_ply) &&
                                  !side_in_check &&
                                  !bm.is_capture() &&
                                  !bm.is_promotion() &&
                                  !bm.is_en_passant() &&
                                  (std::abs(sc) < search::kMateThreshold) &&
                                  (std::abs(sc) <= cfg.max_score) &&
                                  (static_cast<int>(pos.halfmove_clock()) <= cfg.max_rule50) &&
                                  (pos.occupancy().popcount() >= cfg.min_pieces);

                if (pass_basic) {
                    StateInfo tmp_st{};
                    pos.make_move(bm, tmp_st);
                    const bool mv_gives_check = in_check(pos);
                    pos.undo_move(bm, tmp_st);
                    if (mv_gives_check) {
                        pass_basic = false;
                    }
                }

                bool keep = false;
                if (!pass_basic) {
                    cut_tactical.fetch_add(1ULL, std::memory_order_relaxed);
                } else if (cfg.max_eval_diff > 0) {
                    shared_eval->refresh_accumulator(pos, eval_acc);
                    const int static_ev = shared_eval->evaluate(pos, eval_acc);
                    if (std::abs(sc - static_ev) > cfg.max_eval_diff) {
                        cut_eval_diff.fetch_add(1ULL, std::memory_order_relaxed);
                    } else {
                        keep = true;
                    }
                } else {
                    keep = true;
                }

                // Preserve the full contiguous move chain (filtered plies receive VALUE_NONE = 32002 so the trainer skips them)
                GamePlyRecord rec{};
                rec.pos      = pos;
                rec.move     = bm;
                rec.score    = keep ? static_cast<int16_t>(std::clamp(sc, -31999, 31999)) : kBinpackValueNone;
                rec.ply      = static_cast<uint16_t>(ply);
                rec.is_quiet = keep;
                game_chain.push_back(rec);

                // Win/draw adjudication (disabled by default via win_adj_score=0 / draw_adj_ply=0; games end by checkmate or natural rules)
                const int white_sc = (pos.side_to_move() == Color::White) ? sc : -sc;
                if (std::abs(sc) >= search::kMateThreshold) {
                    white_result = (white_sc > 0) ? 1 : -1;
                    game_finished = true;
                    break;
                }
                if (cfg.win_adj_score > 0 && std::abs(white_sc) >= cfg.win_adj_score) {
                    const int cur_side = (white_sc > 0) ? 1 : -1;
                    if (cur_side == win_adj_side) {
                        ++win_adj_streak;
                    } else {
                        win_adj_side   = cur_side;
                        win_adj_streak = 1;
                    }
                    if (win_adj_streak >= cfg.win_adj_plies) {
                        white_result = win_adj_side;
                        game_finished = true;
                        break;
                    }
                } else {
                    win_adj_side   = 0;
                    win_adj_streak = 0;
                }

                if (cfg.draw_adj_ply > 0 && ply >= cfg.draw_adj_ply && std::abs(white_sc) <= cfg.draw_adj_score &&
                    pos.occupancy().popcount() <= 24) {
                    ++draw_adj_streak;
                    if (draw_adj_streak >= cfg.draw_adj_plies) {
                        white_result = 0;
                        game_finished = true;
                        break;
                    }
                } else {
                    draw_adj_streak = 0;
                }

                pos.make_move(bm, states[static_cast<size_t>(ply)]);
                ++ply;
            }

            if (!game_finished) {
                white_result = 0;
            }

            // Delta-encode and write the full game move chain to .binpack
            writer.write_game_chain(game_chain, white_result);

            const uint64_t g_now = games_done.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
            if (white_result > 0)      white_wins.fetch_add(1ULL, std::memory_order_relaxed);
            else if (white_result < 0) black_wins.fetch_add(1ULL, std::memory_order_relaxed);
            else                       draws.fetch_add(1ULL, std::memory_order_relaxed);

            if ((cfg.max_games > 0 && g_now >= cfg.max_games) ||
                (cfg.max_positions > 0 && writer.quiet_written() >= cfg.max_positions)) {
                g_stop_requested.store(true, std::memory_order_release);
                break;
            }
        }
        active_workers.fetch_sub(1, std::memory_order_release);
    };

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(cfg.threads));
    for (int t = 0; t < cfg.threads; ++t) {
        workers.emplace_back(worker_fn, t);
    }

    auto last_report = t_start;
#if defined(_WIN32)
    const bool interactive_tty = (_isatty(_fileno(stdin)) != 0);
#else
    const bool interactive_tty = false;
#endif

    while (active_workers.load(std::memory_order_acquire) > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

#if defined(_WIN32)
        if (interactive_tty && !g_stop_requested.load(std::memory_order_relaxed)) {
            while (_kbhit()) {
                const int ch = _getch();
                if (ch == 'q' || ch == 'Q' || ch == 3) {
                    std::cout << "\n[datagen] Pause requested ('q'). Finishing active games & packing .binpack...\n"
                              << std::flush;
                    g_stop_requested.store(true, std::memory_order_release);
                    break;
                }
            }
        }
#endif

        const auto now = std::chrono::steady_clock::now();
        const double since_report = std::chrono::duration<double>(now - last_report).count();
        if (since_report >= static_cast<double>(cfg.report_sec)) {
            last_report = now;
            const double elapsed = std::max(0.001, std::chrono::duration<double>(now - t_start).count());
            const uint64_t g  = games_done.load(std::memory_order_relaxed);
            const uint64_t qp = writer.quiet_written();
            const uint64_t cp = writer.chain_plies_written();
            const uint64_t pb = writer.payload_bytes_written();
            const uint64_t nd = total_nodes.load(std::memory_order_relaxed);
            const uint64_t ww = white_wins.load(std::memory_order_relaxed);
            const uint64_t bw = black_wins.load(std::memory_order_relaxed);
            const uint64_t dr = draws.load(std::memory_order_relaxed);
            const uint64_t ps = total_plies_searched.load(std::memory_order_relaxed);
            const uint64_t dc = cut_eval_diff.load(std::memory_order_relaxed);
            const uint64_t tc = cut_tactical.load(std::memory_order_relaxed);
            const double mb   = static_cast<double>(writer.bytes_written()) / (1024.0 * 1024.0);
            const double keep_pct = (ps > 0) ? (100.0 * static_cast<double>(qp) / static_cast<double>(ps)) : 0.0;
            const double diff_pct = (ps > 0) ? (100.0 * static_cast<double>(dc) / static_cast<double>(ps)) : 0.0;
            const double tact_pct = (ps > 0) ? (100.0 * static_cast<double>(tc) / static_cast<double>(ps)) : 0.0;
            const double b_per_q  = (qp > 0) ? (static_cast<double>(pb) / static_cast<double>(qp)) : 0.0;
            const double b_per_p  = (cp > 0) ? (static_cast<double>(pb) / static_cast<double>(cp)) : 0.0;

            std::cout << "[datagen] " << std::fixed << std::setprecision(1) << elapsed << "s"
                      << " | games=" << g << " (W:" << ww << " D:" << dr << " B:" << bw << ")"
                      << " | quiet=" << qp << " (" << std::setprecision(0) << (static_cast<double>(qp) / elapsed) << " pos/s)"
                      << " | keep=" << std::setprecision(1) << keep_pct << "% (tact_cut=" << tact_pct << "%, diff_cut=" << diff_pct << "%)"
                      << " | " << std::setprecision(2) << b_per_p << " B/ply (" << b_per_q << " B/quiet)"
                      << " | NPS=" << (static_cast<double>(nd) / elapsed / 1e6) << "M"
                      << " | size=" << mb << " MB (chunks=" << writer.chunks_written() << ")\n"
                      << std::flush;
        }
    }

    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }

    writer.close();
    if (tb_limit > 0) {
        tb_free();
    }

    const double total_sec = std::max(0.001, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    const uint64_t final_g  = games_done.load(std::memory_order_relaxed);
    const uint64_t final_qp = writer.quiet_written();
    const uint64_t final_cp = writer.chain_plies_written();
    const uint64_t final_pb = writer.payload_bytes_written();
    const uint64_t final_ps = total_plies_searched.load(std::memory_order_relaxed);
    const uint64_t final_dc = cut_eval_diff.load(std::memory_order_relaxed);
    const uint64_t final_tc = cut_tactical.load(std::memory_order_relaxed);
    const double final_mb   = static_cast<double>(writer.bytes_written()) / (1024.0 * 1024.0);
    const double final_bp   = (final_cp > 0) ? (static_cast<double>(final_pb) / static_cast<double>(final_cp)) : 0.0;
    const double final_bq   = (final_qp > 0) ? (static_cast<double>(final_pb) / static_cast<double>(final_qp)) : 0.0;

    std::cout << "=====================================================================\n"
              << "[datagen] Safely stopped & packed!\n"
              << "  Output File : " << cfg.out_path << " (" << std::fixed << std::setprecision(2) << final_mb
              << " MB, " << writer.chunks_written() << " BINP chunks)\n"
              << "  Density     : " << final_bp << " bytes/ply | " << final_bq << " bytes/quiet_pos\n"
              << "  Games       : " << final_g
              << " (W:" << white_wins.load() << " D:" << draws.load() << " B:" << black_wins.load() << ")\n"
              << "  Quiet Pos   : " << final_qp << " (" << std::setprecision(0)
              << (static_cast<double>(final_qp) / total_sec) << " pos/s)\n"
              << "  Filter Split: keep=" << std::setprecision(1)
              << (final_ps > 0 ? 100.0 * static_cast<double>(final_qp) / static_cast<double>(final_ps) : 0.0)
              << "% | tactical_cut="
              << (final_ps > 0 ? 100.0 * static_cast<double>(final_tc) / static_cast<double>(final_ps) : 0.0)
              << "% | diff_cut(|s-ev|>" << cfg.max_eval_diff << ")="
              << (final_ps > 0 ? 100.0 * static_cast<double>(final_dc) / static_cast<double>(final_ps) : 0.0) << "%\n"
              << "  Elapsed     : " << std::setprecision(1) << total_sec << " s\n"
              << "=====================================================================\n"
              << std::flush;
    return 0;
}

} // namespace valkyrie::datagen
