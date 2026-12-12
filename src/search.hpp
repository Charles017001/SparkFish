#include <functional>
/**
 * @file search.hpp
 * @brief Sparkfish C++20 Chess Engine - Stage 4: Transposition Table (TT),
 *        Staged Move Ordering (TT / MVV-LVA + SEE / Killers / Countermove / History),
 *        Quiescence Search, Iterative Deepening + Aspiration Windows, and
 *        PVS with RFP, NMP, LMR, LMP, and Singular Extensions.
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
#include <thread>
#include <iomanip>

namespace valkyrie::search {

// ============================================================================
// 1. 搜索常量与杀棋分数 (Mate Score <-> Ply 标准转化)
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

// 将搜索树内的杀棋分转化为置换表存储分（以当前节点距离将死的步数为准，消除根距 Ply 偏移）
[[nodiscard]] constexpr int score_to_tt(int score, int ply) noexcept {
    if (score >= kMateThreshold)  return score + ply;
    if (score <= -kMateThreshold) return score - ply;
    return score;
}

// 将置换表读出的杀棋分还原为当前搜索树 Ply 下的杀棋分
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

// 子力基础价值表（用于 MVV-LVA、SEE 静态交换评估与 Delta Pruning）
inline constexpr std::array<int, 7> kPieceValue = {
    208,   // Pawn (匹配 NNUE 内部单位)
    781,   // Knight
    825,   // Bishop
    1276,  // Rook
    2538,  // Queen
    30000, // King
    0      // None
};

[[nodiscard]] constexpr int piece_value(PieceType pt) noexcept {
    return kPieceValue[static_cast<size_t>(pt)];
}

[[nodiscard]] constexpr int piece_value(Piece p) noexcept {
    return (p == Piece::None) ? 0 : piece_value(piece_type(p));
}

// 判断某方是否拥有除王和兵以外的子力（用于 NMP 残局 Zugzwang 过滤）
[[nodiscard]] inline bool has_non_pawn_material(const Position& pos, Color side) noexcept {
    const Bitboard non_pawn =
        pos.pieces(side, PieceType::Knight) |
        pos.pieces(side, PieceType::Bishop) |
        pos.pieces(side, PieceType::Rook)   |
        pos.pieces(side, PieceType::Queen);
    return non_pawn.any();
}

// ▼▼▼ 在这里直接粘贴下面这个函数即可！▼▼▼
[[nodiscard]] inline bool is_passed_pawn(const Position& pos, Square sq, Color c) noexcept {
    const int f = static_cast<int>(file_of(sq));
    const int r = static_cast<int>(rank_of(sq));
    uint64_t files = (1ULL << f);
    if (f > 0) files |= (1ULL << (f - 1));
    if (f < 7) files |= (1ULL << (f + 1));
    uint64_t span = 0ULL;
    for (int rank = 0; rank < 8; ++rank) span |= (files << (rank * 8));
    const uint64_t forward_mask = (c == Color::White)
        ? ((r >= 7) ? 0ULL : ~((1ULL << ((r + 1) * 8)) - 1ULL)) // r==7 时前方无格，避免 1ULL<<64 未定义行为
        : ((1ULL << (r * 8)) - 1ULL);
    return (pos.pieces(~c, PieceType::Pawn).raw() & span & forward_mask) == 0ULL;
}
// ▲▲▲ 添加结束 ▲▲▲

// O(1) 直接读取 Position 增量维护的兵型与非兵子力 Zobrist 键
[[nodiscard]] inline uint64_t compute_pawn_key(const Position& pos) noexcept {
    return pos.pawn_key();
}

[[nodiscard]] inline uint64_t compute_non_pawn_key(const Position& pos, Color side) noexcept {
    return pos.non_pawn_key(side);
}

// 快速估算下一步走完后的 Zobrist Key（用于向 CPU 提前发出 TT 缓存预取指令）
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
// 2. 置换表 (Transposition Table, TT) - 16 字节紧凑对齐 Entry 与动态 MB 分配
// ============================================================================

enum class TTBound : uint8_t {
    None       = 0,
    UpperBound = 1, // Alpha (Fail-Low)
    LowerBound = 2, // Beta  (Fail-High)
    Exact      = 3  // PV Exact
};

// 紧凑 16 字节 TTEntry（每个 64 字节缓存行恰好容纳 4 个条目）
struct alignas(16) TTEntry {
    uint64_t key         = 0ULL; // 完整 64-bit Zobrist Key 防止高并发/深层伪碰撞
    uint16_t best_move   = 0;    // Move::raw()
    int16_t  score       = 0;    // 经过 score_to_tt 调整后的分数
    int16_t  static_eval = 0;    // 静态 NNUE 评估缓存
    int8_t   depth       = -1;   // 搜索深度
    uint8_t  gen_bound = 0;    // 高 5 位存 age (0..31)，bit 2 存 ttPv，低 2 位存 TTBound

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

// 64 字节硬件缓存行对齐的 4 路组相联簇 (4-way Set-Associative Cluster)
struct alignas(64) TTCluster {
    std::array<TTEntry, 4> entries{};
};

static_assert(sizeof(TTCluster) == 64, "TTCluster must match 64-byte hardware cache line");

class TranspositionTable {
public:
    explicit TranspositionTable(size_t size_mb = 16) {
        resize_mb(size_mb);
    }

    void resize_mb(size_t size_mb) {
        size_mb = std::clamp<size_t>(size_mb, 1, 262144);
        const size_t target_bytes = size_mb * 1024ULL * 1024ULL;
        const size_t max_clusters = target_bytes / sizeof(TTCluster);

        size_t pow2 = 1ULL;
        while ((pow2 << 1U) <= max_clusters) {
            pow2 <<= 1U;
        }

        table_.assign(pow2, TTCluster{});
        clusters_ = table_.data();
        mask_ = pow2 - 1ULL;
        age_  = 0;
    }

    void clear(size_t num_threads = 1) noexcept {
        if (num_threads <= 1 || table_.size() < 65536ULL) {
            std::fill(table_.begin(), table_.end(), TTCluster{});
        } else {
            const size_t n_workers = std::min<size_t>(num_threads, 64);
            const size_t total = table_.size();
            const size_t chunk = (total + n_workers - 1) / n_workers;
            std::vector<std::thread> workers;
            workers.reserve(n_workers - 1);
            for (size_t t = 1; t < n_workers; ++t) {
                const size_t beg = t * chunk;
                if (beg >= total) break;
                const size_t end = std::min(total, beg + chunk);
                workers.emplace_back([this, beg, end]() noexcept {
                    std::fill(table_.begin() + static_cast<std::ptrdiff_t>(beg),
                              table_.begin() + static_cast<std::ptrdiff_t>(end),
                              TTCluster{});
                });
            }
            const size_t end0 = std::min(total, chunk);
            std::fill(table_.begin(), table_.begin() + static_cast<std::ptrdiff_t>(end0), TTCluster{});
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
        }
        age_ = 0;
    }

    void new_search() noexcept {
        age_ = static_cast<uint8_t>((age_ + 1U) & 0x1FU);
    }

    [[nodiscard]] size_t size_entries() const noexcept { return table_.size() * 4; }
    [[nodiscard]] size_t size_mb() const noexcept {
        return (table_.size() * sizeof(TTCluster)) / (1024ULL * 1024ULL);
    }

    [[nodiscard]] bool probe(uint64_t key, TTEntry& out_entry) const noexcept {
        const TTCluster& c = clusters_[key & mask_];
        for (size_t i = 0; i < 4; ++i) {
            if (c.entries[i].key == key && c.entries[i].bound() != TTBound::None) {
                out_entry = c.entries[i];
                return true;
            }
        }
        return false;
    }

    // 硬件预取：提前将对应 key 的 64 字节 TTCluster 载入 L1 缓存行
    void prefetch(uint64_t key) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&clusters_[key & mask_]);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(reinterpret_cast<const char*>(&clusters_[key & mask_]), _MM_HINT_T0);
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
        TTCluster& c = clusters_[key & mask_];

        // 单趟 4 路扫描：同时检测同键命中、首个空槽与最低保护分淘汰槽（逻辑与三趟完全等价）
        int empty_idx = -1;
        size_t victim_idx = 0;
        int min_val = 999999;

        for (size_t i = 0; i < 4; ++i) {
            TTEntry& e = c.entries[i];
            const TTBound eb = e.bound();
            if (eb == TTBound::None) {
                if (empty_idx < 0) empty_idx = static_cast<int>(i);
                continue;
            }
            if (e.key == key) {
                if (best_move.is_none()) {
                    best_move = e.move();
                }
                if (bound == TTBound::Exact ||
                    depth + 2 >= static_cast<int>(e.depth) ||
                    e.age() != age_)
                {
                    e.best_move   = best_move.raw();
                    e.score       = static_cast<int16_t>(std::clamp(score_to_tt(score, ply), -32767, 32767));
                    e.static_eval = static_cast<int16_t>(std::clamp(static_eval, -32767, 32767));
                    e.depth       = static_cast<int8_t>(std::clamp(depth, 0, 127));
                    const bool pv_flag = is_pv || e.is_pv();
                    e.gen_bound   = static_cast<uint8_t>((age_ << 3U) | (pv_flag ? 0x04U : 0U) | static_cast<uint8_t>(bound));
                }
                return;
            }
            if (empty_idx < 0) {
                int val = static_cast<int>(e.depth) * 2;
                if (e.age() == age_) val += 128;
                if (eb == TTBound::Exact) val += 16;
                if (val < min_val) {
                    min_val = val;
                    victim_idx = i;
                }
            }
        }

        const size_t target_idx = (empty_idx >= 0) ? static_cast<size_t>(empty_idx) : victim_idx;

        // 严格保护当前轮次的深层条目免遭叶子节点 (QSearch depth=0) 覆盖
        if (empty_idx < 0 && depth == 0 && c.entries[target_idx].age() == age_ && c.entries[target_idx].depth > 0) {
            return;
        }

        TTEntry& dst = c.entries[target_idx];
        dst.key         = key;
        dst.best_move   = best_move.raw();
        dst.score       = static_cast<int16_t>(std::clamp(score_to_tt(score, ply), -32767, 32767));
        dst.static_eval = static_cast<int16_t>(std::clamp(static_eval, -32767, 32767));
        dst.depth       = static_cast<int8_t>(std::clamp(depth, 0, 127));
        dst.gen_bound   = static_cast<uint8_t>((age_ << 3U) | (is_pv ? 0x04U : 0U) | static_cast<uint8_t>(bound));
    }

    [[nodiscard]] int hashfull() const noexcept {
        if (table_.empty()) return 0;
        const size_t sample_clusters = std::min<size_t>(table_.size(), 250);
        int used = 0;
        for (size_t i = 0; i < sample_clusters; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                if (clusters_[i].entries[j].bound() != TTBound::None && clusters_[i].entries[j].age() == age_) {
                    ++used;
                }
            }
        }
        return (used * 1000) / static_cast<int>(sample_clusters * 4);
    }

private:
    std::vector<TTCluster> table_{};
    TTCluster*             clusters_ = nullptr;
    size_t                 mask_ = 0;
    uint8_t                age_  = 0;
};

// ============================================================================
// 3. 静态交换评估 (Static Exchange Evaluation, SEE) - 用于区分 Good / Bad Captures
// ============================================================================

// 计算盘面各方攻击目标格 sq 的所有攻击子位棋盘（给定自定义占位 occ）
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

// 判断走法 m 的静态交换得分是否 >= threshold (O(1) 快速位棋盘射线揭露算法)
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

        // 寻找最小价值攻击子 (Least Valuable Attacker)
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
            // 若对方还有攻击子，则王吃子后会被反杀
            if ((attackers & pos.pieces(~stm)).any()) {
                res ^= 1;
            }
            break;
        }

        occ.clear(lva_sq);

        // 揭露后方X射线滑动攻击子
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
// 4. 历史启发式表与杀手/反制走法表 (Heuristics Table)
// ============================================================================

struct SearchHeuristics {
    static constexpr int kMaxHistory = 16384;

    // killers[ply][0..1]
    std::array<std::array<Move, 2>, kMaxPly> killers{};
    // countermoves[piece_12][to_64]
    std::array<std::array<Move, 64>, 13> countermoves{};
    // main_history[color_2][from_64][to_64][from_threatened_2][to_threatened_2] (128 KB 威胁感知历史)
    std::array<std::array<std::array<std::array<std::array<int16_t, 2>, 2>, 64>, 64>, 2> history{};
    // conthist: ply-1 (对手上一轮走的棋)
    std::array<std::array<std::array<std::array<int16_t, 64>, 12>, 64>, 12> conthist{};
    // conthist2: ply-2 (我方自身上一步走法形成的战略延续)
    std::array<std::array<std::array<std::array<int16_t, 64>, 12>, 64>, 12> conthist2{};
    // conthist4: ply-4 (我方两步前走法形成的长程延续)
    std::array<std::array<std::array<std::array<int16_t, 64>, 12>, 64>, 12> conthist4{};
    // capture_history[moved_piece_12][to_64][captured_type_6]
    std::array<std::array<std::array<int16_t, 6>, 64>, 12> capture_history{};
    // correction_history[color_2][16384] (兵型 + 白/黑非兵子力多源评估校准历史)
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

    // 衰减历史表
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
        // 补齐吃子历史表衰减，防止中残局被开局已失效的吃子偏好误导
        for (auto& p : capture_history) {
            for (auto& s : p) {
                for (auto& val : s) {
                    val /= 2;
                }
            }
        }
    }

    // 1-ply 延续历史操作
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

    // 2-ply 延续历史操作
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
        return (p + nw + nb) / 24;
    }

    void update_correction(Color c, uint64_t pawn_key, uint64_t np_w_key, uint64_t np_b_key, int depth, int diff) noexcept {
        constexpr int kCorrLimit = 2048;
        constexpr int kMaxStep   = kCorrLimit / 4; // 512: 单步重力衰减封顶 25%，杜绝单节点 100% 覆写饱和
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
// 4.5 节点级 O(1) 精确将军判定器 (CheckInfo：零 make_move 直接将军与闪将预计算)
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
// 5. 阶段式启发式走法排序器 (Staged MovePicker)
//    阶段顺序：TT_MOVE -> GOOD_CAPTURES -> KILLERS -> COUNTERMOVE / QUIETS -> BAD_CAPTURES
// ============================================================================

enum class PickerStage : uint8_t {
    TTMove = 0,
    GenerateMoves,
    GoodCaptures,
    Killer1,
    Killer2,
    CounterMove,
    ScoreQuiets,       // 延迟安静走法打分阶段（仅在吃子和杀手走法均未截断时触发）
    QuietMoves,
    QuietChecksRaw,    // FP/LMP 触发于打分前：免打分直接过滤剩余原始安静步，仅放行安静将军
    QuietChecksScored, // FP/LMP 触发于打分后：免选择排序直接过滤剩余安静步，仅放行安静将军
    BadCaptures,
    Done
};

struct ScoredMove {
    Move    move;
    int32_t score;
};

class MovePicker {
public:
    // 兼容原有的 7 参数构造（供静止搜索调用）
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

    // 支持 2-ply/4-ply 延续历史与惰性威胁掩码的完整构造（零 2KB moves_ 清零开销）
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
        Bitboard* enemy_threats_ptr = nullptr,
        bool* enemy_threats_ready = nullptr,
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
        enemy_threats_ptr_(enemy_threats_ptr),
        enemy_threats_ready_(enemy_threats_ready),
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

    // 惰性按阶段挑选下一个走法；无须一次性全排序，若前序走法触发 Beta 截断则零后续排序开销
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
                            // 易位 TT 走法严格核验：易位权、王/车实际归位以及无阻挡路径（防哈希碰撞与 960 错位）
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
                    if (!generated_) {
                        generate_and_partition();
                    }
                    stage_ = PickerStage::GoodCaptures;
                    break;
                }

                case PickerStage::GoodCaptures: {
                    if (good_cap_idx_ < num_good_caps_) {
                        const Move m = pick_best(moves_, good_cap_idx_, num_good_caps_);
                        if (out_stage) *out_stage = PickerStage::GoodCaptures;
                        return m;
                    }
                    if (captures_only_) {
                        stage_ = PickerStage::Done;
                    } else {
                        stage_ = PickerStage::Killer1;
                    }
                    break;
                }

                case PickerStage::Killer1: {
                    stage_ = PickerStage::Killer2;
                    if (!killer1_.is_none() && killer1_ != tt_move_ && remove_quiet_move(killer1_)) {
                        if (out_stage) *out_stage = PickerStage::Killer1;
                        return killer1_;
                    }
                    break;
                }

                case PickerStage::Killer2: {
                    stage_ = PickerStage::CounterMove;
                    if (!killer2_.is_none() && killer2_ != tt_move_ && killer2_ != killer1_ &&
                        remove_quiet_move(killer2_))
                    {
                        if (out_stage) *out_stage = PickerStage::Killer2;
                        return killer2_;
                    }
                    break;
                }

                case PickerStage::CounterMove: {
                    // 试完反制走法后，流转到延迟打分阶段 ScoreQuiets
                    stage_ = PickerStage::ScoreQuiets;
                    if (!counter_move_.is_none() &&
                        counter_move_ != tt_move_ &&
                        counter_move_ != killer1_ &&
                        counter_move_ != killer2_ &&
                        remove_quiet_move(counter_move_))
                    {
                        if (out_stage) *out_stage = PickerStage::CounterMove;
                        return counter_move_;
                    }
                    break;
                }

                case PickerStage::ScoreQuiets: {
                    // 核心延迟机制：只有当 TT、好吃子、杀手1/2、反制全部未能截断时，才首次对安静走法打分！
                    score_quiet_moves();
                    stage_ = PickerStage::QuietMoves;
                    break;
                }

                case PickerStage::QuietMoves: {
                    if (quiet_idx_ < quiet_end_) {
                        const Move m = pick_best(moves_, quiet_idx_, quiet_end_);
                        if (out_stage) *out_stage = PickerStage::QuietMoves;
                        return m;
                    }
                    stage_ = PickerStage::BadCaptures;
                    break;
                }

                case PickerStage::QuietChecksRaw: {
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
                        const Move m = moves_[quiet_idx_++].move;
                        if (ci && ci->gives_check(pos_, m)) {
                            if (out_stage) *out_stage = PickerStage::QuietChecksScored;
                            return m;
                        }
                    }
                    stage_ = PickerStage::BadCaptures;
                    break;
                }

                case PickerStage::BadCaptures: {
                    if (bad_cap_idx_ < MoveList::kMaxMoves) {
                        const Move m = pick_best(moves_, bad_cap_idx_, MoveList::kMaxMoves);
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

    // 当 LMP / FP 触发后跳过非将军安静走法（免打分与选择排序），仅保留后续真正构成将军的安静走法
    void skip_quiets() noexcept {
        if (stage_ == PickerStage::Killer1 ||
            stage_ == PickerStage::Killer2 ||
            stage_ == PickerStage::CounterMove ||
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
    Bitboard*               enemy_threats_ptr_ = nullptr;
    bool*                   enemy_threats_ready_ = nullptr;
    CheckInfo*              check_info_ptr_ = nullptr;
    bool*                   check_info_ready_ = nullptr;
    bool                    captures_only_ = false;
    PickerStage             stage_         = PickerStage::TTMove;
    bool                    generated_     = false;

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

    // 单趟选择排序：仅将 [cur_idx .. end_idx) 中最高分的走法交换到 cur_idx 并返回
    [[nodiscard]] static Move pick_best(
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
        return arr[cur_idx++].move;
    }

    // 若特殊安静走法（Killer / Countermove）存在于安静走法池中，则将其提取出来避免重复搜索
    [[nodiscard]] bool remove_quiet_move(Move target) noexcept {
        for (size_t i = 0; i < num_quiets_; ++i) {
            if (raw_list_[i] == target) {
                raw_list_[i] = raw_list_[--num_quiets_];
                return true;
            }
        }
        return false;
    }

    // 延迟安静走法打分：仅在安静走法真正被需要时，才惰性计算 enemy_threats 并提公因式查表打分
    void score_quiet_moves() noexcept {
        const Color us = pos_.side_to_move();
        Bitboard threats(0ULL);
        if (enemy_threats_ptr_ != nullptr) {
            if (enemy_threats_ready_ != nullptr && !*enemy_threats_ready_) {
                *enemy_threats_ptr_ = compute_attacked_squares(pos_, ~us);
                *enemy_threats_ready_ = true;
            }
            threats = *enemy_threats_ptr_;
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

            int32_t q_score = side_hist[from_i][to_i][threats.test(from) ? 1U : 0U][threats.test(to) ? 1U : 0U];
            const auto mp = static_cast<size_t>(pos_.piece_on(from));
            if (mp < 12U) {
                if (ch1) q_score += (*ch1)[mp][to_i] * 2;
                if (ch2) q_score += (*ch2)[mp][to_i];
                if (ch4) q_score += (*ch4)[mp][to_i];
            }
            const uint8_t to_f = file_of(to);
            const uint8_t to_r = rank_of(to);
            if (to_f >= 2U && to_f <= 5U && to_r >= 2U && to_r <= 5U) {
                q_score += 32;
            }
            moves_[quiet_idx_ + i] = ScoredMove{ m, q_score };
        }
    }

    void generate_and_partition() noexcept {
        generated_ = true;
        if (captures_only_) {
            generate_captures(pos_, raw_list_);
        }
        else {
            generate_pseudo_legal_moves(pos_, raw_list_);
        }
        const Color us = pos_.side_to_move();

        const size_t total = raw_list_.size();
        for (size_t i = 0; i < total; ++i) {
            const Move m = raw_list_[i];
            if (m == tt_move_) continue;

            if (m.is_capture() || m.is_promotion()) {
                const Piece attacker_p = pos_.piece_on(m.from_sq());
                const Piece victim_p = m.is_en_passant()
                    ? make_piece(~us, PieceType::Pawn)
                    : (m.is_capture() ? pos_.piece_on(m.to_sq()) : Piece::None);

                const int32_t attacker_val = piece_value(attacker_p);
                const int32_t victim_val   = piece_value(victim_p);
                const int32_t promo_val    = m.is_promotion() ? piece_value(m.promotion_type()) : 0;
                const int32_t mvv_lva      = victim_val * 7 + promo_val * 6 - attacker_val;
                const int32_t cap_hist     = heuristics_.get_capture_history(attacker_p, m.to_sq(), piece_type(victim_p));

                const int32_t cap_score = mvv_lva + cap_hist / 2;
                const bool is_obvious_good = (attacker_val <= victim_val);

                if (m.is_promotion() || is_obvious_good || see_ge(pos_, m, 0)) {
                    moves_[num_good_caps_++] = ScoredMove{ m, cap_score };
                }
                else if (!captures_only_) {
                    moves_[--bad_cap_start_] = ScoredMove{ m, cap_score };
                }
            }
            else if (!captures_only_) {
                raw_list_[num_quiets_++] = m;
            }
        }
        if (bad_cap_start_ < MoveList::kMaxMoves) {
            std::reverse(moves_.begin() + static_cast<std::ptrdiff_t>(bad_cap_start_), moves_.end());
        }
        bad_cap_idx_ = bad_cap_start_;
    }
};

// ============================================================================
// 6. 搜索配置、时间控制器与搜索统计结果结构体
// ============================================================================

struct SearchControl {
    std::atomic<bool>    uci_stop{false};          // 仅由 UCI stop / quit / 新命令置 true，仅在无活跃搜索时由 cmd_go 清零
    std::atomic<bool>    helpers_stop{false};      // 主线程结束本轮搜索时置 true 通知辅助线程退出，绝不被辅助线程覆写
    std::atomic<bool>    ponder{false};            // 仅由 cmd_go 初始化，由 cmd_ponderhit / stop_search 置 false
    std::atomic<int64_t> search_start_ms{0};       // 本轮 go / go ponder 启动时间戳（用于软时限累计含 ponder 思考时长）
    std::atomic<int64_t> ponderhit_epoch_ms{0};    // 收到 ponderhit 时刻（0 表示普通搜索或尚未命中；硬时限以此为准防超时）
    std::atomic<int64_t> soft_time_ms{0};          // 软时限（仅主线程使用）
    std::atomic<int64_t> hard_time_ms{0};          // 硬时限（主线程与辅助线程均遵守）

    [[nodiscard]] static int64_t now_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
};

struct SearchLimits {
    int      max_depth = 64;
    uint64_t max_nodes = 0;     // 0 表示不限制节点数
    int64_t  soft_time_ms = 0;     // 迭代加深软时限（0 表示不限）
    int64_t  hard_time_ms = 0;     // 搜索内部硬时限（0 表示不限）
    bool     is_ponder = false; // 后台思考模式
    int      contempt = 0;     // 藐视和棋分数（正数代表激进拒绝和棋，负数代表求和）
    int      anti_trade = 100; // 拒兑子偏置倍率百分比（0..200，默认 100，随 contempt 同步生效）
    int      thread_id = 0;     // 线程编号（0 为主线程，1..N-1 为辅助线程）
    int      syzygy_probe_depth = 1;
    bool     syzygy_50_move_rule = true;
    int      syzygy_probe_limit = 7;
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

    // 剪枝触发统计（用于分析与验证）
    uint64_t rfp_prunes       = 0;
    uint64_t nmp_prunes       = 0;
    uint64_t lmp_prunes       = 0;
    uint64_t lmr_researches   = 0;
    uint64_t singular_extends = 0;
    uint64_t tbhits = 0;
};

// 1024 倍定点数 LMR 对数减深查找表（Fractional LMR）
struct LmrTable {
    std::array<std::array<int, 64>, 64> reductions{};

    LmrTable() noexcept {
        for (int d = 1; d < 64; ++d) {
            for (int m = 1; m < 64; ++m) {
                reductions[static_cast<size_t>(d)][static_cast<size_t>(m)] =
                    static_cast<int>(1024.0 * (0.72 + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / 1.86));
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
// 6.5 Cuckoo 哈希表 (Marcel van Kervinck / Stockfish 1 步重复和棋 O(1) 预判)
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

    // 预判当前局面是否存在合法一步可逆非兵走法直接进入重复和棋（严格受 plies_from_null 约束，绝不跨空步误判）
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
// 7. 零侵入 O(1) 空步执行器 (NullMoveGuard)
//    自动兼容 Stage 1 Position 类（利用非易位敏感格的原地走子翻转走子方、清除过路兵、压入历史哈希）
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
// 8. Searcher 核心搜索引擎类 (PVS + Quiescence + RFP + NMP + LMR + LMP + SE)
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

    void resize_tt_mb(size_t mb) { tt_->resize_mb(mb); }
    void clear_tt() noexcept { tt_->clear(); }
    void clear_heuristics() noexcept { ctx_->heuristics.clear(); }

    void notify_ponderhit(int64_t soft_ms, int64_t hard_ms) noexcept {
        ctrl_->ponderhit_epoch_ms.store(SearchControl::now_ms(), std::memory_order_release);
        ctrl_->soft_time_ms.store(soft_ms, std::memory_order_release);
        ctrl_->hard_time_ms.store(hard_ms, std::memory_order_release);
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

    // ------------------------------------------------------------------------
    // 迭代加深 (Iterative Deepening) + 期望窗口 (Aspiration Windows) 主入口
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
            // 共享外部控制块：严禁在此覆写 uci_stop / helpers_stop / ponder / 时钟起点，彻底消除 stop/ponderhit 丢失竞态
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
        }

        root_color_ = pos.side_to_move(); // 记录根节点执棋方

        stats_ = SearchStats{};
        nmp_min_ply_ = 0;
        if (is_main_thread) {
            tt_->new_search();
            ctx_->heuristics.age_history();
        }

        // 若进入 search_position 前已收到 stop 信号，立即短路返回，绝不启动无效搜索
        if (is_stopped()) {
            MoveList root_moves;
            generate_legal_moves(pos, root_moves);
            if (!root_moves.empty()) {
                stats_.best_move = root_moves[0];
                stats_.pv_line   = {root_moves[0]};
            }
            return stats_;
        }

        // 初始化根节点 NNUE 累加器栈
        evaluator_->refresh_accumulator(pos, ctx_->acc_stack[0], &ctx_->finny_table);
        for (auto& node : ctx_->node_stack) {
            node = PlyNodeState{};
        }
        ctx_->root_move_nodes.fill(0ULL);

        int prev_score     = 0;
        int avg_score      = kValueNone;
        Move best_root_mv  = Move::null();
        std::vector<Move> best_pv{};
        int move_stability = 0;

        const int max_d = std::clamp(limits_.max_depth, 1, kMaxPly - 2);

        for (int depth = 1; depth <= max_d; ++depth) {
            if (!is_main_thread && depth > 1 && ((depth + limits_.thread_id) % 3 == 0)) {
                continue;
            }
            root_depth_ = depth;
            ctx_->node_stack[0].double_extensions = 0;
            ctx_->node_stack[0].reduction = 0;
            ctx_->pv_length.fill(0);

            // T1v3 动态期望窗口：均势/残局 25 起步，实打实搜满完整 depth（杜绝 adj_depth 虚假高深度与欠搜）
            int delta = 25;
            int alpha = -kInfiniteScore;
            int beta = kInfiniteScore;

            // 深度 >= 4 时开启期望窗口
            if (depth >= 4 && !is_mate_score(prev_score)) {
                const int ref_avg = (avg_score == kValueNone) ? prev_score : avg_score;
                delta = std::clamp(25 + (ref_avg * ref_avg) / 14000, 25, 65);
                alpha = std::max(-kInfiniteScore, prev_score - delta);
                beta = std::min(kInfiniteScore, prev_score + delta);
            }

            int score = 0;
            int fail_count = 0;

            while (true) {
                score = pvs<true>(pos, depth, 0, alpha, beta, false);
                if (is_stopped()) break;

                // 当前搜索窗口已经是全窗口时，搜索结果为真实极限值，直接退出
                if (alpha <= -kInfiniteScore && beta >= kInfiniteScore) {
                    break;
                }

                if (score <= alpha) {
                    // Fail-Low 智能重居中：下压 beta，平滑拓宽 alpha
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-kInfiniteScore, score - delta);
                    delta += delta / 2;
                    ++fail_count;
                }
                else if (score >= beta) {
                    // Fail-High 温和收紧下界，平滑拓宽 beta
                    alpha = std::max(beta - delta, alpha);
                    beta = std::min(kInfiniteScore, score + delta);
                    delta += delta / 2;
                    ++fail_count;
                }
                else {
                    // 分数刚好落在窗口内部，完美一遍过！
                    break;
                }

                // 连续失误过多或步长超出 500 时，立即全开窗口一步到位
                if (fail_count >= 4 || delta > 500) {
                    alpha = -kInfiniteScore;
                    beta = kInfiniteScore;
                    score = pvs<true>(pos, depth, 0, alpha, beta, false);
                    break;
                }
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
                if (new_best == best_root_mv) {
                    ++move_stability;
                } else {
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

            // 必胜杀棋提前跳出机制：强制杀棋序列已 100% 算穿到底，立即退出
            if (prev_score >= kMateThreshold) {
                const int mate_plies = kMateScore - prev_score;
                if (depth >= mate_plies) {
                    break;
                }
            }

            // 自适应动态步时控制（仅主线程开启软时限且非后台思考时执行；先 acquire 检查 ponder 状态，再采样当前时钟）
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

                    // 1. 基于 move_stability 的动态伸缩因子
                    if (depth >= 5 && !is_mate_score(prev_score)) {
                        if (move_stability == 0) {
                            // 战术危机（刚刚突发换招）：短时限封顶 1.5x 防透支，长时限允许 2.3x 深算
                            const int64_t crisis_pct = low_time_budget ? 150 : 230;
                            target_soft = (target_soft * crisis_pct) / 100;
                        }
                        else if (move_stability == 1) {
                            // 换招再确认阶段：短时限 1.25x，常规 1.4x
                            const int64_t recheck_pct = low_time_budget ? 125 : 140;
                            target_soft = (target_soft * recheck_pct) / 100;
                        }
                        else if (move_stability >= 4) {
                            // 走法连续 4 层稳固：适度省时
                            target_soft = (target_soft * 70) / 100;
                        }
                        else if (move_stability >= 2) {
                            // 走法正常平稳：微幅节约
                            target_soft = (target_soft * 91) / 100;
                        }

                        // 局势突发暴跌（失分超过 35 cp）：防御性长考
                        if (depth >= 3 && last_score - score >= 35) {
                            const int64_t drop_pct = low_time_budget ? 140 : 174;
                            target_soft = std::max(target_soft, (cur_soft_ms * drop_pct) / 100);
                        }

                        // NodeTM: 根据根节点最佳着法占总节点的比例动态微调软时限
                        if (!best_root_mv.is_none() && stats_.nodes > 0) {
                            const size_t best_idx = (static_cast<size_t>(sq_index(best_root_mv.from_sq())) << 6U) |
                                static_cast<size_t>(sq_index(best_root_mv.to_sq()));
                            const double best_frac = static_cast<double>(ctx_->root_move_nodes[best_idx]) /
                                static_cast<double>(stats_.nodes);
                            const double node_scale = std::clamp(1.38 - best_frac * 0.60, 0.85, 1.30);
                            target_soft = static_cast<int64_t>(static_cast<double>(target_soft) * node_scale);
                        }
                    }

                    // 硬时限安全红线保护：本方计时绝不超出 hard_time - 25ms，防超时判负
                    if (cur_hard_ms > 0) {
                        const int64_t safe_ceiling = std::max<int64_t>(10, cur_hard_ms - 25);
                        if (own_clock_ms >= safe_ceiling) {
                            break;
                        }
                        if (ph_epoch == 0) {
                            target_soft = std::min(target_soft, safe_ceiling);
                        }
                    }

                    // 2. 预测下一层完成度（Next-Depth Feasibility Check）：
                    // 使用含后台思考累计的 total_elapsed_ms，若 ponder 已充分思考则在 ponderhit 后快速出招省时
                    if (total_elapsed_ms >= target_soft || (depth >= 6 && total_elapsed_ms * 100 >= target_soft * 65)) {
                        break;
                    }
                }
            }
        }

        // 兜底：若 depth 1 因极短时限未产出 best_move，则挑选第一个合法走法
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
        uint8_t             next_state_w = 0;
        uint8_t             next_state_b = 0;
    };

    struct SearchContext {
        SearchHeuristics                                heuristics{};
        std::array<nnue::Accumulator, kMaxPly + 2>      acc_stack{};
        nnue::FinnyTable                                finny_table{};
        std::array<PlyNodeState, kMaxPly + 2>      node_stack{};
        std::array<std::array<Move, kMaxPly>, kMaxPly>  pv_table{};
        std::array<size_t, kMaxPly>                     pv_length{};
        std::array<uint64_t, 4096>                      root_move_nodes{};
    };

    void ensure_accumulator(const Position& pos, int ply) const noexcept {
        auto& target = ctx_->acc_stack[static_cast<size_t>(ply)];
        if (!target.computed_white) {
            int anc = ply;
            bool need_refresh = false;
            while (anc > 0 && !ctx_->acc_stack[static_cast<size_t>(anc)].computed_white) {
                --anc;
                const auto& ns = ctx_->node_stack[static_cast<size_t>(anc)];
                if (ns.dirty.white_king_moved) {
                    need_refresh = true;
                    break;
                }
            }
            if (!need_refresh && ctx_->acc_stack[static_cast<size_t>(anc)].computed_white && (ply - anc) <= 8) {
                const int anc_sb = ctx_->acc_stack[static_cast<size_t>(anc)].white_bucket / nnue::kNumKingBuckets;
                for (int k = anc; k < ply; ++k) {
                    if (static_cast<int>(ctx_->node_stack[static_cast<size_t>(k)].next_state_w) != anc_sb) {
                        need_refresh = true;
                        break;
                    }
                }
                if (!need_refresh) {
                    for (int k = anc; k < ply; ++k) {
                        const auto& src = ctx_->acc_stack[static_cast<size_t>(k)];
                        auto& dst = ctx_->acc_stack[static_cast<size_t>(k + 1)];
                        dst.white_king_sq = src.white_king_sq;
                        dst.white_bucket = src.white_bucket;
                        dst.computed_white = true;
                        evaluator_->apply_delta_perspective(
                            Color::White, src.white_king_sq, src.white_bucket,
                            ctx_->node_stack[static_cast<size_t>(k)].dirty, src.white, dst.white);
                    }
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
            while (anc > 0 && !ctx_->acc_stack[static_cast<size_t>(anc)].computed_black) {
                --anc;
                const auto& ns = ctx_->node_stack[static_cast<size_t>(anc)];
                if (ns.dirty.black_king_moved) {
                    need_refresh = true;
                    break;
                }
            }
            if (!need_refresh && ctx_->acc_stack[static_cast<size_t>(anc)].computed_black && (ply - anc) <= 8) {
                const int anc_sb = ctx_->acc_stack[static_cast<size_t>(anc)].black_bucket / nnue::kNumKingBuckets;
                for (int k = anc; k < ply; ++k) {
                    if (static_cast<int>(ctx_->node_stack[static_cast<size_t>(k)].next_state_b) != anc_sb) {
                        need_refresh = true;
                        break;
                    }
                }
                if (!need_refresh) {
                    for (int k = anc; k < ply; ++k) {
                        const auto& src = ctx_->acc_stack[static_cast<size_t>(k)];
                        auto& dst = ctx_->acc_stack[static_cast<size_t>(k + 1)];
                        dst.black_king_sq = src.black_king_sq;
                        dst.black_bucket = src.black_bucket;
                        dst.computed_black = true;
                        evaluator_->apply_delta_perspective(
                            Color::Black, src.black_king_sq, src.black_bucket,
                            ctx_->node_stack[static_cast<size_t>(k)].dirty, src.black, dst.black);
                    }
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
    int   nmp_min_ply_ = 0; // 高深度 NMP 验证搜索期间禁用空步剪枝的层数下限

    // 50 步规则连续平滑衰减（Shuffling Damping）：不污染 TT 中存储的 raw_eval
    [[nodiscard]] static constexpr int apply_rule50_damping(int eval, int halfmove_clock) noexcept {
        if (eval == kValueNone || is_mate_score(eval)) return eval;
        const int hmc = std::clamp(halfmove_clock, 0, 100);
        return (eval * (200 - hmc)) / 200;
    }

    // 动态计算当前节点和棋分（将 cp 换算为内部单位 208=100cp，解决 Negamax 奇偶层符号问题）
    [[nodiscard]] int draw_score(const Position& pos, int ply) const noexcept {
        (void)ply;
        if (limits_.contempt == 0) return kDrawScore;
        const int draw_bias = (limits_.contempt * 208) / 100;
        const bool is_root_side = (pos.side_to_move() == root_color_);
        return is_root_side ? -draw_bias : draw_bias;
    }

    // 棋风拒兑子偏置：正 Contempt 下在均势/微优/微劣区间显式惩罚兑后与兑子，大优/大劣(>2.0兵)自动平滑归零
    // 严格按内部 208=100cp 尺度标定；偏置上限与 300 单位过渡带保证估值严格单调递增，不反转客观优劣
    [[nodiscard]] int compute_style_bias(const Position& pos, int eval) const noexcept {
        if (limits_.contempt == 0 || limits_.anti_trade <= 0 || is_mate_score(eval)) return 0;

        const int eff_style = std::clamp((limits_.contempt * limits_.anti_trade) / 100, -200, 200);
        if (eff_style == 0) return 0;

        const bool is_root_side = (pos.side_to_move() == root_color_);
        const int our_eval = is_root_side ? eval : -eval;

        // 安全护栏：|our_eval| <= 120 (~0.58 兵) 全额生效，120..420 (~0.58..2.02 兵) 线性衰减，>= 420 彻底归零
        const int abs_eval = std::abs(our_eval);
        if (abs_eval >= 420) return 0;
        const int guard = (abs_eval <= 120) ? 100 : ((420 - abs_eval) * 100) / 300;

        // 统计盘面非兵子力复杂度（后权重=3，车/象/马权重=1，常规范围 -8..+10）
        const int minors_rooks =
            (pos.pieces(Color::White, PieceType::Knight) | pos.pieces(Color::Black, PieceType::Knight) |
                pos.pieces(Color::White, PieceType::Bishop) | pos.pieces(Color::Black, PieceType::Bishop) |
                pos.pieces(Color::White, PieceType::Rook) | pos.pieces(Color::Black, PieceType::Rook)).popcount();
        const int queens =
            (pos.pieces(Color::White, PieceType::Queen) | pos.pieces(Color::Black, PieceType::Queen)).popcount();
        const int centered = (minors_rooks + 3 * queens) - 8;

        // 标定（208=100cp）：Contempt=24, AntiTrade=100 满护栏下，兑一对后罚 ~18 cp，兑一对轻/重子罚 ~6 cp
        // 上限钳制在 ±220（斜率 |dbias/deval| <= 220/300 = 0.73 < 1），确保任意合法参数均保持估值单调性
        const int bias_for_us = std::clamp((eff_style * centered * guard) / 385, -220, 220);
        return is_root_side ? bias_for_us : -bias_for_us;
    }

    [[nodiscard]] int apply_style_bias(const Position& pos, int eval) const noexcept {
        const int bias = compute_style_bias(pos, eval);
        if (bias == 0) return eval;
        return std::clamp(eval + bias, -kMateThreshold + 1, kMateThreshold - 1);
    }

    // 每隔 1024/2048 节点检查一次硬时间上限与最大节点上限
    void check_time_and_limits() noexcept {
        if (limits_.max_nodes > 0 && stats_.nodes >= limits_.max_nodes) {
            local_stop_.store(true, std::memory_order_relaxed);
            return;
        }
        if ((stats_.nodes & 1023ULL) != 0ULL) return;
        // 先 acquire 读取 ponder 状态，确保 ponderhit 写入的 ponderhit_epoch_ms / hard_time_ms 对本线程可见
        if (is_pondering()) return;

        const int64_t hard_ms = ctrl_->hard_time_ms.load(std::memory_order_relaxed);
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
    // 静态搜索 (Quiescence Search): Stand-pat 剪枝 + 吃子/升变搜索消除地平线效应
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
        // 仅当起跳格 from 与敌王共线（行/列/斜线）时才可能发生闪将，单次 O(1) 查表免 2 次 PEXT
        return attacks::line_bb(ksq, from).any();
    }

    template <bool IsPV>
    [[nodiscard]] int quiescence(Position& pos, int ply, int alpha, int beta, int qs_depth = 0, int known_in_check = -1) {
        if (ply > stats_.seldepth) {
            stats_.seldepth = ply;
        }

        check_time_and_limits();
        if (is_stopped()) return 0;

        // 50 回合与三次重复判和 + Cuckoo 1 步重复和棋预判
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
            return apply_style_bias(pos, evaluator_->evaluate(pos, ctx_->acc_stack[static_cast<size_t>(ply)]));
        }

        const bool is_in_check = (known_in_check >= 0) ? (known_in_check != 0) : in_check(pos);

        // 1. 置换表探测
        TTEntry tte{};
        bool tt_hit = false;
        Move tt_move = Move::null();
        int  tt_score = kValueNone;
        if (tt_->probe(pos.zobrist_key(), tte)) {
            tt_hit = true;
            ++stats_.tt_hits;
            tt_move = tte.move();
            tt_score = score_from_tt(tte.score, ply);
            // 非 PV 节点正常 TT 截断；PV 节点仅保留深层 PVS 条目 (depth > 0)，禁止浅层静止条目 (depth <= 0) 直接截断
            if ((!IsPV || tte.depth > 0) &&
                (tte.bound() == TTBound::Exact ||
                 (tte.bound() == TTBound::LowerBound && tt_score >= beta) ||
                 (tte.bound() == TTBound::UpperBound && tt_score <= alpha)))
            {
                return tt_score;
            }
        }

        // 2. Stand-pat 静态评估剪枝（仅当未被将军时可用）
        int raw_stand_pat = kValueNone;
        int stand_pat = -kInfiniteScore;
        int best_score = -kInfiniteScore;
        if (!is_in_check) {
            if (tt_hit && tte.static_eval != kValueNone) {
                raw_stand_pat = static_cast<int>(tte.static_eval);
            }
            else {
                ensure_accumulator(pos, ply);
                raw_stand_pat = evaluator_->evaluate(pos, ctx_->acc_stack[static_cast<size_t>(ply)]);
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

            // 利用 TT 搜索分精炼 stand_pat 基准（PV 节点仅信任 depth > 0 的深层 PVS 条目，避免浅层静止条目间接截断）
            if ((!IsPV || tte.depth > 0) && tt_hit && !is_mate_score(tt_score) &&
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

        // 3. 挑选吃子与升变走法（若被将军则生成全部逃将走法）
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

            // T1v2 QSearch 剪枝（按 208=100cp 尺度校准 + 豁免反吃回格 prev_to）
            if (!is_in_check && !m.is_promotion()) {
                const int futility_base = stand_pat + 350;
                const bool is_recapture = (prev_to != Square::None && m.to_sq() == prev_to);
                if (stage != PickerStage::TTMove) {
                    const int gain = m.is_en_passant()
                        ? piece_value(PieceType::Pawn)
                        : piece_value(pos.piece_on(m.to_sq()));
                    if (stand_pat + gain + 450 < alpha) {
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

                // GoodCaptures 阶段在生成分类时已验证 see_ge(pos, m, 0)，仅对 TTMove 等其余阶段校验
                if (stage != PickerStage::GoodCaptures && !see_ge(pos, m, 0)) {
                    continue;
                }
            }

            const Bitboard pin_bb = (is_in_check || piece_type(pos.piece_on(m.from_sq())) == PieceType::King || m.is_en_passant())
                ? Bitboard(0ULL)
                : get_pinned();
            if (!is_legal(pos, m, pin_bb, is_in_check)) continue;
            ++legal_moves;

            // TT 硬件缓存行预取：提前将静止搜索子局面的 TT Cluster 拉入 L1 Cache
            tt_->prefetch(approximate_key_after(pos, m));

            ++stats_.nodes;
            ++stats_.qnodes;

            // 拷贝当前层 Accumulator 至下一层并增量更新（悔棋时直接丢弃子层 Accumulator，零回滚开销）
            const Color us    = pos.side_to_move();
            const Piece moved = pos.piece_on(m.from_sq());
            const bool cand_check = may_give_check(pos, m);
            StateInfo st{};
            pos.make_move(m, st);

            auto& child_acc = ctx_->acc_stack[static_cast<size_t>(ply + 1)];
            child_acc.computed_white = false;
            child_acc.computed_black = false;
            ctx_->node_stack[static_cast<size_t>(ply)].dirty = nnue::extract_dirty_features(us, moved, m, st);
            ctx_->node_stack[static_cast<size_t>(ply)].next_state_w = static_cast<uint8_t>(pos.k32h3_state_block(Color::White));
            ctx_->node_stack[static_cast<size_t>(ply)].next_state_b = static_cast<uint8_t>(pos.k32h3_state_block(Color::Black));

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

        // 若被将军且无任何合法逃将走法，则判定为被将死
        if (is_in_check && legal_moves == 0) {
            return -kMateScore + ply;
        }

        const TTBound q_bound = (best_score >= beta) ? TTBound::LowerBound : TTBound::UpperBound;
        tt_->store(pos.zobrist_key(), best_move, best_score, raw_stand_pat, 0, q_bound, ply);
        return best_score;
    }

    // ------------------------------------------------------------------------
    // Alpha-Beta / PVS 主搜索核心 (含 RFP, NMP, Singular Extensions, LMP, LMR)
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

        // 1. 叶节点进入 Quiescence Search
        if (depth <= 0) {
            return quiescence<IsPV>(pos, ply, alpha, beta, 0, known_in_check);
        }

        check_time_and_limits();
        if (is_stopped()) return 0;

        if (!is_root) {
            // 50 回合与重复局面判和（精确区分树内循环与真实历史）+ Cuckoo 1 步重复预判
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

            // Mate Distance Pruning (杀棋步数距离剪枝)
            alpha = std::max(alpha, -kMateScore + ply);
            beta  = std::min(beta,   kMateScore - ply - 1);
            if (alpha >= beta) {
                return alpha;
            }
        }

        if (ply >= kMaxPly - 1) {
            ensure_accumulator(pos, ply);
            return apply_style_bias(pos, evaluator_->evaluate(pos, ctx_->acc_stack[ply_idx]));
        }

        // 清空子层杀手走法，防止异分支过时 Killer 污染当前子树的走法排序
        if (excluded_move.is_none() && ply + 1 < kMaxPly) {
            ctx_->heuristics.killers[ply_idx + 1] = { Move::null(), Move::null() };
        }

        const bool is_in_check = (known_in_check >= 0) ? (known_in_check != 0) : in_check(pos);

        // 2. 置换表探测 (TT Probe)
        TTEntry tte{};
        bool tt_hit  = false;
        Move tt_move = Move::null();
        int  tt_score = kValueNone;

        if (excluded_move.is_none() && tt_->probe(pos.zobrist_key(), tte)) {
            tt_hit = true;
            ++stats_.tt_hits;
            tt_move = tte.move();
            tt_score = score_from_tt(tte.score, ply);

            // 非 PV 节点且 TT 深度充足时直接截断返回
            if (!IsPV && tte.depth >= depth) {
                if (tte.bound() == TTBound::Exact ||
                    (tte.bound() == TTBound::LowerBound && tt_score >= beta) ||
                    (tte.bound() == TTBound::UpperBound && tt_score <= alpha))
                {
                    return tt_score;
                }
            }
        }

        const bool tt_pv = IsPV || (tt_hit && tte.is_pv());

        // 2.5 Syzygy WDL 残局库探测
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

        // 3. 静态评估计算与 Improving 趋势判定（raw_eval 存原始评估，static_eval 存校准后评估，eval 存 TT 精炼评估）
        int raw_eval = kValueNone;
        int static_eval = kValueNone;
        int eval = kValueNone;
        if (!is_in_check) {
            if (tt_hit && tte.static_eval != kValueNone) {
                raw_eval = tte.static_eval;
            }
            else {
                ensure_accumulator(pos, ply);
                raw_eval = evaluator_->evaluate(pos, ctx_->acc_stack[ply_idx]);
            }
            // CorrHist 多源动态校准：结合兵型与双方非兵子力偏差修正 static_eval（绝不污染 raw_eval）
            const int corr = ctx_->heuristics.get_correction(
                pos.side_to_move(),
                compute_pawn_key(pos),
                compute_non_pawn_key(pos, Color::White),
                compute_non_pawn_key(pos, Color::Black));
            const int damped_eval = apply_rule50_damping(raw_eval, pos.halfmove_clock());
            const int obj_static_eval = std::clamp(damped_eval + corr, -kMateThreshold + 1, kMateThreshold - 1);
            // 与 quiescence 统一叠加风格偏置：保持剪枝/Improving/CorrHist 处于同一坐标空间，同时 raw_eval 仍保持纯客观写入 TT
            static_eval = apply_style_bias(pos, obj_static_eval);
            ctx_->node_stack[ply_idx].static_eval = static_eval;

            // 使用 TT 搜索分精炼 eval（专供 Razoring/RFP/NMP/FP 剪枝判断，不污染 static_eval、improving 与 CorrHist）
            eval = static_eval;
            if (tt_hit && !is_mate_score(tt_score) &&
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

        // T1 事后减深修正 (Hindsight Reduction Adjustment): 依据父层大幅 LMR 后的真实评估反馈即时补救或追加减深
        if (!is_root && !is_in_check && static_eval != kValueNone && ply >= 1) {
            const int prev_red  = ctx_->node_stack[ply_idx - 1].reduction;
            const int prev_eval = ctx_->node_stack[ply_idx - 1].static_eval;
            if (prev_eval != kValueNone) {
                const int eval_sum = static_eval + prev_eval; // > 0 表示对手上一手变差 (opponentWorsening)
                if (prev_red >= 3 && eval_sum <= 0 && ply < 2 * root_depth_ && depth < kMaxPly - 2) {
                    ++depth;
                }
                else if (prev_red >= 2 && depth >= 2 && eval_sum > 170) {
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

        // 提前提取上一层与上上层历史走子（用于延续历史、反制走法与 ProbCut 排序）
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

        // 4. 非 PV、非将军、非奇异搜索下的前向剪枝 (Razoring, RFP, NMP & ProbCut)
        if (!IsPV && !is_in_check && excluded_move.is_none()) {

            // (A0) Razoring (浅层剃刀剪枝): 对极度劣势的浅层节点(depth <= 3)，用静止搜索探底快速剪枝
            if (depth <= 3 &&
                eval != kValueNone &&
                std::abs(alpha) < kMateThreshold &&
                eval + 136 + 161 * depth <= alpha)
            {
                const int q_score = quiescence<false>(pos, ply, alpha, beta, 0, is_in_check ? 1 : 0);
                if (q_score <= alpha) {
                    return q_score; // 连吃子反抗都救不回局势，直接把整棵子树一刀切掉！
                }
            }

            // (A) RFP (Reverse Futility Pruning / 静态空步剪枝)
            const int rfp_margin = (improving ? 69 : 125) * depth;
            if (depth <= 8 &&
                eval != kValueNone &&
                eval - rfp_margin >= beta &&
                std::abs(beta) < kMateThreshold &&
                std::abs(eval) < kMateThreshold)
            {
                ++stats_.rfp_prunes;
                return beta;
            }

            // (A2) TT 快速 ProbCut: TT 已有足够深度的下界分且远超 beta，直接截断免走法生成
            if (depth >= 5 &&
                tt_hit &&
                tte.depth >= depth - 4 &&
                (tte.bound() == TTBound::LowerBound || tte.bound() == TTBound::Exact) &&
                std::abs(beta) < kMateThreshold &&
                !is_mate_score(tt_score) &&
                tt_score >= beta + 404)
            {
                return tt_score;
            }

            // (B) NMP (Null Move Pruning / 空步剪枝)
            // T1v2：放开浅层 null_depth <= 0 直入 QSearch + 轻微 fail-low depth--（不加 cut_node 硬限）
            const bool prev_was_null = (ply > 0 && ctx_->node_stack[ply_idx - 1].current_move.is_none());
            if (depth >= 3 &&
                ply >= nmp_min_ply_ &&
                !prev_was_null &&
                eval != kValueNone &&
                eval >= beta &&
                std::abs(beta) < kMateThreshold &&
                has_non_pawn_material(pos, pos.side_to_move()))
            {
                const int r = 3 + depth / 6 + std::min(3, (eval - beta) / 200);
                const int null_depth = depth - r;

                StateInfo null_st{};
                NullMoveGuard null_guard(pos, null_st);
                if (null_guard.active()) {
                    // 提前预取空步后局面的 TT 缓存行
                    tt_->prefetch(pos.zobrist_key());
                    // Lazy NNUE：空步走子不拷贝 4KB 累加器，仅记录空 DirtyFeatures
                    ctx_->acc_stack[ply_idx + 1].computed_white = false;
                    ctx_->acc_stack[ply_idx + 1].computed_black = false;
                    ctx_->node_stack[ply_idx].dirty = nnue::DirtyFeatures{};
                    ctx_->node_stack[ply_idx].next_state_w = static_cast<uint8_t>(pos.k32h3_state_block(Color::White));
                    ctx_->node_stack[ply_idx].next_state_b = static_cast<uint8_t>(pos.k32h3_state_block(Color::Black));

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
                            return beta; // 严格返回 beta，杜绝虚高评估污染父节点窗口
                        }
                        // 高深度验证搜索：禁用当前子树 NMP，确认不走棋依然 >= beta 再截断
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

            // (C) ProbCut (概率快速前向剪枝): 置于 RFP 与 NMP 之后，仅针对高 SEE 吃子/升变做 QSearch 探路 + 浅搜验证
            const int prob_beta = beta + 218 - 60 * (improving ? 1 : 0);
            if (depth >= 5 &&
                std::abs(beta) < kMateThreshold &&
                prob_beta < kMateThreshold &&
                static_eval != kValueNone)
            {
                if (tt_hit &&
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

                    // Lazy NNUE 协议 + 同步 node_stack（防无效全量刷新与 ContHist/prev_was_null 污染）
                    auto& child_acc = ctx_->acc_stack[ply_idx + 1];
                    child_acc.computed_white = false;
                    child_acc.computed_black = false;
                    ctx_->node_stack[ply_idx].dirty = nnue::extract_dirty_features(prob_us, prob_moved, pm, prob_st);
                    ctx_->node_stack[ply_idx].next_state_w = static_cast<uint8_t>(pos.k32h3_state_block(Color::White));
                    ctx_->node_stack[ply_idx].next_state_b = static_cast<uint8_t>(pos.k32h3_state_block(Color::Black));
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

        // 5. 阶段式走法枚举与 PVS 主循环
        // (B2) IIR (Internal Iterative Reductions): 缺少置换表引导时浅搜 1 层建立粗略排序
        if (depth >= 4 && tt_move.is_none() && (IsPV || cut_node)) {
            --depth;
        }

        // 惰性威胁掩码：仅当真正走到安静走法打分/历史剪枝/LMR/更新时才计算一次，~80% TT/吃子截断节点零开销
        Bitboard enemy_threats(0ULL);
        bool enemy_threats_ready = false;
        auto get_enemy_threats = [&]() noexcept -> Bitboard {
            if (!enemy_threats_ready) {
                enemy_threats = compute_attacked_squares(pos, ~pos.side_to_move());
                enemy_threats_ready = true;
            }
            return enemy_threats;
        };

        // 节点级惰性精确将军判定信息（仅首次需要时预计算一次，供剪枝豁免与走子将军判定复用）
        CheckInfo check_info{};
        bool check_info_ready = false;
        auto get_check_info = [&]() noexcept -> const CheckInfo& {
            if (!check_info_ready) {
                check_info.init(pos);
                check_info_ready = true;
            }
            return check_info;
        };

        MovePicker picker(pos, tt_move, ply, ctx_->heuristics, prev_piece, prev_to, prev2_piece, prev2_to, false, prev4_piece, prev4_to, &enemy_threats, &enemy_threats_ready, &check_info, &check_info_ready);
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
            const Move m = picker.next_move(&stage);
            if (m.is_none()) break;
            if (m == excluded_move) continue;

            const bool is_quiet = (!m.is_capture() && !m.is_promotion());
            ++move_count;

            int known_move_check = (stage == PickerStage::QuietChecksRaw || stage == PickerStage::QuietChecksScored) ? 1 : -1;

            // 1. 剪枝安全屏障：首个候选走法（move_count == 1）以及将军局面严禁任何前向剪枝！
            if (!IsPV && !is_in_check && move_count > 1 && best_score > -kMateThreshold) {
                if (is_quiet) {
                    const bool move_gives_check = (known_move_check >= 0)
                        ? (known_move_check != 0)
                        : get_check_info().gives_check(pos, m);
                    known_move_check = move_gives_check ? 1 : 0;

                    if (!move_gives_check) {
                        // T1v3 校准：分离 3 项历史 (hp_hist) 与 5 项 LMR 历史 (total_h)，杜绝 History Pruning 双重惩罚过剪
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

                        const int base_lmr_r = (depth >= 3) ? kLmrTable.get(depth, std::max(1, legal_moves + 1)) : 0;
                        const int base_lmr_depth = std::max(0, depth - 1 - base_lmr_r);

                        int r_fixed = (depth >= 3) ? kLmrTable.get_fixed(depth, std::max(1, legal_moves + 1)) : 0;
                        if (tt_pv)      r_fixed -= 1024;
                        if (!improving) r_fixed += 1024;
                        r_fixed -= (total_h * 202) >> 10;
                        const int lmr_r = std::max(0, (r_fixed + 512) >> 10);
                        const int lmr_depth = std::max(0, depth - 1 - lmr_r);

                        // (C1) FP (Futility Pruning): 恢复安全裕量（217/214 + 260/141 * lmr_depth），上限 lmr_depth <= 8
                        if (lmr_depth <= 8) {
                            const int fp_margin = (improving ? 217 : 214) + (improving ? 260 : 141) * lmr_depth;
                            if (eval != kValueNone && eval + fp_margin <= alpha) {
                                if (stage == PickerStage::QuietMoves) {
                                    picker.skip_quiets();
                                }
                                continue;
                            }
                        }

                        // (C1.5) Quiet SEE Pruning: 用校准后的 lmr_depth 驱动并按 208 尺度保留战术弃兵缓冲
                        if (lmr_depth <= 8) {
                            if (!see_ge(pos, m, -35 * lmr_depth * lmr_depth - 140)) {
                                continue;
                            }
                        }

                        // (C2) LMP (Late Move Pruning / 晚步剪枝): 扩展至 depth <= 10
                        if (depth <= 10) {
                            const int lmp_limit = (4 + depth * depth) / (2 - (improving ? 1 : 0));
                            if (quiet_count >= lmp_limit) {
                                ++stats_.lmp_prunes;
                                if (stage == PickerStage::QuietMoves) {
                                    picker.skip_quiets();
                                }
                                continue;
                            }
                        }

                        // (C3) History Pruning (使用原标定 3 项 hp_hist + base_lmr_depth，消除双重惩罚过剪)
                        if (base_lmr_depth <= 4) {
                            if (hp_hist < -2418 * (base_lmr_depth + 1)) {
                                continue;
                            }
                        }
                    }
                    else if (depth <= 6) {
                        // 安静将军豁免 FP/LMP/History，仅保留与吃子一致的保守 SEE 护栏防止纯白送大子将军炸树
                        if (!see_ge(pos, m, -140 * depth)) {
                            continue;
                        }
                    }
                }
                else {
                    // (C1.5b) T1 吃子 Futility Pruning（非升变、非将军吃子）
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
                                const int cap_fp_margin = 200 + 210 * cap_lmr_depth + piece_value(cap_victim) + cap_hist / 16;
                                if (eval + cap_fp_margin <= alpha) {
                                    continue;
                                }
                            }
                        }
                    }
                    if (stage == PickerStage::BadCaptures && depth <= 8) {
                        // (C1.6) Bad Capture SEE Pruning: 过滤白送大子的严重亏子吃子（不豁免将军）
                        if (!see_ge(pos, m, -140 * depth)) {
                            continue;
                        }
                    }
                }
            }

            // 2. 只有通过了上面所有剪枝、真正需要深入搜索的走法，才进行合法性检查！
            // 大幅规避了对被剪枝安静走法的昂贵射线计算
            const Bitboard pin_bb = (is_in_check || piece_type(pos.piece_on(m.from_sq())) == PieceType::King || m.is_en_passant())
                ? Bitboard(0ULL)
                : get_pinned();
            if (!is_legal(pos, m, pin_bb, is_in_check)) continue;
            ++legal_moves;
            if (is_quiet) ++quiet_count;
            ++stats_.nodes;

            // 3. 置换表硬件预取：提前把下层局面的 TT Cluster 拉入 L1 缓存
            tt_->prefetch(approximate_key_after(pos, m));

            // (D) Singular Extensions (奇异延伸：双倍延伸单路径封顶 + 208 尺度门槛 + Cut 节点负延伸) + 将军延伸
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
                const int singular_beta = tt_score - 2 * depth;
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
                    // Multi-Cut: 连排除 tt_move 后的次优走法都能突破 beta
                    return singular_beta;
                }
                else if (se_score >= beta) {
                    return beta;
                }
                else if (tt_score >= beta) {
                    // 负延伸 (Negative Extension): 次优走法也能突破，局面平庸非单向独大，扣减 1 层节约算力
                    extension = -1;
                }
                else if (cut_node) {
                    // Cut 节点存在多个可接受走法，扣减 2 层大幅压低高深度 EBF
                    extension = -2;
                }
            }

            // 复用节点级精确 gives_check（免去走子后 in_check() 与对非将军步的冗余 check-SEE）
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
            // 若本步为将进入 LMR 的安静走法，须在 make_move 修改 pos 之前完成敌方威胁掩码的惰性计算
            const bool need_lmr_threats = is_quiet && depth >= 3 && legal_moves >= (IsPV ? 4 : 2);
            const Bitboard lmr_threats = need_lmr_threats ? get_enemy_threats() : Bitboard(0ULL);

            StateInfo st{};
            pos.make_move(m, st);

            auto& child_acc = ctx_->acc_stack[ply_idx + 1];
            child_acc.computed_white = false;
            child_acc.computed_black = false;
            ctx_->node_stack[ply_idx].dirty = nnue::extract_dirty_features(us, moved, m, st);
            ctx_->node_stack[ply_idx].next_state_w = static_cast<uint8_t>(pos.k32h3_state_block(Color::White));
            ctx_->node_stack[ply_idx].next_state_b = static_cast<uint8_t>(pos.k32h3_state_block(Color::Black));
            const uint64_t root_nodes_before = is_root ? stats_.nodes : 0ULL;

            ctx_->node_stack[ply_idx].current_move = m;
            ctx_->node_stack[ply_idx].moved_piece = moved;
            ctx_->node_stack[ply_idx].reduction = 0;
            ctx_->node_stack[ply_idx + 1].double_extensions =
                ctx_->node_stack[ply_idx].double_extensions + (extension == 2 ? 1 : 0);

            if (extension == 0 && ply < 2 * root_depth_ && gives_check && depth <= 6 && is_see_good) {
                extension = 1;
            }

            // (D2) Passed Pawn Push Extension (补齐 ply < 2*root_depth_ 护栏，防止残局炸树)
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

            // (E) PVS + LMR (Late Move Reductions / 晚步对数减深)
            if (legal_moves == 1) {
                // 第一个走法使用全窗口搜索（恢复原版 false，避免 cut_node 连锁四重过减）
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
                        // GoodCaptures 保守版轻度 LMR：基础减半 + 吃子历史连续微调，上限封顶 2 层
                        r /= 2;
                        if (tt_pv)       r -= 1024;
                        if (gives_check) r -= 1024;
                        if (!improving)  r += 512;
                        if (cut_node)    r += 512;
                        const PieceType cap_pt = m.is_en_passant() ? PieceType::Pawn : piece_type(st.captured_piece);
                        if (cap_pt != PieceType::None) {
                            r -= (ctx_->heuristics.get_capture_history(moved, m.to_sq(), cap_pt) * 184) >> 10;
                        }
                        reduction = (r + 512) >> 10;
                        reduction = std::min(reduction, 2);
                    }
                    else {
                        if (tt_pv)       r -= 1024;
                        if (gives_check) r -= 1024;
                        if (stage == PickerStage::Killer1 || stage == PickerStage::Killer2 || stage == PickerStage::CounterMove) {
                            r -= 1024;
                        }
                        if (!improving)  r += 1024;
                        if (cut_node)    r += 1024;

                        if (is_quiet) {
                            if (tt_capture) r += 1024;
                            // 1024 定点数连续历史微调（T1 解除 depth/2+1 封顶，允许高深度烂招减深到底）
                            int32_t total_hist = ctx_->heuristics.get_history(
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
                            r -= (total_hist * 202) >> 10;
                            reduction = (r + 512) >> 10;
                        }
                        else {
                            // BadCaptures: 加重 1 层并结合吃子历史微调，上限放宽至 3 层
                            r += 1024;
                            const PieceType cap_pt = m.is_en_passant() ? PieceType::Pawn : piece_type(st.captured_piece);
                            if (cap_pt != PieceType::None) {
                                r -= (ctx_->heuristics.get_capture_history(moved, m.to_sq(), cap_pt) * 184) >> 10;
                            }
                            reduction = (r + 512) >> 10;
                            reduction = std::min(reduction, 3);
                        }
                    }

                    // 仅对真正 6/7 线通路兵轻度保护（减深 -1 而非清零，避免残局死高兵拖垮整棵树）
                    const bool is_passed_high_pawn = (piece_type(moved) == PieceType::Pawn &&
                        ((us == Color::White && rank_of(m.to_sq()) >= 5U) ||
                         (us == Color::Black && rank_of(m.to_sq()) <= 2U)) &&
                        is_passed_pawn(pos, m.to_sq(), us));
                    if (is_passed_high_pawn) {
                        reduction = std::max(0, reduction - 1);
                    }

                    reduction = std::clamp(reduction, 0, std::max(0, new_depth - 1));
                }

                // 1) 减深零宽窗口探测 (LMR + Zero-Window)
                ctx_->node_stack[ply_idx].reduction = reduction;
                score = -pvs<false>(pos, new_depth - reduction, ply + 1, -alpha - 1, -alpha, true, gives_check ? 1 : 0);

                // 2) 若减深搜索突破 alpha，必须消除减深幻觉：在正常完整深度 new_depth 下重搜！
                if (reduction > 0 && score > alpha) {
                    ++stats_.lmr_researches;
                    ctx_->node_stack[ply_idx].reduction = 0;
                    score = -pvs<false>(pos, new_depth, ply + 1, -alpha - 1, -alpha, !cut_node, gives_check ? 1 : 0);
                }

                // 3) 若在 PV 节点上零宽初搜依然突破 alpha（且未超过 beta 发生截断），展开全窗口重搜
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
                        // Beta 截断：更新 Killer、Countermove 与 History 表（含对之前失败安静走法的负反馈惩罚）
                        if (is_quiet) {
                            const Bitboard th = get_enemy_threats();
                            ctx_->heuristics.update_killer(ply, m);
                            if (ply > 0) {
                                ctx_->heuristics.update_countermove(prev_piece, prev_to, m);
                            }
                            const int bonus = std::min(2400, 350 * depth - 200);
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
                            // 安静步截断区：对先前失败的吃子走法给予较温和的半额负反馈，避免过度误伤战术吃子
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
                            // 吃子截断区：当前截断吃子给全额正反馈，先前失败吃子给全额负反馈（含过路兵处理）
                            const PieceType victim_pt = m.is_en_passant()
                                ? PieceType::Pawn
                                : piece_type(pos.piece_on(m.to_sq()));
                            const int bonus = std::min(2400, 350 * depth - 200);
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

        // 6. 将死 (Checkmate) 与 逼和 (Stalemate) 判定
        if (legal_moves == 0) {
            if (!excluded_move.is_none()) {
                return alpha;
            }
            return is_in_check ? (-kMateScore + ply) : draw_score(pos, ply);
        }

        // 7. 写入置换表 (奇异搜索时不污染主置换表)
        if (excluded_move.is_none()) {
            const TTBound bound = (best_score >= beta)
                ? TTBound::LowerBound
                : (best_score > orig_alpha ? TTBound::Exact : TTBound::UpperBound);
            tt_->store(pos.zobrist_key(), best_move, best_score, raw_eval, depth, bound, ply, tt_pv);

            // 更新多源 CorrHist 评估校准历史（过滤吃子/升变战术截断与反方向界值，防止污染静态估值校准）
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
// 9. 阶段四 PVS 搜索与剪枝自检入口 (当定义 VALKYRIE_STAGE4_MAIN 时编译为独立可执行文件)
//    g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Werror -x c++ -DVALKYRIE_STAGE4_MAIN search.hpp -o search_test
// ============================================================================
#ifdef VALKYRIE_STAGE4_MAIN
int main() {
    using namespace valkyrie;

    std::cout << "=== Valkyrie C++20 Engine (search.hpp) - Stage 4 TT, MovePicker & PVS Self-Test ===\n";

    // 1. 验证 Mate Score <-> Ply 转化恒等式
    constexpr int kTestMateIn3 = search::kMateScore - 5; // ply = 5 处的杀棋分
    constexpr int kStoredTT    = search::score_to_tt(kTestMateIn3, 5);
    constexpr int kRestoredPly8 = search::score_from_tt(kStoredTT, 8);
    static_assert(kStoredTT == search::kMateScore, "TT Mate normalization failed");
    static_assert(kRestoredPly8 == search::kMateScore - 8, "TT Mate ply restoration failed");
    std::cout << "[PASS] Mate Score <-> Ply Normalization : Verified\n";

    // 2. 初始化 16MB 置换表与 Searcher
    search::Searcher searcher(16);
    std::cout << "[PASS] Transposition Table Allocated    : " << searcher.tt().size_mb()
              << " MB (" << searcher.tt().size_entries() << " entries, 16B/entry)\n";

    // 3. 测试战术杀棋发现 (Scholar's Mate in 1: Qxf7#)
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

    // 4. 测试 Kiwipete 复杂中局深度 6 迭代加深 + 期望窗口 + PVS 剪枝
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