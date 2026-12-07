/**
 * @file nnue.hpp
 * @brief sparkfish C++20 Chess Engine - Stage 3: HalfKAv2 512x2 NNUE Evaluation Network,
 *        23,107,844-Byte Binary Loader, Dual-Perspective Incremental Accumulator,
 *        Pairwise Clipped-ReLU (>> 9), 4-Bucket LayerStacks (fc_0/fc_1/fc_2 + l1_skip).
 * @standard C++20 (-std=c++20 / /std:c++20)
 * @license GNU Affero General Public License v3.0 (AGPL-3.0)
 */

#pragma once

#include "position.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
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

// 非 MSVC 编译器（Linux/macOS/Android/MinGW）支持编译期 .incbin 内嵌权重（兼容 OpenBench EVALFILE）
// MSVC 保持使用 Win32 .rc 资源段（nnue_embed.res），完全不受影响
#if !defined(_MSC_VER) && defined(SPARKFISH_EMBED_NNUE)
#if !defined(SPARKFISH_EVALFILE)
#if defined(EVALFILE)
#define SPARKFISH_EVALFILE EVALFILE
#else
#define SPARKFISH_EVALFILE "SparkfishV4.nnue"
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
// 1. 网络拓扑常量、Magic 与 Hash 校验码 (严格对标 23,107,844 字节正式训练网络)
// ============================================================================

    inline constexpr uint32_t kVersion = 0x6A448AFAU;
    inline constexpr uint32_t kFeatureHash = 0xAB005CEFU;
    inline constexpr uint32_t kFtHash = 0xAB0054EFU; // kFeatureHash ^ (1024 * 2) -> 0xAB005CEF ^ 2048
    inline constexpr uint32_t kFcHash = 0x63336A4AU;
    inline constexpr uint32_t kNetHash = 0xC8333EA5U; // kFtHash ^ kFcHash -> 0xAB0054EF ^ 0x63336A4A

    inline constexpr size_t kFtInputDims = 67584;       // K32H3: 96 桶 x 11 平面 x 64 格
    inline constexpr size_t kFtHalfDims = 1024;        // 单视角特征变换器输出维度
    inline constexpr size_t kFtPairwiseOut = 512;         // 单视角成对相乘后维度 (1024 / 2)
    inline constexpr size_t kFc0InDims = 1024;        // Us(512) + Them(512) 拼接
    inline constexpr size_t kFc0OutDims = 16;          // fc_0 输出维度
    inline constexpr size_t kFc1InDims = 32;          // [ (fc0_out^2) >> 7, fc0_out ] 双激活拼接 (16 * 2)
    inline constexpr size_t kFc1OutDims = 32;          // fc_1 输出维度
    inline constexpr size_t kFc2InDims = 96;          // fc_0 双激活(32维) + fc_1 双激活(64维) 残差拼接 = 96 维
    inline constexpr size_t kNumLsBuckets = 4;           // 4 个子力分桶 (LayerStacks)

    inline constexpr size_t kExpectedFileSize = 69278980ULL; // K32H3 1024x2 精确字节数
inline constexpr double kNnue2Score       = 600.0;

// 量化缩放系数（严格对标 PyTorch 训练器 layer_stacks.py 的量化尺度）
inline constexpr int32_t kFc0WeightShift = 7;     // fc_0 输出 >> 7 (权重缩放 128)
inline constexpr int32_t kFc1WeightShift = 6;     // fc_1 输出 >> 6 (权重缩放 64)
inline constexpr int32_t kSkipScaleShift = 7;     // l1_skip(尺度 128) << 7 对齐至 fc2_sum(尺度 16384)
inline constexpr int64_t kOutputScale    = 16384; // 128 * 128 = 16,384
inline constexpr int64_t kNnue2ScoreInt  = 600;   // cp = (combined * 600) / 16384

// 根据盘面总棋子数动态选择 LayerStack 分桶 [0..3]
[[nodiscard]] constexpr int select_layer_stack_bucket(int piece_count) noexcept {
    return std::clamp((piece_count - 1) / 8, 0, 3);
}

// ============================================================================
// 2. 双视角增量累加器 (Accumulator) 与 DirtyPiece 差异记录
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

// 记录单步 make_move / undo_move 引起的特征增删（最多移除 2 子 + 新增 2 子，如王车易位或吃过路兵）
struct DirtyFeatures {
    static constexpr size_t kMaxChanged = 2;

    struct PieceSq {
        Piece  piece = Piece::None;
        Square sq    = Square::None;
    };

    std::array<PieceSq, kMaxChanged> removed{};
    std::array<PieceSq, kMaxChanged> added{};
    size_t num_removed    = 0;
    size_t num_added      = 0;
    bool   white_king_moved = false;
    bool   black_king_moved = false;

    constexpr void add_removed(Piece p, Square s) noexcept {
        assert(num_removed < kMaxChanged);
        removed[num_removed++] = PieceSq{p, s};
    }

    constexpr void add_added(Piece p, Square s) noexcept {
        assert(num_added < kMaxChanged);
        added[num_added++] = PieceSq{p, s};
    }
};

// 从 (Position, Move, StateInfo) 提取精确的 DirtyFeatures（零分支遗漏涵盖升变、易位、吃过路兵）
[[nodiscard]] constexpr DirtyFeatures extract_dirty_features(
    Color mover_color,
    Piece moved_piece_before,
    Move m,
    const StateInfo& st) noexcept
{
    DirtyFeatures df{};
    const Square   from = m.from_sq();
    const Square   to   = m.to_sq();
    const MoveFlag fl   = m.flags();

    if (piece_type(moved_piece_before) == PieceType::King) {
        if (mover_color == Color::White) df.white_king_moved = true;
        else                             df.black_king_moved = true;
    }

    // 王车易位（统一 King-captures-Rook 编码：from=王起点, to=车起点）：先移除原王车再放回目标格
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
        return df;
    }

    // 1. 起点棋子移除
    df.add_removed(moved_piece_before, from);

    // 2. 终点棋子新增（考虑升变）
    const Piece placed = m.is_promotion()
        ? make_piece(mover_color, m.promotion_type())
        : moved_piece_before;
    df.add_added(placed, to);

    // 3. 被吃子移除（常规吃子或吃过路兵）
    if (fl == MoveFlag::EnPassantCapture) {
        const Square cap_sq = (mover_color == Color::White)
            ? static_cast<Square>(sq_index(to) - 8U)
            : static_cast<Square>(sq_index(to) + 8U);
        df.add_removed(st.captured_piece, cap_sq);
    } else if (st.captured_piece != Piece::None) {
        df.add_removed(st.captured_piece, to);
    }

    return df;
}

// ============================================================================
// 3. LayerStack 子力分桶结构体与 Network 完整参数存储
// ============================================================================

struct alignas(64) LayerStackBucket {
    // fc_0: 1024 -> 16
    alignas(64) std::array<int32_t, kFc0OutDims>               fc0_biases{};    // 64 B
    alignas(64) std::array<int8_t, kFc0OutDims* kFc0InDims>  fc0_weights{};   // 16,384 B
    // 转置重排后的稀疏块权重: [256 个 4字节块][16 输出][4 字节] = 16,384 B
    alignas(64) std::array<int8_t, kFc0InDims* kFc0OutDims>  fc0_weights_t{}; // 16,384 B

    // fc_1: 32 -> 32
    alignas(64) std::array<int32_t, kFc1OutDims>               fc1_biases{};  // 128 B
    alignas(64) std::array<int8_t,  kFc1OutDims * kFc1InDims>  fc1_weights{}; // 1,024 B

    // fc_2: 96 -> 1 (前 32 维 fc0 双激活 + 后 64 维 fc1 双激活拼接)
    int32_t                                                    fc2_bias = 0;  // 4 B
    alignas(64) std::array<int8_t,  kFc2InDims>                fc2_weights{}; // 96 B
};

struct NetworkParameters {
    // Feature Transformer: 偏置 int16_t[512] (1,024 B) + 权重 int8_t[45056 * 512] (23,068,672 B)
    alignas(64) std::array<int16_t, kFtHalfDims>               ft_biases{};
    alignas(64) std::array<int8_t,  kFtInputDims * kFtHalfDims> ft_weights{};

    // 4 个子力分桶 (LayerStacks)
    std::array<LayerStackBucket, kNumLsBuckets>                buckets{};
};

// ============================================================================
// ============================================================================
// 3.5 现代全套残局缩放因子体系 (Endgame Scale Factor System - 严格对标 Stockfish)
//     覆盖：KNNK双马、材质不足、错色象边兵死要塞(KBPK)、纯异色格象(OCB)、
//           带重子异色格象(KRB v KRB / KQB v KQB)、车单兵对车(KRPKR菲利多尔/边兵)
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

    // 中局零 popcount 快路径：有兵、有马且有车/后时，(A)~(E) 任何一条残局规则均不可能命中
    if ((w_pawns | b_pawns).any() && (w_knights | b_knights).any() && (w_rooks | b_rooks | w_queens | b_queens).any()) {
        return 64;
    }

    const Bitboard w_bishops = pos.pieces(Color::White, PieceType::Bishop);
    const Bitboard b_bishops = pos.pieces(Color::Black, PieceType::Bishop);
    const int w_p_count = w_pawns.popcount();
    const int b_p_count = b_pawns.popcount();
    const int total_pawns = w_p_count + b_p_count;

    // ------------------------------------------------------------------------
    // (A) 无兵特殊残局（材质不足 / 双马 / 双轻子对单轻子 / 车轻子理论和棋）
    // ------------------------------------------------------------------------
    if (total_pawns == 0 && w_queens.empty() && b_queens.empty()) {
        const int w_minors = w_knights.popcount() + w_bishops.popcount();
        const int b_minors = b_knights.popcount() + b_bishops.popcount();

        if (w_rooks.empty() && b_rooks.empty()) {
            constexpr uint64_t kDarkSquares = 0xAA55AA55AA55AA55ULL;
            auto has_opp_bishops = [](Bitboard bb) noexcept -> bool {
                return (bb.raw() & kDarkSquares) != 0ULL && (bb.raw() & ~kDarkSquares) != 0ULL;
                };

            // KBK / KNK / KBKB (同或异色单轻子对单轻子): 材质不足绝对和棋
            if (w_minors <= 1 && b_minors <= 1) return 0;

            // 纯同色格多象对单王 (如升变同色象): 无法控制异色格，绝对死和
            if ((w_knights.empty() && b_minors == 0 && !has_opp_bishops(w_bishops)) ||
                (b_knights.empty() && w_minors == 0 && !has_opp_bishops(b_bishops)))
            {
                return 0;
            }

            // KNNK (双马对单王): 国际象棋规则下双马无法对孤王强制杀棋
            if ((w_knights.popcount() == 2 && w_bishops.empty() && b_minors == 0) ||
                (b_knights.popcount() == 2 && b_bishops.empty() && w_minors == 0))
            {
                return 0;
            }

            // KNN vs KB / KN (双马对单象或单马): 理论必和
            if ((w_knights.popcount() == 2 && w_bishops.empty() && b_minors == 1) ||
                (b_knights.popcount() == 2 && b_bishops.empty() && w_minors == 1))
            {
                return 4;
            }

            // 双轻子对单轻子: 仅异色格双象对单马 (KBB vs KN) 为理论必胜，放行全额评估；
            // 同色格双象对单马、KBN vs KB / KBN vs KN / KBB vs KB 均压缩为理论和棋
            if ((w_minors == 2 && b_minors == 1) || (b_minors == 2 && w_minors == 1)) {
                const bool w_kbb_vs_kn = (w_bishops.popcount() == 2 && has_opp_bishops(w_bishops) && b_knights.popcount() == 1);
                const bool b_kbb_vs_kn = (b_bishops.popcount() == 2 && has_opp_bishops(b_bishops) && w_knights.popcount() == 1);
                if (!w_kbb_vs_kn && !b_kbb_vs_kn) {
                    return 8;
                }
            }
        }

        // KR vs KN / KR vs KB (单车对单轻子)
        if (w_rooks.popcount() == 1 && b_rooks.empty() && w_minors == 0 && b_minors == 1) {
            return b_bishops.any() ? 6 : 10;
        }
        if (b_rooks.popcount() == 1 && w_rooks.empty() && b_minors == 0 && w_minors == 1) {
            return w_bishops.any() ? 6 : 10;
        }

        // KRN vs KR / KRB vs KR (车+轻子对单车)
        if (w_rooks.popcount() == 1 && b_rooks.popcount() == 1) {
            if ((w_minors == 1 && b_minors == 0) || (b_minors == 1 && w_minors == 0)) {
                return 16;
            }
        }
    }

    // ------------------------------------------------------------------------
    // (A2) 单轻子对单兵 (KB vs KP / KN vs KP): 仅靠单轻子无法将杀，通常为死和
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
    // (B) 错色象与边兵理论和棋 (Wrong-Colored Bishop & Rook Pawn, KBPK)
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
            return 0; // 错色象边兵死要塞：直接判 0 分理论和棋！
        }
    }

    // ------------------------------------------------------------------------
    // (C) 纯异色格象残局 (Opposite-Colored Bishops + Pawns)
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
            // 通路兵安全屏障：若存在已深入至第 6/7 横排（白）或第 2/3 横排（黑）的高威胁过河通兵（如 a6 兵），
            // 胜势杀伤力巨大，严禁无脑按死和棋压缩评估，必须 100% 保持神经网络真实全额评估！
            const bool has_advanced_pawns =
                ((w_pawns & Bitboard(0x00FFFF0000000000ULL)).any() ||
                    (b_pawns & Bitboard(0x0000000000FFFF00ULL)).any());
            if (has_advanced_pawns) {
                return 64; // 64 / 64 = 100% 全额无损评估，绝不除以 8！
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
                if (locked_pairs >= 1 || adv_pawn_blockaded) return 0; // 兵数均等且死锁：绝对死和棋 (归零)
                if (total_pawns <= 4) return 2;
                return 8;
            }
            if (pawn_diff == 1) {
                if (locked_pairs >= 2) return 0; // 至少两对兵死锁：不可突破的绝对死要塞，对标 Stockfish 精确判 0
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
    // (D) 带重子的异色格象残局 (KRB vs KRB / KQB vs KQB)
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
    // (E) 单车单兵对单车残局 (KRPKR - 菲利多尔防御与边兵死和)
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

// 3.8 Finny Table (王移动增量刷新缓存表，每线程独立持有，零锁开销)
struct alignas(64) FinnyEntry {
    alignas(64) std::array<int16_t, kFtHalfDims> acc{};
    std::array<Bitboard, 12>                     piece_bbs{};
    bool                                         h_flip = false;
    bool                                         valid = false;
};

struct FinnyTable {
    std::array<std::array<FinnyEntry, kNumBuckets>, 2> entries{};
    uint64_t network_id = 0ULL;

    void clear() noexcept {
        for (auto& side : entries) {
            for (auto& e : side) {
                e.valid = false;
            }
        }
    }
};

// 4. Evaluator 评估网络核心类 (支持二进制加载、增量累加器维护、前向推理)
// ============================================================================

class Evaluator {
public:
    Evaluator() : params_(std::make_unique<NetworkParameters>()) {
        init_deterministic_test_weights();
    }

    // 初始化确定性非零测试权重（当未加载外部 .nnue 文件时可用于自检与增量一致性验证）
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
        // 仅抽样初始化部分 FT 权重以保证启动瞬时完成，同时赋予各子力合理梯度
        std::memset(params_->ft_weights.data(), 0, params_->ft_weights.size());
        constexpr int16_t kPieceBase[6] = {12, 34, 36, 52, 96, 0};
        for (size_t ksq = 0; ksq < kNumBuckets; ++ksq) {
            for (size_t plane = 0; plane < 11; ++plane) {
                const int sign = (plane < 10 && (plane % 2 == 1)) ? -1 : 1;
                const int pt   = (plane < 10) ? static_cast<int>(plane / 2) : 5;
                const int base = sign * kPieceBase[pt];
                for (size_t sq = 0; sq < 64; ++sq) {
                    const size_t feat_idx = sq + plane * 64 + ksq * 704;
                    int8_t* w_row = &params_->ft_weights[feat_idx * kFtHalfDims];
                    const int center_bonus = 7 - static_cast<int>(
                        std::abs(static_cast<int>(sq & 7) - 3) + std::abs(static_cast<int>(sq >> 3) - 3));
                    for (size_t d = 0; d < kFtHalfDims; ++d) {
                        const int jitter = static_cast<int>(((feat_idx * 131 + d * 17) & 7)) - 3;
                        w_row[d] = static_cast<int8_t>(std::clamp(base + sign * center_bonus + jitter, -127, 127));
                    }
                }
            }
        }

        for (size_t b = 0; b < kNumLsBuckets; ++b) {
            auto& ls = params_->buckets[b];
            for (size_t i = 0; i < kFc0OutDims; ++i) {
                ls.fc0_biases[i] = static_cast<int32_t>((next_val() % 256ULL) - 128ULL);
            }
            for (size_t i = 0; i < ls.fc0_weights.size(); ++i) {
                ls.fc0_weights[i] = static_cast<int8_t>((next_val() % 33ULL) - 16ULL);
            }
            for (size_t i = 0; i < kFc1OutDims; ++i) {
                ls.fc1_biases[i] = static_cast<int32_t>((next_val() % 256ULL) - 128ULL);
            }
            for (size_t i = 0; i < ls.fc1_weights.size(); ++i) {
                ls.fc1_weights[i] = static_cast<int8_t>((next_val() % 33ULL) - 16ULL);
            }
            ls.fc2_bias = static_cast<int32_t>((next_val() % 128ULL) - 64ULL);
            for (size_t i = 0; i < kFc2InDims; ++i) {
                ls.fc2_weights[i] = static_cast<int8_t>((next_val() % 33ULL) - 16ULL);
            }
        }
        pack_fc0_weights();
        ++network_id_;
    }

    // ------------------------------------------------------------------------
    // 统一内存网络加载器：严格校验 69,278,980 字节结构与 VERSION / NET_HASH / FT_HASH / FC_HASH
    // ------------------------------------------------------------------------
    [[nodiscard]] bool load_network_from_memory(const void* data, size_t size) {
        network_loaded_ = false;
        if (data == nullptr || size < kExpectedFileSize) {
            return false;
        }

        const auto* bytes = static_cast<const uint8_t*>(data);
        size_t offset = 0;

        auto read_bytes = [&](void* dst, size_t n) -> bool {
            if (offset + n > size) return false;
            std::memcpy(dst, bytes + offset, n);
            offset += n;
            return true;
            };
        auto read_u32 = [&](uint32_t& out) -> bool {
            return read_bytes(&out, sizeof(uint32_t));
            };

        // 1. 校验 Header
        uint32_t version = 0, net_hash = 0, desc_len = 0;
        if (!read_u32(version) || version != kVersion) return false;
        if (!read_u32(net_hash) || net_hash != kNetHash) return false;
        if (!read_u32(desc_len) || desc_len > 4096U) return false;
        if (size != (kExpectedFileSize - 84ULL) + desc_len) return false;

        if (offset + desc_len > size) return false;
        offset += desc_len;

        // 2. 校验 Feature Transformer Header
        uint32_t ft_hash = 0;
        if (!read_u32(ft_hash) || ft_hash != kFtHash) return false;

        if (!read_bytes(params_->ft_biases.data(), params_->ft_biases.size() * sizeof(int16_t))) {
            return false;
        }
        if (!read_bytes(params_->ft_weights.data(), params_->ft_weights.size() * sizeof(int8_t))) {
            return false;
        }

        // 3. 循环读取 4 个 LayerStack 子力分桶
        for (size_t b = 0; b < kNumLsBuckets; ++b) {
            uint32_t fc_hash = 0;
            if (!read_u32(fc_hash) || fc_hash != kFcHash) return false;

            auto& ls = params_->buckets[b];
            if (!read_bytes(ls.fc0_biases.data(), ls.fc0_biases.size() * sizeof(int32_t))) return false;
            if (!read_bytes(ls.fc0_weights.data(), ls.fc0_weights.size() * sizeof(int8_t))) return false;
            if (!read_bytes(ls.fc1_biases.data(), ls.fc1_biases.size() * sizeof(int32_t))) return false;
            if (!read_bytes(ls.fc1_weights.data(), ls.fc1_weights.size() * sizeof(int8_t))) return false;
            if (!read_bytes(&ls.fc2_bias, sizeof(int32_t))) return false;
            if (!read_bytes(ls.fc2_weights.data(), ls.fc2_weights.size() * sizeof(int8_t))) return false;
        }

        pack_fc0_weights();
        ++network_id_;
        network_loaded_ = true;
        return true;
    }

    // 从可执行文件内置只读资源段零拷贝加载默认 NNUE 权重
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

    // 保留外置磁盘文件加载接口（用于 EvalFile 热切换新权重）
    [[nodiscard]] bool load_network(const std::string& path) {
        network_loaded_ = false;
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) return false;

        const auto file_size = static_cast<size_t>(ifs.tellg());
        if (file_size < kExpectedFileSize) {
            return false;
        }
        ifs.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(file_size);
        if (!ifs.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(file_size))) {
            return false;
        }
        return load_network_from_memory(buffer.data(), buffer.size());
    }

    // 导出符合 23,107,844 字节规范的二进制网络文件（用于本地自检验证 load_network）
    [[nodiscard]] bool save_network(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;

        // 为精确对齐 23,107,844 字节：
        // FT 参数 = 1,024 + 23,068,672 = 23,069,696 字节
        // 4 个 LayerStack (含 4 个 FC_HASH 16字节 + 4 * 9,508 字节参数 = 38,048 字节)
        // Header (Version 4B + NetHash 4B + DescLen 4B + FT_HASH 4B = 16B) + DescLen(84B) = 100B
        // 总计: 23,069,696 + 38,048 + 100 = 23,107,844 字节
        const std::string desc(84, 'V');
        const uint32_t version  = kVersion;
        const uint32_t net_hash = kNetHash;
        const uint32_t desc_len = static_cast<uint32_t>(desc.size());
        const uint32_t ft_hash  = kFtHash;
        const uint32_t fc_hash  = kFcHash;

        ofs.write(reinterpret_cast<const char*>(&version),  sizeof(uint32_t));
        ofs.write(reinterpret_cast<const char*>(&net_hash), sizeof(uint32_t));
        ofs.write(reinterpret_cast<const char*>(&desc_len), sizeof(uint32_t));
        ofs.write(desc.data(), static_cast<std::streamsize>(desc.size()));
        ofs.write(reinterpret_cast<const char*>(&ft_hash),  sizeof(uint32_t));

        ofs.write(reinterpret_cast<const char*>(params_->ft_biases.data()),
                  static_cast<std::streamsize>(params_->ft_biases.size() * sizeof(int16_t)));
        ofs.write(reinterpret_cast<const char*>(params_->ft_weights.data()),
                  static_cast<std::streamsize>(params_->ft_weights.size() * sizeof(int8_t)));

        for (size_t b = 0; b < kNumLsBuckets; ++b) {
            const auto& ls = params_->buckets[b];
            ofs.write(reinterpret_cast<const char*>(&fc_hash), sizeof(uint32_t));
            ofs.write(reinterpret_cast<const char*>(ls.fc0_biases.data()),
                      static_cast<std::streamsize>(ls.fc0_biases.size() * sizeof(int32_t)));
            ofs.write(reinterpret_cast<const char*>(ls.fc0_weights.data()),
                      static_cast<std::streamsize>(ls.fc0_weights.size() * sizeof(int8_t)));
            ofs.write(reinterpret_cast<const char*>(ls.fc1_biases.data()),
                      static_cast<std::streamsize>(ls.fc1_biases.size() * sizeof(int32_t)));
            ofs.write(reinterpret_cast<const char*>(ls.fc1_weights.data()),
                      static_cast<std::streamsize>(ls.fc1_weights.size() * sizeof(int8_t)));
            ofs.write(reinterpret_cast<const char*>(&ls.fc2_bias), sizeof(int32_t));
            ofs.write(reinterpret_cast<const char*>(ls.fc2_weights.data()),
                      static_cast<std::streamsize>(ls.fc2_weights.size() * sizeof(int8_t)));
        }

        return ofs.good();
    }

    // ------------------------------------------------------------------------
    // 累加器全量刷新与增量更新 (make_move / undo_move 联动)
    // ------------------------------------------------------------------------

    // 对单个视角 (White 或 Black) 进行刷新；若传入 FinnyTable 则仅对变动棋子做增量差值更新
    void refresh_perspective(const Position& pos, Color perspective, Accumulator& acc, FinnyTable* ft = nullptr) const noexcept {
        const Bitboard king_bb = pos.pieces(perspective, PieceType::King);
        if (king_bb.empty()) return;
        const Square ksq = king_bb.lsb();
        const int    bucket = k32h3_bucket(perspective, ksq, pos.k32h3_state_block(perspective));
        const bool   h_flip = file_of(ksq) < 4U;

        auto& vec = acc[perspective];

        if (ft != nullptr) {
            if (ft->network_id != network_id_) {
                ft->clear();
                ft->network_id = network_id_;
            }
            FinnyEntry& entry = ft->entries[static_cast<size_t>(perspective)][static_cast<size_t>(bucket)];
            if (!entry.valid || entry.h_flip != h_flip) {
                entry.acc = params_->ft_biases;
                entry.piece_bbs.fill(Bitboard(0ULL));
                entry.h_flip = h_flip;
                entry.valid = true;
            }

            const int8_t* rem_rows[32];
            const int8_t* add_rows[32];
            size_t num_rem = 0;
            size_t num_add = 0;

            for (size_t p_idx = 0; p_idx < 12; ++p_idx) {
                const Piece p = static_cast<Piece>(p_idx);
                const Bitboard cur_bb = pos.pieces(p);
                const Bitboard prev_bb = entry.piece_bbs[p_idx];
                if (cur_bb == prev_bb) continue;

                Bitboard removed = prev_bb & ~cur_bb;
                Bitboard added = cur_bb & ~prev_bb;

                while (removed.any()) {
                    const Square sq = removed.pop_lsb();
                    const int feat_idx = k32h3_index(perspective, ksq, bucket, p, sq);
                    rem_rows[num_rem++] = &params_->ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
                }
                while (added.any()) {
                    const Square sq = added.pop_lsb();
                    const int feat_idx = k32h3_index(perspective, ksq, bucket, p, sq);
                    add_rows[num_add++] = &params_->ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
                }
                entry.piece_bbs[p_idx] = cur_bb;
            }

            if (num_rem > 0 || num_add > 0) {
#if defined(__AVX2__)
                // 寄存器分块（每次 64 维 = 4 个 ymm）：一趟直接双写 entry.acc 与目标 vec，彻底省去 2KB 尾拷贝
                for (size_t i = 0; i < kFtHalfDims; i += 64) {
                    __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i]));
                    __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 16]));
                    __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 32]));
                    __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&entry.acc[i + 48]));
                    for (size_t r = 0; r < num_rem; ++r) {
                        const int8_t* w = rem_rows[r] + i;
                        a0 = _mm256_sub_epi16(a0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w))));
                        a1 = _mm256_sub_epi16(a1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w + 16))));
                        a2 = _mm256_sub_epi16(a2, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w + 32))));
                        a3 = _mm256_sub_epi16(a3, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w + 48))));
                    }
                    for (size_t a = 0; a < num_add; ++a) {
                        const int8_t* w = add_rows[a] + i;
                        a0 = _mm256_add_epi16(a0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w))));
                        a1 = _mm256_add_epi16(a1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w + 16))));
                        a2 = _mm256_add_epi16(a2, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w + 32))));
                        a3 = _mm256_add_epi16(a3, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(w + 48))));
                    }
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i]), a0);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 16]), a1);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 32]), a2);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&entry.acc[i + 48]), a3);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i]), a0);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 16]), a1);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 32]), a2);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i + 48]), a3);
                }
#else
                for (size_t r = 0; r < num_rem; ++r) {
                    const int8_t* w_row = rem_rows[r];
                    for (size_t i = 0; i < kFtHalfDims; ++i) {
                        entry.acc[i] = static_cast<int16_t>(entry.acc[i] - static_cast<int16_t>(w_row[i]));
                    }
                }
                for (size_t a = 0; a < num_add; ++a) {
                    const int8_t* w_row = add_rows[a];
                    for (size_t i = 0; i < kFtHalfDims; ++i) {
                        entry.acc[i] = static_cast<int16_t>(entry.acc[i] + static_cast<int16_t>(w_row[i]));
                    }
                }
                vec = entry.acc;
#endif
            } else {
                vec = entry.acc;
            }
        }
        else {
            vec = params_->ft_biases;
            for (Square sq : pos.occupancy()) {
                const Piece p = pos.piece_on(sq);
                const int feat_idx = k32h3_index(perspective, ksq, bucket, p, sq);
                const int8_t* w_row = &params_->ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
#if defined(__AVX2__)
                for (size_t i = 0; i < kFtHalfDims; i += 16) {
                    __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&w_row[i]));
                    __m256i w16 = _mm256_cvtepi8_epi16(w8);
                    __m256i a16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&vec[i]));
                    a16 = _mm256_add_epi16(a16, w16);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&vec[i]), a16);
                }
#else
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    vec[i] = static_cast<int16_t>(vec[i] + static_cast<int16_t>(w_row[i]));
                }
#endif
            }
        }

        if (perspective == Color::White) {
            acc.white_king_sq = ksq;
            acc.white_bucket = bucket;
            acc.computed_white = true;
        }
        else {
            acc.black_king_sq = ksq;
            acc.black_bucket = bucket;
            acc.computed_black = true;
        }
    }

    // 全量刷新双视角累加器
    void refresh_accumulator(const Position& pos, Accumulator& acc, FinnyTable* ft = nullptr) const noexcept {
        refresh_perspective(pos, Color::White, acc, ft);
        refresh_perspective(pos, Color::Black, acc, ft);
    }

    // 在 make_move 后对 Accumulator 进行快速增量更新：
    // - 若某方王发生移动，则仅对该方视角执行 O(N) 全量刷新；
    // - 否则仅对变动的棋子权重从 int8_t 符号扩展并加减至 int16_t[512] 累加器。
    void update_on_make_move(
        const Position& pos_after_move,
        const DirtyFeatures& df,
        Accumulator& acc) const noexcept
    {
        // White 视角更新
        const bool w_phase_changed = !acc.computed_white ||
            pos_after_move.k32h3_state_block(Color::White) != (acc.white_bucket / kNumKingBuckets);
        if (w_phase_changed || df.white_king_moved) {
            refresh_perspective(pos_after_move, Color::White, acc);
        }
        else {
            apply_delta_perspective(Color::White, acc.white_king_sq, acc.white_bucket, df, acc.white, false);
        }

        // Black 视角更新
        const bool b_phase_changed = !acc.computed_black ||
            pos_after_move.k32h3_state_block(Color::Black) != (acc.black_bucket / kNumKingBuckets);
        if (b_phase_changed || df.black_king_moved) {
            refresh_perspective(pos_after_move, Color::Black, acc);
        }
        else {
            apply_delta_perspective(Color::Black, acc.black_king_sq, acc.black_bucket, df, acc.black, false);
        }
    }

    // 零拷贝全链路直写：直接以父节点累加器计算差分并直接写入子节点，彻底消除 2KB 冗余 memcpy
    void update_on_make_move(
        const Position& pos_after_move,
        const DirtyFeatures& df,
        const Accumulator& parent,
        Accumulator& child,
        FinnyTable* ft = nullptr) const noexcept
    {
        const bool w_phase_changed = !parent.computed_white ||
            pos_after_move.k32h3_state_block(Color::White) != (parent.white_bucket / kNumKingBuckets);
        if (w_phase_changed || df.white_king_moved) {
            refresh_perspective(pos_after_move, Color::White, child, ft);
        }
        else {
            child.white_king_sq = parent.white_king_sq;
            child.white_bucket = parent.white_bucket;
            child.computed_white = true;
            apply_delta_perspective(Color::White, parent.white_king_sq, parent.white_bucket, df, parent.white, child.white);
        }

        const bool b_phase_changed = !parent.computed_black ||
            pos_after_move.k32h3_state_block(Color::Black) != (parent.black_bucket / kNumKingBuckets);
        if (b_phase_changed || df.black_king_moved) {
            refresh_perspective(pos_after_move, Color::Black, child, ft);
        }
        else {
            child.black_king_sq = parent.black_king_sq;
            child.black_bucket = parent.black_bucket;
            child.computed_black = true;
            apply_delta_perspective(Color::Black, parent.black_king_sq, parent.black_bucket, df, parent.black, child.black);
        }
    }

    // 在 undo_move 后对 Accumulator 进行快速逆向回滚（或直接恢复栈顶 Accumulator）
    void update_on_undo_move(
        const Position& pos_after_undo,
        const DirtyFeatures& df,
        Accumulator& acc) const noexcept
    {
        const bool w_phase_changed = !acc.computed_white ||
            pos_after_undo.k32h3_state_block(Color::White) != (acc.white_bucket / kNumKingBuckets);
        if (w_phase_changed || df.white_king_moved) {
            refresh_perspective(pos_after_undo, Color::White, acc);
        }
        else {
            apply_delta_perspective(Color::White, acc.white_king_sq, acc.white_bucket, df, acc.white, true);
        }

        const bool b_phase_changed = !acc.computed_black ||
            pos_after_undo.k32h3_state_block(Color::Black) != (acc.black_bucket / kNumKingBuckets);
        if (b_phase_changed || df.black_king_moved) {
            refresh_perspective(pos_after_undo, Color::Black, acc);
        }
        else {
            apply_delta_perspective(Color::Black, acc.black_king_sq, acc.black_bucket, df, acc.black, true);
        }
    }

    // 便捷联动封装：一次完成 Position::make_move + Accumulator 增量更新
    void make_move_with_nnue(Position& pos, Move m, StateInfo& st, Accumulator& acc) const {
        const Color us    = pos.side_to_move();
        const Piece moved = pos.piece_on(m.from_sq());
        pos.make_move(m, st);
        const DirtyFeatures df = extract_dirty_features(us, moved, m, st);
        update_on_make_move(pos, df, acc);
    }

    // 便捷联动封装：一次完成 Position::undo_move + Accumulator 逆向回滚
    void undo_move_with_nnue(Position& pos, Move m, const StateInfo& st, Accumulator& acc) const noexcept {
        const Color us = ~pos.side_to_move();
        const Piece moved_before = m.is_promotion()
            ? make_piece(us, PieceType::Pawn)
            : pos.piece_on(m.to_sq());
        const DirtyFeatures df = extract_dirty_features(us, moved_before, m, st);
        pos.undo_move(m, st);
        update_on_undo_move(pos, df, acc);
    }

    // ------------------------------------------------------------------------
    // 前向推理接口 evaluate(pos, acc)
    // ------------------------------------------------------------------------
    [[nodiscard]] int evaluate(const Position& pos, Accumulator& acc) const noexcept {
        if (!acc.computed_white) refresh_perspective(pos, Color::White, acc);
        if (!acc.computed_black) refresh_perspective(pos, Color::Black, acc);

        const Color us   = pos.side_to_move();
        const Color them = ~us;

        const auto& us_acc   = acc[us];
        const auto& them_acc = acc[them];

        // 1. 特征变换器成对乘法与激活 (Pairwise Clipped-ReLU):
        // 每个视角截断到 [0, 255]，前半区(256维)与后半区(256维)相乘并右移 9 位：
        // out[i] = (clamp(acc[i], 0, 255) * clamp(acc[i + 256], 0, 255)) >> 9 (范围 [0, 127])
        // Us 与 Them 拼接得到 512 维输入 ft_out
        alignas(64) std::array<uint8_t, kFc0InDims> ft_out;
#if defined(__AVX2__)
        struct NnzEntry {
            alignas(16) uint16_t indices[8];
        };
        static constexpr auto kNnzTable = []() consteval {
            std::array<NnzEntry, 256> tbl{};
            for (size_t m = 0; m < 256; ++m) {
                size_t cnt = 0;
                for (uint16_t b = 0; b < 8; ++b) {
                    if (m & (1ULL << b)) tbl[m].indices[cnt++] = b;
                }
            }
            return tbl;
        }();

        const __m256i zero   = _mm256_setzero_si256();
        const __m256i max255 = _mm256_set1_epi16(255);
        uint16_t nnz[kFc0InDims / 4 + 16];
        size_t nnz_cnt = 0;

        // 线性单流遍历 Us 与 Them 累加器（提升 L1 硬件预取命中率）；
        // 省略 32 次 _mm256_permute4x64_epi64，由 pack_fc0_weights() 预重排权重列块匹配自然 lane 顺序（逐比特数学等价）
        for (size_t i = 0; i < kFtPairwiseOut; i += 32) {
            const __m256i u0_lo = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&us_acc[i])), zero), max255);
            const __m256i u1_lo = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&us_acc[i + kFtPairwiseOut])), zero), max255);
            const __m256i u0_hi = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&us_acc[i + 16])), zero), max255);
            const __m256i u1_hi = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&us_acc[i + kFtPairwiseOut + 16])), zero), max255);
            const __m256i prod_u_lo = _mm256_srli_epi16(_mm256_mullo_epi16(u0_lo, u1_lo), 9);
            const __m256i prod_u_hi = _mm256_srli_epi16(_mm256_mullo_epi16(u0_hi, u1_hi), 9);
            const __m256i pack_u = _mm256_packus_epi16(prod_u_lo, prod_u_hi);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&ft_out[i]), pack_u);

            const uint32_t mask_u = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pack_u, zero)))) & 0xFFU;
            const __m128i base_u = _mm_set1_epi16(static_cast<int16_t>(i >> 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&nnz[nnz_cnt]),
                             _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(kNnzTable[mask_u].indices)), base_u));
            nnz_cnt += static_cast<size_t>(std::popcount(mask_u));
        }

        for (size_t i = 0; i < kFtPairwiseOut; i += 32) {
            const __m256i t0_lo = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&them_acc[i])), zero), max255);
            const __m256i t1_lo = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&them_acc[i + kFtPairwiseOut])), zero), max255);
            const __m256i t0_hi = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&them_acc[i + 16])), zero), max255);
            const __m256i t1_hi = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(&them_acc[i + kFtPairwiseOut + 16])), zero), max255);
            const __m256i prod_t_lo = _mm256_srli_epi16(_mm256_mullo_epi16(t0_lo, t1_lo), 9);
            const __m256i prod_t_hi = _mm256_srli_epi16(_mm256_mullo_epi16(t0_hi, t1_hi), 9);
            const __m256i pack_t = _mm256_packus_epi16(prod_t_lo, prod_t_hi);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&ft_out[i + kFtPairwiseOut]), pack_t);

            const uint32_t mask_t = static_cast<uint32_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pack_t, zero)))) & 0xFFU;
            const __m128i base_t = _mm_set1_epi16(static_cast<int16_t>((i + kFtPairwiseOut) >> 2));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&nnz[nnz_cnt]),
                             _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(kNnzTable[mask_t].indices)), base_t));
            nnz_cnt += static_cast<size_t>(std::popcount(mask_t));
        }
#else
        for (size_t i = 0; i < kFtPairwiseOut; ++i) {
            const int32_t u0 = std::clamp<int32_t>(us_acc[i],                  0, 255);
            const int32_t u1 = std::clamp<int32_t>(us_acc[i + kFtPairwiseOut], 0, 255);
            ft_out[i] = static_cast<uint8_t>((u0 * u1) >> 9);

            const int32_t t0 = std::clamp<int32_t>(them_acc[i],                  0, 255);
            const int32_t t1 = std::clamp<int32_t>(them_acc[i + kFtPairwiseOut], 0, 255);
            ft_out[i + kFtPairwiseOut] = static_cast<uint8_t>((t0 * t1) >> 9);
        }
#endif

        // 2. 根据总棋子数动态选择 LayerStack 分桶: bucket = std::clamp((piece_count - 1) / 8, 0, 3)
        const int piece_count = pos.occupancy().popcount();
        const int bucket_idx  = select_layer_stack_bucket(piece_count);
        const auto& ls        = params_->buckets[static_cast<size_t>(bucket_idx)];

        // 3. fc_0 (1024 -> 16): 稀疏非零块 2x 展开 + 4 路独立累加器 AVX2 矩阵乘法（数学 100% 逐比特等价）
#if defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc0_a = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ls.fc0_biases[0]));
        __m256i acc1_a = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ls.fc0_biases[8]));
        __m256i acc0_b = zero;
        __m256i acc1_b = zero;
        const uint32_t* ft_out_32 = reinterpret_cast<const uint32_t*>(ft_out.data());
        const int8_t* fc0_wt_base = ls.fc0_weights_t.data();

        size_t k = 0;
        for (; k + 1 < nnz_cnt; k += 2) {
            const size_t c0 = nnz[k];
            const size_t c1 = nnz[k + 1];
            const __m256i in0 = _mm256_set1_epi32(static_cast<int32_t>(ft_out_32[c0]));
            const __m256i in1 = _mm256_set1_epi32(static_cast<int32_t>(ft_out_32[c1]));
            const int8_t* wp0 = fc0_wt_base + (c0 << 6U);
            const int8_t* wp1 = fc0_wt_base + (c1 << 6U);
            const __m256i w00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp0));
            const __m256i w01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp0 + 32));
            const __m256i w10 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp1));
            const __m256i w11 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wp1 + 32));
            acc0_a = _mm256_add_epi32(acc0_a, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, w00), ones));
            acc1_a = _mm256_add_epi32(acc1_a, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, w01), ones));
            acc0_b = _mm256_add_epi32(acc0_b, _mm256_madd_epi16(_mm256_maddubs_epi16(in1, w10), ones));
            acc1_b = _mm256_add_epi32(acc1_b, _mm256_madd_epi16(_mm256_maddubs_epi16(in1, w11), ones));
        }
        if (k < nnz_cnt) {
            const size_t c0 = nnz[k];
            const __m256i in0 = _mm256_set1_epi32(static_cast<int32_t>(ft_out_32[c0]));
            const int8_t* wp0 = fc0_wt_base + (c0 << 6U);
            acc0_a = _mm256_add_epi32(acc0_a, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp0))), ones));
            acc1_a = _mm256_add_epi32(acc1_a, _mm256_madd_epi16(_mm256_maddubs_epi16(in0, _mm256_load_si256(reinterpret_cast<const __m256i*>(wp0 + 32))), ones));
        }

        const __m256i acc0 = _mm256_srai_epi32(_mm256_add_epi32(acc0_a, acc0_b), kFc0WeightShift);
        const __m256i acc1 = _mm256_srai_epi32(_mm256_add_epi32(acc1_a, acc1_b), kFc0WeightShift);

        // 直接寄存器提取 l1_skip = fc0_out[14] - fc0_out[15]，零栈回读
        const int32_t l1_skip = _mm256_extract_epi32(acc1, 6) - _mm256_extract_epi32(acc1, 7);

        const __m256i max127   = _mm256_set1_epi16(127);
        const __m256i max128   = _mm256_set1_epi16(128);
        const __m256i min_n128 = _mm256_set1_epi16(-128);

        // 双激活拼接 l1x_: [ clamp((fc0_out^2) >> 7, 0, 127), clamp(fc0_out, 0, 127) ]
        // 严格对标 layer_stacks.py：先平方（保留负分支）再截断至 127；将输入对称限幅到 [-128, 128] 杜绝 int16 平方溢出
        const __m256i fc0_16   = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc0, acc1), 0b11011000);
        const __m256i fc0_clip = _mm256_min_epi16(_mm256_max_epi16(fc0_16, zero), max127);
        const __m256i fc0_sym  = _mm256_min_epi16(_mm256_max_epi16(fc0_16, min_n128), max128);
        const __m256i fc0_sqr  = _mm256_min_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(fc0_sym, fc0_sym), 7), max127);
        const __m256i fc0_act_vec = _mm256_permute4x64_epi64(_mm256_packus_epi16(fc0_sqr, fc0_clip), 0b11011000);

        // 4. fc_1 (32 -> 32): 全寄存器直连拼装（彻底消除 16B store -> 32B load 转发停顿），对齐加载
        auto compute_fc1_4 = [&](size_t o) noexcept -> __m128i {
            const int8_t* w_ptr = &ls.fc1_weights[o * kFc1InDims];
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(fc0_act_vec, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr))), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(fc0_act_vec, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 32))), ones);
            const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(fc0_act_vec, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 64))), ones);
            const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(fc0_act_vec, _mm256_load_si256(reinterpret_cast<const __m256i*>(w_ptr + 96))), ones);

            const __m256i h01   = _mm256_hadd_epi32(p0, p1);
            const __m256i h23   = _mm256_hadd_epi32(p2, p3);
            const __m256i h0123 = _mm256_hadd_epi32(h01, h23);

            __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            sum4 = _mm_add_epi32(sum4, _mm_load_si128(reinterpret_cast<const __m128i*>(&ls.fc1_biases[o])));
            return _mm_srai_epi32(sum4, kFc1WeightShift);
        };

        const __m256i f1_0 = _mm256_set_m128i(compute_fc1_4(4),  compute_fc1_4(0));
        const __m256i f1_1 = _mm256_set_m128i(compute_fc1_4(12), compute_fc1_4(8));
        const __m256i f1_2 = _mm256_set_m128i(compute_fc1_4(20), compute_fc1_4(16));
        const __m256i f1_3 = _mm256_set_m128i(compute_fc1_4(28), compute_fc1_4(24));

        const __m256i f1_16_lo = _mm256_permute4x64_epi64(_mm256_packs_epi32(f1_0, f1_1), 0b11011000);
        const __m256i f1_16_hi = _mm256_permute4x64_epi64(_mm256_packs_epi32(f1_2, f1_3), 0b11011000);

        const __m256i f1_clip_lo = _mm256_min_epi16(_mm256_max_epi16(f1_16_lo, zero), max127);
        const __m256i f1_clip_hi = _mm256_min_epi16(_mm256_max_epi16(f1_16_hi, zero), max127);

        const __m256i f1_sym_lo = _mm256_min_epi16(_mm256_max_epi16(f1_16_lo, min_n128), max128);
        const __m256i f1_sym_hi = _mm256_min_epi16(_mm256_max_epi16(f1_16_hi, min_n128), max128);
        const __m256i f1_sqr_lo = _mm256_min_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(f1_sym_lo, f1_sym_lo), 7), max127);
        const __m256i f1_sqr_hi = _mm256_min_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(f1_sym_hi, f1_sym_hi), 7), max127);

        const __m256i fc1_sqr_vec  = _mm256_permute4x64_epi64(_mm256_packus_epi16(f1_sqr_lo, f1_sqr_hi), 0b11011000);
        const __m256i fc1_clip_vec = _mm256_permute4x64_epi64(_mm256_packus_epi16(f1_clip_lo, f1_clip_hi), 0b11011000);

        // 5. fc_2 (96 -> 1): 三段 32 字节对齐 AVX2 点积求和
        const __m256i fw0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ls.fc2_weights[0]));
        const __m256i fw1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ls.fc2_weights[32]));
        const __m256i fw2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&ls.fc2_weights[64]));

        __m256i fc2_acc = _mm256_madd_epi16(_mm256_maddubs_epi16(fc0_act_vec, fw0), ones);
        fc2_acc = _mm256_add_epi32(fc2_acc, _mm256_madd_epi16(_mm256_maddubs_epi16(fc1_sqr_vec, fw1), ones));
        fc2_acc = _mm256_add_epi32(fc2_acc, _mm256_madd_epi16(_mm256_maddubs_epi16(fc1_clip_vec, fw2), ones));

        __m128i fc2_128 = _mm_add_epi32(_mm256_castsi256_si128(fc2_acc), _mm256_extracti128_si256(fc2_acc, 1));
        fc2_128 = _mm_add_epi32(fc2_128, _mm_shuffle_epi32(fc2_128, _MM_SHUFFLE(1, 0, 3, 2)));
        fc2_128 = _mm_add_epi32(fc2_128, _mm_shuffle_epi32(fc2_128, _MM_SHUFFLE(2, 3, 0, 1)));
        const int32_t fc2_sum = ls.fc2_bias + _mm_cvtsi128_si32(fc2_128);
#else
        alignas(64) std::array<int32_t, kFc0OutDims> fc0_raw{};
        for (size_t o = 0; o < kFc0OutDims; ++o) {
            int32_t sum = ls.fc0_biases[o];
            const int8_t* w_row = &ls.fc0_weights[o * kFc0InDims];
            for (size_t i = 0; i < kFc0InDims; ++i) {
                sum += static_cast<int32_t>(ft_out[i]) * static_cast<int32_t>(w_row[i]);
            }
            fc0_raw[o] = sum >> kFc0WeightShift;
        }
        const int32_t l1_skip = fc0_raw[14] - fc0_raw[15];

        // 双激活拼接 l1x_: [ clamp((fc0_out^2) >> 7, 0, 127), clamp(fc0_out, 0, 127) ] 得到 32 维输入 fc0_act
        alignas(64) std::array<uint8_t, kFc1InDims> fc0_act{};
        for (size_t i = 0; i < kFc0OutDims; ++i) {
            const int32_t sym = std::clamp<int32_t>(fc0_raw[i], -128, 128);
            const int32_t clipped = std::clamp<int32_t>(fc0_raw[i], 0, 127);
            fc0_act[i] = static_cast<uint8_t>(std::min<int32_t>(127, (sym * sym) >> 7)); // Sqr (保留负分支)
            fc0_act[i + kFc0OutDims] = static_cast<uint8_t>(clipped);                     // CReLU
        }

        // 4. fc_1 (32 -> 32): int8_t 权重 + int32_t 偏置，输出 >> 6 (因权重缩放为 64)
        alignas(64) std::array<int32_t, kFc1OutDims> fc1_raw{};
        for (size_t o = 0; o < kFc1OutDims; ++o) {
            int32_t sum = ls.fc1_biases[o];
            const int8_t* w_row = &ls.fc1_weights[o * kFc1InDims];
            for (size_t i = 0; i < kFc1InDims; ++i) {
                sum += static_cast<int32_t>(fc0_act[i]) * static_cast<int32_t>(w_row[i]);
            }
            fc1_raw[o] = sum >> kFc1WeightShift;
        }

        // 严格对标 layer_stacks.py: l3_input = torch.cat([l1x_, l2x_], dim=1)
        alignas(64) std::array<uint8_t, kFc2InDims> fc2_in{};
        for (size_t i = 0; i < kFc1InDims; ++i) {
            fc2_in[i] = fc0_act[i];
        }
        for (size_t i = 0; i < kFc1OutDims; ++i) {
            const int32_t sym = std::clamp<int32_t>(fc1_raw[i], -128, 128);
            const int32_t clipped = std::clamp<int32_t>(fc1_raw[i], 0, 127);
            fc2_in[32 + i] = static_cast<uint8_t>(std::min<int32_t>(127, (sym * sym) >> 7));
            fc2_in[32 + kFc1OutDims + i] = static_cast<uint8_t>(clipped);
        }

        // 5. fc_2 (96 -> 1): int8_t 权重 + int32_t 偏置
        int32_t fc2_sum = ls.fc2_bias;
        for (size_t i = 0; i < kFc2InDims; ++i) {
            fc2_sum += static_cast<int32_t>(fc2_in[i]) * static_cast<int32_t>(ls.fc2_weights[i]);
        }
#endif

        // 合成对齐尺度 (16384): combined = fc2_sum + (l1_skip << 7)
        // 最终 centipawn 评分: cp = static_cast<int>((static_cast<int64_t>(combined) * 600) / 16384)
        const int32_t combined = fc2_sum + (l1_skip << kSkipScaleShift);
        int cp = static_cast<int>((static_cast<int64_t>(combined) * kNnue2ScoreInt) / kOutputScale);

        // 1. 全局残局缩放因子体系 (Endgame Scale Factor System - 对标 Stockfish)
        const int scale = calculate_endgame_scale_factor(pos);
        if (scale < 64) {
            cp = (cp * scale) / 64;
        }

        // 50 步连续平滑衰减已移至 search.hpp 中提取 raw_eval 之后执行，避免污染 TT 静态评估缓存
        return cp;
    }

    [[nodiscard]] const NetworkParameters& parameters() const noexcept { return *params_; }

public:
    [[nodiscard]] bool is_network_loaded() const noexcept { return network_loaded_; }

private:
    std::unique_ptr<NetworkParameters> params_;
    bool                               network_loaded_ = false;
    uint64_t                           network_id_ = 1ULL;

    void pack_fc0_weights() noexcept {
        // AVX2 下按 _mm256_packus_epi16 自然 lane 顺序 [0,1,4,5,2,3,6,7] 预重排 4 字节列块，消除推理期 32 次 vpermq
        constexpr size_t kPackusOrder[8] = { 0, 1, 4, 5, 2, 3, 6, 7 };
        for (size_t b = 0; b < kNumLsBuckets; ++b) {
            auto& ls = params_->buckets[b];
            for (size_t c = 0; c < kFc0InDims / 4; ++c) {
#if defined(__AVX2__)
                const size_t src_c = (c & ~size_t(7)) | kPackusOrder[c & 7U];
#else
                const size_t src_c = c;
#endif
                for (size_t o = 0; o < kFc0OutDims; ++o) {
                    const size_t dst_base = c * 64U + o * 4U;
                    const size_t src_base = o * kFc0InDims + src_c * 4U;
                    for (size_t j = 0; j < 4; ++j) {
                        ls.fc0_weights_t[dst_base + j] = ls.fc0_weights[src_base + j];
                    }
                }
            }
        }
    }

    public:
        // 零拷贝单趟向量化融合核：直接从 src 读取基准，一步完成 sub(removed) 与 add(added) 并直接写入 dst
        void apply_delta_perspective(
        Color perspective,
        Square ksq,
        int bucket,
        const DirtyFeatures& df,
        const std::array<int16_t, kFtHalfDims>& src,
        std::array<int16_t, kFtHalfDims>& dst) const noexcept
    {
        // 覆盖 99% 局面的常规走子与吃子（1 删 1 增）：8x YMM (128维/轮) 对齐单趟融合流水线
        if (df.num_removed == 1 && df.num_added == 1) {
            const int feat_rem0 = k32h3_index(perspective, ksq, bucket, df.removed[0].piece, df.removed[0].sq);
            const int8_t* w_rem0 = &params_->ft_weights[static_cast<size_t>(feat_rem0) * kFtHalfDims];
            const int feat_add0 = k32h3_index(perspective, ksq, bucket, df.added[0].piece, df.added[0].sq);
            const int8_t* w_add0 = &params_->ft_weights[static_cast<size_t>(feat_add0) * kFtHalfDims];

#if defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 128) {
                for (size_t u = 0; u < 128; u += 64) {
                    const size_t idx = i + u;
                    __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[idx]));
                    __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[idx + 16]));
                    __m256i s2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[idx + 32]));
                    __m256i s3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[idx + 48]));
                    __m256i wr0 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[idx])));
                    __m256i wr1 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[idx + 16])));
                    __m256i wr2 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[idx + 32])));
                    __m256i wr3 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[idx + 48])));
                    __m256i wa0 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[idx])));
                    __m256i wa1 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[idx + 16])));
                    __m256i wa2 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[idx + 32])));
                    __m256i wa3 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[idx + 48])));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[idx]),      _mm256_add_epi16(_mm256_sub_epi16(s0, wr0), wa0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[idx + 16]), _mm256_add_epi16(_mm256_sub_epi16(s1, wr1), wa1));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[idx + 32]), _mm256_add_epi16(_mm256_sub_epi16(s2, wr2), wa2));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[idx + 48]), _mm256_add_epi16(_mm256_sub_epi16(s3, wr3), wa3));
                }
            }
#else
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                dst[i] = static_cast<int16_t>(src[i] - static_cast<int16_t>(w_rem0[i]) + static_cast<int16_t>(w_add0[i]));
            }
#endif
            return;
        }

        // 覆盖全部常规吃子、升变吃子与吃过路兵（2 删 1 增）：单趟对齐 AVX2 融合流水线
        if (df.num_removed == 2 && df.num_added == 1) {
            const int feat_rem0 = k32h3_index(perspective, ksq, bucket, df.removed[0].piece, df.removed[0].sq);
            const int8_t* w_rem0 = &params_->ft_weights[static_cast<size_t>(feat_rem0) * kFtHalfDims];
            const int feat_rem1 = k32h3_index(perspective, ksq, bucket, df.removed[1].piece, df.removed[1].sq);
            const int8_t* w_rem1 = &params_->ft_weights[static_cast<size_t>(feat_rem1) * kFtHalfDims];
            const int feat_add0 = k32h3_index(perspective, ksq, bucket, df.added[0].piece, df.added[0].sq);
            const int8_t* w_add0 = &params_->ft_weights[static_cast<size_t>(feat_add0) * kFtHalfDims];

#if defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 64) {
                __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i]));
                __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 16]));
                __m256i s2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 32]));
                __m256i s3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 48]));
                __m256i r00 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[i])));
                __m256i r01 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[i + 16])));
                __m256i r02 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[i + 32])));
                __m256i r03 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[i + 48])));
                __m256i r10 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem1[i])));
                __m256i r11 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem1[i + 16])));
                __m256i r12 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem1[i + 32])));
                __m256i r13 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem1[i + 48])));
                __m256i a00 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[i])));
                __m256i a01 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[i + 16])));
                __m256i a02 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[i + 32])));
                __m256i a03 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[i + 48])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]),      _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s0, r00), r10), a00));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s1, r01), r11), a01));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 32]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s2, r02), r12), a02));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 48]), _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(s3, r03), r13), a03));
            }
#else
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                dst[i] = static_cast<int16_t>(
                    src[i] - static_cast<int16_t>(w_rem0[i]) - static_cast<int16_t>(w_rem1[i]) + static_cast<int16_t>(w_add0[i]));
            }
#endif
            return;
        }

        // 王车易位（2 删 2 增）：单趟融合直写（从 5 趟 2KB 读写降至 1 趟）
        if (df.num_removed == 2 && df.num_added == 2) {
            const int8_t* w_rem0 = &params_->ft_weights[static_cast<size_t>(k32h3_index(perspective, ksq, bucket, df.removed[0].piece, df.removed[0].sq)) * kFtHalfDims];
            const int8_t* w_rem1 = &params_->ft_weights[static_cast<size_t>(k32h3_index(perspective, ksq, bucket, df.removed[1].piece, df.removed[1].sq)) * kFtHalfDims];
            const int8_t* w_add0 = &params_->ft_weights[static_cast<size_t>(k32h3_index(perspective, ksq, bucket, df.added[0].piece, df.added[0].sq)) * kFtHalfDims];
            const int8_t* w_add1 = &params_->ft_weights[static_cast<size_t>(k32h3_index(perspective, ksq, bucket, df.added[1].piece, df.added[1].sq)) * kFtHalfDims];
#if defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 32) {
                __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i]));
                __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&src[i + 16]));
                s0 = _mm256_sub_epi16(s0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[i]))));
                s1 = _mm256_sub_epi16(s1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem0[i + 16]))));
                s0 = _mm256_sub_epi16(s0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem1[i]))));
                s1 = _mm256_sub_epi16(s1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_rem1[i + 16]))));
                s0 = _mm256_add_epi16(s0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[i]))));
                s1 = _mm256_add_epi16(s1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add0[i + 16]))));
                s0 = _mm256_add_epi16(s0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add1[i]))));
                s1 = _mm256_add_epi16(s1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_add1[i + 16]))));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]),      s0);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i + 16]), s1);
            }
#else
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                dst[i] = static_cast<int16_t>(
                    src[i] - static_cast<int16_t>(w_rem0[i]) - static_cast<int16_t>(w_rem1[i])
                           + static_cast<int16_t>(w_add0[i]) + static_cast<int16_t>(w_add1[i]));
            }
#endif
            return;
        }

        // 通用兜底（空步 0 删 0 增等）：仅在确需拷贝时执行
        dst = src;
        for (size_t r = 0; r < df.num_removed; ++r) {
            const int feat_idx = k32h3_index(perspective, ksq, bucket, df.removed[r].piece, df.removed[r].sq);
            const int8_t* w_row = &params_->ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
#if defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 16) {
                __m256i d = _mm256_load_si256(reinterpret_cast<const __m256i*>(&dst[i]));
                __m256i w16 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_row[i])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]), _mm256_sub_epi16(d, w16));
            }
#else
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                dst[i] = static_cast<int16_t>(dst[i] - static_cast<int16_t>(w_row[i]));
            }
#endif
        }
        for (size_t a = 0; a < df.num_added; ++a) {
            const int feat_idx = k32h3_index(perspective, ksq, bucket, df.added[a].piece, df.added[a].sq);
            const int8_t* w_row = &params_->ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
#if defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 16) {
                __m256i d = _mm256_load_si256(reinterpret_cast<const __m256i*>(&dst[i]));
                __m256i w16 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(&w_row[i])));
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dst[i]), _mm256_add_epi16(d, w16));
            }
#else
            for (size_t i = 0; i < kFtHalfDims; ++i) {
                dst[i] = static_cast<int16_t>(dst[i] + static_cast<int16_t>(w_row[i]));
            }
#endif
        }
    }

    void apply_delta_perspective(
        Color perspective,
        Square ksq,
        int bucket,
        const DirtyFeatures& df,
        std::array<int16_t, kFtHalfDims>& acc_vec,
        bool reverse) const noexcept
    {
        // 正向 make_move: 减去 removed，加上 added
        // 逆向 undo_move: 加上 removed，减去 added
        for (size_t r = 0; r < df.num_removed; ++r) {
            const int feat_idx = k32h3_index(perspective, ksq, bucket, df.removed[r].piece, df.removed[r].sq);
            const int8_t* w_row = &params_->ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
#if defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 16) {
                __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&w_row[i]));
                __m256i w16 = _mm256_cvtepi8_epi16(w8);
                __m256i a16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc_vec[i]));
                a16 = (!reverse) ? _mm256_sub_epi16(a16, w16) : _mm256_add_epi16(a16, w16);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&acc_vec[i]), a16);
            }
#else
            if (!reverse) {
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    acc_vec[i] = static_cast<int16_t>(acc_vec[i] - static_cast<int16_t>(w_row[i]));
                }
            }
            else {
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    acc_vec[i] = static_cast<int16_t>(acc_vec[i] + static_cast<int16_t>(w_row[i]));
                }
            }
#endif
        }

        for (size_t a = 0; a < df.num_added; ++a) {
            const int feat_idx = k32h3_index(perspective, ksq, bucket, df.added[a].piece, df.added[a].sq);
            const int8_t* w_row = &params_->ft_weights[static_cast<size_t>(feat_idx) * kFtHalfDims];
#if defined(__AVX2__)
            for (size_t i = 0; i < kFtHalfDims; i += 16) {
                __m128i w8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&w_row[i]));
                __m256i w16 = _mm256_cvtepi8_epi16(w8);
                __m256i a16 = _mm256_load_si256(reinterpret_cast<const __m256i*>(&acc_vec[i]));
                a16 = (!reverse) ? _mm256_add_epi16(a16, w16) : _mm256_sub_epi16(a16, w16);
                _mm256_store_si256(reinterpret_cast<__m256i*>(&acc_vec[i]), a16);
            }
#else
            if (!reverse) {
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    acc_vec[i] = static_cast<int16_t>(acc_vec[i] + static_cast<int16_t>(w_row[i]));
                }
            }
            else {
                for (size_t i = 0; i < kFtHalfDims; ++i) {
                    acc_vec[i] = static_cast<int16_t>(acc_vec[i] - static_cast<int16_t>(w_row[i]));
                }
            }
#endif
        }
    }
};

} // namespace valkyrie::nnue

// ============================================================================
// 5. 阶段三 NNUE 自检与测试入口 (当定义 VALKYRIE_STAGE3_MAIN 时编译为独立可执行文件)
//    g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Werror -x c++ -DVALKYRIE_STAGE3_MAIN nnue.hpp -o nnue_test
// ============================================================================
#ifdef VALKYRIE_STAGE3_MAIN
int main(int argc, char* argv[]) {
    using namespace valkyrie;

    static_assert((nnue::kFeatureHash ^ (1024U * 2U)) == nnue::kFtHash, "FT_HASH mismatch");
    static_assert((nnue::kFtHash ^ nnue::kFcHash) == nnue::kNetHash,   "NET_HASH mismatch");

    std::cout << "=== Valkyrie C++20 Engine (nnue.hpp) - Stage 3 HalfKAv2 1024x2 NNUE Self-Test ===\n";
    std::cout << "VERSION      : 0x" << std::hex << nnue::kVersion     << "\n";
    std::cout << "FEATURE_HASH : 0x" << std::hex << nnue::kFeatureHash << "\n";
    std::cout << "FT_HASH      : 0x" << std::hex << nnue::kFtHash      << "\n";
    std::cout << "FC_HASH      : 0x" << std::hex << nnue::kFcHash      << "\n";
    std::cout << "NET_HASH     : 0x" << std::hex << nnue::kNetHash     << std::dec << "\n";
    std::cout << "Target Bytes : " << nnue::kExpectedFileSize << " bytes (45,056 x 1024 int8 FT)\n";

    nnue::Evaluator evaluator;

    // 若命令行传入了正式 .nnue 网络路径则直接加载；否则生成临时 23,107,844 字节网络文件并测试完整二进制加载流程
    const std::string net_path = (argc > 1) ? argv[1] : "/tmp/valkyrie_test_net.nnue";
    if (argc <= 1) {
        const bool saved = evaluator.save_network(net_path);
        assert(saved);
    }

    const bool loaded = evaluator.load_network(net_path);
    std::cout << "load_network(\"" << net_path << "\") : " << (loaded ? "SUCCESS" : "FAILED") << "\n";
    assert(loaded);

    Position pos;
    const bool fen_ok = pos.set_from_fen(Position::kStartFEN);
    assert(fen_ok);

    nnue::Accumulator acc{};
    evaluator.refresh_accumulator(pos, acc);

    const int start_cp = evaluator.evaluate(pos, acc);
    std::cout << "Startpos Static Eval : " << start_cp << " cp (LayerStack Bucket = "
              << nnue::select_layer_stack_bucket(pos.occupancy().popcount()) << ")\n";

    // 验证增量更新 make_move_with_nnue / undo_move_with_nnue 与全量刷新 refresh_accumulator 100% 一致
    StateInfo st1{}, st2{};
    const Move m1(Square::e2, Square::e4, MoveFlag::DoublePawnPush);
    const Move m2(Square::e7, Square::e5, MoveFlag::DoublePawnPush);

    evaluator.make_move_with_nnue(pos, m1, st1, acc);
    evaluator.make_move_with_nnue(pos, m2, st2, acc);

    nnue::Accumulator scratch_acc{};
    evaluator.refresh_accumulator(pos, scratch_acc);
    assert(acc.white == scratch_acc.white);
    assert(acc.black == scratch_acc.black);
    std::cout << "After 1. e4 e5 Eval  : " << evaluator.evaluate(pos, acc)
              << " cp (Incremental == Scratch Acc: VERIFIED)\n";

    evaluator.undo_move_with_nnue(pos, m2, st2, acc);
    evaluator.undo_move_with_nnue(pos, m1, st1, acc);
    assert(evaluator.evaluate(pos, acc) == start_cp);
    std::cout << "After Undo Eval      : " << evaluator.evaluate(pos, acc) << " cp (Restored 100%)\n";

    return 0;
}
#endif