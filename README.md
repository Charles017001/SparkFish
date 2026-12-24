<div align="center">
  <img src="./assets/Logo.png" alt="SparkFish Logo" width="160" style="border-radius: 20%;">
  <h1>SparkFish 4.1 Alpha</h1>
  <p>A strong C++20 UCI chess engine</p>
  <p>Supported: Android / Windows / macOS / Linux</p>
  <div align="center">

SparkFish is a C++20 chess engine built from scratch, using Alpha-Beta search and a Bullet 1.0 NNUE (`(768×16hm + 23,296 Threats) -> 1024 (SCReLU) × 2 -> 1 × 8`) for fast, accurate play across standard chess and Chess960.
It also offers 3 playing styles (`Aggressive`, `Normal`, `Solid`) via UCI `Style` / `Contempt` options to challenge all kinds of opponents.

<p align="center">
  <a href="https://charles017001.github.io/SparkFish-Website/">
    <img src="./assets/website-btn.svg" alt="Visit SparkFish Website" height="42">
  </a>
  &nbsp;
  <a href="https://github.com/Charles017001/SparkFish/releases/latest">
    <img src="./assets/download-btn.svg" alt="Download Latest Release" height="42">
  </a>
  &nbsp;
  <a href="https://lichess.org/@/SparkchessEngine">
    <img src="./assets/lichess-btn.svg" alt="Play on Lichess" height="42">
  </a>
</p>

<div align="center">
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPLv3-brightgreen?style=flat-square" alt="License"></a>
    <a href="https://github.com/Charles017001/SparkFish/releases/latest"><img src="https://img.shields.io/github/v/release/Charles017001/SparkFish?style=flat-square&color=007ec6&label=OFFICIAL%20RELEASE" alt="Latest Release"></a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/SIMD-AVX--512%20%7C%20AVX2%20%7C%20NEON-5c2d91?style=flat-square" alt="SIMD AVX-512 | AVX2 | NEON">
    <a href="https://github.com/Charles017001/SparkFish/releases"><img src="https://img.shields.io/github/downloads/Charles017001/SparkFish/total?style=flat-square&color=success&label=DOWNLOADS" alt="Downloads"></a>
  </p>
</div>

### Current Ratings (4.0 — Tested by CCI)
**STC:** 2904 · **LTC:** 3243 · **VLTC:** 3316
</div>
</div>

## Clarification

🔖 **SparkFish is written from scratch.** None of the current releases are derived from Stockfish. An older prototype (`SparkChess 2.0 HCE`, based on modified Stockfish 11 source code) was permanently removed from the repository long ago.

For anyone who wants to verify the current codebase objectively:

1. **JPlag scan results:** All current SparkFish releases have been scanned against 50 official Stockfish source releases (from Stockfish's GitHub tags) using JPlag. The full results are available here:  
   https://github.com/Charles017001/JPlag-repo-for-Originality-Check-Results  
   If you question the methodology or think any result is inaccurate, please open an issue with concrete technical specifics or rerun JPlag independently against the release source archives.

2. **Direct source audit:** Every release package includes a `src.zip` archive so anyone can inspect the code directly. The only external/standard components included are publicly available Zobrist hashing constants for the PolyGlot opening book format and the Syzygy tablebase probing code (Fathom). Earlier 3.x versions contained mistaken license/attribution comments (such as stray MIT notes); those were clerical errors, not evidence of copying Stockfish.

Those genuinely looking for facts have both the full reports and the source archives here. I do not engage with bad-faith comments focused solely on the engine's name or on the long-removed 2.0 prototype.

Regarding the repository's commit history: I chose to clear earlier commit records after repeated personal attacks unrelated to technical review. Full source code for every released version remains preserved and downloadable in the repository's release packages (`src.zip`).

## The Story of SparkFish

**This chess engine was originally conceived as a personal training tool, with a target Elo rating of around 1900. However, after delving into the latest developments and technical knowledge within the field of engine design, I decided to expand the project into a fully functional, competitive chess engine. Version 1.3 featured a reasonably accurate hand-crafted evaluation function, along with scaling updates for endgame positions. With the transition to version 1.4, I shifted my development methodology, incorporating SPRT (Sequential Probability Ratio Test) and SPSA (Simultaneous Perturbation Stochastic Approximation) to calibrate and test search parameters. I also leveraged AI as a powerful assistant to help with code generation and the practical implementation of new ideas. Today, SparkFish has fully transitioned to an NNUE (Efficiently Updatable Neural Network) architecture, serving as a robust, well-rounded engine for use on online platforms and in various competitive rankings.**

## 1. System Requirements & Installation

### 1.1 Requirements
- **OS**: Linux (Ubuntu 20.04+ recommended), Windows (10/11 x86_64), macOS (arm64 / x86_64), or Android (arm64-v8a)
- **Compiler**: GCC 11+, Clang 16+, or MSVC (full **C++20** support required)
- **CPU**: x86_64 with AVX-512 / AVX2 + BMI2 (or SSE4.1 fallback) or ARM64 NEON

### 1.2 Compilation from Source

#### On Linux / macOS (Makefile)
```bash
# Automatically downloads LiteFish-net-v6-threats.bin if not present locally (or pass EVALFILE=...)
make native

# Download default NNUE weights explicitly
make net

# Portable / CI targets (add PGO=1 for profile-guided optimization)
make avx512    STATIC=1   # sparkfish-4.1-linux-avx512
make avx2-bmi2 STATIC=1   # sparkfish-4.1-linux-avx2-bmi2
make avx2      STATIC=1   # sparkfish-4.1-linux-avx2 (no PEXT)
make sse41     STATIC=1   # sparkfish-4.1-linux-sse41

# Explicit embedded NNUE path (OpenBench standard)
make EXE=SparkFish EVALFILE=/path/to/LiteFish-net-v6-threats.bin

# Build with Clang + 3-stage IR-PGO + Full-LTO
make native CXX=clang++ CC=clang PGO=1
```

#### On Windows (Clang/LLVM IR-PGO + Full-LTO or MSVC)
```bash
# 1. Compile Syzygy C module (MSVC example)
cl /nologo /I src\syzygy /std:c11 /experimental:c11atomics /O2 /Oi /GL /arch:AVX2 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /c src\syzygy\tbprobe.c

# 2. Compile PGO-instrumented build
cl /nologo /I src /I src\syzygy /std:c++20 /O2 /Oi /GL /arch:AVX2 /DNDEBUG /EHsc /Fe:SparkFish_AVX2_Gen.exe src\main.cpp tbprobe.obj nnue_embed.res /link /LTCG /GENPROFILE /STACK:8388608

# 3. Collect PGO profile data
SparkFish_AVX2_Gen.exe bench 14

# 4. Compile final PGO-optimized binary
cl /nologo /I src /I src\syzygy /std:c++20 /O2 /Oi /GL /arch:AVX2 /DNDEBUG /EHsc /Fe:SparkFish_AVX2.exe src\main.cpp tbprobe.obj nnue_embed.res /link /LTCG /USEPROFILE /PGD:SparkFish_AVX2_Gen.pgd /STACK:8388608
```

## 2. Basic UCI Usage

SparkFish conforms to the standard UCI protocol. Launch the executable from a terminal or connect it to any chess GUI (Arena, Cute Chess, BanksiaGUI, Fritz, Chessis, DroidFish).

### 2.1 Interactive Terminal Mode
Start the engine directly:
```bash
./SparkFish
```

Common UCI commands:
```text
uci                       # Initialize engine and print engine parameters
isready                   # Check if engine is ready (replies 'readyok')
setoption name Threads value 8
setoption name Hash value 256
position startpos moves e2e4 e7e5
go depth 15               # Search to depth 15
go wtime 300000 btime 300000 winc 2000 binc 2000  # Timed search
quit                      # Terminate the engine
```

---

## 3. Other Features

### 3.1 Syzygy Endgame Tablebases
SparkFish integrates Fathom (`src/syzygy/`) for lock-free **Syzygy WDL + DTZ** endgame tablebase probing (up to 7-man) both at the root (with repetition draw protection on winning positions) and inside search:
- `SyzygyPath`: Directory (or separator-delimited directories) containing `.rtbw` / `.rtbz` files.
- `SyzygyProbeDepth`: Minimum remaining search depth to probe WDL tables (default `1`, range `1–100`).
- `Syzygy50MoveRule`: Respect the 50-move rule for cursed wins / blessed losses (default `true`).
- `SyzygyProbeLimit`: Maximum piece count to probe (default `7`, range `0–7`).

```text
setoption name SyzygyPath value /path/to/syzygy
setoption name SyzygyProbeLimit value 6
setoption name Syzygy50MoveRule value true
isready
```

### 3.2 Built-in Multi-Threaded Self-Play Datagen (`--datagen`)
SparkFish includes a native multi-threaded self-play data generator (`src/datagen.hpp`) that writes standard delta-chain `.binpack` files directly without external tools:
- Supports PGN opening suites (`--pgn`), Polyglot opening books (`--book`), random opening plies (`--random-plies`), Syzygy TB adjudication (`--syzygy`), and fixed-node searches (`--nodes`).
- Run `./SparkFish --datagen --help` to see all available flags.

```bash
./SparkFish --datagen \
  --pgn 8moves_v3.pgn \
  --random-plies 2 \
  --threads 6 \
  --nodes 5000 \
  --out sparkfish_selfplay.binpack
```

### 3.3 Chess960 (Fischer Random Chess / FRC)
Full **Chess960** support is built across move generation, castling, legality/pin checks, and NNUE incremental updates:
- Supports **Shredder-FEN / X-FEN** castling rights and standard UCI King-captures-Rook castling notation (including swap and stay-in-place castling).
- Enable via standard UCI option before sending Chess960 positions:

```text
setoption name UCI_Chess960 value true
position fen bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9
go depth 16
```

---

## 4. Validation & Elo Testing (SPRT)

Validate that code or weight updates produce a measurable Elo increase using Sequential Probability Ratio Testing (SPRT):

```bash
cutechess-cli \
  -engine name=SparkFish_New  cmd=./sparkfish-new \
  -engine name=SparkFish_Base cmd=./sparkfish-base \
  -each proto=uci tc=10+0.1 \
  -rounds 2000 \
  -repeat \
  -openings file=openings.pgn format=pgn order=random \
  -sprt elo0=0 elo1=5 alpha=0.05 beta=0.05 \
  -concurrency 8
```

---

## 5. The Core of the Engine
**SparkFish 4.1 Alpha** is powered by a **Bullet 1.0** NNUE architecture (`LiteFish-net-v6-threats.bin`), featuring a **`(768 × 16 horizontally mirrored king buckets + 23,296 slider threats = 35,584) -> 1024 (SCReLU) × 2 -> 1 × 8`** pure `int16_t` topology (`72,910,864` B raw / `72,910,912` B 64B-padded) with **AVX-512 / AVX2 / ARM64 NEON** vectorized inference, pipelined threat-table prefetching, and `[2][2][16]` FinnyTable incremental king-bucket caching.
> **Note:** NNUE weights only work with the corresponding engine versions listed in the release notes; do not mix weights across incompatible architectures (e.g., 4.0 `K32H3` vs 4.1 Alpha Bullet 1.0 Threats).

## 6. NNUE Training Data & Attribution
The NNUE weights for SparkFish 4.1 Alpha are trained with [`jw1912/bullet`](https://github.com/jw1912/bullet) using publicly available binpack datasets alongside self-play data generated by SparkFish's built-in `--datagen` module:
- **Public Datasets**: Stockfish Hugging Face binpack datasets (`official-stockfish/master-binpacks`, `official-stockfish/master-smallnet-binpacks`).
- **Database Attribution**: Contains information derived from Leela Chess Zero (Lc0) training data, made available under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- Any rights in individual contents of the database are licensed under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

## 7. AI Usage
Most of the current version source code was written with AI assistance (Gemini 4 carbon/neon), while engine design, algorithmic ideas, code review, and full-scale testing are led by the author.

## 8. License
SparkFish is free, open-source software:
- **Versions 1.0 – 4.0:** Distributed under the **GNU GPLv3** (`GPL-3.0`).
- **Version 4.1 Alpha and later:** Distributed under the **GNU AGPLv3** (`AGPL-3.0`).

See [CREDITS.md](CREDITS.md) for attributions and acknowledgements, and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

Copyright © 2026 Charles Everett
