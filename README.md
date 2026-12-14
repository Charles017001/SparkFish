
<div align="center">
  <img src="./assets/Logo.png" alt="SparkChess Logo" width="160" style="border-radius: 20%;">
  <h1>SparkFish </h1>
  <p>A strong C++20 UCI chess engine</p>
  <p>Supported:Android/Windows/MacOS/Linux</p>
  <div align="center">

SparkFish is a powerful C++20 chess engine built from scratch, using Alpha-Beta search and a Bullet 1.0 NNUE (`(768x16hm) -> 1024x2 SCReLU -> 1x8`) to perform fast, accurate attack and defense.
It also offers 3 playing styles (`Aggressive`, `Normal`, `Solid`) via UCI `Style` / `Contempt` options to challenge all kinds of opponents.

<p align="center">
  <a href="https://sparkfish.ai.studio">
    <img src="./assets/website-btn.svg" alt="Visit SparkFish Website" height="42">
  </a>
  &nbsp;
  <a href="https://github.com/Lester-chess/SparkFish-NNUE-Chess-Engine/releases/latest">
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
    <a href="https://github.com/Lester-chess/SparkFish-NNUE-Chess-Engine/releases/latest"><img src="https://img.shields.io/github/v/release/Lester-chess/SparkFish-NNUE-Chess-Engine?style=flat-square&color=007ec6&label=OFFICIAL%20RELEASE" alt="Latest Release"></a>
  </p>
  
  <p>

<!-- AVX2 指令集加速 -->
<img src="https://img.shields.io/badge/SIMD-AVX2-5c2d91?style=flat-square" alt="SIMD AVX2">
<a href="https://github.com/Lester-chess/SparkFish-NNUE-Chess-Engine/releases"><img src="https://img.shields.io/github/downloads/Lester-chess/SparkFish-NNUE-Chess-Engine/total?style=flat-square&color=success&label=DOWNLOADS" alt="Downloads"></a>
</p>
</div>






Time control:[Lichess Blitz/rapid/bullet](https://lichess.org/@/SparkchessEngine)

CCRL [blitz benchmark](https://www.computerchess.org/).

Current Ratings:4.0    Tested by CCI

STC:2904  LTC:3243 VLTC:3316
</div>
</div>

## 1. System Requirements & Installation

### 1.1 Requirements
- **OS**: Linux (Ubuntu 20.04+ recommended), Windows (10/11 x86_64), macOS (arm64 / x86_64), or Android (arm64-v8a)
- **Compiler**: GCC 11+, Clang 16+, or MSVC (full **C++20** support required)
- **CPU**: x86_64 with AVX2 / BMI2 (or SSE4.1 fallback) or ARM64 NEON

### 1.2 Compilation from Source

#### On Linux / macOS (Makefile)
```bash
# Put LiteFishnet-121426.bin in the root directory (or pass EVALFILE=...)
make native

# Portable / CI targets
make avx2-bmi2 STATIC=1   # sparkfish-4.1-linux-avx2-bmi2
make avx2      STATIC=1   # sparkfish-4.1-linux-avx2 (no PEXT)
make avx512    STATIC=1   # sparkfish-4.1-linux-avx512
make sse41     STATIC=1   # sparkfish-4.1-linux-sse41

# Explicit embedded NNUE path (OpenBench standard)
make EXE=SparkFish EVALFILE=/path/to/LiteFishnet-121426.bin

# Build with Clang
make native CXX=clang++ CC=clang
```

#### On Windows: PGO with MSVC
```bash
# 1. Compile Syzygy C module
cl /nologo /I src\syzygy /std:c11 /experimental:c11atomics /O2 /Oi /GL /arch:AVX2 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /c src\syzygy\tbprobe.c

# 2. Compile PGO-instrumented build
cl /nologo /I src /I src\syzygy /std:c++20 /O2 /Oi /GL /arch:AVX2 /DNDEBUG /EHsc /Fe:SparkFish_AVX2_Gen.exe src\main.cpp tbprobe.obj nnue_embed.res /link /LTCG /GENPROFILE /STACK:8388608

# 3. Collect PGO profile data
(echo uci & echo isready & echo position startpos & echo go depth 14 & echo position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1 & echo go depth 13 & echo position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1 & echo go depth 16 & echo quit) | SparkFish_AVX2_Gen.exe

# 4. Compile final PGO-optimized binary
cl /nologo /I src /I src\syzygy /std:c++20 /O2 /Oi /GL /arch:AVX2 /DNDEBUG /EHsc /Fe:SparkFish_AVX2.exe src\main.cpp tbprobe.obj nnue_embed.res /link /LTCG /USEPROFILE /PGD:SparkFish_AVX2_Gen.pgd /STACK:8388608
```
## 2. Basic UCI Usage

SparkFish conforms to the standard UCI protocol. Launch the executable from a terminal or connect it to any chess GUI (Arena, Cute Chess, BanksiaGUI, Fritz, DroidFish).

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

## 3. New Features (4.1-dev)

### 3.1 Syzygy Endgame Tablebases
SparkFish integrates Fathom (`src/syzygy/`) for lock-free **Syzygy WDL + DTZ** endgame tablebase probing (up to 7-man) both at the root and inside search:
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
SparkFish includes a native multi-threaded self-play data generator (`src/datagen.hpp`) that writes Stockfish-compatible delta-chain `.binpack` files directly without external tools:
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

### 5. The Core of the Engine
SparkFish 4.1-dev (`SparkFish-261214L5`) is powered by a **Bullet 1.0** NNUE architecture (`LiteFishnet-121426.bin`), featuring a **`(768 × 16 horizontally mirrored king buckets) -> 1024 (SCReLU) × 2 -> 1 × 8`** topology (`25,200,656` / `25,200,704` bytes) with AVX2 vectorized inference and `[2][2][16]` FinnyTable incremental king-bucket caching.
> **Note:** NNUE weights in this repository only work with the corresponding engine versions listed in the release notes; do not mix weights across incompatible architectures (e.g., 4.0 `K32H3` vs 4.1-dev Bullet 1.0).

### 6. License
SparkFish is free, open-source software:
- **Versions 1.0 – 4.0:** Distributed under the **GNU GPLv3** (`GPL-3.0`).
- **Version 4.1-dev and later:** Distributed under the **GNU AGPLv3** (`AGPL-3.0`).

Copyright © 2026 Charles Everett
