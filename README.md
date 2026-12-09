
<div align="center">
  <img src="./assets/Logo.jpg" alt="SparkChess Logo" width="160" style="border-radius: 20%;">
  <h1>SparkFish </h1>
  <p>A strong C++20 UCI chess engine</p>
  <p>Supported:Android/Windows/MacOS/Linux</p>
  <div align="center">

SparkFish is a powerful C++ Chess engine built from scratch, using Alpha-Beta search and K32H3 NNUE to perform accurate attck and defence.Born to be one of the most strongest engines.
Also have 3 Style to choose:Aggressive,Normal,Solid.Change it,and Challenge all kinds of opponents.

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
- **Linux** (Ubuntu 20.04+ recommended) or **Windows** (10/11 x86_64)
- **Compiler**: GCC / G++ (v9.0+ supporting C++17) or MSVC
- **Dependencies**: OpenMP (for multi-threaded tuning)
- **Compatibility Layer (Optional)**: Wine (required only if running Windows `.exe` on Linux instances)

### 1.2 Compilation from Source

#### On Linux (Native / AutoDL / VPS)
```bash
# Put NNUE file in the root directory. 
make native

# 
make avx2-bmi2 STATIC=1   # sparkfish-4.1-linux-avx2-bmi2
make avx2      STATIC=1   # sparkfish-4.1-linux-avx2（无 PEXT）
make avx512    STATIC=1   # sparkfish-4.1-linux-avx512
make sse41     STATIC=1   # sparkfish-4.1-linux-sse41

#
make EXE=SparkFish EVALFILE=/path/to/SparkfishV4.nnue

# 若使用 Clang(CC=clang)
make native CXX=clang++ CC=clang
```

#### On Windows:PGO,use MSVC
```bash
# 1. Compile SYZYGY part
cl /nologo /I syzygy /std:c11 /experimental:c11atomics /O2 /Oi /GL /arch:AVX2 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /c syzygy\tbprobe.c

# 2. Compile PGO -gen version
cl /nologo /I syzygy /std:c++20 /O2 /Oi /GL /arch:AVX2 /DNDEBUG /EHsc /Fe:SparkFish_AVX2_Gen.exe main.cpp tbprobe.obj nnue_embed.res /link /LTCG /GENPROFILE /STACK:8388608

# 3. Run bench and prepare for final compile
SparkFish_AVX2_Gen.exe bench

(echo uci & echo isready & echo position startpos & echo go depth 14 & echo position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1 & echo go depth 13 & echo position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1 & echo go depth 16 & echo quit) | SparkFish_AVX2_Gen.exe

#4. Compile final version using pgo files
cl /nologo /I syzygy /std:c++20 /O2 /Oi /GL /arch:AVX2 /DNDEBUG /EHsc /Fe:SparkFish_AVX2.exe main.cpp tbprobe.obj nnue_embed.res /link /LTCG /USEPROFILE /PGD:SparkFish_AVX2_Gen.pgd /STACK:8388608

```
## 2. Basic UCI Usage

SparkChess conforms to the standard UCI protocol. Launch the executable from a terminal or connect it to any chess GUI (Arena, Cutechess, Bankia, Fritz).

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

## 2. Validation & Elo Testing (SPRT)

Validate that the updated weights produce a measurable Elo increase using Sequential Probability Ratio Testing (SPRT):

```bash
cutechess-cli \
  -engine name=SparkChess_Tuned cmd=./sparkchess-tuned \
  -engine name=SparkChess_Base  cmd=./sparkchess-base \
  -each proto=uci tc=10+0.1 \
  -rounds 2000 \
  -repeat \
  -openings file=openings.pgn format=pgn order=random \
  -sprt elo0=0 elo1=5 alpha=0.05 beta=0.05 \
  -concurrency 10
```
---
## 3. The core of the engine

### 3. The Core of the Engine
SparkFish 4.x is powered by the **K32H3^** NNUE architecture (`SparkFishV4`), featuring a `(67584 -> 1024)x2 -> 16 -> 32 -> 1 (x4)` topology trained on binpacks from the [`official-stockfish`](https://huggingface.co/official-stockfish) Hugging Face datasets.
> **Note:**: NNUE network in my repo works only for the versions I write in the release notes,do not try to use them in different versions.

### 4. License
SparkFish is free, open-source software:
- **Versions 1.0 – 4.0:** Distributed under the **GNU GPLv3** (`GPL-3.0`).
- **Version 4.1-dev and later:** Distributed under the **GNU AGPLv3** (`AGPL-3.0`).

Copyright © 2026 Charles Everett
