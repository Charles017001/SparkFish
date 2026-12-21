# ============================================================================
# SparkFish-261221L7 Cross-Platform & OpenBench Makefile (PSQ + Slider Threats NNUE)
#
# Directory layout:
#   src/main.cpp, src/*.hpp, src/syzygy/tbprobe.c
#
# Usage:
#   - OpenBench standard : make EXE=<out> EVALFILE=<path/to/net.bin>
#   - Linux GCC / Clang  : make [avx512 | avx2-bmi2 | avx2 | sse41 | native]
#   - Windows MinGW-w64  : mingw32-make EXE=SparkFish.exe EVALFILE=LiteFish-net-v6-threats.bin
#   - macOS (arm64/x64)  : make macos-arm64 / make macos-x64
#   - Android NDK arm64  : make android-arm64 CXX=.../aarch64-linux-android24-clang++ CC=.../aarch64-linux-android24-clang
# ============================================================================

SRC_DIR    := src
SYZYGY_DIR := $(SRC_DIR)/syzygy
MAIN_SRC   := $(SRC_DIR)/main.cpp
TB_SRC     := $(SYZYGY_DIR)/tbprobe.c

UNAME_S := $(shell uname -s 2>/dev/null || echo Unknown)
UNAME_M := $(shell uname -m 2>/dev/null || echo x86_64)

# Platform detection
ifeq ($(ANDROID),1)
    TARGET_OS := android
else ifeq ($(OS),Windows_NT)
    TARGET_OS := windows
else ifeq ($(UNAME_S),Darwin)
    TARGET_OS := macos
else
    TARGET_OS := linux
endif

# Default compilers
ifeq ($(TARGET_OS),macos)
    CXX ?= clang++
    CC  ?= clang
else
    CXX ?= g++
    CC  ?= gcc
endif

# Default output name (OpenBench passes EXE=... explicitly)
ifeq ($(TARGET_OS),windows)
    EXE ?= SparkFish.exe
else
    EXE ?= SparkFish
endif

# Architecture flags (OpenBench uses native by default; CI / targets override ARCH_FLAGS)
ifeq ($(TARGET_OS),android)
    ARCH_FLAGS ?= -march=armv8-a+simd
else ifeq ($(TARGET_OS),macos)
    ifeq ($(UNAME_M),arm64)
        ARCH_FLAGS ?= -arch arm64
    else
        ARCH_FLAGS ?= -march=native
    endif
else
    ARCH_FLAGS ?= -march=native
endif

# Base C++20 & C11 flags
CXXFLAGS := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wno-unused-parameter -I$(SRC_DIR) -I$(SYZYGY_DIR) $(ARCH_FLAGS)
CFLAGS   := -std=c11 -O3 -DNDEBUG -I$(SRC_DIR) -I$(SYZYGY_DIR) $(ARCH_FLAGS)
LDFLAGS  :=

# Optional LTO (default on for Linux/Windows; disabled on Android & macOS .incbin builds)
LTO ?= 1
ifeq ($(LTO),1)
    ifneq ($(TARGET_OS),android)
        CXXFLAGS += -flto
        LDFLAGS  += -flto
    endif
endif

# Optional SPSA tunable build (-DSPARKFISH_SPSA)
ifeq ($(SPSA),1)
    CXXFLAGS += -DSPARKFISH_SPSA
endif

# Platform-specific threading, stack, and runtime linking
ifeq ($(TARGET_OS),windows)
    LDFLAGS  += -static -static-libgcc -static-libstdc++ -Wl,--stack,8388608 -lpthread
else ifeq ($(TARGET_OS),macos)
    CXXFLAGS += -pthread
    LDFLAGS  += -pthread -Wl,-stack_size,0x800000
else ifeq ($(TARGET_OS),android)
    CXXFLAGS += -pthread
    LDFLAGS  += -static-libstdc++ -pthread
else
    CXXFLAGS += -pthread
    LDFLAGS  += -pthread
    ifeq ($(STATIC),1)
        LDFLAGS += -static-libstdc++ -static-libgcc
    endif
endif

# Embedded NNUE support (explicit EVALFILE=... or auto-detect LiteFish-net-v6-threats.bin / SparkfishV4.nnue)
ifneq ($(strip $(EVALFILE)),)
    EVALFILE_NORM := $(subst \,/,$(EVALFILE))
    CXXFLAGS += -DSPARKFISH_EMBED_NNUE "-DSPARKFISH_EVALFILE=\"$(EVALFILE_NORM)\""
else ifneq ($(wildcard LiteFish-net-v6-threats.bin),)
    CXXFLAGS += -DSPARKFISH_EMBED_NNUE "-DSPARKFISH_EVALFILE=\"LiteFish-net-v6-threats.bin\""
else ifneq ($(wildcard $(SRC_DIR)/LiteFish-net-v6-threats.bin),)
    CXXFLAGS += -DSPARKFISH_EMBED_NNUE "-DSPARKFISH_EVALFILE=\"$(SRC_DIR)/LiteFish-net-v6-threats.bin\""
else ifneq ($(wildcard SparkfishV4.nnue),)
    CXXFLAGS += -DSPARKFISH_EMBED_NNUE "-DSPARKFISH_EVALFILE=\"SparkfishV4.nnue\""
else ifneq ($(wildcard $(SRC_DIR)/SparkfishV4.nnue),)
    CXXFLAGS += -DSPARKFISH_EMBED_NNUE "-DSPARKFISH_EVALFILE=\"$(SRC_DIR)/SparkfishV4.nnue\""
endif

# Intermediate Syzygy object
TB_OBJ := build_tbprobe_cc.o

.PHONY: all openbench native avx512 avx2-bmi2 avx2 sse41 macos-arm64 macos-x64 android-arm64 clean

all: openbench

openbench:
	$(CC) $(CFLAGS) -c $(TB_SRC) -o $(TB_OBJ)
	$(CXX) $(CXXFLAGS) $(MAIN_SRC) $(TB_OBJ) -o "$(EXE)" $(LDFLAGS)
	rm -f $(TB_OBJ)

native:
	$(MAKE) openbench ARCH_FLAGS="-march=native" EXE="$(EXE)" EVALFILE="$(EVALFILE)"

avx512:
	$(MAKE) openbench ARCH_FLAGS="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mbmi2 -mpopcnt" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-avx512$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)"

avx2-bmi2:
	$(MAKE) openbench ARCH_FLAGS="-mavx2 -mbmi2 -mpopcnt" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-avx2-bmi2$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)"

avx2:
	$(MAKE) openbench ARCH_FLAGS="-mavx2 -mpopcnt -DVALKYRIE_NO_PEXT" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-avx2$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)"

sse41:
	$(MAKE) openbench ARCH_FLAGS="-msse4.1 -mpopcnt -DVALKYRIE_NO_PEXT" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-sse41$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)"

macos-arm64:
	$(MAKE) openbench CXX=clang++ CC=clang ARCH_FLAGS="-arch arm64" LTO=0 EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-macos-arm64,$(EXE))" EVALFILE="$(EVALFILE)"

macos-x64:
	$(MAKE) openbench CXX=clang++ CC=clang ARCH_FLAGS="-arch x86_64 -mavx2 -mbmi2 -mpopcnt" LTO=0 EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-macos-x86_64-avx2,$(EXE))" EVALFILE="$(EVALFILE)"

android-arm64:
	$(MAKE) openbench ANDROID=1 ARCH_FLAGS="-march=armv8-a+simd" LTO=0 EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-android-arm64,$(EXE))" EVALFILE="$(EVALFILE)"

clean:
	rm -f $(TB_OBJ) SparkFish SparkFish.exe sparkfish-4.1-*
