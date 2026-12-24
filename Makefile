# ============================================================================
# SparkFish 4.1 Alpha Cross-Platform, TCEC & OpenBench Makefile
#
# Directory layout:
#   src/main.cpp, src/*.hpp, src/syzygy/tbprobe.c
#
# Usage:
#   - OpenBench standard : make EXE=<out> EVALFILE=<path/to/net.bin>
#   - Linux GCC / Clang  : make [avx512 | avx2-bmi2 | avx2 | sse41 | native] [PGO=1] [STATIC=1]
#   - Windows MinGW-w64  : mingw32-make EXE=SparkFish.exe EVALFILE=LiteFish-net-v6-threats.bin
#   - macOS (arm64/x64)  : make macos-arm64 / make macos-x64
#   - Android NDK arm64  : make android-arm64 CXX=.../aarch64-linux-android24-clang++ CC=.../aarch64-linux-android24-clang
#   - Download weights   : make net
#   - Offline / no-embed : make NO_NET=1
# ============================================================================

ENGINE_VERSION   := SparkFish 4.1 Alpha
SRC_DIR          := src
SYZYGY_DIR       := $(SRC_DIR)/syzygy
MAIN_SRC         := $(SRC_DIR)/main.cpp
TB_SRC           := $(SYZYGY_DIR)/tbprobe.c

DEFAULT_NET_FILE := LiteFish-net-v6-threats.bin
ALT_NET_FILE     := sparkfish_threats_v1_sb600.bin
DEFAULT_NET_URL  := https://huggingface.co/datasets/Charles102221/SparkFish-network/resolve/main/sparkfish_threats_v1_sb600.bin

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
LLVM_PROFDATA ?= llvm-profdata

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
        CFLAGS   += -flto
        LDFLAGS  += -flto
    endif
endif

# Optional PGO build (PGO=1 runs bench $(PGO_DEPTH) to collect IR/edge profile)
PGO ?= 0
PGO_DEPTH ?= 14
PGO_DIR := pgo_build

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

# Embedded NNUE resolution (OpenBench EVALFILE=... > local net > auto-download unless NO_NET=1)
NO_NET ?= 0
NET_PREREQ :=
ifneq ($(strip $(EVALFILE)),)
    EMBED_EVALFILE := $(subst \,/,$(EVALFILE))
else ifneq ($(wildcard $(DEFAULT_NET_FILE)),)
    EMBED_EVALFILE := $(DEFAULT_NET_FILE)
else ifneq ($(wildcard $(SRC_DIR)/$(DEFAULT_NET_FILE)),)
    EMBED_EVALFILE := $(SRC_DIR)/$(DEFAULT_NET_FILE)
else ifneq ($(wildcard $(ALT_NET_FILE)),)
    EMBED_EVALFILE := $(ALT_NET_FILE)
else ifneq ($(wildcard $(SRC_DIR)/$(ALT_NET_FILE)),)
    EMBED_EVALFILE := $(SRC_DIR)/$(ALT_NET_FILE)
else ifneq ($(NO_NET),1)
    EMBED_EVALFILE := $(DEFAULT_NET_FILE)
    NET_PREREQ     := net
endif

ifneq ($(strip $(EMBED_EVALFILE)),)
    CXXFLAGS += -DSPARKFISH_EMBED_NNUE "-DSPARKFISH_EVALFILE=\"$(EMBED_EVALFILE)\""
endif

# Intermediate Syzygy object
TB_OBJ := build_tbprobe_cc.o

.PHONY: all openbench net native avx512 avx2-bmi2 avx2 sse41 macos-arm64 macos-x64 android-arm64 clean

all: openbench

net:
	@if [ ! -f "$(DEFAULT_NET_FILE)" ]; then \
		echo "Downloading $(ENGINE_VERSION) NNUE weights to $(DEFAULT_NET_FILE)..."; \
		if command -v curl >/dev/null 2>&1; then \
			curl -fL --retry 3 --retry-delay 5 "$(DEFAULT_NET_URL)" -o "$(DEFAULT_NET_FILE).tmp"; \
		elif command -v wget >/dev/null 2>&1; then \
			wget -O "$(DEFAULT_NET_FILE).tmp" "$(DEFAULT_NET_URL)"; \
		else \
			echo "Error: neither curl nor wget is available to download $(DEFAULT_NET_URL)"; \
			exit 1; \
		fi; \
		NET_SIZE=$$(wc -c < "$(DEFAULT_NET_FILE).tmp"); \
		if [ "$$NET_SIZE" -lt 70000000 ]; then \
			echo "Error: downloaded NNUE file is unexpectedly small ($$NET_SIZE bytes)."; \
			rm -f "$(DEFAULT_NET_FILE).tmp"; \
			exit 1; \
		fi; \
		mv "$(DEFAULT_NET_FILE).tmp" "$(DEFAULT_NET_FILE)"; \
		echo "Downloaded $(DEFAULT_NET_FILE) ($$NET_SIZE bytes)."; \
	fi

openbench: $(NET_PREREQ)
ifeq ($(PGO),1)
	rm -rf $(PGO_DIR) $(TB_OBJ) "$(EXE).pgo_gen"
	mkdir -p $(PGO_DIR)
ifneq (,$(findstring clang,$(CXX)))
	$(CC) $(CFLAGS) -fprofile-generate=$(PGO_DIR) -c $(TB_SRC) -o $(TB_OBJ)
	$(CXX) $(CXXFLAGS) -fprofile-generate=$(PGO_DIR) $(MAIN_SRC) $(TB_OBJ) -o "$(EXE).pgo_gen" $(LDFLAGS)
	./"$(EXE).pgo_gen" bench $(PGO_DEPTH)
	$(LLVM_PROFDATA) merge -o $(PGO_DIR)/pgo.profdata $(PGO_DIR)/*.profraw
	$(CC) $(CFLAGS) -fprofile-use=$(PGO_DIR)/pgo.profdata -c $(TB_SRC) -o $(TB_OBJ)
	$(CXX) $(CXXFLAGS) -fprofile-use=$(PGO_DIR)/pgo.profdata $(MAIN_SRC) $(TB_OBJ) -o "$(EXE)" $(LDFLAGS)
else
	$(CC) $(CFLAGS) -fprofile-generate=$(PGO_DIR) -c $(TB_SRC) -o $(TB_OBJ)
	$(CXX) $(CXXFLAGS) -fprofile-generate=$(PGO_DIR) $(MAIN_SRC) $(TB_OBJ) -o "$(EXE).pgo_gen" $(LDFLAGS)
	./"$(EXE).pgo_gen" bench $(PGO_DEPTH)
	$(CC) $(CFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction -c $(TB_SRC) -o $(TB_OBJ)
	$(CXX) $(CXXFLAGS) -fprofile-use=$(PGO_DIR) -fprofile-correction $(MAIN_SRC) $(TB_OBJ) -o "$(EXE)" $(LDFLAGS)
endif
	rm -rf $(PGO_DIR) $(TB_OBJ) "$(EXE).pgo_gen"
else
	$(CC) $(CFLAGS) -c $(TB_SRC) -o $(TB_OBJ)
	$(CXX) $(CXXFLAGS) $(MAIN_SRC) $(TB_OBJ) -o "$(EXE)" $(LDFLAGS)
	rm -f $(TB_OBJ)
endif

native:
	$(MAKE) openbench ARCH_FLAGS="-march=native" EXE="$(EXE)" EVALFILE="$(EVALFILE)" PGO="$(PGO)" LTO="$(LTO)" NO_NET="$(NO_NET)"

avx512:
	$(MAKE) openbench ARCH_FLAGS="-mavx512f -mavx512bw -mavx512vl -mavx512dq -mbmi2 -mfma -mpopcnt" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-avx512$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)" PGO="$(PGO)" LTO="$(LTO)" NO_NET="$(NO_NET)"

avx2-bmi2:
	$(MAKE) openbench ARCH_FLAGS="-mavx2 -mbmi2 -mfma -mpopcnt" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-avx2-bmi2$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)" PGO="$(PGO)" LTO="$(LTO)" NO_NET="$(NO_NET)"

avx2:
	$(MAKE) openbench ARCH_FLAGS="-mavx2 -mfma -mpopcnt -DVALKYRIE_NO_PEXT" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-avx2$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)" PGO="$(PGO)" LTO="$(LTO)" NO_NET="$(NO_NET)"

sse41:
	$(MAKE) openbench ARCH_FLAGS="-msse4.1 -mpopcnt -DVALKYRIE_NO_PEXT" EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-linux-sse41$(if $(filter windows,$(TARGET_OS)),.exe,),$(EXE))" EVALFILE="$(EVALFILE)" PGO="$(PGO)" LTO="$(LTO)" NO_NET="$(NO_NET)"

macos-arm64:
	$(MAKE) openbench CXX=clang++ CC=clang ARCH_FLAGS="-arch arm64" LTO=0 PGO=0 EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-macos-arm64,$(EXE))" EVALFILE="$(EVALFILE)" NO_NET="$(NO_NET)"

macos-x64:
	$(MAKE) openbench CXX=clang++ CC=clang ARCH_FLAGS="-arch x86_64 -mavx2 -mbmi2 -mfma -mpopcnt" LTO=0 PGO=0 EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-macos-x86_64-avx2,$(EXE))" EVALFILE="$(EVALFILE)" NO_NET="$(NO_NET)"

android-arm64:
	$(MAKE) openbench ANDROID=1 ARCH_FLAGS="-march=armv8-a+simd" LTO=0 PGO=0 EXE="$(if $(filter SparkFish SparkFish.exe,$(EXE)),sparkfish-4.1-android-arm64,$(EXE))" EVALFILE="$(EVALFILE)" NO_NET="$(NO_NET)"

clean:
	rm -rf $(TB_OBJ) $(PGO_DIR) *.profraw *.profdata *.pgo_gen SparkFish SparkFish.exe sparkfish-4.1-*
