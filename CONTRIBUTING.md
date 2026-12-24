# Contributing to SparkFish

Thank you for your interest in contributing to **SparkFish**! Contributions — including bug reports, performance optimizations, search/evaluation improvements, build fixes, and documentation updates — are welcome.

---

## 1. Reporting Issues

Before opening a new issue, please check existing issues to avoid duplicates. When reporting a bug, please include:
- **Engine version & build target** (e.g., `SparkFish 4.1 Alpha`, `linux-avx2-bmi2`, `android-arm64`)
- **Compiler & OS** (e.g., Clang 23 / GCC 13, Ubuntu 24.04 / Windows 11)
- **Exact reproduction steps**: FEN / move sequence, UCI options (`Hash`, `Threads`, `UCI_Chess960`, `SyzygyPath`, etc.), and expected vs. actual output

---

## 2. Pull Request Guidelines

### Code Style & Standards
- **Language**: Standard **C++20** (`-std=c++20`) with zero warnings under `-Wall -Wextra`.
- **Modularity**: Keep changes focused and minimal; avoid unrelated refactoring in the same PR.
- **Originality**: All contributed code must be original work or properly licensed and compatible with **GNU AGPLv3**. Do not copy code from other chess engines.
- **No large binaries**: Never commit compiled executables, object files, PGO profiles, or `.bin`/`.nnue` weight files to the repository.

### Required Verification Before Submitting
1. **Build cleanly** on your target platform (e.g., `make native` or `make avx2-bmi2`).
2. **Run the built-in self-test suite** and verify all checks pass:
   ```bash
   ./SparkFish --self-test
   ```
3. **Record the deterministic benchmark signature**:
   ```bash
   ./SparkFish bench 12
   ```
   - For **non-functional** changes (refactoring, SIMD/speedups, build fixes): `bench 12` node count must remain identical to the baseline.
   - For **functional** search or evaluation changes: include SPRT test results (e.g., via `cutechess-cli` or `fastchess` at STC `10+0.1` and/or LTC `30+0.3` with a standard opening book such as UHO) demonstrating a measurable Elo gain or simplification.

---

## 3. Licensing

By submitting a pull request or patch to SparkFish, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** (see [LICENSE](LICENSE)).

For project credits, dataset attributions, and acknowledgements, see [CREDITS.md](CREDITS.md).
