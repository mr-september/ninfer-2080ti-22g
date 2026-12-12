# AGENTS.md

## Product and architecture

This repository is a single-product derivative of Neroued/ninfer (see [NOTICE](NOTICE)): a C++/CUDA inference engine for dense Qwen3.8-27B (`Qwen3_5ForCausalLM`, `groupwise-int` Q4/Q5/Q6/Q8 and BF16 weights) on one NVIDIA RTX 2080 Ti with 22 GB (Turing, `sm_75`), built natively on Windows 11 and on Linux/WSL2/Docker. It includes vision input, MTP, DFlash and DFlash2 speculative decoding, Qwen3.6-27B support, the CLI, the OpenAI/Anthropic-compatible server, `ninfer-perplexity` and `ninfer-logit-compare`.

The build targets Turing only (`sm_75`); see [Build system](docs/maintainer/build-system.md). NVFP4, K8V4, the FP8 kernels and the Blackwell kernel files are gone. The Qwen4Exp, PLE, NF4 and MoE model-side code and the FP8 formats stay, without GPU kernels for Turing, in anticipation of the Qwen4 series; they do not run on a 2080 Ti today, and Ops without Turing kernels throw "unsupported". Do not add features for removed targets or formats. `git checkout v0.1.0` gives the code from before the cut-down.

A second model family, Inkling-2-Mini (`src/models/inkling2`, records in [`port/`](port/README.md), [roadmap](port/roadmap.md)), is feature complete on the same card: text and image chat through the CLI and the server, DSpark speculative decoding and an optional residual edit. It was built to beat the donor engine ninfer-all on decode speed, artifact size and quality; the roadmap owns the results and the remaining work. It is the one exception to the removed-formats rule: its NVFP4 expert blocks run on the sm_75 ggml-derived block-quant reader in `src/models/inkling2/bridge` (integer decode and DP4A/IMMA, no FP4 hardware), compiled against `third_party/ggml-quants`. The bridge is donor-derived code kept as it is until a rewrite of its hot kernels (listed in the roadmap) into repo-native formats; behavior-preserving changes to the Inkling path are held to the gates recorded in [engine-seam](port/m6/engine-seam.md) (decode logits fingerprint, byte-identical corpus perplexity JSON, speculative output equal to plain) and to identical per-kernel SASS.

V3 `.ninfer` is the only C++ product artifact. Generation, offline CausalScoring, CLI, serving and inference benchmarks use the public Engine. Model data is immutable; every Program owns its mutable state and device allocations. Runtime owns execution and publication policy; product and serving own input acquisition and protocol translation.

Keep architecture, binding and execution explicit. Do not introduce generic model graphs, family base classes, plugin discovery, string-driven execution, hidden device allocation or runtime weight repacking.

This is a local, single-owner project with trusted local models, artifacts and workflows. Do not derive requirements from another deployment or trust model.

## Change policy

There is no upstream sync. Project-owned contracts do not preserve backward compatibility: replace behavior completely and remove superseded aliases, fallbacks and transition branches, together with their tests and docs. Advertised OpenAI and Anthropic protocols are external contracts; update schema tests and serving documentation together. Update stable requirements in their existing authoritative document.

Work directly on `master` and push to `origin master`; never create branches or worktrees. Use Conventional Commit subjects with lowercase types. Commit and push only at checkpoints: a finished feature, fix, measurement or cleanup whose applicable checks pass. Each commit is a cohesive cluster that stands on its own (code, tests and docs of one change together); do not commit per edit, per turn or per experiment step, and keep intermediate work in the worktree. Write messages in plain, specific language that says what changed and why. Do not rewrite pushed history except in an explicit history cleanup the owner requested.

## Behavior-preserving changes

Deletions, renames, consolidations and refactors must not change what the product computes. Hold them to exact equality, never "within noise": the build compiles, CTest passes, protocol B perplexity and `ninfer-logit-compare` are bit-identical to the pre-change run, greedy CLI output and the startup memory plan are identical, and per-kernel SASS hashes of surviving kernels are identical, compared on the compiled device objects (executable-level hashes also move when the device linker lays out shared memory for a different object set). Run the cheap checks on every commit (preprocessed device-pass identity of the affected translation units, the compile-database comparison, `git show -M --stat` for moves, and the targeted unit test for host logic), and the heavy ones (release build with the full translation-unit sweep, dev build and CTest, logit-compare, SASS hashes, then perplexity and the A/B smoke) once per batch. Do not loosen a gate, re-baseline or call a difference noise; report it. A commit that removes a feature also removes every doc, help text, test and CMake reference to it.

A `q5_a16_sliced_k_mma` kernel compiles non-reproducibly under nvcc 12.9; confirm a SASS difference by recompiling before reporting it as a change.

## Verification and reporting

Before changing Ops, numerical or state semantics, read [Op development](docs/maintainer/op-development.md). Qualify affected production routes directly against the contract's independent mathematical oracle or specified exact reference. Kernel parity and plausible model output do not establish mathematical correctness; perplexity does.

Measure performance at the claimed scope, and establish the baseline, workloads, metrics and acceptance criteria before evaluating results. Report the baseline, hardware/toolchain, commands, run conditions, metrics, coverage, result distribution and worst changes. Include small and unexplained regressions. The standard measurements and acceptance rules are in [Turing port](docs/turing-port.md#standard-measurements-and-acceptance-rules).

## References

Read [Engine architecture](docs/maintainer/engine-architecture.md) before changing execution or ownership. [README](README.md) and executable `--help` define capabilities and exact commands. The [documentation map](docs/README.md) routes to detailed contracts; [Tests](tests/README.md) and [Benchmarks](bench/README.md) own their commands.

## Local environment

Windows 11, PowerShell, Visual Studio 2022 Build Tools, CUDA 12.9, vcpkg (checkout path in `VCPKG_ROOT`). Build with `scripts\build.ps1` (release, `build\windows`) or `scripts\build.ps1 -Dev` (tests and benchmarks, `build\windows-dev`); set `VCPKG_ROOT` and `CMAKE_BUILD_PARALLEL_LEVEL=4`, because nvcc runs out of memory at the default. Run tests with `PYTHONUTF8=1` and `ctest --test-dir build\windows-dev`. Python is `.venv\Scripts\python.exe`: uv-managed 3.14 with CUDA PyTorch from the cu126 wheel index, whose CUDA major version matches the 12.9 toolkit as PyTorch's JIT extension build requires; run tests that compile extensions from a VS developer shell. `build\windows-dev` caches it as `Python3_EXECUTABLE`; pass `-DPython3_EXECUTABLE=<repo>/.venv/Scripts/python.exe` when reconfiguring.

The usual local model is `models/qwen3_8_27b.ninfer` (v3, `groupwise-int`). Select artifacts by explicit path, never glob order, modification time or "latest". The model needs about 18 GB of VRAM; check that the desktop holds under about 3 GB. Run one GPU job per card and never two on the same card. With two cards, a running server does not block work on the card it does not use: pin every job to its card explicitly with `CUDA_VISIBLE_DEVICES` (an unpinned job lands on device 0, the server's main card). Equality gates, tests and smoke runs are card-independent and fit the second card at contexts up to roughly 64k; timing comparisons stay on one card within one session, with the server idle; runs that need nearly the whole card (the 138k and 248k needle prefills, the 262,144 configuration) need the server stopped. The second card also carries the desktop, so check its free memory first. Machine-specific ids are in the owner's local notes, not here.

Store all agent-generated temporary files under the repository-root `.agent-tmp/<task>/` (ignored by Git; do not commit it): plans, experimental code and binaries, test data, logs, profiling captures and reports. Remove what is no longer needed when the task ends. Reserve `out/` for model weights, companion files and explicitly retained artifacts.

## Releases

A release is a tag plus a Windows zip (`scripts\package.ps1`) and notes; Linux builds from source. Cut one when a user-visible flag, default or supported surface changes, when a validated milestone's published numbers should match a tag, before a numerics-changing step (a known-good baseline to roll back to), or after a batch of bit-identical performance work. Do not cut one per optimization step, for records-only changes, or for changes nobody can observe. Squash history before tagging; a published tag is not moved afterwards.

Versions stay in 0.x: a minor bump for a user-visible feature, removed support or changed contract; a patch bump for a fix or an identical-numerics performance change. A numerics-changing release gets its own bump and states the perplexity change in its notes. 1.0 is not planned, because project-owned contracts do not preserve backward compatibility.

Build and test the release candidate from an exported copy of the tagged commit under `.agent-tmp/`, never from a working tree with uncommitted edits. Checks: release and dev builds, CTest, the Inkling decode fingerprints and corpus perplexity JSON, a Qwen smoke run (protocol B perplexity and bench-short), the zip started from an empty directory with a stripped PATH, and notes that state what changed in flags, defaults and measured results. Tagging, pushing and publishing the release wait for the owner.
