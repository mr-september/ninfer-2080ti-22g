# NInfer tools

`tools/` contains artifact conversion and inspection, benchmark orchestration, and serving smoke
checks. To download and run an existing artifact, start with the [project README](../README.md).
To build your own weights, use the [weight conversion guide](../docs/weight-conversion.md).

Run commands from the repository root with a Python environment containing the dependencies
for the selected tool. The converter needs Python 3.10 or newer; the maintained environment is Python 3.14.

The artifact, conversion and upgrade tools run on Linux and native Windows. Offset I/O and
page-cache hints are in `artifact/file_io.py`; on Windows they use seek-and-read under a lock and
skip the cache hints.

Python tools are independent of CMake; there is no `NINFER_BUILD_TOOLS` option.
Tools that launch native binaries require an explicit executable or build-directory argument.
The stored-scale CUDA quantization extension uses PyTorch's visible-device architecture selection;
`TORCH_CUDA_ARCH_LIST` can set an explicit architecture list.

## Task index

| Task | Location |
|---|---|
| Convert weights with an official or custom recipe | [`convert/`](convert/); [user guide](../docs/weight-conversion.md) |
| Inspect artifact metadata and objects | [`artifact/inspect.py`](artifact/inspect.py) |
| One-time upgrade of official v2 artifacts | [`upgrade_ninfer_v2_to_v3.py`](upgrade_ninfer_v2_to_v3.py), with positional `INPUT OUTPUT` paths |
| Run benchmark matrices | [`bench/`](bench/README.md) |
| Measure external Serve TTFT | [`bench/ttft/`](bench/ttft/README.md) |
| Write an Inkling-2-Mini `--residual-edit` file from Unbound's `edit.pt` | [`inkling2_edit_import.py`](inkling2_edit_import.py) |
| Exercise a resident HTTP server | [`smoke/serve_contract.py`](smoke/serve_contract.py) |
| Exercise thinking preservation through a managed server | [`smoke/serve_thinking_preservation.py`](smoke/serve_thinking_preservation.py) |
| Measure sustained device-memory bandwidth | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu); [build command](#memory-bandwidth-probe) |

## Memory bandwidth probe

This probe is a CMake benchmark target, using the selected native CUDA architecture and benchmark
reference table. With a configured development tree:

```bash
cmake --build build/dev -j --target ninfer_memory_bandwidth_bench
./build/dev/bench/ninfer_memory_bandwidth_bench
```

## Artifact workflow

The [conversion guide](../docs/weight-conversion.md) owns commands for official/custom recipes,
mixed sources, optional components, resources and sharding. The converter writes a `.ninfer`
artifact plus its `.conversion.json` report. Inspect a result with:

```bash
python3 -m tools.artifact.inspect out/qwen3_6_27b.ninfer --objects
```

Numeric formats, layouts and framing are defined by the references in the
[documentation map](../docs/README.md).

## Benchmark orchestration

`tools/bench/run_ninfer_bench_matrix.py` builds and runs the public-Engine benchmark matrix and
writes ignored local reports below `profiles/bench/`:

```bash
python3 tools/bench/run_ninfer_bench_matrix.py --build-dir build/dev --preset core --dry-run
python3 tools/bench/run_ninfer_bench_matrix.py --build-dir build/dev --preset core
```

See [`tools/bench/README.md`](bench/README.md) and [`bench/README.md`](../bench/README.md) for the
orchestrator and executable contracts.

For request-arrival latency, use the managed Qwen3.8-27B TTFT campaign. Its measurement
runner remains an external-only HTTP client; the separate controller owns Serve lifecycle and
artifacts. See [`tools/bench/ttft/README.md`](bench/ttft/README.md).

## Serving smoke

After starting `ninfer-serve` in another terminal:

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 \
  --model qwen3.6-27b
```

The client exercises OpenAI, Anthropic, streaming, usage, multimodal, and tool-call response
surfaces against the resident process.

For typed rewrite-checkpoint and thinking-history behavior, the managed smoke script launches a
real server and consumes the repository fixture:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --server-bin build/dev/apps/ninfer-serve \
  --artifact out/qwen3_6_27b.ninfer --backend mtp
```
