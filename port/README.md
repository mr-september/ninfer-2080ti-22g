# Inkling-2-Mini port records

The goal, measured results, decisions and the remaining work are in the [roadmap](roadmap.md); the code is `src/models/inkling2` (executor, Program, Frontend, loader) and its bridge to the ggml-derived block-quant kernels, `src/models/inkling2/bridge`. Commands and flags are in [CLI](../docs/cli.md#inkling-2-mini) and [HTTP serving](../docs/serving.md); the artifact is described by the [model card](../model-cards/Inkling-2-Mini-NInfer/README.md).

| Topic | Owner |
|---|---|
| Public Engine integration: Program, Startup, Frontend, multi-row prefill and verification, DSpark, residual edit, vision | [m6/engine-seam.md](m6/engine-seam.md) |
| Decode speed: where the step goes, ranked opportunities, what landed | [m6/speed-review.md](m6/speed-review.md) |
| Visit order of the executor, binding shapes | [m3/visit-flow.md](m3/visit-flow.md), [m3/binding-shapes.md](m3/binding-shapes.md) |
| Memory policy, quantization plan, M4 measurements and speed diagnosis | [m4/plan.md](m4/plan.md) |
| Bridge build recipe and dispatch map of the vendored reader (M5) | [m4/backend-port.md](m4/backend-port.md) |
| Refusal-direction edit prior art | [m4/strata-lut-research.md](m4/strata-lut-research.md) |
| Donor perplexity reference and the pinned corpus ids | [m4/ppl_donor_reference_20261128.json](m4/ppl_donor_reference_20261128.json), [m4/ppl_port/](m4/ppl_port/) |
| Second-GPU sidecars (vision, DSpark) behind a device link, 256k context planning and prefill at depth, measurements | [m7/multi-device.md](m7/multi-device.md) |
| Mathematical specs (attention and convolutions, loop residual, MoE routing) | [specs/](specs/) |
| Reference server and per-op references, M2 evidence | [reference/](reference/README.md) |
| Geometry, memory ledger, kernel inventories, parity harness against the donor server | [m0/](m0/) |
| External reference clone | [BASALT-REFERENCE.md](BASALT-REFERENCE.md) |

The `m` prefixes are the milestones of the port's first versions and are kept so the records keep their dates and paths.
