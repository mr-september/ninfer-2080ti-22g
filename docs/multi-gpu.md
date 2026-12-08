# Multi-GPU

One model per card runs as independent instances (data parallelism). Inkling-2-Mini can additionally place its vision tower and DSpark drafter on a second card. Layer splitting across cards (pipeline parallelism) for Qwen is a design note only: it has not been run on two cards.

## Independent instances

An Engine binds to one device (`--device N`, default `0`) and owns its streams, KV cache and arenas. Run one process per card on distinct ports and put a reverse proxy in front for `/v1/chat/completions` or `/v1/messages`:

```bash
./build/release/apps/ninfer-serve models/qwen3_8_27b.ninfer --device 0 --port 8080 &
./build/release/apps/ninfer-serve models/qwen3_8_27b.ninfer --device 1 --port 8081 &
```

`CUDA_VISIBLE_DEVICES` renumbers the devices a process sees and `--device` indexes that set; `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes the order match `nvidia-smi`.

## Inkling-2-Mini on two cards

`--vision-device N` and `--dspark-device N` put the vision tower and the DSpark drafter on device `N`; `--device-link auto|host|peer` chooses how the target's hidden states reach the drafter. The second card buys memory, not speed (decode 4 to 5% slower with the drafter remote), and it is what lets DSpark run at the full 262,144-token context. Rules, the 256k plans and link status are in [CLI: Devices](cli.md#devices) and [256k context](cli.md#256k-context); the design record is [port/m7/multi-device.md](../port/m7/multi-device.md).

## Pipeline parallelism for Qwen (design note)

Tensor parallelism needs two all-reduces per layer, 128 barriers per decode token on the 64-layer 27B; at about 15 us each over PCIe that is 1.9 ms per token (+20 to 40% decode time) and requires sharding every fused kernel. Pipeline parallelism splits the layers across cards and sends one hidden-state row (D = 5120, 10.24 KB) per token at the stage boundary, about 15 us, and leaves the single-card kernels unchanged. Tensor parallelism is rejected on PCIe topologies; pipeline parallelism is the candidate for pooling VRAM when a model does not fit one card.

Constraints for an implementation: the single-card Program path stays free of multi-device branches; a separate stage executor owns one `DeviceContext` per stage; each stage instantiates its own CUDA Graph, synchronized by cross-device events with peer access enabled. Validation needs two physical cards: `nvidia-smi topo -m`, single-card runs on the second card, and a concurrent two-server run without VRAM collision.
