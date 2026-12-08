# TPU v7x vs GB200: hardware comparison

_Peak specs from NVIDIA's Blackwell datasheet and Google Cloud's documentation, December 2026. Machine shapes are the Google Cloud VMs each chip is rented in._

[Home](README.md) · [GPU-to-TPU migration](gpu-to-tpu-migration.md)

## Summary

- **Per chip, TPU v7x is close to GB200.** Peak BF16 is 2,307 vs 2,500 TFLOP/s, HBM is 192 GiB vs 186 GB, and HBM bandwidth is 7.4 vs 8.0 TB/s. On compute and bandwidth, v7x is about 92% of GB200, and usable HBM is about the same.
- **For jobs that fit inside one NVLink domain (up to 72 GPUs), GB200 has the edge.** Inside an NVL72 rack, every GPU reaches every other at 1.8 TB/s through NVLink switches. On v7x, each chip's 1.2 TB/s is split across links to its neighbors in a 3D torus. GB200 also reaches host memory much faster (cache-coherent NVLink-C2C instead of PCIe), supports FP4, and runs the native CUDA stack.
- **For jobs far larger than 72 chips, v7x may have the edge.** Past 72 GPUs, GB200 traffic leaves NVLink for the network at 400 Gbps per GPU. v7x keeps its 1.2 TB/s inter-chip interconnect (ICI) across the whole slice, up to a 9,216-chip pod. This is an argument from specs, not from measured scaling.

All FLOP/s figures are **dense peak**. NVIDIA headlines 2:4 structured-sparsity numbers, which are 2× the dense figures below and rarely apply to training. "Per chip" means one Blackwell GPU for GB200 and one TPU chip for v7x.

## Per chip

| | GB200 (per Blackwell GPU) | TPU v7x (Ironwood) |
|---|---|---|
| **Compute** | | |
| Architecture | Blackwell (2024), TSMC 4NP, 2 dies | Ironwood (2025), 2 chiplets |
| Peak BF16 | 2,500 TFLOP/s | 2,307 TFLOP/s |
| Peak FP8 | 5,000 TFLOP/s | 4,614 TFLOP/s |
| Peak FP4 | 10,000 TFLOP/s | Not supported (FP8 is the lowest) |
| Peak TF32 | 1,250 TFLOP/s | Not published |
| Compute-bound above (BF16 FLOPs per HBM byte) | ~313 | ~313 |
| **Memory** | | |
| HBM capacity | 186 GB HBM3e | 192 GiB HBM3e (physical) |
| HBM bandwidth | 8.0 TB/s | 7.38 TB/s |
| Devices the framework sees per chip | 1 | 2 (one TensorCore per chiplet, 96 GiB each) |
| Link to host memory | NVLink-C2C to a Grace CPU, 900 GB/s per Grace (shared by 2 GPUs), cache-coherent | PCIe (rate not published) |
| **Interconnect** | | |
| Scale-up link per chip (bidirectional) | NVLink 5, 1,800 GB/s | ICI, 1,200 GB/s |
| Scale-up domain | 72 GPUs (NVL72 rack, 18 machines), switched | Whole slice, up to a 9,216-chip pod, 3D torus |
| HBM inside one scale-up domain | 13.4 TB | Up to ~1.7 PiB (full pod) |
| Network beyond that domain, per chip (Google Cloud) | 400 Gbps, RDMA over RoCE | 100 Gbps data-center network, used only between slices |
| **Power** | | |
| Max power per chip | Up to 1,200 W | Not published |

## Per machine (Google Cloud VM)

Both machines have 4 accelerators, so per-machine and per-chip ratios are the same.

| | GB200 (`a4x-highgpu-4g`) | TPU v7x (`tpu7x-standard-4t`) |
|---|---|---|
| Accelerators | 4 GPUs + 2 Grace CPUs | 4 chips (8 TensorCores) |
| Peak BF16 | 10.0 PFLOP/s | 9.2 PFLOP/s |
| Peak FP8 | 20.0 PFLOP/s | 18.5 PFLOP/s |
| HBM | 744 GB | 768 GiB |
| HBM bandwidth | 32 TB/s | 29.5 TB/s |
| vCPUs | 140 (Arm, Grace) | 224 (x86) |
| Host RAM | 884 GB | 960 GB |
| Max network bandwidth | 2,000 Gbps (4 × 400 Gbps RDMA + 400 Gbps host) | 400 Gbps (traffic inside a slice uses ICI instead) |

## Host memory and topology

HBM is effectively equal between the two chips. They differ in how fast each chip reaches host memory and in how bandwidth behaves across machines.

### Host memory: similar size, but GB200 reaches it much faster

- A GB200 machine has 884 GB of host RAM; a v7x machine has 960 GB.
- On GB200, Grace CPU memory is cache-coherent with the GPUs over NVLink-C2C at 900 GB/s per Grace CPU, shared by its two GPUs.
- v7x hosts connect to their four chips over PCIe. Google doesn't publish the rate; PCIe Gen5 x16 tops out at 128 GB/s.
- This matters when offloading optimizer state or activations to host RAM. Activation offload is the main alternative to recomputing activations in the backward pass.

### Across machines: different topologies

- **GB200 NVL72** pools 13.4 TB of HBM in one switched domain where any GPU reaches any other at 1.8 TB/s. That suits all-to-all traffic such as tensor or expert parallelism. Past 72 GPUs, bandwidth drops to 400 Gbps per GPU.
- **v7x** has less bandwidth per chip (1.2 TB/s), split across links to its neighbors. But that bandwidth doesn't drop at a fixed size: it continues across the whole slice, which suits very large data-parallel (FSDP) jobs.

## Software

| | GB200 | TPU v7x |
|---|---|---|
| Programming model | CUDA | XLA, through JAX or PyTorch (TorchTPU) |
| PyTorch execution | Eager by default; `torch.compile` (Inductor, Triton kernels) optional | Eager works; `torch.compile(backend="tpu")` is the fast path |
| Shapes | Dynamic shapes are cheap | Static shapes preferred: every new shape is a new compile |
| Low precision | FP8 and FP4 through Transformer Engine | FP8 in hardware; BF16 is the usual training precision |
| Collectives | NCCL | XLA collectives over ICI (`tpu_dist` backend in TorchTPU) |

## Notes

- **GB200 vs B200.** GB200 is a superchip with two Blackwell GPUs and one Grace CPU. Each GPU may draw up to 1,200 W, against 1,000 W in an HGX B200, which is why GB200 is 2,500 BF16 TFLOP/s per GPU against B200's 2,250.
- **GB vs GiB.** NVIDIA's capacities are roughly what frameworks can allocate. Google's 192 GiB (about 206 GB) is physical, and the TPU runtime reserves part of it, so the two chips are effectively equal on usable HBM.
- **Derived rows.** "Compute-bound above" is BF16 peak ÷ HBM bandwidth. Per-machine FLOP/s and bandwidth are per-chip values × 4.

## Sources

- [NVIDIA Blackwell datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf): GB200 and B200 per-GPU specs.
- [NVIDIA HGX reference architecture](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html): B200 power.
- [Google Cloud GPU machine types](https://docs.cloud.google.com/compute/docs/gpus): A4X shape.
- [Google Cloud GPU network bandwidth](https://docs.cloud.google.com/compute/docs/gpus/gpu-network-bandwidth).
- [Cloud TPU7x (Ironwood)](https://docs.cloud.google.com/tpu/docs/tpu7x): v7x chip and `tpu7x-standard-4t` specs.
