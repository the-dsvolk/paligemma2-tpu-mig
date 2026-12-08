# Migrating PaliGemma 2 training from GPU to TPU

[Home](README.md) · [TPU v7x vs GB200](tpu-v7x-vs-gb200.md)

## The job

The task was to migrate an open-source PaliGemma 2 fine-tuning script from NVIDIA GPUs to Google Cloud TPU v7x, using TorchTPU (PyTorch on TPU) rather than rewriting it in JAX. The model, data pipeline, hyperparameters and throughput metrics had to stay the same, so TPU runs compare directly with GPU runs of the same script.

- **Model:** [`google/paligemma2-3b-pt-224`](https://huggingface.co/google/paligemma2-3b-pt-224), loaded through Hugging Face Transformers. A SigLIP vision encoder (about 0.4B parameters) turns a 224×224 image into 256 image tokens, and a Gemma 2 2B decoder (26 layers) reads those tokens plus the text.
- **Dataset:** the public Waymo Open Dataset, streamed from Cloud Storage with LitData.
- **Starting point:** Google's Apache-2.0 PaliGemma fine-tuning script, grown into a custom PyTorch training loop on Hugging Face Accelerate, with optional GPU tuning: `torch.compile` on the decoder layers, FP8 through NVIDIA Transformer Engine, and fused AdamW.
- **Target:** Cloud TPU v7x on GKE, one host (4 chips, 8 TensorCores) and a 4-host slice (16 chips), from the public TorchTPU release container.

## What the code was, and what it became

| Area | GPU code (before) | TPU code (after) | Why |
|---|---|---|---|
| Accelerator | NVIDIA H100, B200 and GB200 | Cloud TPU v7x, 2 TensorCores per chip | The migration target |
| Base container | NVIDIA CUDA PyTorch image, multi-arch (GB200 hosts are Arm) | Public TorchTPU image `torch-tpu:0.3.0-rc1` (Python 3.14, torch 2.14, transformers 5.x), pinned by tag; amd64 only | TorchTPU ships as a container; `:latest` moves and flags change between releases |
| Dependency install | `pip install -r requirements.txt` | Same, constrained to the versions already in the base image | Keeps pip from replacing torch, torch_tpu, libtpu or transformers |
| TPU runtime | (none) | libtpu upgraded from 0.0.50 (in the base image) to 0.0.54 | The newer libtpu was faster on this model |
| Device | CUDA through Accelerate | `torch.device("tpu")`; peak FLOP/s from `torch.tpu.get_device_properties()` | TorchTPU device API |
| Training loop | Hugging Face Accelerate (`prepare`, `accumulate`, `backward`) | Plain PyTorch loop with explicit gradient accumulation | Accelerate's CUDA and NCCL paths don't apply; fewer layers between the loop and the compiler |
| Processes | One per GPU | One per TensorCore, 8 per host | Each TensorCore is a separate device |
| Launch | `torchrun` from a cluster job launcher | `python -m torch.tpu.distributed` writes the topology and rendezvous variables, then `torchrun`; one Kubernetes Indexed Job pod per host | TorchTPU needs the slice topology before start-up |
| Data parallelism | DDP over NCCL, wrapped by Accelerate | One compiled `all_reduce` (average) over all gradients after backward | DDP gave NaN gradients on this TorchTPU release (see below) |
| Compilation | Eager by default; optional `torch.compile` per decoder layer (Inductor, `dynamic=True`) | `torch.compile(backend="tpu", fullgraph=True, dynamic=False)` on forward plus loss (backward via AOTAutograd), on the gradient `all_reduce` (multi-device), and on gradient clip plus AdamW: three compiled programs per step | XLA runs best on a few large static graphs |
| Precision | BF16 weights through Accelerate, TF32 matmuls; optional FP8 on the Gemma MLP layers through Transformer Engine | BF16 weights with BF16 autocast; no FP8 | Transformer Engine is CUDA-only; FP8 on v7x not tried yet |
| Padding | Pad to the longest sample in each batch | Pad every sample to a fixed length (320 tokens, just above the longest sample) | A new sequence length would trigger a new compile |
| Image-feature merge | Hugging Face `masked_scatter` | `gather` plus `torch.where`, same values and gradients | `masked_scatter`'s backward has a data-dependent output size, which TorchTPU can't compile |
| Host syncs | Hugging Face checks the image-token count with `.item()` on every forward | Bypassed by the custom image merge; `TRANSFORMERS_DISABLE_TORCH_CHECK=1` disables `transformers` runtime checks under compile | `.item()` forces a device-to-host sync every step and splits the graph |
| Loss | `outputs.loss` from Hugging Face: language-model head and cross-entropy at every position | Custom loss that starts the language-model head at the last image position | Image positions never have labels, so the loss is identical, and the 257,216-wide vocabulary logits for the image positions are never computed |
| Activation checkpointing | On: full, or selective with FP8 | Off | Crashed the TorchTPU compiler (see below) |
| Optimizer | AdamW (optionally the fused CUDA kernel); Accelerate gradient clipping; Hugging Face linear warmup and decay scheduler | Fused AdamW (`fused=True`, `capturable=True`), learning rate held in a device tensor and updated in place; same linear schedule computed on the host | A Python-float learning rate would be baked into the compiled program and force a recompile each time it changes; fused AdamW cuts optimizer step time |
| Model checkpoints | Async distributed checkpoints to cloud storage (NVIDIA Resiliency Extension) | Removed | Out of scope for a throughput port; CUDA-specific |
| Fault tolerance | NVIDIA Resiliency Extension heartbeats | Removed | CUDA-specific |
| Experiment tracking | Weights & Biases | No-op tracer that keeps the call sites; metrics go to the job log | The W&B client in use didn't support Python 3.14 yet |
| Data loading | LitData streaming, 4 worker processes | Same LitData pipeline, 0 worker processes plus a background prefetch thread | Workers forked after TPU start-up can grab the libtpu lockfile; a background thread overlaps data prep with the device step without forking |
| Metrics | Samples/s, and TFLOP/s per device counted as 7 × parameters × 512 tokens | Samples/s, plus samples/s per chip, non-padding tokens/s, and TFLOP/s counted as 6 × parameters × padded length (7× with recompute) with MFU against the device's peak; compile warm-up steps excluded | Samples/s per chip is the number that compares across platforms; TFLOP/s depends on each side's padding and recompute |
| MFU | ~15% stock / ~23% tuned on GB200 (4 GPUs); ~19% stock / ~27% tuned on H100 (8 GPUs) | ~36% on TPU v7x (4 chips; ~35% counting the vision tower at 256 tokens) | Same formula on both sides (6 × parameters × sequence length against dense BF16 peak, ~306 tokens on GPU vs 320 padded on TPU; tuned GPU runs use FP8 on the MLP layers). Full-step compilation, no recomputation, prefix-sliced loss, fused AdamW and background prefetch drive the TPU figure |
| Tests | None for the training loop | CPU tests: loss and gradients match Hugging Face, every parameter gets a gradient, the compiled step is one graph with static shapes and no host syncs | A silent graph break or host sync costs speed without failing the run |
| Size of the training script | About 1,250 lines, plus a 2,000-line checkpoint module | About 600 lines, plus an 80-line loss module | Less to carry to a new backend |

## What stayed the same

- Model weights and Hugging Face model classes (`PaliGemmaForConditionalGeneration`, `PaliGemmaProcessor`).
- Prompt format, tokenizer and image processing.
- Dataset and LitData streaming from Cloud Storage.
- YAML config with command-line `--set` overrides.
- Hyperparameters: learning rate, AdamW betas and weight decay, gradient clipping at 1.0, linear warmup and decay.
- Samples per second as the headline metric, measured the same way on both platforms.

## The training step on TPU

Each step runs three compiled programs. The host only feeds batches and, every few steps, reads the loss.

1. **Host:** a background thread pulls and pads the next batch to the fixed length while the TPU runs; the main thread copies it to the TPU (pixel values as BF16).
2. **Program 1, forward and backward:** merge image features into the text embeddings, run the Gemma 2 decoder, apply the language-model head to text positions only, compute cross-entropy, and run the backward generated from the same graph.
3. **Program 2, gradient all-reduce:** average every gradient across all TensorCores. Marking it SPMD-safe (`torch.tpu.distributed.spmd_safe`) lets XLA fuse the collectives into one program.
4. **Program 3, optimizer:** clip gradients and apply AdamW, reading the learning rate from a device tensor.
5. **Host:** write the next learning rate into that tensor. Read the loss and token count only on logging steps, so non-logging steps have no device-to-host syncs.

## Issues hit along the way

All on the public TorchTPU 0.3.0-rc1 release.

- **Activation checkpointing crashes the compiler.** With checkpointing on, compilation aborted on a fusion in a Gemma 2 decoder layer's RMSNorm (`Check failed: rank == best_window_bounds_in_chunks.size() Cannot find a valid window`), with both libtpu 0.0.50 and 0.0.54. A minimal Gemma 2 reproduction also failed at some shapes without checkpointing, so the trigger looks shape-dependent. Checkpointing stays off, which caps the batch that fits in HBM.
- **DDP produces NaN gradients.** With `DistributedDataParallel`, the first optimizer step turned the weights to NaN, compiled or eager, at any bucket size. An explicit `torch.distributed.all_reduce` over the same gradients trains correctly, and was also faster.
- **Every host gets `NODE_RANK` 0 on GKE.** `torch.tpu.distributed` ranks hosts by the coordinates of their TPU devices, but each pod sees only its own chips and reports `[0, 0, 0]`, so every host becomes node 0 and the rendezvous hangs. The fix is to set `NODE_RANK` from the Indexed Job's completion index.
- **Hugging Face PaliGemma syncs with the host under compile.** `get_placeholder_mask` calls `.item()` on the image-token count. Without `fullgraph` that splits the forward into several graphs; with it, the step syncs every iteration. Setting `TRANSFORMERS_DISABLE_TORCH_CHECK=1` avoids the sync, and the custom image merge bypasses `get_placeholder_mask` altogether; a test asserts the compiled graph has no host syncs.
- **The base image ships an older libtpu.** Installing a newer libtpu on top of the pinned image was faster on this model.
- **Forked data-loader workers and libtpu.** Workers forked after the TPU starts can re-acquire the libtpu lockfile, so the port runs with zero worker processes and overlaps batch prep with a background prefetch thread instead. Workers started with `spawn` should also avoid the lockfile issue; not tried yet.

## Results

Full throughput results are not published yet.

## References

- [PaliGemma 2 paper](https://arxiv.org/abs/2412.03555) and [model card](https://huggingface.co/google/paligemma2-3b-pt-224).
- [Hugging Face PaliGemma documentation](https://huggingface.co/docs/transformers/model_doc/paligemma).
- [TorchTPU](https://github.com/google-pytorch/torch_tpu).
- [Cloud TPU7x (Ironwood)](https://docs.cloud.google.com/tpu/docs/tpu7x).
