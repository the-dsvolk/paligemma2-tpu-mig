# PaliGemma 2 on Cloud TPU

Notes from migrating an open-source PaliGemma 2 fine-tuning script from NVIDIA GPUs to Google Cloud TPU v7x (Ironwood) with TorchTPU, PyTorch's TPU backend.

## Pages

- [TPU v7x vs GB200: hardware comparison](tpu-v7x-vs-gb200.md). Peak compute, memory, interconnect and machine shapes for the two chips, from public datasheets.
- [Migrating PaliGemma 2 training from GPU to TPU](gpu-to-tpu-migration.md). What the GPU code did, what the TPU code does instead, and why each change was needed.

## Status

Throughput results are not published yet.

## About

A personal project. Everything here comes from public sources: vendor documentation, open-source code, and public software releases. Not affiliated with or endorsed by Google or NVIDIA.
