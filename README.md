## MeltKV
MeltKV: Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs

<<<<<<< HEAD
Accepted to appear in ICCAD 2026.

## Overview
=======
## Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs

ICCAD 2026 · Official implementation
>>>>>>> 8dca4a4 (Add fused CUDA decode paths, LongBench, and nomid codebook.)

Long-context LLMs make KV caches dominate memory and latency. Existing vector quantization (VQ) methods compress KV caches to sub-4-bit levels, but often overlook memory alignment and decoding speed.

**MeltKV** is a memory–latency co-optimized KV cache quantization framework. It adaptively assigns bit-widths to grouped key channels and packs indices into standard data types (`uint8` / `uint16`), removing redundant bits. Head-wise codebook sharing further reduces codebook size while preserving accuracy.

At comparable perplexity, MeltKV achieves **48.1% lower memory** and **52.9% lower latency** than state-of-the-art VQ methods, while supporting compression down to **1 bit**.

**Language:** C++/CUDA (fused kernels) + Python

## Overview

Long-context LLMs make KV caches dominate memory and latency. Existing vector quantization (VQ) methods compress KV caches to sub-4-bit levels, but often overlook memory alignment and decoding speed.

**MeltKV** is a memory–latency co-optimized KV cache quantization framework. It adaptively assigns bit-widths to grouped key channels and packs indices into standard data types (`uint8` / `uint16`), removing redundant bits. Head-wise codebook sharing further reduces codebook size while preserving accuracy.

At comparable perplexity, MeltKV achieves **48.1% lower memory** and **52.9% lower latency** than state-of-the-art VQ methods, while supporting compression down to **1 bit**.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="MeltKV overview">
</p>

## Results

WikiText-2 perplexity on **LLaMA-3-8B** (context length 8192):

| Method | PPL ↓ |
|--------|------:|
| Baseline | 5.54 |
| MeltKV 2-bit | 6.09 |
| MeltKV 1-bit | 9.89 |

## Setup

```bash
conda create -n meltkv python=3.12
conda activate meltkv
pip install -r requirements.txt
```

Set the HuggingFace LLaMA path in `configs/llama-3.1-8b.json` (`folder`), or pass `--model-path`. Place evaluation datasets under `datasets/`.

### Codebooks

Shipped under `codebooks/`:

| File | Setting | Layout |
|------|---------|--------|
| `llama3_2bit.pt` | `-M 32 --bit-setting 2bit` | low/mid/high (6/8/10), key_hpg=2 |
| `llama3_1bit.pt` | `-M 16 --bit-setting 1bit` | low/mid/high (6/8/10), key_hpg=2 |
| `llama3_nomid.pt` | `-M 32 --bit-setting nomid` | low/high (6/10), key_hpg=8 |

<<<<<<< HEAD
> Codebook training follows Coupled Quantization (CQ) [Zhang et al., 2024]. 
=======
Codebook training follows Coupled Quantization (CQ) [Zhang et al., 2024].

### CUDA kernels (optional)

Prefill / dequant+SDPA works without compiling. Fused token-by-token decode needs the prebuilt extensions under `kernels/` (or rebuild):

| Mode | Binding | Tiers |
|------|---------|-------|
| `multi` | `kernels/bindings*.so` | 6 + 8 + 10 |
| `nomid` | `kernels/nomid/bindings*.so` | 6 + 10 |

```bash
cd kernels && python setup.py install          # multi
cd kernels/nomid && python setup.py install    # nomid
```
>>>>>>> 8dca4a4 (Add fused CUDA decode paths, LongBench, and nomid codebook.)

## Usage

```bash
# Baseline (FP16)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  --half -p baseline

# MeltKV 2-bit (M=32, dequant+SDPA)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  -M 32 --nbits 8 --half --bit-setting 2bit -p evaluation

# MeltKV 1-bit (M=16, dequant+SDPA)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  -M 16 --nbits 8 --half --bit-setting 1bit -p evaluation

# Fused kernel decode — multi (6/8/10), M=32
python evaluate.py -f llama-3.1-8b.json -d trec \
  -M 32 --half --bit-setting 2bit -p evaluation --decode-mode multi \
  --prefill-length 8192 --num-samples 4

# Fused kernel decode — nomid (6/10), M=32
python evaluate.py -f llama-3.1-8b.json -d trec \
  -M 32 --half --bit-setting nomid --codebook codebooks/llama3_nomid.pt \
  -p evaluation --decode-mode nomid --prefill-length 8192 --num-samples 4

# LongBench pre-RoPE (no fused kernel): 1-bit M=16
python evaluate.py -f llama-3.1-8b.json -d trec \
  -M 16 --half --bit-setting 1bit --quant-rope pre --decode-mode off \
  -p evaluation --prefill-length 8192 --num-samples -1
```

<<<<<<< HEAD
> LongBench support is being cleaned up and will be added soon.

> Built upon [MILLION](https://github.com/ZongwuWang/MILLION) (DAC'25).
=======
`--decode-mode multi|nomid` runs post-RoPE fused attention on packed indices (no FP16 KV materialization). `--decode-mode off` with `--quant-rope pre` uses the LongBench pre-RoPE SDPA path.
>>>>>>> 8dca4a4 (Add fused CUDA decode paths, LongBench, and nomid codebook.)

## Citation

```bibtex
@inproceedings{MeltKV26,
  title={MeltKV: Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs},
  author={Jiyun Han, Seongjoon Cho and Seungkyu Choi},
  booktitle={ICCAD},
  year={2026}
}
```

## License

GPL-3.0 (see `LICENSE`), following MILLION.
