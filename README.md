# MeltKV

**MeltKV: Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs**

Accepted to appear in ICCAD 2026.

**Language:** C++/CUDA (fused kernels) + Python

## Overview

Long-context LLMs make KV caches dominate memory and latency. Existing vector quantization (VQ) methods compress KV caches to sub-4-bit levels, but often overlook memory alignment and decoding speed.

**MeltKV** is a memory–latency co-optimized KV cache quantization framework. It adaptively assigns bit-widths to grouped key channels and packs indices into standard data types (`uint8` / `uint16`), removing redundant bits. Head-wise codebook sharing further reduces codebook size while preserving accuracy.

At comparable perplexity, MeltKV achieves **48.1% lower memory** and **52.9% lower latency** than state-of-the-art VQ methods, while supporting compression down to **1 bit**.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="MeltKV overview">
</p>

## Layout × bit

| `--layout` | `--bit-setting` | Key tiers | M | Codebook | Fused decode |
|------------|-----------------|-----------|---|----------|--------------|
| `mid` | `2bit` | low+mid+high | 32 | `llama3_2bit.pt` | `multi` |
| `mid` | `1bit` | low+mid+high | 16 | `llama3_1bit.pt` | `off` |
| `nomid` | `2bit` | low+high | 32 | `llama3_nomid.pt` | `nomid` |
| `nomid` | `1bit` | low+high | 16 | `llama3_nomid_1bit.pt` | `nomid` |

- Accuracy path: `--decode-mode off` (dequant + SDPA; usually `--quant-rope pre`).
- Fused kernels: `--decode-mode multi|nomid` (skip FP16 KV materialization). `multi` supports M=32 only.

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

Set the HuggingFace model path in `configs/llama-3.1-8b.json` (`folder`), or pass `--model-path`. Place datasets under `datasets/`.

**Codebooks** live in `codebooks/` and are chosen from `--layout` × `--bit-setting` (see table above). Training follows Coupled Quantization (CQ) [Zhang et al., 2024].

**CUDA kernels** (optional):

```bash
cd kernels && python setup.py install          # multi
cd kernels/nomid && python setup.py install    # nomid
```

## Usage

```bash
# WikiText-2 PPL (change --layout / --bit-setting as needed)
python evaluate.py -f llama-3.1-8b.json -d wikitext-2-raw-v1 \
  --layout mid --bit-setting 2bit --half -p evaluation

# LongBench: --num-samples N (first N); N <= 0 = full split
python evaluate.py -f llama-3.1-8b.json -d trec \
  --layout mid --bit-setting 2bit --decode-mode off --quant-rope pre --half \
  -p evaluation --prefill-length 8192 --num-samples 4

# Fused decode example (mid × 2bit → multi)
python evaluate.py -f llama-3.1-8b.json -d trec \
  --layout mid --bit-setting 2bit --decode-mode multi --half \
  -p evaluation --prefill-length 8192 --num-samples 4
```

Baseline FP16: same command with `-p baseline` and without `--layout` / `--bit-setting`.

## Citation

```bibtex
@inproceedings{MeltKV26,
  title={MeltKV: Memory-Aligned KV Cache Compression via Variable-Bit Packed Vector Quantization for Long-Context LLMs},
  author={Jiyun Han, Seongjoon Cho and Seungkyu Choi},
  booktitle={ICCAD},
  year={2026}
}
```

```bibtex
@inproceedings{wang2025million,
  title={MILLION: Mastering Long-Context LLM Inference Via Outlier-Immunized KV Product Quantization},
  author={Wang, Zongwu and Xu, Peng and Liu, Fangxin and Hu, Yiwei and Sun, Qingxiao and Li, Gezi and Li, Cheng and Wang, Xuan and Jiang, Li and Guan, Haibin},
  booktitle={DAC},
  year={2025}
}
```

## License

GPL-3.0 (see `LICENSE`).
