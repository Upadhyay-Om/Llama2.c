# llama2.c_mine

A modular refactor of [karpathy/llama2.c](https://github.com/karpathy/llama2.c) (MIT) in C.
CPU-only, small, and built as a benchmark-driven optimization playground.

> **Baseline (stories15M, 6 threads):** **437.7 decode tok/s** · **452.5 prefill tok/s** · **11.06 ms TTFT** · **2.28 ms/token TPOT**

> **After `#pragma omp simd reduction(+:val)` in `matmul` (5-run medians):** **6 threads: 471.1 decode tok/s** (baseline 437.7) · **1 thread: 219.5 decode tok/s** (baseline 98.6)

> **Optimization 2 — Precomputed RoPE sin/cos table (5-run medians):** **6 threads: 496.5 decode tok/s** (471.1 → 496.5) · **1 thread: 334.0 decode tok/s** · prefill **499.1 tok/s** · TTFT **10.03 ms**

## Benchmarks

Prompt `"Once upon a time"` (5 tokens), `n_gen = 64`, greedy sampling (temp `0`, top-p `1`, seed `42`).
All weights are fp32 (no quantization yet). Values are medians of 5 sequential runs per configuration;
decode min–max is across those 5 runs. Full protocol in [Benchmark methodology](#benchmark-methodology).

**Limitations:** prefill and TTFT use only a 5-token prompt, and decode covers only
positions 5–67, so longer runs may be slower.

### Optimization log

| # | Optimization | 6T decode tok/s | Profile / note | Parity |
|---:|---|---:|---|---|
| 0 | Baseline | 437.7 | final 58.6%, ffn 26.3%, qkv 9.8% | — |
| 1 | `#pragma omp simd reduction` in `matmul` | 471.1 | 1T: 98.6 → 219.5 | output unchanged |
| 2 | **Precomputed RoPE sin/cos table** | **496.5** | rope 0.0194 → 0.0026 ms/fwd (0.9% → 0.1%) | byte-identical greedy + sampled |

1-thread medians are host-load sensitive across sessions (98.6 baseline → 219.5 →
334.0 after optimization 2; in-session pre-opt-2 baseline measured 315.6); use the
6-thread medians for optimization deltas.

### stories15M.bin

| Threads | Prefill tok/s | TTFT ms | Decode tok/s | Decode min–max | TPOT ms/token | e2e ms | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99.8 | 50.12 | 98.6 | 93.9–101.2 | 10.14 | 688.98 | 92.9 | 100.1 |
| 4 | 343.9 | 14.55 | 336.9 | 330.1–355.9 | 2.97 | 202.15 | 316.6 | 341.3 |
| **6 (Baseline)** | **452.5** | **11.06** | **437.7** | **422.0–457.5** | **2.28** | **155.01** | **412.9** | **445.1** |
| 8 | 438.4 | 11.42 | 410.2 | 404.7–431.2 | 2.44 | 165.21 | 387.4 | 417.6 |
| 12 | 286.8 | 17.46 | 312.4 | 290.4–337.2 | 3.20 | 214.07 | 299.0 | 322.3 |

**What this shows:** 6 threads is fastest, mapping one OpenMP thread to each of the
6 physical cores (`OMP_PLACES=cores`). Possible causes for the scaling shape include
unused bandwidth at 4 threads and SMT contention or barrier overhead at 8 and 12
threads. Effective weight reads are about 26-27 GB/s at 6 threads. Whether memory or
the kernel is the limit is not yet confirmed. Variance is real on this shared host
(powersave governor, fluctuating background load); compare medians, not single runs.

### stories42M.bin

| Threads | Prefill tok/s | TTFT ms | Decode tok/s | Decode min–max | TPOT ms/token | e2e ms | Output tok/s | Total tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33.0 | 151.37 | 32.4 | 32.1–33.2 | 30.89 | 2098.32 | 30.5 | 32.9 |
| 4 | 124.4 | 40.22 | 118.6 | 105.5–121.1 | 8.43 | 572.01 | 111.9 | 120.6 |
| **6 (Baseline)** | **168.0** | **29.78** | **162.7** | **156.5–165.3** | **6.15** | **416.66** | **153.6** | **165.6** |
| 8 | 133.2 | 37.55 | 136.0 | 117.9–139.7 | 7.35 | 493.97 | 129.6 | 139.7 |
| 12 | 142.7 | 35.06 | 123.3 | 55.1–143.2 | 8.11 | 549.12 | 116.5 | 125.7 |

**What this shows:** The same shape as stories15M, with a larger drop at 8 threads.
Possible causes include SMT contention or barrier overhead at those thread counts.
Effective weight reads are about 26-27 GB/s at 6 threads. Whether memory or the kernel
is the limit is not yet confirmed. The 12-thread row includes a 55.1 tok/s outlier
during a host-load spike (load average ~5.8), widening its min–max; its median is still
below 6 threads.

### Forward profiling

Built with `make profile` (`-DPROFILE`) and run on `stories15M.bin` with the same
prompt and `n_gen = 64` (68 timed forwards):

```bash
make profile
OMP_NUM_THREADS=6 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bench/bench-profile stories15M.bin tokenizer.bin "Once upon a time" 64
```

| Phase | 6 threads ms/fwd | % total |
|---|---:|---:|
| norm (attention) | 0.0019 | 0.1% |
| qkv | 0.1960 | 9.8% |
| rope | 0.0026 | 0.1% |
| attention | 0.0220 | 1.1% |
| wo | 0.0661 | 3.3% |
| ffn | 0.5274 | 26.4% |
| final (rmsnorm + logits) | 1.1804 | 59.1% |
| **total per forward** | **1.9965** | **100.0%** |

That 6-thread profile run reported decode **497.1 tok/s**, prefill **502.5 tok/s**,
TTFT **9.96 ms**, TPOT **2.01 ms/token**, e2e **136.71 ms**. Before the RoPE table,
the same 6-thread phase measured rope 0.0194 ms/fwd (0.9%).

**What this shows:** matmul-dominated phases (`qkv` + `wo` + `ffn` + `final`) account
for ~98% of forward time; `final` (the 32000-wide logits matmul) alone is ~59%.
These are single-invocation timings, not 5-run medians, and profiling adds timer
overhead; use them for relative phase attribution, not as headline throughput.

### Test environment

| Item | Value |
|---|---|
| Date | 2026-12-28 |
| CPU | AMD Ryzen 5 5625U with Radeon Graphics (6 cores / 12 threads, x86_64) |
| Compiler | GCC 15.2.0 (`gcc (Ubuntu 15.2.0-4ubuntu4) 15.2.0`) |
| Build flags | `-Iinclude -O3 -march=native -fno-math-errno -Wall -Wextra -fopenmp -lm` |
| Thread pinning | `OMP_NUM_THREADS=1/4/6/8/12 OMP_PROC_BIND=close OMP_PLACES=cores` |
| Frequency / load | `powersave` governor: ~2.1 GHz idle, ~3.3–4.0 GHz under load; host load avg ~2.6–5.8 during sweep |
| Commit | `1fbcee8` |
| OS | Linux (Ubuntu) |

## Project structure

```
.
├── makefile          # run, bench, bench-micro, profile, clean
├── include/          # model.h, tokenizer.h, sample.h
├── src/
│   ├── main.c        # CLI entry point (generate / chat)
│   ├── model.c       # checkpoint loading, weights, forward pass, matmul
│   ├── tokenizer.c   # BPE tokenizer load / encode / decode
│   ├── sample.c      # greedy, top-p sampling, RNG
│   ├── generate.c    # generation / chat loops
│   └── utils.c       # helpers
├── bench/
│   ├── bench.c       # end-to-end benchmark (TTFT, prefill, decode, TPOT, e2e)
│   ├── microbench.c  # per-shape matmul microbenchmark
│   └── compat.h      # prototype shim for bench builds
├── stories15M.bin    # model checkpoint (download separately)
├── stories42M.bin    # model checkpoint (download separately)
├── tokenizer.bin     # tokenizer (download separately)
└── README.md
```

Build artifacts (`run`, `bench/bench`, `bench/bench-micro`) and model files are not
tracked in git.

## Setup

### Download models & tokenizer

Model checkpoints and the tokenizer are not committed. Download them into the
repository root (next to the binaries):

```bash
# TinyStories checkpoints (Hugging Face: karpathy/tinyllamas)
curl -L -O https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin    # ~58 MB, baseline
curl -L -O https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin    # ~159 MB, optional
curl -L -O https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin   # ~418 MB, optional

# Llama 2 tokenizer in llama2.c binary format (~424 KB)
curl -L -O https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin
```

Alternatively use `wget` or download from
[tinyllamas on Hugging Face](https://huggingface.co/karpathy/tinyllamas) and
[tokenizer.bin upstream](https://github.com/karpathy/llama2.c/blob/master/tokenizer.bin).
If files are elsewhere, pass explicit paths:
`./run path/to/model.bin -z path/to/tokenizer.bin`.

### Build

```bash
make run          # build ./run
make bench        # build ./bench/bench
make bench-micro  # build ./bench/bench-micro
make clean        # remove binaries
```

## Usage

```bash
# Generate text
./run stories15M.bin -i "Once upon a time" -n 128

# Recommended benchmark: 6 threads (one per physical core)
OMP_NUM_THREADS=6 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bench/bench stories15M.bin tokenizer.bin "Once upon a time" 64

# Full thread-scaling check (also try 1, 4, 8, 12)
for T in 1 4 6 8 12; do
  OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores \
    ./bench/bench stories42M.bin tokenizer.bin "Once upon a time" 64
done

# Per-shape matmul microbenchmark
OMP_NUM_THREADS=6 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bench/bench-micro stories15M.bin
```

## Benchmark methodology

- **Command:** `OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores ./bench/bench <model> tokenizer.bin "Once upon a time" 64`
- **Workload:** prompt = 5 tokens, `n_gen = 64`, greedy (`temp=0`, `top-p=1`, seed `42`).
- **Repetition:** each `bench` invocation performs a built-in warmup generation. Before
  each model's sweep, a short discarded CPU pre-warm let the `powersave` governor reach
  steady clock; then 5 timed runs per thread count were executed sequentially (never in
  parallel). Reported values are medians; `min–max` is decode range across the 5 runs.
- **Build:** clean rebuild of `bench/bench` from `make bench`; no compiler warnings.
- **Definitions:** `decode = (n_gen - 1) / t_decode`, `output tok/s = n_gen / (t_end - t_start)`,
  `TPOT = t_decode / (n_gen - 1)`, `TTFT = time to first logits`.
- **Caveat:** shared desktop host with fluctuating load; single runs can vary by tens of
  percent. Re-run the sweep on an idle machine before comparing small deltas.

## Requirements

- Linux (x86_64 tested) and a C compiler with OpenMP support (GCC 15.2.0 used here)
- GNU `make`
- ~230 MB disk for `stories15M.bin` + `stories42M.bin` + `tokenizer.bin`
- Model files in llama2.c `.bin` format and matching Llama 2 tokenizer

## Planned optimizations

- Compiler flags/OpenMP
- RoPE tables
- fp16 / Q8_0 / Q4_K quantization
- KV-cache quantization
- SIMD matmul
- Threadpool tuning
- Matmul fusion
- Batched prefill
- Flash attention
- Speculative decoding
- Prefix caching
- Continuous batching

## Attribution and license

Derived from [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy,
released under the **MIT License**. See the upstream repository for the original source
and license text. This fork keeps the educational, dependency-free C spirit of the
original while adding benchmarking and optimization experiments.
