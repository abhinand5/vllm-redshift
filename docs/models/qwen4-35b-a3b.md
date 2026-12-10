# Qwen4-35B-A3B on vllm-redshift: user guide

How to run [`Abhinand/Qwen4-35B-A3B-RedShift-6bpw`](https://huggingface.co/Abhinand/Qwen4-35B-A3B-RedShift-6bpw) on one
AMD Radeon AI PRO R9700 (`gfx1201`, RDNA4, 32 GiB) or NVIDIA Blackwell (`sm_120`, Beta — RTX 5090 / RTX PRO 6000), what
the defaults are, and what every switch costs. Numbers below include the `v0.6.0` RDNA4 `i8a8` WMMA prefill stack (`8,046 tok/s` 8K / `7,068 tok/s` 16K), the `v0.5.0` R9700 decode squeeze, the
16,378-token exact BF16 reference KLD suite, full zero-subsetting LiveCodeBench v6 (`n=454`), and Blackwell `sm_120`
32 GB validation; per-version history is in [`models/qwen4-35b-a3b/CHANGELOG.md`](../../models/qwen4-35b-a3b/CHANGELOG.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-35b-a3b-r9700-dark.svg">
  <img alt="Qwen4-35B-A3B v0.5.0 on one Radeon AI PRO R9700: 5.1K–5.8K prefill and up to 317 tok/s decode vs v0.4.0 and v0.3.0." src="../../assets/qwen4-35b-a3b-r9700-light.svg" width="800">
</picture>

## Checkpoint effective bits-per-weight

Routed MoE experts are quantized with EXL3 (`114× K=5` + `6× K=6`, `5.089 bpw`), while all dense text, attention,
shared-expert, embedding, `lm_head`, HyperConnection, and vision weights remain untouched BF16 — bringing the overall
GPU checkpoint to **~6.1 bpw** (`6.095 bpw` core GPU / `6.152 bpw` with FP8 MTP):

| Scope | Logical Params | Size | True Effective bpw |
| --- | ---: | ---: | ---: |
| Routed experts only (`114× K=5` + `6× K=6` EXL3 + `suh`/`svh`) | `32.212B` | `19.08 GiB` | `5.089 bpw` |
| Text GPU model (routed + BF16 dense/attn/shared/embed/`lm_head`) | `35.038B` | `24.35 GiB` | `5.969 bpw` |
| Core GPU model (text + BF16 vision, excl. MTP & PLE) | `35.484B` | `25.18 GiB` | `6.095 bpw` |
| All GPU weights (text + BF16 vision + FP8 MTP) | `36.343B` | `26.03 GiB` | `6.152 bpw` |
| Full checkpoint (all GPU weights + offloaded FP8 PLE) | `56.823B` | `45.10 GiB` | `6.818 bpw` |

## What's new in `v0.6.0` (1× R9700 `i8a8` WMMA Prefill Stack + Beta Blackwell `sm_120`)

### 1× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GB) — Compiled + HIP Graphs + `incoai` DFlash2 (`mb=8192`)

`v0.6.0` adds a full native RDNA4 `i8a8` WMMA prefill stack on top of `v0.5.0`'s W8A16 1-launch decode kernels: Group-128 `i8a8` WMMA EXL3 MoE (`moe_forward_prefill_i8a8_m256`), 4-warp Direct-B double-buffered Group-128 `i8a8` dense (`w8a8_i8_g128_bm64_kernel`), fused `hc_combine_norm_quant_prefill_rdna4` + lossless W8A16 `hc_up_gate_mix_i8a8_coal_kernel`, QSA v7 `BKV=64` FP8 sparse + zero-spill `D_SPLIT=2` BF16 dense causal, 1-launch RDNA4 BF16 WMMA chunked GDN with native prefix-cache checkpoints (`rdna4_gdn_wmma_chunked`), and a 16-thread `ple_mmap_gather_cpu` pool:

| Metric (1× R9700, `mb=8192`, `incoai` DFlash2 `k=7`) | **`v0.6.0` Default (`i8a8` prefill + W8A16 decode)** | `v0.5.0` Default (W8A16, 16-bit acts) | `v0.4.0` Pure BF16 (`VLLM_QWEN4_W8A16=0`) |
|---|---:|---:|---:|
| Exact 16,378-tok KLD vs BF16 | **`0.02333`** *(11.7% < Official FP8 `0.0264`)* | `0.02203` | **`0.01950`** |
| Top-1 Agreement vs BF16 | **`94.81%`** | `94.82%` | **`95.17%`** |
| `longctx_24k` KLD | **`0.02249`** (`93.46%` Top-1) | `0.02159` | **`0.01878`** |
| Prefill — 8K (compiled, 0% KV hit, warm PLE) | **`8,046 tok/s`** (`1,018 ms`, **`+56.5%`**) | `5,140 tok/s` (`1,593 ms`) | `~2,770–3,031 tok/s` |
| Prefill — 16K (compiled, 0% KV hit, warm PLE) | **`7,068 tok/s`** (`2,318 ms`, **`+32.6%`**) | `5,331 tok/s` (`3,073 ms`) | `~2,770 tok/s` |
| Pure GPU 8K Model Forward (eager profile) | **`998.7 ms`** (`8,203 tok/s`, **`1.44×`**) | `1,440.4 ms` | — |
| Decode — Chat (`T=0.7, top_p=0.80, pp=1.5`) | **`204–213` mean / `265–286` peak tok/s** | `196.7` / `237.0` tok/s | `158.7` / `202.2` tok/s |
| Decode — Thinking (`T=1.0, top_p=0.95`) | **`150–166` mean / `241–263` peak tok/s** | `155.9` / `177.5` tok/s | `133.2` / `215.9` tok/s |
| Decode — Greedy (`T=0.0`, deterministic `256/256`) | **`223–227` mean / `288–289` peak tok/s** | `190.6` / `316.7` tok/s | `145.7` / `252.7` tok/s |
| Prefix-Cache GDN Checkpoint Parity | **`64/64` exact greedy match** | — | — |

*(Opt-out toggles: `VLLM_QWEN4_DENSE_I8A8=0`, `VLLM_QWEN4_QSA_FP8_PREFILL=0`, `VLLM_QWEN4_GDN_WMMA=0`, `VLLM_QWEN4_W8A16=0`.)*

### Full LiveCodeBench v6 (`2024-08-01..2025-05-01`, `n=454`, zero subsetting)

Evaluated across all 454 official problems on RTX PRO 6000 Blackwell (`T=0.6`, identical serving flags and grading harness):

| Model | Text GPU Weights | Overall `pass@1` | Easy (`n=110`) | Medium (`n=141`) | Hard (`n=203`) | `test6` (`n=175`, newest) | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 Reference** | `~70 GiB` | `57.71%` (`262/454`) | `94.55%` (`104`) | `68.09%` (`96`) | `30.54%` (`62`) | `51.43%` (`90`) | `136` |
| **Official FP8** | `~36 GiB` | `56.17%` (`255/454`) | `93.64%` (`103`) | `68.79%` (`97`) | `27.09%` (`55`) | `52.00%` (`91`) | `138` |
| **`RedShift-6bpw`** | **`24.35 GiB`** (fits 32 GB) | **`56.39%` (`256/454`)** | **`94.55%` (`104`)** | **`68.79%` (`97`)** | **`27.09%` (`55`)** | **`54.29%` (`95`)** | **`133`** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-35b-a3b-lcb-v6-dark.svg">
  <img alt="Full LiveCodeBench v6 (n=454, zero subsetting): RedShift-6bpw 56.39% beats Official FP8 56.17% vs BF16 57.71%." src="../../assets/qwen4-35b-a3b-lcb-v6-light.svg" width="800">
</picture>

### NVIDIA Blackwell `sm_120` / RTX 5090 32 GB Support (Beta)

`v0.5.0` adds native Warp32 CUDA EXL3 QTIP (`mul1`, `K ∈ {4, 5, 6}`) kernels (`csrc/qwen4_exp/exl3_moe_cuda.cu`, `vllm/models/qwen4_exp/nvidia/exl3_moe.py`) using `__funnelshift_r`, PTX `dp4a.u32.u32`, Split-K=2 `M=1` (`23.7 µs/L` = `0.95 ms` for all 40 MoE layers), grouped `M=3..64` decode (`cos=0.999988` vs BF16 reference), and `HostPinnedEmbeddingMethod` (`VLLM_QWEN4_HOST_EMBED=1`).

- **32 GB RTX 5090 budget check (validated on RTX PRO 6000 `sm_120` with `VLLM_QWEN4_HOST_EMBED=1`, `engram_config={"cpu_offload": true}`, `kv_cache_memory_bytes=3e9`, `max_model_len=32768`, full CUDA graphs):** `23.56 GiB` weights, **`26.68 GiB` reserved / `27.18 GiB` peak** (`>4.8 GiB` headroom on 32 GB), **`144.5 tok/s`** single-stream greedy decode without speculative decoding.
- **Status: Beta** — validated on Blackwell `sm_120` (PRO 6000 under 32 GB budget); live RTX 5090 validation is next to promote out of Beta.

## Previous `v0.4.0` baseline reference (pure BF16 dense, `VLLM_QWEN4_W8A16=0`)

The default delivers a **`262,144`-token (`256K`) context stream with Vision + DFlash2** in 100% VRAM while beating
our strict 16,378-token exact KLD gate (`≤ 0.02050` vs full BF16) at **`0.01950`**:

- **Zero `exllamav3` runtime dependency.** Routed MoE experts (`mul1` EXL3, `K ∈ {4, 5, 6}`), BF16 router + FP32 softmax +
  top-K, and the BF16 shared expert + residual add run through a single `torch.compile`-opaque native RDNA4 wave32 HIP
  block (`csrc/qwen4_exp/exl3_moe_rdna4.cu`, AOT-compiled into `vllm._qwen4_exl3_rdna4.abi3.so`), using native `gfx1201`
  `v_dot2_f32_bf16`, `v_dot2_f32_f16`, 16 KB LDS grouped-expert verify kernels, and fused **EXL3-to-BF16-WMMA** prefill.
- **2× faster prefill + RDNA4 QSA sparse prefill fix.** Combining fused BF16-WMMA MoE prefill with coalesced,
  empty-tile-skipping `BN=16` RDNA4 QSA sparse attention doubles prefill throughput (`1.4K → 2.6K–3.0K tok/s` lossless,
  `2.8K–3.3K tok/s` FP8 Fast) and cuts concurrent 166K needle wall time by **2.2×** (`289s → 130s`).
- **Zero-copy host-RAM `embed_tokens` (`+0.96 GiB` VRAM, `0.00000` KLD).** The `970 MiB` BF16 embedding table stays in
  pinned system RAM via UVA (`VLLM_QWEN4_HOST_EMBED=1`, default on at TP=1), lifting the default FP8 KV cache pool to
  **`296,897` tokens (`1.13×` of `262,144`)** with Vision + DFlash2 active.
- **Untouched BF16 dense/attention/vision/output weights by default.** Dense/GDN/QSA/shared-expert/`lm_head`/HC/vision
  weights stay 100% BF16 (`mean_KLD = 0.01950`, `Top-1 = 95.17%` over 16,378 tokens).
- **Disk-offloaded FP8 PLE.** The 19 GiB Per-Layer n-gram Embedding table streams directly from NVMe via parallel
  `posix_fadvise(POSIX_FADV_WILLNEED)` + zero-syscall C++ `mmap` gather (`0 GiB` VRAM, `0 GiB` pinned RAM).
- **Mathematically lossless speculative decoding (DFlash2 / MTP-3).** If `DRAFT_DIR` (`~/models/Qwen4-35B-A3B-Dflash2`,
  Apache-2.0 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) is present,
  `model.env` enables **DFlash2** (`k=7`, block size 8, `rejection_sample_method="block"`,
  `draft_sample_method="probabilistic"`, `draft_lm_head_quantization="fp8_per_tensor"`); otherwise it falls back
  to the checkpoint's built-in **MTP-3** (`k=3`).

### Single opt-in speed toggle: `VLLM_QWEN4_FP8_FAST=1`

Default is **100% lossless (`VLLM_QWEN4_FP8_FAST=0`, `0.01950` KLD)**. Setting **`VLLM_QWEN4_FP8_FAST=1`** switches
only **`GDN.in_proj_qkvz`**, **`QSA.qkv_proj`**, and **`lm_head`** (shared directly with DFlash2 with zero duplicate
copy) to online RDNA4 per-tensor FP8 (`ROCmFP8ScaledMMLinearKernel`), while leaving sensitive attention
`out_proj`/`o_proj`, `in_proj_ba`, `indexer`, `HC`, `shared_expert`, `router`, `ple`, and `visual` untouched in BF16:

- Frees **`+1.64 GiB` more VRAM** (`24.38 GiB` total with Vision + DFlash2, **`-2.60 GiB` vs `v0.3.0`**)
- Expands the default FP8 KV cache pool to **`360,694` tokens (`1.38×` @ 262K)** and enables `--max-num-batched-tokens 4096`
- Pushes prefill to **`3,344 / 2,955 / 2,808 tok/s`** and decode to **`174.9` mean chat / `282.2` peak tok/s**
- Holds exact 16,378-token KLD at **`0.02444`** (still lower than Official FP8's `0.0264`)

| setting | `v0.4.0` Default (Lossless) | `VLLM_QWEN4_FP8_FAST=1` | where |
|---|---|---|---|
| context | `262,144` (`296,897` KV pool = `1.13×`) | `262,144` (`360,694` KV pool = `1.38×`) | `MAX_MODEL_LEN` |
| prefill chunk / seqs | `2048` tokens / 2 seqs | `4096` tokens / 2 seqs | `SERVE_ARGS` |
| KV cache | FP8 main + FP8 QSA indexer + BF16 GDN SSM (`3.59 GiB`) | same (`4.38 GiB`) | `KV_CACHE_BYTES` |
| target weights | 100% untouched BF16 + EXL3 (`0.01950` KLD) | `QKV` + shared `lm_head` FP8 (`0.02444` KLD) | `VLLM_QWEN4_FP8_FAST` |
| embeddings / PLE | Host-RAM UVA `embed_tokens` + NVMe `mmap` PLE | same | `VLLM_QWEN4_HOST_EMBED` |
| speculative decoding | DFlash2 (`k=7`) if `DRAFT_DIR` exists, else MTP-3 | same | `SPEC_ARGS` |
| reasoning / tools | `--reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice` | same | `SERVE_ARGS` |
| port | 8005, bound to `127.0.0.1` | same | `PORT` |

## Measured performance on 1x Radeon AI PRO R9700 (`v0.4.0` AOT image)

### Decode throughput (Qwen4 recommended sampling + greedy, 512 tokens across 5 domains)

Evaluated with Qwen4's official recommended sampling parameters:
- **Thinking Mode:** `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`
- **Non-thinking Mode:** `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`

| mode (512 tok, DFlash2 `k=7`, FP8 KV `262K`) | `v0.4.0` Default (Lossless) Mean / Peak | **`v0.4.0` `VLLM_QWEN4_FP8_FAST=1` Mean / Peak** | `v0.3.0` baseline Mean / Peak |
|---|---:|---:|---:|
| **Non-thinking (`T=0.7, top_p=0.80, top_k=20, pp=1.5`)** | **`158.7` / `202.2` tok/s** | **`174.9` / `219.9` tok/s** | `158.7` / `202.4` tok/s |
| **Thinking (`T=1.0, top_p=0.95, top_k=20`)** | **`133.2` / `215.9` tok/s** | **`135.9` / `209.5` tok/s** | `122.9–132.6` / `191.9–214.6` tok/s |
| **Greedy (`T=0.0`, Thinking)** | **`145.7` / `252.7` tok/s** | **`156.3` / `282.2` tok/s** | `142.8` / `244.0` tok/s |

Per-domain decode breakdown on the final `v0.4.0` image (`tok/s`, excluding TTFT):

| domain | Default Lossless (Think / Chat / Greedy) | `VLLM_QWEN4_FP8_FAST=1` (Think / Chat / Greedy) |
|---|---:|---:|
| math reasoning | **215.9** / **202.2** / **252.7** | **209.5** / **219.9** / **282.2** |
| structured JSON | 127.8 / **194.4** / 120.5 | 125.3 / **213.0** / 130.3 |
| code refactoring / edit | 116.2 / **170.8** / 114.2 | 121.8 / **211.8** / 135.6 |
| code generation | 110.3 / **148.9** / 145.6 | 123.3 / **154.8** / 127.5 |
| creative prose | 95.8 / 77.3 / 95.3 | 99.6 / 74.7 / 105.8 |

### Release check & prefill scaling (`v0.4.0` AOT image `dc53003536de`)

| benchmark | `v0.3.0` Default | **`v0.4.0` Default (Lossless)** | **`v0.4.0` `VLLM_QWEN4_FP8_FAST=1`** |
|---|---:|---:|---:|
| KV cache pool (`262K` ctx, Vision + DFlash2) | `266,146` (`1.02×`) | **`296,897` (`1.13×`)** | **`360,694` (`1.38×`)** |
| `release-check.sh` chat `17*23=391` / tool call | True / True | **True / True** | **True / True** |
| `release-check.sh` decode (story / code / explain) | `96.9 / 175.4 / 109.1` | **`99.3 / 182.4 / 110.4` tok/s** | **`107.5 / 165.6 / 125.0` tok/s** |
| Prefill: 4K / 16K / 64K tokens | `1,428 / 1,400 / 1,376` | **`3,031 / 2,770 / 2,614` tok/s** (`1.9–2.1×`) | **`3,344 / 2,955 / 2,808` tok/s** (`2.0–2.3×`) |
| Concurrent NIAH (`2× 166K` tokens) | `2/2` (`289.1 s` wall) | **`2/2` (`129.6 s` wall — `2.23×` faster)** | **`2/2` (`126.3 s` wall — `2.29×` faster)** |

### Quality verification (16,378-token exact KLD gate vs full BF16 reference)

Evaluated across `prose_wikitext` (4,094 tok), `code_stack` (4,094 tok), `reasoning_math` (4,094 tok), and
`longctx_24k` (4,096 tok) against the full BF16 checkpoint (hard lossless quality gate `≤ 0.02050`):

| Configuration | 16,378-tok `mean_KLD` | Top-1 Agreement | `longctx_24k` KLD | Vision + DFlash2 KV Pool |
|---|---:|---:|---:|---:|
| **`v0.4.0` Default (Lossless: BF16 WMMA + Host Embed + FP8 KV)** | **`0.01950`** (PASS) | **`95.17%`** | **`0.01878`** | **`296,897` tok (`1.13×` @ 262K)** |
| `v0.3.0` Default (BF16 reconstruct + FP8 KV) | `0.02014` (PASS) | `95.08%` | `0.01991` | `266,146` tok (`1.02×` @ 262K) |
| **`v0.4.0` `VLLM_QWEN4_FP8_FAST=1` (`QKV` + shared `lm_head` FP8)** | **`0.02444`** *(beats Official FP8 `0.0264`)* | `94.23%` | `0.02451` | **`360,694` tok (`1.38×` @ 262K)** |
| Native RDNA4 QAT NVFP4 KV + BF16 weights (`MODE=long_ctx` / `concurrent`) | `0.02484` (QAT) | `94.50%` | `0.02541` | **`538K–640K+` tok** |

*(Note: Quantizing attention `out_proj`/`o_proj` in per-tensor FP8 was tested and rejected — it jumped KLD to `0.03174` for only `0.30 GiB` saved and slowed decode down. `VLLM_QWEN4_FP8_FAST=1` deliberately excludes `out_proj`/`o_proj`.)*

## Three built-in modes (`v0.4.0`)

Set `MODE=default` (default), `MODE=long_ctx`, or `MODE=concurrent` with `scripts/serve.sh`, `scripts/create-container.sh`,
or `scripts/serve-native.sh`. Add `VLLM_QWEN4_FP8_FAST=1` to any mode for extra VRAM headroom and faster decode/prefill:

| Mode (`MODE=...`) | Context & Max Seqs | KV Cache & Pool | Vision | Highlights (1× R9700) |
|---|---|---|---|---|
| **`default`** *(default)* | **`262,144` (`256K`)**, 2 seqs | FP8 KV + FP8 Indexer (**`297K` lossless / `361K` FP8 Fast**) | **Yes** | **`3.0K–3.3K`** prefill; **`159–175`** chat mean / **`253–282`** peak; `2×166K` needles in `126–130s`; **`0.0195` KLD** lossless (`0.0244` FP8 Fast) |
| **`long_ctx`** | **`524,288` (`512K`)**, 1 seq | Native RDNA4 QAT NVFP4 KV + FP8 Indexer (**`640K+` tok**) | Text-only | `512K` full context in 100% VRAM with DFlash2 `k=7`; `437K` NIAH verified `found=True` |
| **`concurrent`** | **`196,608` (`192K`)**, **4 seqs** | Native RDNA4 QAT NVFP4 KV + FP8 Indexer (**`520K+` tok**) | Text-only | Up to 4 concurrent long-context streams (`245+ tok/s` aggregate across 4 streams) |

## Running it

```bash
scripts/build-image.sh qwen4-35b-a3b

# 1. Default (lossless 0.0195 KLD): 262K context, Vision + DFlash2, FP8 KV
MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# 2. Single-toggle FP8 Fast mode (0.0244 KLD, 361K KV, up to 3.3K prefill & 282 tok/s peak):
VLLM_QWEN4_FP8_FAST=1 MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# 3. Long context: 512K (524,288) context, text-only + DFlash2, native QAT NVFP4 KV
MODE=long_ctx MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# 4. Concurrent: 192K (196,608) context, up to 4 concurrent streams + DFlash2, NVFP4 KV
MODE=concurrent MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b
```

For persistent containers (`docker start` / `docker stop` or `modelctl`):

```bash
scripts/create-container.sh qwen4-35b-a3b
VLLM_QWEN4_FP8_FAST=1 scripts/create-container.sh qwen4-35b-a3b vllm-qwen4-fast
MODE=long_ctx scripts/create-container.sh qwen4-35b-a3b vllm-qwen4-longctx
MODE=concurrent scripts/create-container.sh qwen4-35b-a3b vllm-qwen4-concurrent
```

If [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (~754 MiB, Apache-2.0) is
at `~/models/Qwen4-35B-A3B-Dflash2` (or `DRAFT_DIR=...`), `scripts/serve.sh` mounts it at `/draft:ro` and enables
DFlash2 automatically.

### Additional overrides

```bash
# Keep embed_tokens in GPU VRAM instead of pinned host RAM:
VLLM_QWEN4_HOST_EMBED=0 KV_CACHE_BYTES=3420000000 scripts/serve.sh qwen4-35b-a3b

# Strict BF16 KV cache (65K context, 0.01990 KLD):
MAX_MODEL_LEN=65536 KV_CACHE_BYTES=2684354560 scripts/serve.sh qwen4-35b-a3b --kv-cache-dtype auto --mamba-ssm-cache-dtype float32

# Force built-in MTP-3 (no external drafter needed):
SPEC_ARGS='--speculative-config {"method":"mtp","num_speculative_tokens":3}' scripts/serve.sh qwen4-35b-a3b

# Disable speculative decoding (plain decode):
SPEC_ARGS= scripts/serve.sh qwen4-35b-a3b
```

## Reasoning, tools, and vision

- **Reasoning:** `--reasoning-parser qwen4` separates `<think>...</think>` into the message's `reasoning` field.
- **Tool calling:** OpenAI `tools` / `tool_choice="auto"` returns structured `tool_calls` via `--tool-call-parser qwen4`.
- **Vision:** Standard OpenAI `image_url` content parts work natively across Plain, MTP-3, and DFlash2 modes.
- **Idle CPU:** `ROCPROFILER_REGISTER_ENABLED=0` keeps idle CPU at ~0%.
