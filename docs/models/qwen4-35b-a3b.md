# Qwen4-35B-A3B on vllm-redshift: user guide

How to run [`Abhinand/Qwen4-35B-A3B-RedShift-6bpw`](https://huggingface.co/Abhinand/Qwen4-35B-A3B-RedShift-6bpw) on one
AMD Radeon AI PRO R9700 (`gfx1201`, RDNA4, 32 GiB), what the defaults are, and what every switch costs. Numbers are
from the final `v0.3.0` production image (`scripts/release-check.sh`, Qwen4 recommended sampling benchmarks, and the
16,378-token exact BF16 reference KLD suite); per-version history is in
[`models/qwen4-35b-a3b/CHANGELOG.md`](../../models/qwen4-35b-a3b/CHANGELOG.md).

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

## The default setup (`v0.3.0`)

The default delivers a **`262,144`-token (`256K`) context stream with Vision + DFlash2** in 100% VRAM while passing
our strict 16,378-token exact KLD gate (`≤ 0.02050` vs full BF16):

- **Zero `exllamav3` runtime dependency.** Routed MoE experts (`mul1` EXL3, `K ∈ {5, 6}`), BF16 router + FP32 softmax +
  top-K, and the BF16 shared expert + residual add run through a single `torch.compile`-opaque native RDNA4 wave32 HIP
  block (`csrc/qwen4_exp/exl3_moe_rdna4.cu`, AOT-compiled into `vllm._qwen4_exl3_rdna4.abi3.so`), using native `gfx1201`
  `v_dot2_f32_bf16`, `v_dot2_f32_f16`, and 16 KB LDS grouped-expert verify kernels (`M = 3..32`).
- **Untouched BF16 target weights.** Dense/GDN/QSA/shared-expert/`lm_head`/HyperConnection/vision weights stay 100%
  BF16 (`26.03 GiB` total GPU weights with EXL3 routed experts and FP8 MTP; `25.18 GiB` core GPU).
- **FP8 KV + FP8 QSA Indexer + BF16 GDN SSM (`266,146` KV tokens = `1.02×` of `262,144`).** Verified on the
  16,378-token exact BF16 reference at **`mean_KLD = 0.02014`** (`Top-1 = 95.08%`, virtually identical to BF16 KV's
  `0.01990`).
- **Disk-offloaded FP8 PLE.** The 19 GiB Per-Layer n-gram Embedding table streams directly from NVMe via parallel
  `posix_fadvise(POSIX_FADV_WILLNEED)` + zero-syscall C++ `mmap` gather (`0 GiB` VRAM, `0 GiB` pinned RAM).
- **Mathematically lossless speculative decoding (DFlash2 / MTP-3).** If `DRAFT_DIR` (`~/models/Qwen4-35B-A3B-Dflash2`,
  Apache-2.0 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) is present,
  `model.env` enables **DFlash2** (`k=7`, block size 8, `rejection_sample_method="block"`,
  `draft_sample_method="probabilistic"`, `draft_lm_head_quantization="fp8_per_tensor"` running at `577 GB/s` via
  `ROCmFP8ScaledMMLinearKernel` while target verification uses the untouched BF16 `lm_head`); otherwise it falls back
  to the checkpoint's built-in **MTP-3** (`k=3`).

| setting | default (`v0.3.0`) | where |
|---|---|---|
| context | `262,144` tokens (`266,146` KV pool = `1.02×`) | `MAX_MODEL_LEN` |
| concurrent requests | 2 (`--max-num-batched-tokens 1024`) | `SERVE_ARGS` |
| KV cache | FP8 main + FP8 QSA indexer + BF16 GDN SSM (`3.19 GiB`) | `SERVE_ARGS`, `KV_CACHE_BYTES` |
| speculative decoding | DFlash2 (`k=7`, block + probabilistic + `fp8_per_tensor` draft `lm_head`) if `DRAFT_DIR` exists, else MTP-3 | `SPEC_ARGS` |
| PLE embeddings | NVMe disk offload (`{"disk_offload":true}`) | `--engram-config` in `SERVE_ARGS` |
| reasoning / tools | `--reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice` | `SERVE_ARGS` |
| port | 8005, bound to `127.0.0.1` | `PORT` |

## Measured performance on 1x Radeon AI PRO R9700 (`v0.3.0` image)

### Decode throughput (Qwen4 recommended sampling + greedy, 512 tokens across 5 domains)

Evaluated with Qwen4's official recommended sampling parameters:
- **Thinking Mode:** `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`
- **Non-thinking Mode:** `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`

| mode (512 tok, DFlash2 `k=7`) | `v0.3.0` FP8 KV `262K` (default) Mean / Peak | `v0.2.0` FP8 KV `262K` Mean / Peak | `v0.2.0` NVFP4 KV `448K` (opt-in) Mean / Peak |
|---|---:|---:|---:|
| **Non-thinking (`T=0.7, top_p=0.80, top_k=20, pp=1.5`)** | **`158.7` / `202.4` tok/s** | `149.4` / `187.9` tok/s | `136.7` / `185.9` tok/s |
| **Thinking (`T=1.0, top_p=0.95, top_k=20`)** | **`122.9–132.6` / `191.9–214.6` tok/s** | `119.2` / `206.1` tok/s | `112.6` / `183.4` tok/s |
| **Greedy (`T=0.0`, Thinking)** | **`142.8` / `244.0` tok/s** | `136.6` / `213.3` tok/s | `125.5` / `200.2` tok/s |

Per-domain decode breakdown on the default `v0.3.0` FP8 KV `262K` server (`tok/s`, excluding TTFT):

| domain | Thinking (`T=1.0`) | Non-thinking (`T=0.7`) | Greedy (`T=0.0`) |
|---|---:|---:|---:|
| math reasoning | **191.9–214.6** | **202.4** | **244.0** |
| structured JSON | 125.9 | **186.0** | 119.1 |
| code refactoring / edit | 122.8 | **177.8** | 112.9 |
| code generation | 80.1–112.5 | **150.5** | 146.2 |
| creative prose | 93.7 | 76.8 | 92.0 |

### Release check & long-context scaling (`v0.3.0` image)

| benchmark | `v0.3.0` Default FP8 KV (`262K`, Vision + DFlash2) | Opt-in Native RDNA4 NVFP4 KV (`448K`, Vision + DFlash2) |
|---|---:|---:|
| KV cache pool | **`266,146` tok** (`1.02×` @ `262,144`, `3.19 GiB`) | **`481,890` tok** (`1.05×` @ `458,752` / `448K`, `3.30 GiB`) |
| `release-check.sh` decode (story / code / explain) | **96.9 / 175.4 / 109.1 tok/s** (`+31.1%` code vs `v0.2.0`) | — |
| Prefill: 4K / 16K / 64K tokens | **1,428 / 1,400 / 1,376 tok/s** | — |
| Long-context NIAH retrieval & decode | **`209,099` tok `found=True` (`158.5 tok/s` decode!)** | **`1/1` @ `388,590` tok** (`196.7 s`, `found=True`) |
| Concurrent NIAH (`release-check.sh`) | **`2/2` concurrent @ `166K` tok** (`289.1 s` wall) | — |

### Quality verification (16,378-token exact KLD gate vs full BF16 reference)

Evaluated across `prose_wikitext` (4,094 tok), `code_stack` (4,094 tok), `reasoning_math` (4,094 tok), and
`longctx_24k` (4,096 tok) against the full BF16 checkpoint (hard quality gate `≤ 0.02050`):

| KV / GDN SSM configuration | 16,378-tok `mean_KLD` | Top-1 Agreement | `longctx_24k` KLD | Vision + DFlash2 KV Pool |
|---|---:|---:|---:|---:|
| BF16 KV (`auto`) + FP32 GDN SSM | **0.01990** (PASS) | **95.29%** | ~0.0199 | ~90K (`68K` @ `2.5 GiB`) |
| FP8 KV + FP8 Indexer + FP32 GDN SSM | **0.01978** (PASS) | 94.88% | 0.01881 | ~255K |
| **FP8 KV + FP8 Indexer + BF16 GDN SSM (`v0.3.0` Default)** | **0.02014** (PASS) | **95.08%** | 0.01991 | **`266,146` tok (`1.02×` @ `262K`)** |
| Native RDNA4 QAT NVFP4 KV + FP8 Indexer + BF16 GDN SSM (Opt-In) | 0.02484 (QAT) | 94.50% | 0.02541 | **`481,890` tok (`1.05×` @ `448K`)** |

Run-to-run determinism: `max_top1_lp_diff = 0.000000` (`4094/4094` exact top-1 match) on both FP8 and NVFP4 KV paths.

## Three built-in modes (`v0.3.0`)

Set `MODE=default` (default), `MODE=long_ctx`, or `MODE=concurrent` with `scripts/serve.sh`, `scripts/create-container.sh`,
or `scripts/serve-native.sh`. Every mode keeps 100% of target weights untouched (`26.0 GiB` BF16 + EXL3 `K=5,6`) and runs
mathematically lossless DFlash2 `k=7` (`fp8_per_tensor` draft `lm_head`, falling back to built-in MTP-3 if `DRAFT_DIR` is absent):

| Mode (`MODE=...`) | Context & Max Seqs | KV Cache & Pool | Vision | Verified Live Throughput (1× R9700) |
|---|---|---|---|---|
| **`default`** *(default)* | **`262,144` (`256K`)**, 2 seqs | FP8 KV + FP8 Indexer (`3.19 GiB` → **`266,146` tok = `1.02×`**) | **Yes** | Non-thinking **`158.7 / 202.4`**, Thinking **`122.9–132.6 / 214.6`**, Greedy **`142.8 / 244.0 tok/s`** (`175.4` code); `209K` NIAH **`158.5 tok/s` decode**; **`0.02014` KLD** (`95.08%` Top-1) |
| **`long_ctx`** | **`524,288` (`512K`)**, 1 seq | Native RDNA4 QAT NVFP4 KV + FP8 Indexer (`3.60 GiB` → **`538,736` tok = `1.03×`**) | Text-only | Non-thinking **`146.1 / 205.4`**, Thinking **`118.8 / 177.4`**, Greedy **`137.6 / 243.3 tok/s`**; **`437,099`-tok NIAH `found=True` @ `1,359 tok/s`** (`0` OOM/faults) |
| **`concurrent`** | **`196,608` (`192K`)**, **4 seqs** | Native RDNA4 QAT NVFP4 KV + FP8 Indexer (`3.60 GiB` → **`431,215` tok = `2.19×` @ 192K**) | Text-only | **4× concurrent 512-tok decode: `244.6 tok/s` aggregate** (`61–89 tok/s`/stream); **`2/2` concurrent `171K` needles `found=True`** (`207.3s`, `0` OOM/faults) |

## Running it

```bash
scripts/build-image.sh qwen4-35b-a3b

# 1. Default: 262K context, Vision + DFlash2, FP8 KV
MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# 2. Long context: 512K (524,288) context, text-only + DFlash2, native QAT NVFP4 KV
MODE=long_ctx MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# 3. Concurrent: 192K (196,608) context, up to 4 concurrent streams + DFlash2, NVFP4 KV
MODE=concurrent MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b
```

For persistent containers (`docker start` / `docker stop` or `modelctl`):

```bash
scripts/create-container.sh qwen4-35b-a3b
MODE=long_ctx scripts/create-container.sh qwen4-35b-a3b vllm-qwen4-longctx
MODE=concurrent scripts/create-container.sh qwen4-35b-a3b vllm-qwen4-concurrent
```

If [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (~754 MiB, Apache-2.0) is
at `~/models/Qwen4-35B-A3B-Dflash2` (or `DRAFT_DIR=...`), `scripts/serve.sh` mounts it at `/draft:ro` and enables
DFlash2 automatically.

### Additional overrides

```bash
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
