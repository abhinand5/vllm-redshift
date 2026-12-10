# Changelog — qwen4-35b-a3b

## v0.6.1 (2026-12-10)

**Hotfix for non-checkpointed GDN prefill fallback OOM (`qwen_gdn_linear_attn.py`):**

- Fixed an `else:` → `elif not _used_rdna4_wmma_gdn:` control-flow bug in `_forward_core` (`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`) where non-checkpointed prefill batches (e.g., concurrent requests, mixed decode+prefill, or chunks not crossing a 1088-token checkpoint boundary) ran `rdna4_gdn_wmma_chunked` and then fell through into `fla_chunk_gated_delta_rule` a second time, allocating ~400+ MiB of duplicate FLA intermediates and risking OOM under 262K + Vision + DFlash2 VRAM budgets.
- Verified with exact 16,378-token BF16 KLD (`0.02352`, `94.65%` Top-1), mixed decode + 6.7K prefill (`7,213 tok/s`), and 2× concurrent 16K/26K requests (`42,970` tokens in `5.63 s` = `7,627 tok/s` aggregate, zero OOM).

## v0.6.0 (2026-12-10)

**RDNA4 `i8a8` WMMA prefill stack — `8,046 tok/s` 8K prefill (`+56.5%` vs `v0.5.0`) and `7,068 tok/s` 16K prefill (`+32.6%`) on 1× R9700 (`gfx1201`) with `0.02333` exact 16.4K KLD (`94.81%` Top-1 — still 11.7% better than Official FP8 `0.0264`), `64/64` prefix-cache GDN checkpoint parity, `256/256` greedy determinism, and zero decode regression:**

- **EXL3 MoE `i8a8` WMMA Prefill (`moe_forward_prefill_i8a8_m256`, `csrc/qwen4_exp/exl3_moe_rdna4.cu`):**
  - Replaced FP16-WMMA prefill with a Group-128 INT8 `iu8` WMMA EXL3 MoE kernel (`M=128`, 16 warps, 1024-thread tile builder, 128-bit `uint4` top-k reduction) — cuts 40-layer MLP prefill from **`622.6 ms → 377.8 ms` (`1.65×` faster)** with zero checkpoint changes.
- **Direct-B Double-Buffered Group-128 `i8a8` Dense Prefill (`w8a8_i8_g128_bm64_kernel`):**
  - 4-warp (`128`-thread) double-buffered `sh_A[2][64][72]` (`9.4 KB` LDS, direct-L2 `W_packed`, `cos=1.000000`) for GDN `in_proj_qkvz`/`out_proj`, QSA `qkv_proj`/`o_proj`, and `HC.down` (`M >= 256`; disable via `VLLM_QWEN4_DENSE_I8A8=0`).
  - Shared expert prefill remains lossless `unpack+BF16` (ties `w8a8` at `18.6 ms/40L` with zero activation quantization error).
- **Fused HyperConnection Quantization + Lossless W8A16 `HC.up` (`hyperconnection.py`):**
  - Fused Group-128 `xn` quantization into `hc_combine_norm_quant_prefill_rdna4` + `w8a8_i8_g128_prequant_prefill_rdna4`, eliminating 78× HBM re-reads of the 134 MB `xn` tensor (`~10.5 GB` saved per 8K prefill).
  - Fused `HC.up + sigmoid + 4-stream mix` (`hc_up_gate_mix_i8a8_coal_kernel`) uses **lossless W8A16 BF16 WMMA** on `lowrank` (eliminates the 134 MB `gate` tensor write+read without the `+0.00294` KLD penalty caused by INT8 `_hc_silu` activation quantization).
- **QSA Prefill v7 (`qsa_sparse_v7_bkv64_fp8_kernel` + Zero-Spill Dense Causal, `ops/qsa.py`):**
  - Upgraded sparse QSA (`2048+`) to `BKV=64` FP8 WMMA with exact Granlund-Montgomery fast division, skip-rescale when `nmax <= max_val`, and 4×4 in-register V byte transpose (`VLLM_QWEN4_QSA_FP8_PREFILL=1` default, opt-out `=0`).
  - Replaced the spilling (`544 B/lane`) dense causal kernel (`0..2048`) with a zero-spill `D_SPLIT=2 BKV=32` lossless BF16 WMMA kernel (`cos=0.9999995`), cutting 10-layer QSA prefill from **`312.5 ms → 205.9 ms`**.
- **Native RDNA4 WMMA Chunked GDN Prefill with Prefix-Cache Checkpoints (`rdna4_gdn_wmma_chunked`, `qwen_gdn_linear_attn.py`):**
  - Single-launch BF16 WMMA chunked recurrence (`CHUNK=32, D=128`, FP32 state resident in registers, parallel 16×16 block inversion, native `checkpoint_state` export for `enable_prefix_caching=True`) — cuts 30-layer GDN recurrence from **`135 ms → 76.6 ms`** (`out cos=0.999992`, `state cos=0.999998`, **`64/64` exact prefix-cache greedy parity**; disable via `VLLM_QWEN4_GDN_WMMA=0`).
- **Multi-Threaded PLE `mmap` Gather (`ple_mmap_gather_cpu`):**
  - Added a fork-safe persistent 16-thread C++ worker pool for prefill batches (`num_rows > 512`, bypassing vLLM's `OMP_NUM_THREADS=1`), cutting warm 8K PLE gather from **`35 ms → ~2 ms`**.
- **Verified Benchmarks (`v0.6.0`, 1× R9700, compiled + HIP graphs + `incoai` DFlash2 `k=7`, `mb=8192`):**
  - **8K Prefill (0% KV hit, warm PLE):** **`8,046 tok/s`** (`1,018.2 ms` best / `1,018.8 ms` median, **`+56.5%` vs `v0.5.0`**; pure GPU forward **`998.7 ms`** vs `1,440.4 ms` in `v0.5.0`).
  - **16K Prefill (0% KV hit, warm PLE):** **`7,068 tok/s`** (`2,318.2 ms` best / `2,318.5 ms` median, **`+32.6%` vs `v0.5.0`**).
  - **Exact 16,378-tok BF16 KLD:** **`0.02333`** (`Top-1 = 94.81%`, `longctx_24k = 0.02249` — 11.7% better than Official FP8 `0.02642`).
  - **Decode (`incoai` DFlash2 `k=7`):** Chat (`T=0.7`) **`204–213` mean / `265–286` peak**, Thinking (`T=1.0`) **`150–166` mean / `241–263` peak**, Greedy (`T=0.0`) **`223–227` mean / `288–289` peak tok/s**; **`256/256` exact greedy determinism**; **`64/64` exact prefix-cache GDN parity**.

## v0.5.0 (2026-12-10)

**Massive R9700 decode & prefill squeeze (`18.65 ms/step`, up to `316.7 tok/s` peak Greedy / `237.0 tok/s` peak Chat, `5,140–5,331 tok/s` default 16-bit prefill, `5,842 tok/s` opt-in fast prefill, `0.02203` exact 16.4K KLD), full zero-subsetting LiveCodeBench v6 (`n=454`) beating Official FP8 (`56.39%` vs `56.17%`), and Beta NVIDIA Blackwell `sm_120` CUDA EXL3 support (RTX 5090 32 GB ready):**

- **R9700 Decode Squeeze (`23.93 ms → 18.65 ms/step` median, `17.93 ms` min):**
  - **Group-128 INT8 W8A16 BF16-WMMA (`VLLM_QWEN4_W8A16=1`, default ON):** Quantizes dense GDN, QSA, HyperConnection, shared expert, `lm_head`, and DFlash2 draft layers online to Group-128 INT8 weights while keeping all activations in 16-bit BF16 (`40–43 dB` SQNR, **`0.02203`** exact 16,378-token KLD — still **16.5% better than Official FP8's `0.0264`**). Cuts dense weight bandwidth in half and frees `>3 GiB` VRAM (`22.31 GiB` loaded weights). Set `VLLM_QWEN4_W8A16=0` to revert to pure BF16 dense (`0.01950` KLD).
  - **1-Launch Persistent RDNA4 Decode Kernels (`csrc/qwen4_exp/exl3_moe_rdna4.cu`):** Fused 1-launch HyperConnections (`hc_persistent_1launch_rdna4`), 1-launch BF16 WMMA router+softmax+topk+group (`router_bf16_wmma_1launch`), 1-launch W8A16 shared expert + top-K reduce (`shared_expert_persistent_1launch_rdna4`), 1-launch W8A16 linear (`w8a16_wmma_1launch`), fused GDN `in_proj_qkvz + in_proj_ba`, and native RDNA4 GDN MTP conv/post-conv kernels.
  - **DFlash2 Upgrades:** Auto-detects `incoai/Qwen4-35B-A3B-DFlash2` (`~/models/Qwen4-35B-A3B-DFlash2-incoai`) or `RadixArk/Qwen4-35B-A3B-Dflash2`, applies W8A16 to the 5 draft layers (`0.0000` target KLD cost), and adds opt-in 4-bit (`~262 MiB` asym Group-32 INT4) draft `lm_head` (`VLLM_QWEN4_DFLASH_W4_LM_HEAD=1`).
- **R9700 Prefill Squeeze (`2,207 tok/s → 5,140–5,331 tok/s` Default, `5,842 tok/s` Opt-In Fast Prefill — `2.4–2.65×` Faster!):**
  - **Native RDNA4 WMMA Sparse QSA (`qsa_sparse_fp8_v4_rdna4`):** Fixed upstream RDNA4 bug where `get_cdna_version()` returns `0` (not `None`), silently disabling RDNA4 QSA fast paths. Added native dense-causal (`0..2047`) + sparse BF16-Q/FP8-KV WMMA (`4.1×` faster default lossless: `1,036 ms → 255 ms`) and opt-in FP8×FP8 WMMA (`5.3×` faster: `196 ms`).
  - **FP16 WMMA M=256 EXL3 MoE Prefill (`moe_forward_prefill_wmma_m256`):** 512-thread 16-warp kernel sharing dequantized FP16 weight tiles across 256 M-rows (`2×` fewer EXL3 trellis dequants) + BF16 slot output (`-32%` MoE prefill: `921 ms → 631 ms`, `cos=0.999986`).
  - **Native RDNA4 GDN Prefill Fusion + 1K Sub-Chunking:** Added row-major fused `gdn_prefill_conv_qkv_rdna4` (`6.35×` faster: `101.2 ms → 15.9 ms` for 30L, eliminating transposed `causal_conv1d_fn + fused_post_conv_prep`), `rms_norm_gated_128_rdna4` (`11.66×` faster: `118.5 ms → 10.2 ms`), `hc_combine_norm_prefill_rdna4` (`1.76×` faster: `107.4 ms → 61.1 ms`), and exact bit-for-bit 1K GDN FLA sub-chunking (`max_diff=0.00000`, `1.60×` faster via 64 MB MALL locality).
  - **Opt-In `VLLM_QWEN4_FAST_PREFILL=1`:** Default stays 100% 16-bit prefill activations (`0.02203` KLD); opt-in `VLLM_QWEN4_FAST_PREFILL=1` enables FP8×FP8 WMMA sparse QSA past pos 2048 + dynamic per-tensor FP8 dense prefill GEMMs (`5,842 tok/s` 8K / `5,792 tok/s` 16K, `0.03248` KLD).
- **NVIDIA Blackwell `sm_120` CUDA EXL3 Support — Beta (`csrc/qwen4_exp/exl3_moe_cuda.cu`, `vllm/models/qwen4_exp/nvidia/exl3_moe.py`):**
  - Native Warp32 CUDA EXL3 QTIP (`mul1`, `K ∈ {4, 5, 6}`) decode/verify/reconstruct kernels (`__funnelshift_r`, PTX `dp4a`, Split-K=2 `M=1` at `23.7 µs/L = 0.95 ms` for 40L, grouped `M=3..64`, `cos=0.999988` vs BF16 reference) + `HostPinnedEmbeddingMethod` for 32 GB RTX 5090.
  - Validated on RTX PRO 6000 Blackwell (`sm_120`) under an RTX 5090 32 GB VRAM budget (`23.56 GiB` weights, **`26.68 GiB` reserved / `27.18 GiB` peak**, **`144.5 tok/s`** single-stream greedy decode without spec decode). Marked **Beta** pending live RTX 5090 verification.
- **Verified Benchmarks (`v0.5.0`):**
  - **Full LiveCodeBench v6 (`2024-08-01..2025-05-01`, `n=454`, zero subsetting, PRO 6000, `T=0.6`):**
    - BF16 Reference: `57.71%` (`262/454`) — Easy `94.55%`, Medium `68.09%`, Hard `30.54%`
    - Official FP8: `56.17%` (`255/454`) — Easy `93.64%`, Medium `68.79%`, Hard `27.09%`
    - **`RedShift-6bpw`:** **`56.39%` (`256/454`)** — Easy **`94.55%`**, Medium **`68.79%`**, Hard **`27.09%`** (**beats Official FP8** while fitting in 32 GB; highest score on newest `test6` split: `54.29%` vs `52.00%` FP8 / `51.43%` BF16).
  - **1× R9700 Compiled + HIP Graphs + `incoai` DFlash2 (`mb=8192`):**
    - Exact 16,378-tok KLD vs BF16: **`0.02203` (`Top-1 = 94.82%`)** default (`longctx_24k=0.02159`); `0.03248` (`93.30%`) with `VLLM_QWEN4_FAST_PREFILL=1`.
    - Decode (5-domain official Qwen4 sampling): Thinking (`T=1.0`) **`155.9` mean / `177.5` peak**, Chat (`T=0.7`) **`196.7` mean / `237.0` peak**, Greedy (`T=0.0`) **`190.6` mean / `316.7` peak tok/s**; greedy determinism **`256/256` exact match**.
    - Prefill (3-iter median): Default **`5,140 tok/s`** 8K (steady-state `5,343 tok/s`) / **`5,331 tok/s`** 16K; `VLLM_QWEN4_FAST_PREFILL=1` **`5,842 tok/s`** 8K / **`5,792 tok/s`** 16K. Peak VRAM: `29.58 GiB` allocated / `29.99 GiB` reserved.

## v0.4.0 (2026-12-08)

**2× faster prefill, sharper lossless quality (`0.0195` KLD), `+0.96 GiB` freed VRAM by default, native `K=4` EXL3 readiness, and a single opt-in `VLLM_QWEN4_FP8_FAST=1` toggle (`3,344 tok/s` prefill, up to `282 tok/s` decode, `361K` FP8 KV pool):**

- **Fused EXL3-to-BF16-WMMA Prefill Kernel (`csrc/qwen4_exp/exl3_moe_rdna4.cu`, `vllm/models/qwen4_exp/amd/exl3_moe.py`):**
  - Replaced two-step BF16 expert reconstruction + `torch._grouped_mm` with a single-pass RDNA4 tensor-core prefill kernel (`moe_forward_prefill_wmma`, `K ∈ {4, 5, 6}`, `WMMA_M_TILE=128`, GPU-side tile scheduler with zero host sync, `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`, FP32 accumulation through output Hadamard, deterministic top-k reduction).
  - MoE-only prefill speedup: **`6.28×` at `M=512`**, **`3.79×` at `M=1024`**, **`2.95×` at `M=2048`**, **`1.86×` at `M=4096`**.
  - Keeping FP32 accumulation across the output Hadamard also **improved** exact 16,378-token KLD on `RedShift-6bpw` from `0.02014` down to **`0.01950`** (`Top-1 = 95.17%`).
- **RDNA4 QSA Sparse Prefill Optimization (`vllm/models/qwen4_exp/amd/ops/qsa.py`):**
  - Switched `_qsa_sparse_paged_gqa_splitk_kernel` to coalesced `[BLOCK_N, HEAD_DIM]` key loads, empty `-1` tile skipping, and `BLOCK_N=16` on `gfx1201` prefill (eliminating VGPR scratch spilling: **`1.58×` faster** on full 16K sparse, **`3.12×` faster** on 2K causal; decode `M=8` stays at `0.96 ms`).
- **Zero-Copy Host-RAM `embed_tokens` (`VLLM_QWEN4_HOST_EMBED=1`, default on for RedShift TP=1):**
  - Keeps the `970 MiB` BF16 input embedding table in pinned system RAM via vLLM's native UVA mapping (`get_accelerator_view_from_cpu_tensor`) and standard `F.embedding` (`0.00000` KLD, `~10 µs` at `M=8`, 100% HIP-graph safe).
  - Frees **`0.96 GiB` VRAM** by default (lifting the default FP8 KV cache pool from `266K` to **`297K` tokens = `1.13×` @ 262K** with Vision + DFlash2 active, and enabling `--max-num-batched-tokens 2048`).
- **Native `K=4` EXL3 Kernel Support (`K ∈ {4, 5, 6}`):**
  - Added `K_BITS = 4` across all decode, grouped-verify, WMMA prefill, and BF16 reconstruct kernels (`0/256` bit mismatches, `0.999994` cos, **`1.20–1.21×` faster** than `K=5` at `M=8..16`), auto-detected from checkpoint safetensors headers — ready for upcoming `RedShift-4bpw` checkpoints.
- **Single Opt-In Speed Toggle (`VLLM_QWEN4_FP8_FAST=1`, default `0` = lossless):**
  - Quantizes only `GDN.in_proj_qkvz`, `QSA.qkv_proj`, and `lm_head` online to RDNA4 Per-Tensor FP8 (`ROCmFP8ScaledMMLinearKernel`), sharing the single FP8 `lm_head` directly with DFlash2 (`0` duplicate copy), while leaving sensitive attention `out_proj`/`o_proj`, `in_proj_ba`, `indexer`, `HC`, `shared_expert`, `router`, `ple`, and `visual` in BF16.
  - Frees **`2.60 GiB` total VRAM** vs `v0.3.0` (`24.38 GiB` with Vision + DFlash2), unlocks **`360,694` FP8 KV tokens (`1.38×` @ 262K)** + `--max-num-batched-tokens 4096`, boosts decode by **`+10–16%`**, and holds exact 16,378-token KLD at **`0.02444`** (still beating Official FP8's `0.0264`).
  - Added `core/0106-compilation-cache-qwen4-redshift-env-factors.patch` (`vllm/compilation/caching.py`) so switching `VLLM_QWEN4_*` flags never hits stale `torch.compile` AOT cache entries, and wired `VLLM_QWEN4_*` pass-through in `scripts/docker-args.sh` and `scripts/create-container.sh`.
- **Verified Quality & Performance (`v0.4.0` AOT image `dc53003536de`):**
  - **Default (Lossless, `VLLM_QWEN4_FP8_FAST=0`):**
    - Exact 16,378-tok KLD: **`0.01950`** (`Top-1 = 95.17%`, sharper than `v0.3.0`'s `0.02014`).
    - `release-check.sh` (`v0.4.0-20261208-1917-dc53003536de.json`): `chat_391=True`, `tool_call=True`, KV pool **`296,897` tok (`1.13×`)**, decode **story `99.3` / code `182.4` / explain `110.4` tok/s**, prefill **`3,031` / `2,770` / `2,614` tok/s** (4K/16K/64K, **`1.90–2.12×` vs `v0.3.0`**), **`2/2` concurrent `166K` needles found in `129.6s`** (**`2.23×` faster than `v0.3.0`'s `289.1s`**).
    - Qwen4 Sampling (`v0.4.0-qwen4-sampling-fp8-262k.json`): Non-thinking **`158.7` / `202.2`**, Thinking **`133.2` / `215.9`**, Greedy **`145.7` / `252.7` tok/s**.
  - **Opt-In FP8 Fast (`VLLM_QWEN4_FP8_FAST=1`):**
    - Exact 16,378-tok KLD: **`0.02444`** (`Top-1 = 94.23%`, beats Official FP8 `0.0264`).
    - `release-check.sh` (`v0.4.0-20261208-1921-dc53003536de.json`): `chat_391=True`, `tool_call=True`, KV pool **`360,694` tok (`1.38×`)**, decode **story `107.5` / code `165.6` / explain `125.0` tok/s**, prefill **`3,344` / `2,955` / `2,808` tok/s** (4K/16K/64K, **`2.04–2.34×` vs `v0.3.0`**), **`2/2` concurrent `166K` needles found in `126.3s`** (**`2.29×` faster**).
    - Qwen4 Sampling (`v0.4.0-qwen4-sampling-fp8fast-262k.json`): Non-thinking **`174.9` / `219.9`** (`+10.2%` mean), Thinking **`135.9` / `209.5`**, Greedy **`156.3` / `282.2` tok/s** (`+15.7%` peak!).

## v0.3.0 (2026-12-08)

All-in lossless Tier A decode optimization (`0.00000` target KLD regression — untouched BF16 target weights, untouched EXL3 routed experts): native RDNA4 `v_dot2_f32_bf16` fused router + shared-expert HIP kernels in a single `torch.compile`-opaque MoE block op, plus `577 GB/s` RDNA4 `fp8_per_tensor` DFlash2 draft `lm_head` (`ROCmFP8ScaledMMLinearKernel`). Cuts total `M=8` verify+draft step latency from **`28.2 ms` -> `22.25 ms` (`-21.1%`)**:

- **Fused RDNA4 `v_dot2_f32_bf16` Router & Shared-Expert HIP Kernels (`csrc/qwen4_exp/exl3_moe_rdna4.cu`, `vllm/models/qwen4_exp/amd/exl3_moe.py`):**
  - Added **Kernel 4 (`router_softmax_topk`)**: native `gfx1201` `v_dot2_f32_bf16` router GEMM + exact FP32 softmax + deterministic sorted top-K + renorm (`100.0%` top-K ID parity, `w_max_diff <= 8e-7`, `2.2–2.4×` faster than PyTorch: `1.20 -> 0.55 ms/40L` at `M=8`).
  - Added **Kernel 5 (`shared_expert_fused_add`)**: fused BF16 `gate_up + SiLU*mul + sigmoid(shared_expert_gate) + down + in-place routed residual add` (`2.43–3.64×` faster than PyTorch: `2.24 -> 0.92 ms/40L` at `M=8`, `2.46 -> 0.68 ms/40L` at `M=1`).
  - Unified router, EXL3 routed experts, and shared expert + add into a single opaque `torch.compile` custom op (`torch.ops.vllm.qwen4_redshift_exl3_moe_block`), eliminating inter-op compile glue and intermediate allocations across all 40 MoE layers (`-4.7 ms/step` end-to-end).
- **Fast RDNA4 `fp8_per_tensor` Draft `lm_head` (`ROCmFP8ScaledMMLinearKernel`, 100% Target-Lossless):**
  - Added `draft_lm_head_quantization: "fp8_per_tensor"` (`Fp8PerTensorOnlineLinearMethod`) to `SpeculativeConfig` / `online/lm_head.py`. On `gfx1201`, scalar-scale `torch._scaled_mm` saturates GDDR6 at **`577–590 GB/s` (`0.88 ms` at `M=7`)** — **`2.17×` faster than BF16 (`1.91 ms`)** and **`1.59×` faster than per-channel FP8 (`1.40 ms`)**, while keeping the target `lm_head` untouched BF16 and preserving identical acceptance length (`AL = 3.25` vs `3.20` BF16).
  - Kept the 5 DFlash2 draft layers in BF16 (`1.11 ms` vs `1.33–1.38 ms` in FP8 on `gfx1201`).
- **Clean KV Cache Startup (`core/0105-gpu-worker-empty-cache-before-kv-bytes.patch`):**
  - Added `gc.collect(); torch.cuda.empty_cache()` after `profile_run()` when `kv_cache_memory_bytes` is set, eliminating spurious startup `HIPCachingAllocator` warnings. Tuned `model.env` to `KV_CACHE_BYTES=3420000000` (`266,146` KV tokens = `1.02×` of `262,144` w/ Vision + DFlash2) and `--max-num-batched-tokens 1024` for bulletproof concurrent 166K+ needle stability.
- **Three Built-In Production Modes (`MODE=default|long_ctx|concurrent` in `model.env`):**
  - **`MODE=default`:** `262,144` (`256K`) ctx, Vision + DFlash2, FP8 KV (`266,146` KV pool = `1.02×`, `--max-num-seqs 2`, `0.02014` KLD).
  - **`MODE=long_ctx`:** **`524,288` (`512K`)** ctx, text-only (`--language-model-only`) + DFlash2, native RDNA4 QAT NVFP4 KV (`538,736` KV pool = `1.03×`, `146.1 / 205.4` Non-thinking, `137.6 / 243.3` Greedy, **`437,099`-tok NIAH `found=True` @ `1,359 tok/s`**, `0` OOM/faults).
  - **`MODE=concurrent`:** `196,608` (`192K`) ctx, up to **4 concurrent streams**, text-only + DFlash2, NVFP4 KV (`431,215` KV pool = `2.19×` @ 192K, **4× parallel 512-tok decode: `244.6 tok/s` aggregate** / `61–89 tok/s` per stream, **`2/2` concurrent `171K` needles `found=True`**, `0` OOM/faults).
- **Checkpoint Naming Correction (`RedShift-5bpw` -> `RedShift-6bpw`):**
  - Renamed default `HF_MODEL`, `MODEL_DIR`, and `SERVED_NAME` to `Abhinand/Qwen4-35B-A3B-RedShift-6bpw` to accurately reflect the true overall GPU effective bpw (`5.969 bpw` text GPU / `6.095 bpw` core GPU / `6.152 bpw` all GPU weights with FP8 MTP, while routed EXL3 experts alone are `5.089 bpw`).
- **Verified Quality & Performance (`v0.3.0` AOT image `381f14726e7e`):**
  - **16,378-token exact KLD gate (default FP8 KV + BF16 GDN SSM):** **`mean_KLD = 0.02014` (`≤ 0.02050` PASS), `Top-1 = 95.08%`** (vs `v0.2.0`'s `0.02017` / `94.97%`); direct `M <= 16` fused MoE block KLD check (`max_num_batched_tokens=8`): **`mean_KLD = 0.01713`**.
  - **`release-check.sh`:** `chat_391=True`, `tool_call=True`, decode **`story 96.9 / code 175.4 (+31.1%) / explain 109.1 tok/s`**, prefill `1,428 / 1,400 / 1,376 tok/s`, **`2/2` concurrent `166K` needles found**.
  - **Qwen4 Recommended Sampling (`v0.3.0-qwen4-sampling-fp8-262k.json`):**
    - **Non-thinking (`T=0.7, top_p=0.80, top_k=20, pp=1.5`):** **`158.7` mean / `202.4` peak tok/s** (vs `v0.2.0` `149.4 / 187.9`).
    - **Thinking (`T=1.0, top_p=0.95, top_k=20`):** **`122.9` mean / `191.9` peak tok/s** (`132.6 / 214.6` across repeated `T=1.0` run; `AL = 3.25`).
    - **Greedy (`T=0.0`):** **`142.8` mean / `244.0` peak tok/s** (vs `v0.2.0` `136.6 / 213.3`).
    - **Long-context NIAH (`209,099` tokens):** **`found=True`**, **`158.5 tok/s` decode** at 209K context!

## v0.2.0 (2026-12-08)

`262,144`-token default context (FP8 KV), faster `M=3..32` speculative verification via 16 KB LDS grouped-expert EXL3 HIP kernels, Qwen4-recommended DFlash2 `block` + `probabilistic` sampling, and native RDNA4 Triton support for Qwen4's QAT `--kv-cache-dtype nvfp4` (`481,890` tokens / `448K` with Vision + DFlash2 in 100% VRAM):

- **16 KB LDS Grouped-Expert EXL3 Verify Kernels (`csrc/qwen4_exp/exl3_moe_rdna4.cu`):**
  - Added GPU-side 1-block slot grouper (`exl3_group_slots_kernel`, HIP-graph safe, zero host sync) + `exl3_moe_gate_up_grouped_kernel<K_BITS>` (`16 KB` LDS, 4 WG/CU occupancy on RDNA4) and `exl3_moe_swiglu_down_grouped_kernel<K_BITS>` (`4 KB` LDS) for `M = 3..32` (`S <= 256`).
  - Bit-exact parity (`max_diff = 0.000000`) vs ungrouped kernels on both `K=5` and `K=6`; `1.44x` faster at `M=8` (`8.69 -> 6.03 ms/40L`), `1.81x` faster at `M=16`, `2.13x` faster at `M=32`. Cuts target `M=8` verify step from `28.45 ms` to `22.15 ms` (`-22%`).
  - Halved prefill weight scratch (`_PREFILL_EXPERT_CHUNK = 32`, `-128 MiB` permanent VRAM) and freed intermediate chunk tensors immediately.
- **FP8 KV + `1× 262,144` Context Default (Passes `≤ 0.02050` Exact KLD Gate):**
  - Default `model.env` now serves `--kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 --attention-config '{"indexer_kv_dtype":"fp8"}'` with `MAX_MODEL_LEN=262144` and `3.30 GiB` KV (`273,066` KV tokens = `1.04×` of `262,144` with Vision + DFlash2, `0` OOM warnings).
  - Verified against the 16,378-token exact BF16 reference: **`mean_KLD = 0.02017` (`Top-1 = 94.97%`, `≤ 0.02050` PASS)**; `2/2` concurrent `166K`-token NIAH needles passed in `release-check.sh`.
- **DFlash2 Block Verification + Probabilistic Drafting + Shared BF16 `lm_head`:**
  - Enabled `"rejection_sample_method":"block","draft_sample_method":"probabilistic"` for high acceptance under Qwen4's recommended Thinking (`T=1.0`) and Non-thinking (`T=0.7`) sampling, and shared the target's BF16 `lm_head` (`+0.49 GiB` VRAM reclaimed for 262K+ headroom).
  - Measured on final `v0.2.0` image (512 tok across 5 domains):
    - **Non-thinking (`T=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`):** **`149.4 tok/s` mean / `187.9 tok/s` peak** (`math 187.9`, `json 177.5`, `code_edit 165.9`, `code 149.7`, `prose 66.1`).
    - **Thinking (`T=1.0, top_p=0.95, top_k=20`):** **`119.2 tok/s` mean / `206.1 tok/s` peak** (`math 206.1`, `code 102.0`, `json 101.9`, `code_edit 99.1`, `prose 87.0`).
    - **Greedy (`T=0.0`):** **`136.6 tok/s` mean / `213.3 tok/s` peak**; `release-check.sh` decode jumped to `93.5 / 133.8 / 102.2 tok/s` (`+10.4%` story, `+10.2%` code vs `v0.1.0` DFlash2).
- **Native RDNA4 QAT NVFP4 KV Cache (`--kv-cache-dtype nvfp4`, Opt-In `448K` in 100% VRAM):**
  - Added portable RDNA4 Triton kernels (`qsa_store_nvfp4_cache`, `qsa_sparse_paged_attention_nvfp4`) in `vllm/models/qwen4_exp/amd/` implementing Qwen4's native QAT NVFP4 KV format (`E2M1` + `E4M3FN`/16 block scales, exact vs FP32 reference, `0.000000` run-to-run diff).
  - Unlocks **`481,890` KV tokens (`1.05×` of `448K` = `458,752`) WITH Vision + DFlash2 in `3.30 GiB` VRAM** (`136.7 tok/s` mean / `185.9 tok/s` peak Non-thinking, `112.6` / `183.4` Thinking, `1,932 tok/s` prefill at `399K` context; exact 16,378-tok KLD vs BF16 KV = `0.02484`).

## v0.1.0 (2026-12-08)

Initial native 1x Radeon AI PRO R9700 (`gfx1201`, RDNA4, 32 GiB) port for `Qwen4-35B-A3B-RedShift-6bpw` (originally named `RedShift-5bpw` before correcting to true overall GPU bpw in `v0.3.0`):

- **Native RDNA4 EXL3 QTIP (`mul1`, `K ∈ {5, 6}`) Fused-MoE HIP kernels** (`csrc/qwen4_exp/exl3_moe_rdna4.cu`, zero `exllamav3` runtime dependency, AOT-built as `vllm._qwen4_exl3_rdna4` via CMake):
  - Wave32 coalesced `__shfl` trellis decode + RDNA4 `v_dot2_f32_f16` (`__builtin_amdgcn_fdot2`) + Split-K=2 for `M=1` decode (`42.8 us/L`, `1.61x` faster) and HIP-graph-safe multi-row verify up to `M=128`.
  - 32 KB XOR-swizzled LDS transposed BF16 expert reconstruction + fused gate/up col-major `torch._grouped_mm` + deterministic fixed-order slot reduction (`2.0–2.6x` faster prefill, `~2,000 tok/s` at 8K/32K, `0.000000` run-to-run diff).
  - Verified on the final AOT production image against the 16,378-token BF16 reference: `mean_KLD = 0.01990` (`≤ 0.02050` gate, `Top-1 = 95.29%`).
- **Disk-offloaded FP8 PLE embeddings on ROCm** with parallel `posix_fadvise(POSIX_FADV_WILLNEED)` + zero-syscall C++ `mmap` gather (`0 GiB` VRAM, `0 GiB` pinned RAM).
- **Lossless speculative decoding (MTP-3 + DFlash2):**
  - Reclaimed `1.89 GiB` duplicate BF16 `embed_tokens`/`lm_head` allocation in `Qwen4ExpMTP` at `PP=1` + added R9700 Triton FP8 MoE config (`E=256, N=512`).
  - Integrated `SupportsEagle3` attention-input HC-mix taps on `Qwen4ExpModel` for `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0), reclaimed `1.90 GiB` duplicate DFlash `embed_tokens`/`lm_head`, and enabled mathematically lossless `draft_lm_head_quantization="fp8"` on DFlash2 (`135 tok/s` mean, `217 tok/s` math).
- **Lossless defaults:** BF16 dense/attention/shared/`lm_head`/HC/vision, exact EXL3 routed experts, and BF16 KV cache (`~68K` tokens with DFlash2, `~100K` with MTP-3); opt-in `--kv-cache-dtype fp8` fits `265K` tokens (`1.01x` at `262,144`).
