# vllm-redshift

<p align="center">
  <img src="./assets/banner.png" alt="vLLM RedShift — Fast vLLM ports for Radeon RDNA GPUs" width="640">
</p>

<p align="center">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-Radeon%20AI%20PRO%20R9700-ED1C24">
  <img alt="arch" src="https://img.shields.io/badge/arch-gfx1201%20%C2%B7%20RDNA4-555">
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-10.0%20(pip)-555">
  <img alt="quality" src="https://img.shields.io/badge/quality-lossless%20spec%20decode%20%26%20KLD--gated-2EA44F">
</p>

**Run frontier open models on a single 32 GB AMD Radeon GPU — at full long context, full fidelity, and full speed.**

Upstream vLLM routinely launches new architectures only for NVIDIA Hopper/Blackwell or AMD MI355X datacenter GPUs, leaving consumer RDNA4 cards (`gfx1201`, 32 GB) either unsupported or stuck on slow, heavily compressed fallbacks. **vllm-redshift** bridges that gap one model at a time: native RDNA4 HIP & Triton kernels, lossless speculative decoding, and VRAM-engineered KV/offload paths — maintained as clean, byte-exact patch series on top of pinned upstream vLLM and shipped as turnkey OpenAI-compatible Docker images.

## Supported models at a glance (1× Radeon AI PRO R9700, 32 GB)

| Model | Weights & Fidelity | Context & Modes | Decode Speed (Spec Decode) | Prefill Speed | Full Guide |
|---|---|---|---|---|---|
| **[Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md)** (`v0.3.0`)<br>35B / 3B active hybrid GDN+QSA MoE + Vision + PLE | [`RedShift-6bpw`](https://huggingface.co/Abhinand/Qwen4-35B-A3B-RedShift-6bpw): untouched BF16 dense/attn/shared/`lm_head`/vision + EXL3 `K=5,6` routed experts (`5.09 bpw` routed / `6.15 bpw` all GPU weights, `26.03 GiB`) + NVMe-offloaded FP8 PLE (`19.07 GiB`, `0` VRAM). **KLD `0.0201` vs BF16** (25% lower than 37 GB Official FP8) | **`default`:** `262K` ctx + Vision + DFlash2 (FP8 KV)<br>**`long_ctx`:** **`512K`** (`524,288`) text + DFlash2 (NVFP4 KV, `538K` pool)<br>**`concurrent`:** `192K` × **4 streams** + DFlash2 (NVFP4 KV, `431K` pool) | **DFlash2 `k=7`** (`AL = 3.25`):<br>• Non-thinking (`T=0.7`): **`158.7` mean / `202.4` peak tok/s**<br>• Thinking (`T=1.0`): **`122.9–132.6` mean / `214.6` peak tok/s**<br>• Greedy (`T=0.0`): **`142.8` mean / `244.0` peak tok/s** (`175.4` code)<br>• 4× concurrent: **`244.6 tok/s` aggregate** (`61–89`/stream)<br>• Long ctx: **`158.5 tok/s` at 209K** | **`1,400–1,850` tok/s** (`4K–64K`), **`1,359` tok/s** at `437K` NIAH | [`docs/models/qwen4-35b-a3b.md`](docs/models/qwen4-35b-a3b.md)<br>[`CHANGELOG.md`](models/qwen4-35b-a3b/CHANGELOG.md) |
| **[Inkling-2-Mini](docs/models/inkling-2-mini.md)** (`v0.5.1`)<br>26B / 3.5B active MoE + Vision | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini): **as shipped** (NVFP4 + MXFP8 experts, BF16 dense/attn/`lm_head`/vision, `20 GiB`, zero requantization) | **`196,608` (`192K`)** × **2 concurrent** requests (`416,701`-tok FP8 KV pool) + up to 64 images/prompt | **DSpark `k=7`** (adaptive verify):<br>• `T=1.0`: **`92–116` tok/s** short, **`~137` tok/s** at 41K, **`118–136` tok/s** at 159K<br>• `T=0.0`: **`90–134` tok/s** (`2.9–4.3×` llama.cpp Q8) | **`4,582` tok/s** @ 4K<br>**`4,495` tok/s** @ 16K<br>**`3,741` tok/s** @ 64K | [`docs/models/inkling-2-mini.md`](docs/models/inkling-2-mini.md)<br>[`CHANGELOG.md`](models/inkling2-mini/CHANGELOG.md) |

Both models include native reasoning parsers, OpenAI tool calling, multimodal vision support, and `ROCPROFILER_REGISTER_ENABLED=0` for ~0% idle CPU usage.

## Why vllm-redshift?

### Qwen4-35B-A3B (`models/qwen4-35b-a3b`)
Running Qwen4-35B-A3B on a 32 GB card normally forces a painful trade-off: either crush the whole model down to 3–4 bit GGUFs (losing tool-calling accuracy and dropping vision) or give up on long context. `vllm-redshift` delivers **BF16-grade quality + `262K–512K` context + `159–245 tok/s`** natively inside vLLM:

- **Zero `exllamav3` runtime dependency — pure RDNA4 HIP:** Custom AOT-compiled wave32 HIP kernels (`csrc/qwen4_exp/exl3_moe_rdna4.cu`) run EXL3 `mul1` (`K ∈ {5, 6}`) routed experts with 16 KB LDS grouped-expert verify (`M = 3..32`), plus fused `gfx1201` `v_dot2_f32_bf16` router+softmax+top-K and shared-expert+residual-add inside a single `torch.compile`-opaque MoE block op (`-21%` step latency in `v0.3.0`).
- **Near-BF16 fidelity on 32 GB:** Dense text, GDN, QSA, shared experts, `lm_head`, HyperConnections, and the vision tower stay untouched BF16 — hitting **`0.02014` exact KLD** vs full BF16 across 16,378 tokens (**25% closer to BF16 than 37 GB Official FP8**).
- **Zero-VRAM NVMe PLE streaming:** The 19.1 GiB FP8 Per-Layer n-gram Embedding table streams directly from NVMe via parallel `posix_fadvise` + zero-syscall C++ `mmap` gather (`0 GiB` VRAM, `0 GiB` pinned RAM).
- **Native RDNA4 QAT NVFP4 KV cache (`--kv-cache-dtype nvfp4`):** Custom RDNA4 Triton kernels unlock Qwen4's quantization-aware NVFP4 KV format directly on `gfx1201`, scaling a single 32 GB card to **`524,288` (`512K`) context** (`437K` NIAH verified at `1,359 tok/s`) or **`4` concurrent streams at `196K`** (`244.6 tok/s` aggregate) with DFlash2 still enabled.
- **Mathematically lossless DFlash2 (`k=7`) + built-in MTP-3 fallback:** Uses `block` verification + `probabilistic` drafting with a `577 GB/s` RDNA4 `fp8_per_tensor` draft `lm_head` (`ROCmFP8ScaledMMLinearKernel`) while target verification stays 100% BF16.

### Inkling-2-Mini (`models/inkling2-mini`)
Upstream vLLM targets CUDA Hopper/Blackwell and AMD MI355X (`gfx950`) block-scaled matrix instructions that RDNA4 doesn't have. `vllm-redshift` keeps the **exact official weights as shipped** (zero requantization) and replaces the math underneath:

- **Exact NVFP4 + MXFP8 experts on RDNA4:** Custom Triton kernels decode weights to fp16 in registers and run on RDNA4 matrix cores, with a fused SwiGLU multi-row GEMV for 1–6 token verify.
- **Custom Triton attention + FP8 KV:** Implements Inkling's relative-position bias, attention sinks, and L2 clipping natively on ROCm (`~4,600 tok/s` prefill — `5.5×` Strata, `8.9–24×` llama.cpp).
- **2× `196K` concurrent context in 32 GB:** Tail-only sliding-window conv-state tracking cuts per-request 196K state from `7.2 -> 3.9 GiB`, fitting two full `196K` sessions simultaneously (`416K` KV pool).
- **DSpark speculative decoding with online adaptive verification:** Output-exact FP8 drafter, single-launch Markov recurrence, sampled drafts for `T=1.0`, and online context-aware verify-width tuning (`118–137 tok/s` at 41K–159K context).

<details>
<summary>Inkling-2-Mini head-to-head chart vs Strata &amp; llama.cpp (full details in docs/models/inkling-2-mini.md)</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/inkling2-mini-compare-dark.svg">
  <img alt="Inkling-2-Mini on one Radeon AI PRO R9700 vs Strata and llama.cpp." src="./assets/inkling2-mini-compare-light.svg" width="100%">
</picture>

Measured on `v0.4.0` (`results/inkling2-mini/compare-v0.4.0-20261122.json`); `v0.5.0`/`v0.5.1` added another +7–12% decode at `T=1.0` (`~137 tok/s` at 41K, `118–136 tok/s` at 159K). See [`docs/models/inkling-2-mini.md`](docs/models/inkling-2-mini.md) for the complete tables and methodology.

</details>

## Quick start

```bash
git clone --recursive https://github.com/abhinand5/vllm-redshift && cd vllm-redshift
```

### Run Qwen4-35B-A3B (3 ready-to-run modes)

```bash
scripts/build-image.sh qwen4-35b-a3b   # or IMAGE=ghcr.io/abhinand5/vllm-redshift:qwen4-35b-a3b

# 1. Default: 262K context, Vision + DFlash2, FP8 KV (0.0201 exact KLD)
MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# 2. Long context: 512K (524,288) context, text-only + DFlash2, native QAT NVFP4 KV (538K pool)
MODE=long_ctx MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# 3. Concurrent: 192K (196,608) context, up to 4 concurrent streams + DFlash2, NVFP4 KV (431K pool, 245 tok/s agg)
MODE=concurrent MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b
```

*(If [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is at `~/models/Qwen4-35B-A3B-Dflash2` or `DRAFT_DIR=...`, DFlash2 `k=7` activates automatically; otherwise it falls back seamlessly to the checkpoint's built-in MTP-3.)*

### Run Inkling-2-Mini

```bash
scripts/build-image.sh inkling2-mini   # or IMAGE=ghcr.io/abhinand5/vllm-redshift:inkling2-mini
MODEL_DIR=~/models/Inkling-2-Mini scripts/serve.sh inkling2-mini
```

Then talk to either model like any OpenAI endpoint on port `8005`:
```bash
curl localhost:8005/v1/chat/completions -H content-type:application/json \
  -d '{"model":"Qwen4-35B-A3B-RedShift-6bpw","messages":[{"role":"user","content":"Hi! What can you do?"}]}'
```

Want persistent containers for `docker start` / `docker stop` (or `modelctl`)?
```bash
scripts/create-container.sh qwen4-35b-a3b
MODE=long_ctx scripts/create-container.sh qwen4-35b-a3b vllm-qwen4-longctx
MODE=concurrent scripts/create-container.sh qwen4-35b-a3b vllm-qwen4-concurrent
```

## How the repo works

Upstream vLLM is a pinned git submodule (`vllm/`, never edited). Each model directory names the upstream commit it
targets and a patch series on top, so models can sit on different vLLM versions and a rebase is "bump the commit,
refresh the patches".

```
models/<model>/model.env       VERSION, VLLM_COMMIT, PATCHES, modes, image tag, serve flags
models/<model>/patches/        upstream/ open upstream PRs the model needs (dropped as they merge)
                               core/     small generic vLLM fixes, one per patch
                               model/    the model's AMD backend + its tests
models/<model>/CHANGELOG.md    what changed per version, with numbers
docs/models/<model>.md         complete user guide, modes, benchmarks, and tuning
docker/Dockerfile.rocm-gfx1201 pip ROCm 10.0 (TheRock) + torch 2.13 + Triton 3.8, no system ROCm needed
results/<model>/*.json         verified benchmark runs from each release
```

<details>
<summary><b>Scripts</b></summary>

| script | what it does |
|---|---|
| `scripts/prepare.sh <model>` | `build/<model>/src` = `vllm@VLLM_COMMIT` + patches |
| `scripts/build-image.sh <model>` | Docker image (AOT-builds vLLM C++/HIP/Rust for `gfx1201`; `MAX_JOBS=6`) |
| `scripts/serve.sh <model>` | OpenAI server in Docker on `127.0.0.1:$PORT` |
| `scripts/create-container.sh <model> [name]` | persistent container `vllm-<model>` for `docker start/stop` managers |
| `scripts/serve-native.sh <model>` | same without Docker, from an existing pip-ROCm venv |
| `scripts/export-series.sh <model> <clone> <branch>` | re-cut the patches from a dev branch; proves they rebuild it byte for byte |
| `scripts/release-check.sh <model>` | serve the image, measure it, print it next to the previous run |
| `scripts/build-context.sh <model>` | Docker build context, shared by `build-image.sh` and CI |

</details>

<details>
<summary><b>Development and release workflow</b></summary>

Development happens on a branch in a full vLLM clone (no fork or remote needed). To ship:
1. `scripts/export-series.sh <model> <clone> <branch>`: writes the patches, fails if a changed path is not covered by
   `series.conf`, and proves `VLLM_COMMIT + series` is byte-identical to the branch.
2. `scripts/build-image.sh <model>`, then `scripts/release-check.sh <model>`: prints this build next to the previous one.
3. Decide, commit, push. The check never blocks a release.
4. To publish: bump `VERSION` + `CHANGELOG.md`, commit, push the tag `<model>/vX.Y.Z`; CI builds and pushes to GHCR
   (it refuses a tag that does not match `VERSION` or has no changelog entry):
   ```bash
   git tag qwen4-35b-a3b/v0.3.0 && git push origin qwen4-35b-a3b/v0.3.0
   ```

Each model has its own semver: MAJOR = incompatible serve flags/defaults, API behaviour or weights; MINOR = new vLLM
base or new optimizations; PATCH = fixes only (`0.x` while the port is still moving). Image tags:
`ghcr.io/abhinand5/vllm-redshift:<model>-vX.Y.Z`, `:<model>-vX.Y` (latest patch), `:<model>` (latest release),
`:<model>-<vllm commit>`. A manual CI run publishes only `:<model>-dev-<sha>`; pushing to `main` never publishes.

</details>

<details>
<summary><b>Host &amp; ROCm notes</b></summary>

- Never use a system ROCm 10.1 HIP runtime (it segfaults in `hipStreamCreateWithFlags`); the image ships its own pip ROCm 10.0 (TheRock).
- Set `HIP_VISIBLE_DEVICES=0` when an integrated GPU is present (`scripts/docker-args.sh` sets this automatically).
- Native (no Docker): a venv with torch 2.13+rocm10.0, Triton 3.8 and a vLLM build of the same commit + patches:
  `VENV=/path/.venv-rocm SO_DIR=/path/vllm-build/vllm scripts/serve-native.sh <model>`.

</details>
