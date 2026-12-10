# vllm-redshift

<p align="center">
  <img src="./assets/banner.png" alt="vLLM RedShift — Fast vLLM ports for Radeon RDNA GPUs" width="640">
</p>

<p align="center">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-Radeon%20AI%20PRO%20R9700%20%7C%20Blackwell%20sm__120%20(Beta)-ED1C24">
  <img alt="arch" src="https://img.shields.io/badge/arch-gfx1201%20RDNA4%20%C2%B7%20sm__120%20Beta-555">
  <img alt="ROCm" src="https://img.shields.io/badge/ROCm-10.0%20(pip)-555">
  <img alt="quality" src="https://img.shields.io/badge/quality-lossless%20spec%20decode%20%26%20KLD--gated-2EA44F">
</p>

**Run frontier open models on a single 32 GB GPU — at full long context, full fidelity, and full speed.**

Upstream vLLM routinely launches new architectures only for NVIDIA Hopper/Blackwell or AMD MI355X datacenter GPUs, leaving consumer RDNA4 cards (`gfx1201`, 32 GB) either unsupported or stuck on slow, heavily compressed fallbacks. **vllm-redshift** bridges that gap one model at a time: native RDNA4 HIP & Triton kernels, lossless speculative decoding, and VRAM-engineered KV/offload paths — maintained as clean, byte-exact patch series on top of pinned upstream vLLM and shipped as turnkey OpenAI-compatible Docker images.

## Supported models

All numbers on 1× Radeon AI PRO R9700 (32 GB).

| | **[Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md)** · `v0.6.1` | **[Inkling-2-Mini](docs/models/inkling-2-mini.md)** · `v0.5.1` |
|---|---|---|
| **Model** | 35B MoE, 3B active · vision | 26B MoE, 3.5B active · vision |
| **Weights** | [`RedShift-6bpw`](https://huggingface.co/abhinand/Qwen4-35B-A3B-RedShift-6bpw), `22.3 GiB` GPU (W8A16) · `26.0 GiB` pure BF16 dense | [Official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) as shipped, 20 GiB |
| **Quality** | KLD **`0.0233`** (`94.81%` Top-1) — beats Official FP8 (`0.0264`) · `0.0195` pure BF16 · **LiveCodeBench v6 `56.39%`** (> Official FP8 `56.17%`) | Unchanged (no requantization) |
| **Context** | 262K + vision · 512K text · 4 × 192K | 192K × 2 requests |
| **Decode** | **`204–213` mean / `286` peak Chat · `289` peak Greedy** (`150–166` Thinking) · `145` no-spec on Blackwell `sm_120` (Beta) | 92–137 tok/s at `T=1.0` |
| **Prefill** | **`8,046 tok/s`** (8K) / **`7,068 tok/s`** (16K) native RDNA4 `i8a8` WMMA (`+56.5%` vs `v0.5.0`) | 3,700–4,600 tok/s (4K–64K) |
| **Spec decode** | DFlash2 `k=7` (`incoai` / `RadixArk`), lossless (MTP-3 fallback) | DSpark `k=7`, output-exact |
| **GPUs** | 1× AMD R9700 (`gfx1201`) · **NVIDIA Blackwell `sm_120` / RTX 5090 (Beta)** | 1× AMD R9700 (`gfx1201`) |
| **More** | [Guide](docs/models/qwen4-35b-a3b.md) · [Changelog](models/qwen4-35b-a3b/CHANGELOG.md) | [Guide](docs/models/inkling-2-mini.md) · [Changelog](models/inkling2-mini/CHANGELOG.md) |

Both models ship native reasoning parsers, OpenAI tool calling and vision, and idle at ~0% CPU (`ROCPROFILER_REGISTER_ENABLED=0`).

## Why vllm-redshift?

### Qwen4-35B-A3B

On a 32 GB card you normally choose between a 3–4 bit GGUF (worse tool calling, no vision) and short context. `v0.6.0` delivers near-BF16 quality that beats Official FP8 on full LiveCodeBench v6, **8,046 tok/s 8K / 7,068 tok/s 16K prefill**, and **up to 289 tok/s decode** inside vLLM:

- **Beats Official FP8 in a 32 GB footprint.** Routed experts use 5–6 bit EXL3; dense/attention/shared/`lm_head`/HC weights run in Group-128 INT8 **W8A16** decode + Group-128 **`i8a8` WMMA** prefill with lossless BF16 `HC.up`, `shared_expert`, and QSA `0..2048` (**`0.02333` exact KLD / `94.81%` Top-1** vs BF16 — 11.7% better than Official FP8 `0.0264`; set `VLLM_QWEN4_W8A16=0` for pure BF16 dense at **`0.01950` KLD**). On full zero-subsetting **LiveCodeBench v6 (`n=454`)**, `RedShift-6bpw` scores **`56.39%` (`256/454`)**, beating **Official FP8 (`56.17%`, `255/454`)** vs **BF16 (`57.71%`, `262/454`)**.
- **Pure RDNA4 HIP & `i8a8` WMMA kernels (`8,046 tok/s` 8K prefill, `18.65 ms/step` decode).** Zero `exllamav3` at runtime: Group-128 `i8a8` WMMA EXL3 MoE & Direct-B dense prefill; fused `hc_combine_norm_quant` + lossless W8A16 `hc_up_gate_mix`; QSA v7 `BKV=64` FP8 sparse + zero-spill `D_SPLIT=2` BF16 dense; 1-launch RDNA4 BF16 WMMA chunked GDN with native prefix-cache checkpoints (`64/64` exact parity); 1-launch persistent decode kernels; and a 16-thread `ple_mmap_gather_cpu` pool. Source: `csrc/qwen4_exp/exl3_moe_rdna4.cu` in the [model patch](models/qwen4-35b-a3b/patches/model/0201-qwen4-amd-gfx1201-exl3-ple-mtp-dflash2.patch).
- **NVIDIA Blackwell `sm_120` / RTX 5090 support (Beta).** Native Warp32 CUDA EXL3 QTIP (`mul1`, `K ∈ {4, 5, 6}`) fused MoE kernels (`csrc/qwen4_exp/exl3_moe_cuda.cu`, `0.95 ms` for 40 MoE layers at `M=1`, `cos=0.999988`) + host-pinned `embed_tokens`. Validated on RTX PRO 6000 Blackwell (`sm_120`) under a strict 32 GB RTX 5090 budget (`26.68 GiB` reserved / `27.18 GiB` peak, `144.5 tok/s` single-stream greedy without spec decode). Currently **Beta** pending live RTX 5090 testing.
- **Zero-copy host-RAM `embed_tokens` + 16-thread NVMe-offloaded PLE.** Input embeddings stay in pinned host RAM (`+0.96 GiB` VRAM free, `0.00000` KLD) and the 19.1 GiB PLE table streams from NVMe via a 16-thread `mmap` + `posix_fadvise` pool (`~2 ms` warm 8K gather).
- **Opt-in precision & speed toggles.** Default is `v0.6.0` (`0.02333` KLD, `94.81%` Top-1, `8,046 tok/s` 8K prefill). Add `VLLM_QWEN4_DENSE_I8A8=0 VLLM_QWEN4_QSA_FP8_PREFILL=0` for 16-bit W8A16 prefill (`0.02203` KLD), `VLLM_QWEN4_W8A16=0` for pure BF16 dense (`0.01950` KLD), or `VLLM_QWEN4_DFLASH_W4_LM_HEAD=1` for a 4-bit (~262 MiB) DFlash2 draft `lm_head`.
- **NVFP4 KV cache + lossless speculative decoding.** Native RDNA4 QAT NVFP4 KV reaches 512K context or 4 streams at 192K; DFlash2 `k=7` (`incoai/Qwen4-35B-A3B-DFlash2` or `RadixArk/Qwen4-35B-A3B-Dflash2`) drafts losslessly (MTP-3 fallback built in).

<details>
<summary>Qwen4-35B-A3B v0.5.0 performance on 1× R9700 &amp; full LiveCodeBench v6 charts (full tables in docs/models/qwen4-35b-a3b.md)</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/qwen4-35b-a3b-r9700-dark.svg">
  <img alt="Qwen4-35B-A3B v0.5.0 on one Radeon AI PRO R9700: 5.1K–5.8K prefill and up to 317 tok/s decode vs v0.4.0 and v0.3.0." src="./assets/qwen4-35b-a3b-r9700-light.svg" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/qwen4-35b-a3b-lcb-v6-dark.svg">
  <img alt="Full LiveCodeBench v6 (n=454, zero subsetting): RedShift-6bpw 56.39% beats Official FP8 56.17% vs BF16 57.71%." src="./assets/qwen4-35b-a3b-lcb-v6-light.svg" width="800">
</picture>

</details>

### Inkling-2-Mini

Upstream vLLM relies on block-scaled matrix instructions that only Hopper, Blackwell and MI355X have. vllm-redshift keeps the official weights untouched and replaces the kernels:

- **Exact NVFP4 + MXFP8 experts on RDNA4.** Triton kernels decode weights to fp16 in registers and use RDNA4 matrix cores, with a fused SwiGLU GEMV for 1–6 token verify.
- **Native attention with FP8 KV.** Relative-position bias, attention sinks and L2 clipping run natively on ROCm: ~4,600 tok/s prefill, 5.5× Strata and 8.9–24× llama.cpp.
- **Two 192K sessions in 32 GB.** Tail-only sliding-window conv-state tracking cuts per-request state from 7.2 to 3.9 GiB (416K-token KV pool).
- **DSpark speculative decoding with adaptive verify.** Output-exact FP8 drafter that tunes verify width to the context online: 118–137 tok/s at 41K–159K.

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

# default (v0.6.0 RDNA4 i8a8 WMMA prefill + W8A16 decode): 262K + vision, 0.0233 KLD (94.81% Top-1), 8,046 tok/s 8K prefill
MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# pure BF16 dense mode (0.0195 KLD lossless):
VLLM_QWEN4_W8A16=0 MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# long_ctx: 512K context, text only, NVFP4 KV
MODE=long_ctx MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b

# concurrent: 4 streams × 192K, text only, NVFP4 KV
MODE=concurrent MODEL_DIR=~/models/Qwen4-35B-A3B-RedShift-6bpw scripts/serve.sh qwen4-35b-a3b
```

DFlash2 turns on automatically when [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) is at `~/models/Qwen4-35B-A3B-DFlash2-incoai` or [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is at `~/models/Qwen4-35B-A3B-Dflash2` (or `DRAFT_DIR=...`); otherwise the built-in MTP-3 head is used.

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

| Path | Contents |
|---|---|
| `models/<model>/model.env` | `VERSION`, `VLLM_COMMIT`, `PATCHES`, modes, image tag, serve flags |
| `models/<model>/patches/upstream/` | open upstream PRs the model needs (dropped as they merge) |
| `models/<model>/patches/core/` | small generic vLLM fixes, one per patch |
| `models/<model>/patches/model/` | the model's AMD backend and its tests |
| `models/<model>/CHANGELOG.md` | what changed per version, with numbers |
| `docs/models/<model>.md` | user guide: modes, benchmarks, tuning |
| `docker/Dockerfile.rocm-gfx1201` | pip ROCm 10.0 (TheRock) + torch 2.13 + Triton 3.8; no system ROCm needed |
| `results/<model>/*.json` | verified benchmark runs from each release |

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
