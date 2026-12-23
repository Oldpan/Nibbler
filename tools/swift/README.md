# Swift-Qwen4-35B-A3B Adaptation for Nibbler (DGX Spark)

This directory contains the reproducible adaptation kit for running **`Swift-Qwen4-35B-A3B`** (NVFP4 + `Swift-Qwen4-35B-A3B-Dflash2-Agent` + custom Hessian-weighted GPTQ `dense_w4`) at full speed on stock **`Nibbler 0.4.12+`** binaries for NVIDIA DGX Spark (GB10 / Linux aarch64), with **zero C++/CUDA engine patches**.

> **Note on upstream engine compatibility (`v0.4.12+`)**
> Earlier `v0.4.2` local workarounds (Linux UMA `/proc/meminfo` `MemAvailable` accounting and CUDA 13.0 `.L2::cache_hint` guards in `src/kern/hc/`) have all been superseded by upstream `Nibbler v0.4.6+` / `v0.4.12` (`src/gpu/device_linux.cpp` natively reads `/proc/meminfo` on unified memory and Linux builds target CUDA 13.0 / driver 580+). Therefore, this fork keeps the C++/CUDA engine completely untouched so upstream updates merge cleanly.

---

## Why Swift-Qwen4 Needed Weight-Level Adaptation

Running `TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4` (11 shards, 124,267 tensors) directly on Nibbler hits two root causes:

1. **Cross-shard GDN split disables `kStageGdn` across all 30 linear-attention layers (`core.cpp` `all_fused` guard):**
   - Nibbler marks each GDN layer `g.fused` only when `[in_proj_a, in_proj_b, in_proj_qkv, in_proj_z]` are stored contiguously in canonical order.
   - If even 1 of the 30 GDN layers spans two safetensors shards, Nibbler turns off `kStageGdn` for all 30 layers, adding **~1.01 GB** of BF16 reads per decode step.
   - `repack_swift_gdn.py` symlinks untouched shards (`01..08`) and losslessly repacks only the touched shards (`09/10/11`) in a few seconds so all 120 GDN `in_proj_*` tensors sit contiguously at the start of shard 11.

2. **Fine-tuned dense weights cannot reuse the base Qwen4 `dense-nvfp4` GPTQ side file:**
   - Reusing the base checkpoint's `dense-nvfp4.safetensors` mismatches Swift's fine-tuned dense channels; passing `--no-w4` disables fast 8-bit prefill (`prompt_r16 / hc2 / gdnc / k4x2 / a16`) and drops decode speed ~17%.
   - Running upstream `tools/w4cal/w4cal.py` against the repacked `Swift-Qwen4-35B-A3B-NVFP4-Fused` checkpoint produces a dedicated Hessian-weighted GPTQ `dense_w4` side file (`dense-nvfp4-swift-gptq.safetensors`, 560.5 MiB, 80 calibrated matrices, 77 loaded by default after Nibbler's `attn_o@11/15/19` skip).

---

## Reproduction Steps

### 1. Required Model Files

- Main checkpoint: `TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4`
- Drafter: `quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`

### 2. Losslessly Repack GDN Shards

```bash
# Optional read-only check on the original checkpoint
python3 tools/swift/repack_swift_gdn.py --verify /path/to/Swift-Qwen4-35B-A3B-NVFP4

# Losslessly repack (symlinks untouched shards 01..08, rewrites 09..11)
python3 tools/swift/repack_swift_gdn.py \
  --src /path/to/Swift-Qwen4-35B-A3B-NVFP4 \
  --dst /path/to/Swift-Qwen4-35B-A3B-NVFP4-Fused
```

### 3. Calibrate Custom Swift GPTQ `dense_w4` Side File

Collect Hessians (`hess_A`, `hess_B`) via Nibbler's `w4_calib` pipeline (`tools/w4cal/`) on the repacked Swift checkpoint, then run upstream `tools/w4cal/w4cal.py` with `NIBBLER_MODEL_DIR`:

```bash
NIBBLER_MODEL_DIR=/path/to/Swift-Qwen4-35B-A3B-NVFP4-Fused \
python3 tools/w4cal/w4cal.py \
  --hess /path/to/hess_A /path/to/hess_B \
  --damp 0.1 --block 128 --offsets -4..1 --jobs 8 \
  --out /path/to/dense-nvfp4-swift-gptq.safetensors
```

The exact calibration parameters and matrix list are recorded in [`dense-nvfp4-swift-gptq.manifest.json`](dense-nvfp4-swift-gptq.manifest.json) (`sha256: d9631ed1386c3f7886c8cda09e8931e4bb070e7b31bca56a9b29f63535cb7fb8`).

*(Alternative without offline calibration: start Nibbler with `NIBBLER_W4_FILE=rtn` to use online RTN NVFP4 dense quantization.)*

### 4. Assemble `--models` Layout & Serve

```text
models-swift-gptq/
├── qwen4-nvfp4 -> /path/to/Swift-Qwen4-35B-A3B-NVFP4-Fused
├── dflash2     -> /path/to/Swift-Qwen4-35B-A3B-Dflash2-Agent
└── w4/
    └── dense-nvfp4.safetensors -> /path/to/dense-nvfp4-swift-gptq.safetensors
```

Launch with [`serve_nibbler_swift.sh`](serve_nibbler_swift.sh) (or install as a user service using [`qwen4-nibbler-swift.service.example`](qwen4-nibbler-swift.service.example)):

```bash
NIBBLER_BIN=/path/to/Nibbler-0.4.12-linux-arm64/bin/nibbler \
NIBBLER_MODELS=/path/to/models-swift-gptq \
bash tools/swift/serve_nibbler_swift.sh
```

---

## Measured DGX Spark Results (GB10, 128 GB UMA, Driver 580)

### Held-out Dense Proxy Loss (`Fit A -> Eval B`, 1,136,535 tokens)

| Dense Group | Uncalibrated `w4=rtn` | Scale Search Only | **Swift-GPTQ** | Error Reduction |
| :--- | ---: | ---: | ---: | ---: |
| `attn_o` | 0.05813 | 0.04130 | **0.00538** | **10.8×** |
| `gdn_in` | 0.00131 | 0.00097 | **0.00050** | **2.62×** |
| `attn_q / k / v / ik` | 0.00118–0.00362 | 0.00093–0.00291 | **0.00053–0.00167** | **2.0×–2.4×** |

### Throughput & Quality Summary (8 Slots, 32 GiB `--kv8`, 1M Context)

| Configuration | 1-Stream Code / Prose | 4-Slot / 8-Slot | Cold Prefill 57K / 113K | 12×5 Multi-Agent Wall / Reuse |
| :--- | :---: | :---: | :---: | :---: |
| Base `0.4.10` + public `w4 v3` | 194.7 / 119.3 | 357.9 / 470.7 | 7,338 / 7,207 | 46.46 s / 91.7% |
| Swift unrep'd (`--no-w4`, broken GDN) | 148.6 / 84.9 | 303.6 / 420.2 | 5,731 / 5,653 | 56.38 s / 91.8% |
| Swift-Fused (`--no-w4`) | 171.7 / 109.3 | 313.5 / 465.0 | 5,849 / 5,769 | — |
| Swift-Fused + `w4=rtn` | 197.1 / 119.4 | 378.4 / **506.3** | 7,308 / 7,179 | 48.68 s / 91.8% |
| **Swift-Fused + Custom GPTQ `w4`** | **198.7** / 113.6 | 367.6 / 478.6 | **7,317 / 7,180** | **48.05 s / 91.8%** |

- **Needle-in-a-Haystack (256K–1M):** `10 / 10 PASS`
- **`tool-eval-bench` 2.6.1:** `86 / 100` (`Hard Mode 34/38 = 89%`, `0` errors)
- **Paired 110-task (AIME + GPQA + LCB v6, 8-way):** Base `73/110 (66.36%)` → Swift-Fused `77/110 (70.00%, +3.64 pp)` with `14.6%` fewer tokens and `1/3` fewer truncations.
