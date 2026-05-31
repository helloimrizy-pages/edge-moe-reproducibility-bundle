# Hardware configuration

The two devices listed below are the measurement targets for the study.
Every value was read directly off the host (`sysctl`, `sw_vers`,
`system_profiler`, `clang --version`, `/proc/device-tree/model`,
`/etc/nv_tegra_release`, `nvcc --version`, `lsblk`, `gcc --version`,
`uname -a`) and off the `llama.cpp` build logs. Nothing is estimated.

---

## Apple MacBook Pro M2 Pro (consumer measurement target)

| Field | Value |
|---|---|
| Chip | Apple M2 Pro |
| Performance cores | 6 (`hw.perflevel0.physicalcpu`) |
| Efficiency cores | 4 (`hw.perflevel1.physicalcpu`) |
| Total CPU cores | 10 (`hw.physicalcpu` == `hw.logicalcpu`; M2 Pro 10-core SKU) |
| GPU cores | 16 (consistent with the 10-core CPU SKU) |
| Unified memory | 16 GiB (`hw.memsize` = 17179869184 bytes) |
| Storage | Internal SSD on Apple Fabric, APFS |
| macOS version | macOS 26.3.1, build 25D771280a (Darwin kernel `25.3.0`) |
| clang | Apple clang version 21.0.0 (clang-2100.0.123.102) |
| cmake | 4.3.2 |
| Power source during runs | AC. Battery runs are not used for any reported number. |
| Background activity policy | All non-essential apps quit (browser, mail, chat clients); Spotlight indexing paused; Time Machine off. Earlier runs that included open browser tabs are archived separately and are not part of the headline numbers. |

### llama.cpp build (M2)

| Field | Value |
|---|---|
| Repo | `https://github.com/ggerganov/llama.cpp` |
| Tag | `b4404` |
| Commit | `0827b2c1da299805288abbd556d869318f2b121e` |
| Build flags | `-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release` |
| Backends compiled in | Metal, BLAS (Accelerate), CPU (arm64 with `-mcpu=native+dotprod+i8mm+nosve`); ARM features active: DOTPROD, MATMUL_INT8, FMA, FP16_VECTOR_ARITHMETIC |
| Compiler | Apple clang 21.0.0 (clang-2100.0.123.102) |
| Build command | See `scripts/setup_llamacpp_m2.sh` |
| Built binary path | `llama.cpp/build/bin/llama-cli` |
| Version banner | `version: 4404 (0827b2c1d)` |

### Run-time invocation flags (M2)

```bash
./build/bin/llama-cli \
  -m <model.gguf> \
  -p "<prompt>" \
  -n 256 \
  -t 6 \
  --temp 0 \
  --seed 42 \
  -ngl 99
```

`-t 6` is the headline thread choice. The optional CPU-thread sensitivity
sub-experiment swept `t in {4, 6, 8, 10}` × 4 models × 3 prompts × 3 reps
= 144 runs on M2; per-model throughput optima:

| Model | Optimum | Optimum gen tok/s | Headline `-t 6` gen tok/s | Headroom (lower) |
|---|---:|---:|---:|---:|
| Llama-3.2-1B-Instruct | t=4 | 125.4 | 123.9 | 1.2 % |
| OLMoE-1B-7B-0924-Instruct | t=4 | 113.1 | 110.9 | 2.0 % |
| Qwen2.5-1.5B-Instruct | t=4 | 88.3 | 86.8 | 1.7 % |
| Gemma-2-2B-Instruct | t=4 | 59.6 | 59.2 | 0.7 % |

OLMoE's optimum does not diverge from the dense-baseline median (both at
t=4; divergence = 0 thread units). Source:
`results/summary_tables/cpu_thread_sweep_summary.csv` (t=4 row for the
optimum column, t=6 row for the headline column).

### llama.cpp build provenance (M2) — unpatched (headline)

| Field | Value |
|---|---|
| Binary path | `llama.cpp/build/bin/llama-cli` |
| Base commit | `0827b2c1da299805288abbd556d869318f2b121e` (tag `b4404`) |
| Patch | none (stock) |
| Binary SHA-256 | `88f177ecf0736fff8cd3aa1f5caeff4fc8fe8a21dccbdc61509560369308c045` |
| Build flags | `-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release` |
| Compiler | Apple clang 21.0.0 |
| Used by | All 360 headline runs (180 per device: 144 from Experiment 1 + 36 from Experiment 2; Experiment 4 energy logging runs alongside the Jetson half), plus 144 thread-sweep runs on M2 |

### llama.cpp build provenance (M2) — patched (router-overhead only)

| Field | Value |
|---|---|
| Binary path | `llama.cpp-patched/build/bin/llama-cli` |
| Base commit | `0827b2c1da299805288abbd556d869318f2b121e` (tag `b4404`, same as unpatched) |
| Patch file | `scripts/patches/router_overhead_b4404.patch` |
| Patch SHA-256 | `c7a37a3b3c4f37f39754442e3cd2226baf9b60f4aba79c3ca5d56da35b57ac49` |
| Patch target | `examples/main/main.cpp` (router-overhead instrumentation; pure addition, public-API-only — does not modify `src/llama.cpp`) |
| Binary SHA-256 | `7975310031cc4f6df35bbde1225e22bd2097ffbc640df6d7c476210edcb15475` |
| Build flags | identical to unpatched (`-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release`) |
| Compiler | Apple clang 21.0.0 |
| Activation | env var `LLAMA_ROUTER_OVERHEAD=1` (off by default; the binary behaves like stock when unset) |
| Used by | Router-overhead measurement only (never for headline throughput numbers) |
| Patched-binary slowdown (measured) | OLMoE on M2: 114.5 unpatched → 7.7 patched gen tok/s (14.9× slowdown under cb_eval per-node sync). The slowdown is symmetric across routing and FFN nodes, so the within-MoE routing share survives the inflation even though the absolute throughput does not. |

---

## NVIDIA Jetson Orin Nano 8GB (edge measurement target)

| Field | Value |
|---|---|
| Module | NVIDIA Jetson Orin Nano 8GB |
| CPU | 6× Cortex-A78AE (`lscpu`: 6 cores, NUMA node0 0-5) |
| GPU | 1024-core Ampere with 32 Tensor cores (compute capability 8.7) |
| Unified memory | 8 GB LPDDR5 (`free -h` reports 7.4 GiB usable) |
| Carrier board | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit (Super variant). The Super variant exposes an additional 25 W power mode that we deliberately do not use; see "Power mode" below. |
| Storage | NVMe SSD on M.2 — root on `/dev/nvme0n1p1`, ext4 |
| Cooling | Stock Orin Nano dev-kit active PWM fan |
| Power supply | Dev-kit barrel jack, stock 19 V supply |
| JetPack version | JetPack 6.2 (L4T R36.5.0 + CUDA 12.6 + cuDNN 9.3) |
| L4T version | R36.5.0 |
| Kernel | `5.15.185-tegra` (PREEMPT) |
| OS | Ubuntu 22.04.5 LTS (jammy), aarch64 |
| CUDA version | 12.6.68 |
| cuDNN version | 9.3.0.75 |
| Power mode | 15 W envelope: `POWER_MODEL ID=0 NAME=15W` per `/etc/nvpmodel.conf`. Selected via `sudo nvpmodel -m 0` followed by `sudo jetson_clocks` before each measurement session. The Super dev kit's 25 W mode (MAXN_SUPER) is not used for any reported number — earlier runs at MAXN_SUPER are archived separately and excluded from the headline numbers. |
| jetson_clocks | enabled (`sudo jetson_clocks`) before each measurement session |
| Background activity policy | Headless SSH; no GUI workloads; `tegrastats` is the only intentionally-running side process. Swap is the kernel-default 6× zram partitions (~3.7 GiB total). It is left enabled because OLMoE peak RSS sits at ~8.0 GB (right at the device ceiling) and the kernel relies on zram to absorb the overshoot; disabling zram would convert that spill into an OOM. |

### llama.cpp build (Jetson)

| Field | Value |
|---|---|
| Repo | `https://github.com/ggerganov/llama.cpp` |
| Tag | `b4404` (same as M2) |
| Commit | `0827b2c1da299805288abbd556d869318f2b121e` |
| Build flags | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release` |
| CUDA arch | `87` (Ampere on Orin Nano) |
| Backends compiled in | CUDA, CPU (aarch64 with `-mcpu=cortex-a78ae+crypto+flagm+pauth+noprofile+nossbs+dotprod+noi8mm+nosve`); ARM features active: DOTPROD, FMA, FP16_VECTOR_ARITHMETIC. `i8mm` and `sve` are unsupported by Cortex-A78AE silicon and were auto-disabled. |
| Host compiler | gcc 11.4.0 |
| CUDA host compiler | gcc 11.4.0 (matches host) |
| nvcc | NVIDIA 12.6.68 |
| Build command | See `scripts/setup_llamacpp_jetson.sh` |
| Built binary path | `llama.cpp/build/bin/llama-cli` |

### Run-time invocation flags (Jetson)

```bash
./build/bin/llama-cli \
  -m <model.gguf> \
  -p "<prompt>" \
  -n 256 \
  -t 6 \
  --temp 0 \
  --seed 42 \
  -ngl 99
```

`-ngl 99` offloads every layer to the GPU. If long-prompt OLMoE OOMs at
`-ngl 99`, layers are dropped one at a time and the configuration that
runs is reported.

### llama.cpp build provenance (Jetson) — unpatched (headline)

| Field | Value |
|---|---|
| Binary path | `llama.cpp/build/bin/llama-cli` (on the Jetson host) |
| Base commit | `0827b2c1da299805288abbd556d869318f2b121e` (tag `b4404`, same as M2) |
| Patch | none (stock) |
| Binary SHA-256 | `0f21cfc41cbe8d4db0df5004772a317397a8851ff22fd8cd9b90173bfe6abbbb` |
| Build flags | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release` |
| Compiler | gcc 11.4.0 (host) + nvcc 12.6.68 |
| Used by | All Jetson headline runs at the 15 W envelope. |

### llama.cpp build provenance (Jetson) — patched (router-overhead only)

| Field | Value |
|---|---|
| Binary path | `llama.cpp-patched/build/bin/llama-cli` (on the Jetson host) |
| Base commit | `0827b2c1da299805288abbd556d869318f2b121e` (tag `b4404`, same as unpatched) |
| Patch file | `scripts/patches/router_overhead_b4404.patch` |
| Patch SHA-256 | `c7a37a3b3c4f37f39754442e3cd2226baf9b60f4aba79c3ca5d56da35b57ac49` |
| Patch target | `examples/main/main.cpp` (router-overhead instrumentation; pure addition, public-API-only) |
| Binary SHA-256 | `2124f9e16aa9755fe419435d27cfe616086c961b390edb0247df348678c9d283` |
| Build flags | identical to unpatched (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release`) |
| Compiler | gcc 11.4.0 (host) + nvcc 12.6.68 |
| Activation | env var `LLAMA_ROUTER_OVERHEAD=1` (off by default) |
| Used by | Router-overhead measurement only (Jetson, 15 W envelope). |
| Patched-binary slowdown (measured) | OLMoE on Jetson: 22.9 unpatched → 18.2 patched gen tok/s (1.26× slowdown under cb_eval per-node sync). Much milder than M2 Metal's 14.9× slowdown, because CUDA's per-node `ggml_backend_synchronize` costs roughly 12× less than Metal's. We treat the Jetson within-MoE routing share (8.9 %, decode-dominated) as the cleaner cross-device measurement. |

#### To rebuild the patched binary on the Jetson

```bash
git worktree add ../llama.cpp-patched 0827b2c1d
cd ../llama.cpp-patched
git apply /path/to/scripts/patches/router_overhead_b4404.patch
cmake -B build -S . \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-cli -j 6
shasum -a 256 build/bin/llama-cli
```

### Energy and thermal logging

`tegrastats` is launched in parallel with each inference run via
`scripts/collect_jetson_energy.py`:

```bash
tegrastats --interval 100 --logfile <run_specific_log_path>
```

100 ms sample interval gives ~10 Hz on the SoC rails (the `VDD_*` columns).
For each (model, prompt, repetition) we extract:

- `avg_power_w_during_generation`
- `peak_power_w`
- `joules_per_generated_token` (integrate `power_w * dt` over the generation
  window, divide by token count)
- `peak_soc_temp_c`

Time alignment matters. The runner brackets the inference call with
high-resolution Python timestamps; the tegrastats parser slices the log
to those exact timestamps, so model-loading energy is excluded.

---

## Reproducibility notes

1. The `llama.cpp` tag is the same on M2 and Jetson (`b4404`,
   commit `0827b2c1d`).
2. Models are downloaded from the sources listed in `configs/models.yaml`,
   with SHA-256 hashes recorded in `data/processed/model_hashes.txt` after
   the first successful download.
3. The benchmark runner records its own `git rev-parse HEAD` of the source
   tree into each JSONL line, so any result file can be traced back to the
   exact code that produced it.
