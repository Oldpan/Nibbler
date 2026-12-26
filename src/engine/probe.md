# Decode and attention probes

Configure a **separate** diagnostic build with `-DNIBBLER_ENABLE_PROBES=ON`. The default build compiles out the hooks, extra capture arguments and implementation. Even in a diagnostic build the engine creates no events, output or additional graph nodes until `NIBBLER_PROBE` names an existing output directory. Use a new private directory for each run. Files are overwritten and captured keys, queries and routes can reveal information about the input.

These are offline measurements for a single engine. Use synthetic or authorized prompts. Check the log and available memory before sending traffic. The additional probe allocations are outside the engine memory plan. Measure timing separately from data capture.

## NIBBLER_PROBE_MODE

* `time` (default) records CUDA events around graph launches. The graph includes any drafter and commit work in that launch. The host waits on the end event before reporting. A separate GPU activity trace can be aligned to whole chunks using the steady-clock timestamps. Both graph replay and host scheduling can be affected by profiling.
* `routes` copies the MoE top-eight expert IDs from every layer on every full window before scratch reuse. For each round, consume `routes.u8` in [40, live rows, 8] order. Include leaves and rejected drafts when pricing work. Count rows per expert and split at the active kernel's job cap. With default wide decode, buckets through 64 use 32-pair jobs and bucket 128 uses the grouped prompt kernel (64 columns with A8). Do not use these timings as the uninstrumented cost.
* `qsa` copies the first eight chain rows of single-slot decode at positions ≥8192 to `chains.i32`. For each round consume [10, chain, 512], excluding leaves. It also samples whole 8192-row, single-sequence K8 prompt graphs ending at positions in `NIBBLER_PROBE_ENDS` (space-separated, default `49152 262144 1007616`). Set these to actual chunk ends within the configured context. For the offline qsa.py replay, use multiples of 64 tokens so the group count is divisible by 16. Send one cold long read without competing traffic. Each endpoint is saved once per process. At 1M capacity budget roughly 220 MiB for device buffers, 144 MiB for host staging, and up to 1.4 GiB of disk per endpoint.

## Output layout

Tab-separated `events.tsv` records use the following field order. All tensors are contiguous native-endian arrays. Read the binary files after a clean shutdown.

```text
mode    mode  ld_scores
round   start_ns  active_slots  live_rows  bucket  emitted  gpu_ms  first_slot_pos  chain  leaves  drafters  [slot widths...]
chunk   start_ns  stop_ns  end_position  live_rows  gpu_ms
joint   slots  rows
```

The chunk records cover complete K8 graph launches. They omit NVFP4 chunks and sliced sub-chunks.

Emitted is the sum of the verifier's WindowOut counts, before host stop filtering. Route mode appends the width of each slot in graph row order, including leaves. Each slot starts with its anchor. A zero chain means no decode selections were saved. Each sampled prompt prefix P has nine selecting layers (model layers 3 through 35 every four layers, layer 39 writes only KV). Suffixes describe the following files.

| File | Dimensions | Contents |
|---|---|---|
| P.sel.i32 | 9 × 8192 × 512 | Selected group IDs in ascending position order |
| P.iq.f32 | 9 × 16 × 4 × 128 | Index queries for the last 16 rows |
| P.kg.f32 | 9 × floor(P/4) × 128 | Original group keys in logical page order |
| P.lb.u16 | 9 × 16 × ld_scores | FP16 lower bound codes before pick |
| P.norm.f32 | 9 × 16 × 4 | Histogram words 252 through 255 for row_width |

For sample index j from 0 to 15 only the first floor((P−15+j)/4) groups are causal. Ignore padding in the codes and keys. An incomplete supergroup must be summarized from its visible members alone.

## Kernel intervals on Linux with CUDA 13

The optional standalone collector in `probe/activity.cpp` is independent of the server build. Build it in the diagnostic directory using the same toolkit as the server.

```sh
g++ -std=c++20 -O2 -fPIC -shared -I"$CUDA_HOME/include" probe/activity.cpp \
    -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcupti -o "$build/activity.so"
```

Set `CUDA_INJECTION64_PATH` to the absolute path to that library and `NIBBLER_PROBE_ACTIVITY` to a new TSV path for the diagnostic server process alone. Use time mode. CUPTI failures during capture stop that process. Final flushing at process exit is best effort. Discard the trace if teardown reports a flush or close error. Avoid other profilers in the same run. Record order may differ from timestamp order. Each kernel line contains start and end in nanoseconds, stream ID, graph ID, correlation ID and mangled kernel name. Check that every buffer reports zero dropped records. Match graph launches by timestamps and graph ID. Kernels on separate streams and kernels with programmatic dependencies may overlap. Sweep their interval boundaries before assigning exclusive time.
