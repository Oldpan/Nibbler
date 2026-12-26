# moe - the mixture-of-experts block (spec 04, design A4, A8)

`out[i] = sum_r w_ir y_ir + sigmoid(z_i) s_i` for 1..64 rows (33..64 since lever 20g, "33-64 rows" below): router and
top-8, the routed NVFP4 experts gathered by index (W4A16: f16 activations, design A8), the shared expert with its
sigmoid gate, and the rank-order combine. Rows that chose the same expert are computed together, but no row's order of
summation changes: every row's bits are those of the row alone (A4), whatever n and whatever the other rows.

Interface: `moe.h` - `moe(layer, x, ldx, out, ldo, ncap, n_live, scratch, stream, pdl)`, `moe_scratch_bytes(rows)`,
`moe_scratch(base, rows)` (rows 32 by default, or `kMoeMidRows` = 64), `moe_plans()`, `moe_interleave_gate_up()`; for
prompt chunks `moe_prompt(...)` (below; f32 or x16 rows). Built on `src/kern/prod` (`prod_core.cuh`).

## Optional expert budget for speculative decode

`--batch-ecap B` enables **lossy**, batch-dependent routing for decode windows only.
The default is 0 (disabled). Valid nonzero budgets are 8 through 256.
`--batch-ecap-outer N` protects the first and last N layers, by default four
at each end. The flag is independent of Ultra. It can affect a single writer.

A slot's first row is its anchor. Each layer starts with ordinary Top-8 routing.
If the union fits, every row retains its original weights. Otherwise all anchor
experts survive, even if their union exceeds B. Fill remaining places by summing
each non-anchor's Top-8 mixture weights divided by its slot's total window width
(including its anchor and leaves). The smaller expert ID wins a tie. Recompute
the other rows' Top-8 within this pool and close their rank-ordered FP32 sum at
one. Anchor IDs and weights retain their original bits for the given input to
this layer. Accepted speculative rows can change subsequent inputs, cached
states and generated tokens. Disk cache keys include both settings when enabled.

Run `kern_moe_tests cap` for 32, 64 and 128 row checks against an independently
reconstructed pool. The ordinary `check` run includes these cases.

## Kernels (six PDL launches per call, all graph-capturable, no allocation)

| # | Kernel | Matrix (K-plan C) | Output |
| --- | --- | --- | --- |
| 1 | router | `mlp.gate` 256x2048 BF16 + `shared_expert_gate` as a 17th tile of one row (C 8) | f32 logits l[256], z |
| 2 | top-k, one CTA | - | idx[8], w[8] per row; jobs: per used expert its (row, rank) pairs, experts ascending; nexp |
| 3 | shared gate+up | 1024x2048 BF16, rows interleaved (C 8) | hs = bf16(silu(g) u); xh = f16(x) for kernel 4 |
| 4 | routed gate+up | 1024x2048 NVFP4 per job (C 4) | h = f16(silu(c g) (c u)), c = gate's weight_scale_2 |
| 5 | routed down | 2048x512 NVFP4 per job (C 2) | y = c_d (W_d h) per (row, rank) |
| 6 | shared down + combine | 2048x512 BF16 (C 4) | out = fma chain below |

Kernels 1, 3 and 6 have static weights: they stream their first weights before the PDL wait (3 streams while the
top-k kernel runs). Kernels 4 and 5 read the jobs of kernel 2 and wait first; their grid is capped at 768 CTAs and
loops over `njobs * tiles` items, so the graph serves every routing.

- The top-k kernel groups the (row, rank) pairs by expert with `__match_any_sync` per warp of 32 pairs, a count
  table per warp and a scan over the experts (no loop over all pairs per expert); a job holds up to `kMoeJobRows`
  (32) pairs, so at 32 rows every expert is one job (at 33-64 rows an expert with more pairs takes two). It also
  writes `nexp`, the distinct experts (`Core::last_experts`).
- Kernel 3 writes x rounded once to f16 (`xh`, RN as the mma input rounds f32 rows, so the bits do not change) after
  its PDL wait; kernel 4 reads those rows: half the bytes and fewer dependent loads per pass than the f32 rows.
- Kernels 4, 5 and 6 (routed gate+up, routed down, shared down) run with constant barrier ids (`prod_core.cuh`
  `group_bar<RB>`, src/kern/prod README): 2 CTAs per SM instead of 1. Kernels 1 and 3 keep one CTA per SM
  (`kOwnSm`): they run side by side at the start of the call, and the router's x loads should not queue behind the
  shared expert's weight prefetch. NVFP4 loads 4 steps per pass (G = 4, fewer registers).

## Arithmetic per row (fixed; spec 04 4.1-4.6)

1. l = Wr x and z = wsg . x: canonical BF16 products (x rounded to bf16 at the mma input).
2. Softmax in f32: max, `expf(l - max)`, sum by a 32-lane butterfly (every lane the same bits), divide.
3. Top-8: 8 rounds of argmax by (p desc, expert asc) - the lower expert wins a tie (spec 04).
4. Weights `w_r = v_r / (v_0 + v_1 + ... + v_7)`, the sum in rank order, f32.
5. Expert e of rank r: h = f16(silu(c g) (c u)) with g, u the raw f32 sums (x rounded to f16), then
   y = c_d (W_d h) in f32 (stage 2 `moe_y`, `MoeLayer::yfmt = kMoeYf16`: y rounded once (RN) to f16 when stored,
   see "y as f16" below).
6. Shared: hs = bf16(silu(g) u); s = W_sd hs.
7. `acc = w_0 y_0`, then `acc = fmaf(w_r, y_r, acc)` for r = 1..7, then `out = fmaf(sigmoid(z), s, acc)`.

Built with `--fmad=false`; the fma steps are explicit `__fmaf_rn`.

## Layouts (made at load; the loader's job)

- Router, gate vector, shared down: BF16 as shipped.
- Shared gate+up: one BF16 [1024][2048] matrix, `moe_interleave_gate_up(gate, up, 4096, fused)`: fused row
  16 i + j = gate row 8 i + j, fused row 16 i + 8 + j = up row 8 i + j. One lane of the product then holds gate
  and up of the same unit, so the activation is done in the product's epilogue.
- Routed experts: for each expert the same interleave on the code rows (1024 B) and scale rows (128 B) of
  gate_proj/up_proj, then `prod_nvfp4_layout(M = 1024, K = 2048)`; down_proj `prod_nvfp4_layout(2048, 512)`.
  The 256 experts contiguous (`kMoeGuCodeBytes` etc. per expert), plus `gu_scale2[256]`, `dn_scale2[256]` as f32
  on the device. gate_proj and up_proj share weight_scale_2 in this checkpoint (spec 04 3.2; the test checks all
  256 experts of the layers it loads).
- With `MoeLayer::sc5` (the engine's default since lever 66) the routed scales are sc5 codes instead
  (`kMoeGuSc5Bytes` / `kMoeDnSc5Bytes` per expert), with the escaped tiles' K3 bytes in `gu_ovf` / `dn_ovf`; below
  "Scale codes".

## Scratch

`moe_scratch_bytes(rows)` (2.65 MB for 32 rows, 5.27 MB for 64): logits, idx, w, jobs, njobs, nexp, h (f16), y (f32
per (row, rank)), hs, xh (f16 x), xq (8-bit x of moe_a8), the start kernel's counter. `moe()` takes ncap up to the
scratch's `rows`.
Calls on one stream may share it (the PDL waits order them); concurrent calls need their own. `idx`, `w` and the
router logits stay readable after the call (for tests and for the drafter, which may want the routing).

## Debug input: forced routing (`MoeLayer::force`)

`MoeLayer::force` (default null) points to device memory `int[ncap][8]`. Where a row's first entry is >= 0, the top-k
kernel takes that row's 8 experts from it, in that rank order, instead of choosing them; their weights are still
computed from this call's own router probabilities (step 4). A row with -1 first chooses as usual. Only for tests:
tests/forward ref_match forces the reference's expert choices, so A1 rounding cannot flip a near-tied choice and the
streams can be compared with tight bounds. The engine's normal graphs pass null; the kernel then runs as before
(`kern_moe_tests check` passes unchanged).

## Route copy (`MoeLayer::route`, the model view, 2026-12-14)

`MoeLayer::route` (default null; `moe()` only) points to bytes, usually pinned mapped host memory: beside its `idx`
store the top-k body writes row r's 8 experts in rank order to `route[r * route_ld + 0..7]`. The engine gives each of
the 40 layers its own column of one [rows][40][8] buffer, so after a round the host has every row's routing without
a copy node (src/engine/README.md "Model view"). One byte store per (row, rank) that no thread waits on; nothing else
changes (the arithmetic and every other output keep their bits).

## Tests (`tests/kern/moe`, `kern_moe_tests [all|check|speed|real|prompt|prompt16|sc5|sc5all|mid|midcheck|midspeed ...]`)

`gen_moe.py` (numpy, float64, `python -I`) first reproduces the spec 04 4.7 check values of layers 0 and 20, then
writes 32 rows per layer in the engine's form (`data/moe_L0.bin`, `moe_L20.bin`, 0.86 MB each; identical and
near-identical rows included, so experts are shared by several rows).

- Layer 0 and 20, 32 rows: routing identical to numpy (no near ties occurred), |w - ref| <= 3.4e-7, router
  logits <= 4.6e-6, out max error 1.4e-4 (layer 0) and 1.8e-4 (layer 20) of the row's rms (bound 2e-4; the
  reference sums in float64, the engine in f32 with f16 h).
- Rows identical to the row alone: n = 1..32, permuted, n_live 7 of 32, one row 16 times (one expert group of 16
  columns): out, w, idx, logits of 137 rows, 0 differences.
- Two calls sharing the scratch in a graph with PDL, without PDL and on a stream: equal to plain launches.
- `midcheck` / `midspeed` (`mid` runs both): moe() of 33-64 rows, below "33-64 rows".

## Speed (layer 0, graph of 40 calls with distinct dense weights and distinct rows)

Byte model: 7.34 MB dense (router, gate vector, shared expert) + 1.769 MB per distinct expert of the call.

| N | us / layer (before, master c66bc1b) | experts | MB | GB/s | at 280 GB/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 80.9 (84.2) | 8.0 | 21.5 | 266 | 76.8 us |
| 2 | 129.5 (131.5) | 15.6 | 34.9 | 270 | 124.5 us |
| 4 | 208.9 (215.4) | 28.8 | 58.3 | 279 | 208.1 us |
| 8 | 348.9 (357.8) | 51.7 | 98.8 | 283 | 353.0 us |
| 16 | 563.1 (568.6) | 84.3 | 156.5 | 278 | 559.0 us |
| 32 | 840.2 (864.6) | 126.2 | 230.6 | 274 | 823.4 us |

2026-12-08, the two binaries alternated three times, median. The GB/s of the byte model can pass the memory's
272-280 GB/s: probably experts that consecutive calls share are partly still in L2. `real` rows (below): N = 4 135.6,
8 194.7, 16 283.8, 32 402.1 us per layer.

(Random rows choose more distinct experts than real text does.) Every kernel uses CTAs of 8 warps at every n (4
warps up to 8 rows made the routed experts' CTAs too short to keep the memory busy). Tried without gain: the
shared down product before the routed experts with a separate combine kernel (N = 1 87.7 vs 86.3); 4-step loads
while every kernel ran one CTA per SM (they pay since the routed kernels run two, below).

`kern_moe_tests real` (in `speed` and `all`) times rows like the engine's: the rows of a call share one random vector
and come in groups of 4 around a second (a decode round's slots of up to 4 draft rows), so N = 32 uses about 55
experts per layer (the engine at 8 at once: 50 at 27 rows), not the 126 of random rows.

### Decode against the memory bound (2026-12-08, branch moe-decode)

In the engine (nsys of `batch_probe same N tokens=512`, stage set `gdn,hc,head,attn_q,attn_k,attn_o,shared`, the
call log of an instrumented build for rows and distinct experts per call; exclusive kernel time on the critical
path; bound = the call's bytes at 272 GB/s: router 1 MiB, gate vector, the shared expert 6 MiB BF16 or 3 MiB K8,
1.77 MB per distinct expert):

| at once | rows / call | experts / call | bound ms / round | MoE before | MoE after | of the bound | routed GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.5 | 23.6 | 6.98 | 7.72 | 7.37 | 91 -> 94 % | 261 -> 265 |
| 2 | 10.1 | 24.5 | 7.22 | 8.37 | 8.02 | 86 -> 90 % | 253 -> 258 |
| 4 | 17.1 | 30.5 | 8.77 | 10.93 | 10.07 | 80 -> 87 % | 237 -> 254 |
| 8 | 27.4 | 50.5 | 13.99 | 17.52 | 15.78 | 80 -> 89 % | 234 -> 258 |

What held it back, and what changed:
- One CTA per SM for every kernel: the register barrier id reserved all 16 named barriers. The routed gate+up and
  down CTAs (146-170 registers at G = 8) then had no second CTA to cover the gaps between tiles, worst with many
  rows per expert. Constant barrier ids and G = 4 (95-128 registers): 2 CTAs per SM; routed 234-237 -> 254-258 GB/s
  at 4-8 at once. Shared down + combine 5.3-5.9 -> 2.5-3.5 us per call.
- The routed gate+up read x as f32 rows (two dependent 16-byte loads per 8 values, per tile pass): now the f16 rows
  `xh` written once per call by kernel 3.
- The top-k kernel looped over all (row, rank) pairs for each of the 256 experts: 7.2 / 9.9 us per call at 4 / 8 at
  once, now 5.6 / 6.6 (`__match_any_sync` grouping).
- Left: the dense start of each call (router 8-16 us for 1 MiB: 17 CTAs, each bound by the latency of its x loads;
  top-k 5-7 us; the shared gate+up behind them) costs about 18-27 us per call at 4-8 at once over its bytes, and
  each of the 6 kernels loses a few us at its start and tail (PDL overlaps only part of it).

Tried and not kept: jobs of 8 pairs (one n8 tile each; 1.5-5 % slower, moe.h); the router as 8 one-chain products of
K = 256 whose partial sums the top-k kernel adds in the K-plan's tree (same bits; the router 3.6 -> 2.9 us at N = 1,
but the top-k kernel 4.2 -> 7.9 us reading 8 partial rows: 0.2-3.7 % slower); loading the activations of several
n8 tiles together in `prod_core.cuh` (not faster); the router and shared gate+up with 2 CTAs per SM too (the router
waits longer for its x).

### Decode start in one launch (2026-12-09, branch pr-dfuse)

The start of a call (router 17 CTAs -> top-k 1 CTA -> shared gate+up 64 CTAs) ran as three kernels one after the
other, each waiting for the one before, although the shared gate+up needs only x. `start_kernel` now runs them in one
launch: CTAs 0..16 are the router stage, the others the shared gate+up stage (K8 or BF16), each with its own
stage's launch shape, chains and tree (`prodcore::run` / `k8core::run` take the CTA's place among its stage's CTAs,
`vblock` / `vgrid`; so does `XHalf::write`). The last router CTA to finish (a counter in `MoeScratch::start_cnt`,
atomicInc back to 0, zeroed once by `moe_scratch`) routes every row with the top-k kernel's body (`topk_body`, 256
threads, logits read from L2). Same bits: `kern_moe_tests check` (rows equal the row alone, PDL graph = plain
launches, moe_prompt = moe() per row) and `prompta8q` pass; the identity tests of the engine pass unchanged. With the
dense_a8 shared expert (`NIBBLER_A8_SHARED=1`) the three kernels stayed as they were; that path and the separate
top-k kernel it used were removed on 2026-12-22.

nsys (`batch_probe same N`, serving set, us per call, exclusive time): 1 at once router 7.4-11 + top-k 5.2 + shared
gate+up 9-12 = 22-24 -> start 15-17; 4 at once 12-15 + 5.7 + 21 = 38-41 -> 26-31. Per 1-request round -0.33 ms
(router + top-k + shared 1.17 -> start + shared down 0.84 ms), 80 kernels fewer (730 -> 650). The start is now close to
its bytes (router 1 MiB + shared 2.1 MB K8 / 4.2 MB BF16: 13-21 us at 250 GB/s).

Tried and dropped: the start kernel with a constant barrier id (several CTAs per SM, so the 81 CTAs fit in one wave):
start + quantization 0.81 -> 0.92 ms per round.

### Staged start at 16-32 rows (lever 16, 2026-12-22, branch pr-l15): dropped, code not kept

Idea: every start_kernel CTA is one tile with its 8 chains, so each of the 81 reads all n rows of f32 x from L2 (at
32 rows 256 KB per CTA, ~21 MB per call, for 3-5 MB of weights). Staged: a CTA = 8 warps on 8 tiles of ONE chain
(src/kern/prod's staged products), its chain's 256 values of the rows rounded to bf16 once into shared memory (RN,
ldx8's values), all 4 steps of weights in registers before the PDL wait; 3 router groups (17 tiles) + 8 shared groups
(64 tiles) = 88 CTAs, two per SM. Both versions below were bit-equal to start_kernel (moe8_tests, BF16 and K8 shared,
A16 and H4 routed: n 1..32, n_live, a PDL graph of two calls; out, logits, idx, w: 156 cases, 0 differ). Times: ktrace
exclusive us per call (graph of 40 moe() calls, random rows, K8 shared unless noted; start_kernel first):

- Clusters of 8 (CTA rank = chain), the chain sums over DSMEM in run()'s tree: 16 rows 12.4 -> 20.8, 32 rows 23.1 ->
  30.8. Diagnostics (results wrong, timing only): no cluster launch and no cluster sync 11.1 / 17.2; the cluster
  launch without its barriers 16.5 / 22.7. The cluster launch alone costs ~5 us here, the barriers and DSMEM reads
  ~4-8 more; the top-k of the last router CTA is ~4 us of it either way.
- No clusters: partials through L2 (16 KB per CTA), the last of each group's 8 CTAs (atomic counter) adds them in the
  same tree, the last of the 3 router groups routes: the start itself 9.5 -> 8.4 (4 rows), 12.6 -> 13.7 (16), 23.8 ->
  22.9 (32); BF16 shared 13.4 -> 10.2 (4), 24.0 -> 15.1 (16), 29.9 -> 28.1 (32). But the next kernels lose it: 88
  resident CTAs of 128 registers fill the register file, and the shared down of the call lands behind them (up to +6
  us). Per layer: K8 -0.3 to +1.8 us, BF16 -6 to +2 us. In the engine's rounds (`batch_probe rounds 12 slots=4,8
  w=4`, served set): the 40 starts per round 1,008 -> 1,067 us at 16 rows and 1,421 -> 1,520 us at 32 rows, slower.

Not tried: the bf16 / f16 rows from the hc read (`hc::Read::mixed_bf16 / mixed_f16`, as the attention reads get) as
start_kernel's input: half the L2 bytes of x and no XHalf pass. The staged form read 8x fewer bytes of x and still
grew almost as much from 16 to 32 rows (13.7 -> 22.9 us against 12.6 -> 23.8), so x's L2 bytes are not what makes 32
rows slow.

### Routed grids at decode sizes (lever 17, 2026-12-22, branch pr-l17)

Question: the routed kernels launch one 4-warp item per CTA (up to 1,536 CTAs, `njobs x 16` gate+up items, `x 32`
down items). Do balanced or persistent grids get them closer to the memory bound? Measured on the served form (H4, y
f16, sc5 codes) with `speed real` rows, RadixArk layers 0 and 20. Each form ran in one process against today's,
interleaved A B .. B A, best of each, with a bit check against today's output first (a test mode, not kept).

Where it stood (`sc5speed`, layer 0, the layer time with router and BF16 shared expert against its bytes at 272 GB/s:
7.34 MB dense + 1.70 MB per distinct expert with codes):

| rows | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| us per layer | 78.0 | 104.0 | 135.0 | 194.7 | 278.1 | 404.9 |
| at 272 GB/s | 77.0 | 100.1 | 130.7 | 191.3 | 270.0 | 371.1 |

That is 96-99 % of the bound up to 16 rows and 92 % at 32. Per kernel (lab/ktrace, exclusive us per layer), gate+up
reads 257-264 GB/s at every size. The down product's exclusive time also carries the next kernels' weight prefetch
under PDL. It reached 251 GB/s at 16 rows but 211 GB/s at 32 rows (148 us for 31.2 MB). At NI = 4 ptxas gives that
kernel 255 registers, so 2 CTAs per SM.

Tried, all exact:
- **Persistent grids** (as many CTAs as the occupancy query allows, items in the existing loop): -0.2 to +3.8 % per
  layer in two runs. They were slower or equal at every size, as in the Mistral fork.
- **The CTA's next item into L2** (`cp.async.bulk.prefetch.L2` of its tiles and codes at each item's start) on top:
  +0.7 to +6.2 %. Today's grid with a prefetch of item `it + resident CTAs` lost 0 to +5 %.
- **A minimum of CTAs per SM** (`__launch_bounds__(128, m)`):
  - gate+up at m = 3 / 4: -1.8 to +2.7 %, no consistent gain; m = 5 spills, up to +17 %;
  - down at m = 4: -2.7 to +2.2 %, never better than m = 3; m = 5 spills, up to +24 %;
  - down at m = 3: kept from 9 rows (below).
- **The group's scale bytes per column in one 8-byte load** (instead of 4 x 2 bytes; `mma8`'s byte selectors or `sbyte`
  read the word): the kernels alone were 0-3 % faster. On top of the down's m = 3 the layer moved -0.9 to +0.5 %, so it
  was not kept.

Kept: the H4 down at 9..32 rows (NI 2-4) launches as `dec_dn3_kernel`, the same body with `__launch_bounds__(128, 3)`.
That is 168 registers (8 / 16 / 32 bytes of stack at NI 2 / 3 / 4) and 3 CTAs per SM. At NI = 3 it was 3 CTAs per SM
before too (136 registers): there the gain is ptxas's schedule, not occupancy. Same bits: the body is unchanged.

| rows (NI) | layer time, four runs (L0, L20, L0, L20) | down kernel alone (ktrace, L0, two runs) |
|---|---|---|
| 12 (2) | -0.9 to -1.2 % | |
| 16 (2) | -0.8 to -1.1 % | 90.0 / 90.5 -> 89.1 / 89.5 us |
| 17 (3) | -0.4 to -0.9 % | 96.0 / 99.7 -> 92.5 / 93.4 |
| 24 (3) | -0.9 to +0.2 % | 113.6 / 116.0 -> 109.3 / 110.1 |
| 27 (4) | -2.5 to -3.2 % | 126.6 / 139.8 -> 118.3 / 127.1 |
| 30 (4) | -2.8 to -3.2 % | |
| 32 (4) | -2.5 to -3.8 % | 143.6 / 160.2 -> 130.8 / 135.8 |

At NI = 1 (1-8 rows) the cap takes the down kernel from 126 to 161 registers, 4 -> 3 CTAs per SM, and changed the
layer by -0.9 to +1.3 %. So 1-8 rows keep `dec_kernel`. In the engine (rows per call, README "Decode against the memory
bound"), 1 at once runs about 5.5 rows (unchanged), 2 at once 10 (NI 2, about -1 % of the MoE layer), 4 at once 17
(NI 3) and 8 at once 27 (NI 4). The 27-row kernel numbers give -8 to -13 us per layer, about -0.3 to -0.5 ms per round
at 8 at once. The lever's estimate was -0.7 ms.

### 33-64 rows (lever 20g, 2026-12-23, branch pr-l20g)

With 8 or more requests at once the engine's decode rounds hold 33-64 rows (8 slots x 5 rows = 40), and so do wide
copy rounds of one slot. Those rounds ran the 64-row graphs, whose MoE was `moe_prompt`: 32-row column tiles per
expert that held 5-8 rows each. Its routed stage read 238 GB/s at 40 rows (ktrace, layer 0, 562 us), the decode
kernels at 32 rows 268 GB/s. moe() now takes up to `kMoeMidRows` = 64 rows on a scratch sized for them
(`moe_scratch(base, 64)`):

- **Dense stages per 32-row slice.** The products take 32 rows (4 n8 tiles, prod_core's limit). `Rows::sl` gives a
  stage 32-row slices: item i is tile `i % T` of slice `i / T`, the same CTAs as at 32 rows, so the CTA that streamed a
  tile for slice 0 reads it again for slice 1 from L2. Router (+ gate vector), shared gate+up, shared down and the
  combine (BF16, K8 and NVFP4 shared experts alike) run this way. The x rows, h, y, xq and hs keep their row-major
  layout; only the row index of an item's column changes.
- **Top-k for 512 pairs.** `topk_body<R>`: two pairs per thread at 64 rows, the per-warp count table as bytes
  (16 warps x 256 experts), the same grouping and scan. The start kernel's last router CTA runs it as before; the host
  launches the 64-row variant only when ncap > 32, so the 32-row path is unchanged.
- **Jobs stay at 32 pairs.** An expert with 33-64 pairs takes two consecutive jobs; the routed grids are job-major,
  so the second job's weights come mostly from L2. At 40 rows that happens to 1-3 experts in 40 calls, at 64 rows
  to about one expert per call.

Same bits: every column of every product keeps its row and its K order (A1). `kern_moe_tests midcheck` (layers 0 and
20; A16 y f32 BF16 shared, and the served H4 y f16 sc5 with a K8 and with an NVFP4 shared expert) compares a 64-row
scratch's calls with each row alone: n = 33 / 40 / 57 / 64, 17 rows on the 64-row scratch, one row 64 times,
permuted rows, n_live 40 of 64, a PDL graph of two calls, and moe_prompt with n_live 40. 0 of 382 rows differ in each
form. The 32-row checks (`check`, `prompt` with the shared expert on a graph branch, `sc5`, `prompta8q`) pass
unchanged.

Speed (`kern_moe_tests midspeed`, RadixArk layers 0 / 20 / 39, the served form, rows like 8 slots: a slot's rows share
a vector; 40 calls with their own dense copies; moe_prompt with n_live and the shared expert on its branch, as the
engine ran it; old and new interleaved in one process, A B B A):

| rows | moe_prompt us/layer | moe() us/layer | per round of 40 layers |
|---|---|---|---|
| 8 x 5 = 40 | 611.2 / 663.7 / 588.9 | 531.1 / 579.6 / 513.2 | -3.20 / -3.37 / -3.03 ms |
| 8 x 8 = 64 | 702.1 / 760.7 / 672.2 | 625.6 / 680.1 / 601.4 | -3.06 / -3.22 / -2.83 ms |
| one slot of 64 (wide copy round) | 470.4 / 488.3 / 441.1 | 411.6 / 427.5 / 385.6 | -2.35 / -2.43 / -2.22 ms |

For reference, moe() at 32 rows (8 x 4) took 470-546 us per layer. Two moe() calls of 32 rows instead (the other way
to reuse the decode kernels) took 694 / 750 / 675 us at 40 rows, slower than moe_prompt. Per kernel at 40 rows
(ktrace, layer 0): gate+up 332 us, down 168, start 26.6 (19.5 at 32 rows), shared down 9.0. The routed stage again
reads 268 GB/s.

Not done: the 128-row graphs. There `moe_prompt`'s routed stage is close to the memory bound: 888 us per layer in the
engine's 16 x 8 rounds (ktrace), which at 1.77 MB per expert and 268 GB/s is about 135 distinct experts (layer 39 used
144). So the decode kernels can gain little more than the small kernels (route, plan, scatter, xq: about 3 ms per round
against a start kernel that would grow again). They would need a top-k for 1,024 pairs and up to four jobs per expert.
The estimate is at most about 1 ms per 128-row round, so it was not built.

## Prompt chunks: `moe_prompt` (design A16)

`moe_prompt(layer, x, ldx, out, ldo, ncap, n_live, scratch, stream, pdl)` for any ncap <= `scratch.nmax`, with
`moe_prompt_scratch_bytes(nmax)` (about 148 KB per row) and `moe_prompt_scratch(base, nmax)`. Row i has exactly
the bits of `moe()` for that row (out, idx, w, logits). Eight PDL kernels: round x once to bf16 and f16; router
(tile, the gate vector as a 1-row tile); routing (one warp per row, the decode `route_row`) and expert counts; plan
(per expert its 32-row column tiles, their counters `qdone` cleared) and scatter (rows grouped by expert, all 256
experts); shared gate+up (tile); routed gate+up AND down in one persistent kernel (NVFP4 tiles of 128 weight rows x
32 rows, 2 CTAs per SM, empty n8 tiles skipped); shared down + rank-order combine (tile epilogue). The K-plans are
fixed: router 8, shared 8/4, routed 4/2.

The routed kernel (M7) runs a job list in which the down jobs of column tile k follow the gate+up jobs of tile
k + L, so the down products' y stores overlap gate+up tensor work. A down job waits until the 8 gate+up jobs of
its tile have counted `qdone` up: one thread spins (`ld.acquire`), a barrier passes the order on to the CTA; a
gate+up job counts (`red.release`, one thread) after the barrier that starts the CTA's next job, which follows all
its stores (the release is cumulative: no fence, no extra barrier). This cannot deadlock: the grid is
what the occupancy query allows (all CTAs resident), each round's positions rotate over the CTAs, and every
dependency lies at least two rounds earlier (L = 3 G / 8 + 2 for G CTAs). The products and the epilogues are the
same as before, so the bits are. In one process at 4,096 rows: separate kernels 6.81 ms per layer, one kernel 6.57;
tiles of 128 x 64 (1 CTA per SM) were slower (6.96 one kernel, 7.39 separate).

Tests (`kern_moe_tests prompt`; `all` runs layer 0 at 1,024): layers 0 and 20, n = 33, 300, 4,096 and n_live in
a PDL graph against `moe()` in batches of 32: 0 differing values. Speed (layer 0, median of 10):

| N | us / layer | us / token (40 layers) | TFLOPS |
| --- | --- | --- | --- |
| 256 | 1,716 (was 3,500) | 268 | 8.6 |
| 1,024 | 2,714 (was 4,900) | 106 | 21.8 |
| 4,096 | 6,567 (M7; 7,375 at M6, 10,100 before) | 64 | 36 |

Routed kernel main loop (2026-12-09, branch pr-moe; tile_core's new copy plan and loop, src/kern/prod README):
`ExpCfg` = 4 stages, 2 K steps per barrier (U = 2), the single-thread wait and the deferred finish above; empty
padding jobs now take 8 K steps (tile_core needs at least ST per job; they load nothing and skip their mma). ncu at
4,096 rows (kern_moe_tests prompt, the 5th call): 9.70 -> 8.72 M cycles (4.31 -> 3.92 ms), 15.2 -> 11.7
instructions per HMMA, 4,730 -> about 2,000 SASS instructions, 120 -> 121-123 registers, no spills. The barrier
stall (warps of a CTA out of step, about 20-25 % of the samples) and the data wait are what is left; spinning and
fences are gone. Block, x16 rows, 3 interleaved rounds, medians: us per layer at 256 / 1,024 / 4,096 rows 1,744 / 2,713 / 6,520 -> 1,699 / 2,631 / 6,065 (-7 % at 4,096). Tried: 5 stages with U = 1 (8.78-8.89
M cycles) or U = 2 (8.86): no better than 4 stages and U = 2 (5 stages hold 4 loads in flight, the data wait drops
from 28-35 K to 8.5 K samples, but the barrier stall grows); loading the epilogue's per-column values before the
last K step: no gain (12.8 instructions per HMMA).

mbarrier pipelines instead of the CTA barrier (2026-12-09, same bits, kern_moe_tests prompt passed; not kept, the
producer-warp version is on the local branch pr-moe-pipe):
- Every thread copies as before; per stage a `full` mbarrier (each thread's `cp.async.mbarrier.arrive.noinc`) and an
  `empty` one (each warp or thread after computing the stage), loads 2 steps ahead: 8.9-9.7 M cycles against 8.72.
  Steps one at a time cost the U = 2 savings, the per-thread `try_wait` loops make the loop non-uniform (counters
  leave the uniform datapath: 16.7-17.5 instructions per HMMA), and job descriptions read by every thread from the
  policy (no prep in shared memory) cost about 100 instructions per job and warp.
- A producer warp (warp 8 of 9 makes every copy, 8 compute warps only wait for `full`, compute and arrive on
  `empty`; jobs through a 4-entry shared ring; the last compute warp done with a job releases its counter through
  a shared acq_rel counter, one release per job instead of one per warp, which removed a 1.3 % membar stall):
  14.0 instructions per HMMA, about 2 % fewer counted SM cycles (8.42-8.65 M), but slower in time: ncu 3.91-3.98 ->
  4.02-4.11 ms (the SM clock it reports drops to 2.02-2.14 GHz: the cycle count seems to leave out the time the
  warps sleep in `try_wait`), block at 4,096 rows 6,238 -> 6,441 us (3 interleaved rounds, medians). The compute
  warps now wait for data instead of the barrier (sleep in `try_wait` about 20 % of the samples, 7 % at a job's
  first stage, which includes the down jobs' wait for their gate+up tiles). 9 warps per CTA at 2 CTAs per SM give
  each warp only 96 registers (the register file is per sub-partition: 5 warps on one of them), and 5 stages
  (45 KB per CTA) were much slower (11.5 M cycles, not understood). Without a suspend-time hint in `try_wait` the
  producer's retries took a quarter of all issue slots (47 instructions per HMMA).
- A larger lag between gate+up and down (L = 3 G / 4 + 2 instead of 3 G / 8 + 2) with the producer warp: no gain.
So the barrier stall of the CTA-barrier loop is mostly waiting for data under another name: loads are 2-3 steps
ahead with 2 CTAs per SM, and shared memory (100 KB per SM) allows no more than 5 stages of 8 KB per CTA.

At 4,096 rows (nsys, M6): round 0.29 ms, router 0.17, routing 0.09, shared gate+up 0.37, routed gate+up 2.45
(56 TFLOPS), routed down 2.15, shared down + combine 1.46 (M7: the routed kernel 4.3 ms in ncu). Up to about 1,000 rows the routed weights' read
(453 MB per layer, 1.7 ms) bounds the block. Above, the f32 y of every (row, rank) (64 KB per row, written and read
once: 537 MB per layer at 4,096 rows, about 2 ms) is the largest fixed cost; the rank-order combine (A4) needs all
8 exact values of a row, so it stays.

### x16 form (M8)

`moe_prompt(layer, xb, xh, ldx, out, ldo, ncap, n_live, scratch, stream, pdl)` takes x already rounded once by its
producer: `xb` = bf16(x) for the router and the shared expert, `xh` = f16(x) for the routed experts (row stride ldx,
16-byte aligned rows; the engine passes hc's `read_chunk` outputs `Read::mixed_bf16` / `mixed_f16`, which write
straight into `scratch.xb` / `scratch.xh`). It skips the rounding kernel (seven kernels instead of eight); the bits
are those of the f32 form for the same x (RN once, as `prod_round_rows`). The expert counters `scratch.cnt` used to
be cleared by the rounding kernel: the scatter kernel now clears them after the plan has read them, so every call of
either form leaves them zero; zero them once after `moe_prompt_scratch()` before the first x16 call (the engine
does). Tests: both forms, n = 33, 300, 4,096 and twice in a PDL graph with n_live: 0 differing values; the counters
are zero after each call. Speed at 4,096 rows (same process, best of 5): 6,540 -> 6,470 us per layer (median 6,697
-> 6,485).

Tried and not kept (M8, nsys at 4,096 rows): bulk L2 prefetches of the next job's y spans from the shared-down
tile's `wait()` hook (1,024 prefetches of 256 B per job): shared down + combine 1.55 -> 2.56 ms. Loading a column's
8 weights and sigmoid(z) once per column (hoisted epilogue) instead of per value: 1.55 -> 1.55 ms (the epilogue is
bound by the y reads, about 173 GB/s, not by instructions).

### y as f16 (stage 2 `moe_y`, 2026-12-09, branch pr-moe)

Where shared down + combine's time goes (ncu, 4,096 rows, layer 0): 1.47 ms, of which 1.28 ms are the y reads (a
build that skips them: 0.19 ms); about 283 MB of L2 read misses per layer, the y written by the routed kernel just
before and evicted from the 24 MiB L2. Same bits cannot avoid them: the combine needs all 8 exact y of a row, in
rank order. So `MoeLayer::yfmt` (stage group `moe_y`, core.h) stores y as f16, rounded once (RN) by the routed down
product's store (`ExpertDnP` in `moe()`, `ExpertFusedT` in `moe_prompt()`), and both combines (`SharedDnP`,
`SharedDn8P`, `SharedDnT`) read it back exactly: half the bytes, and the decode and prompt paths still give equal
rows (A1). `moe_prompt_scratch_bytes(nmax, kMoeYf16)` / `moe_prompt_scratch(base, nmax, kMoeYf16)` size y for
f16 (115.6 instead of 147.6 KiB per row; the engine does so when moe_y is on); a scratch sized that way refuses a
kMoeYf32 layer. The default (kMoeYf32) keeps the f32 size, which serves either format (f16 in the front half). f16 rather than bf16: half the gate's KLD
(tests/gate/README.md "moe_y"; |y| < 159 on the gate's text, far from f16's 65,504). `ExpertFusedT` is a template on
the format (`YF`): a runtime choice in its epilogue made it spill (168 bytes of stack at 128 registers, ncu
4.18-4.31 ms instead of 3.92-3.98); the two instances have 123 registers and no stack, as before.

Tests (`kern_moe_tests prompt16`: `prompt` with y as f16, layers 0 and 20): moe_prompt (f32 and x16 rows, n = 33,
300, 4,096, n_live in a PDL graph) equals moe() per row: ok. Speed (ncu, 4,096 rows, layer 0, 4 launches each, same
binary): shared down + combine 1.44-1.48 -> 0.81-0.83 ms; the routed kernel 3.92-3.95 -> 3.77-3.92 ms (its y stores
overlap the mma work). Block (`kern_moe_tests prompt` vs `prompt16`, x16 rows, best of 5 (median)): 256 rows 1,701
(1,705) -> 1,637 (1,641) us, 1,024 2,640 (2,641) -> 2,301 (2,303), 4,096 6,057 (6,077) -> 5,234 (5,289): -13.6 % at
4,096 rows. End to end (`forward_tests prompt speed 4096 32768`, NIBBLER_STAGE2 = the M9 serving set without and
with moe_y, same binary, 6 runs each in A B B A order, medians (best)): 4,096 tokens 808.8 (795.4) -> 772.3 (764.9)
ms, 5,064 -> 5,304 tok/s (-4.5 %); 32,768 tokens 7,113 (6,759) -> 6,956 (6,774) ms, 4,607 -> 4,711 tok/s (-2.2 %;
the run-to-run spread is 5 % and more there, one run of each fell by 15 %). Decode (`forward_tests drafted m5`, one
run each): drafting off 77.5 / 77.4 tok/s, equal (y is 64 KB per decode call).

### The combine inside the next hc read: not done (2026-12-16, analysis only)

Plan item 6 (docs/research basalt-0.8-plan, hc-dense H4) would sum the 8 routed rows and the gated shared row in
hc's `read_chunk` prep instead of in shared down's epilogue, so the combined row `out` (f32, 8 KB) never goes to
DRAM. With the same bits it saves no bytes: the combine's last step is fma(sigmoid(z), s, acc) on the shared
expert's f32 value s, so shared down would have to store s as f32 (8 KB per row) where it stores `out` today, and
prep would read s where it reads `out`. Per row and MoE read: today y 32 KB (f16 y) + out written 8 + read 8; fused
s written 8 + y 32 + s read 8. Equal. Basalt saves the round trip because its shared row and block output are BF16
(not our bits). The fused form would also move the y reads (8 MB per 256-row sub-chunk) into hc's prep, whose
sub-chunk plan (R 8 MB, y 2 MB, xg 4 MB, 5 MB prefetched for the next sub-chunk, hc README) already fills the 24 MiB
L2 and whose down and up already carry DRAM time; up re-folds R' from y, so the combined row would need another
2 MB per sub-chunk in the workspace. Layer 0's output is read by `ple::mix_rows`, not by an hc read. An exact way to
keep `out` out of DRAM is running shared down per hc sub-chunk (out stays in L2, discarded after up), a change
of both APIs and of the shared down's grid (64 tiles on 48 SMs per sub-chunk); not attempted.

## Shared expert as K8 (stage 2, design A6; M9)

`MoeLayer::sh_gu8` / `sh_dn8` (`K8Matrix`, src/kern/prod k8.h): when `sh_gu8.w` is set, the shared expert's gate+up
(the interleaved [1024][2048]) and down ([2048][512]) run as int8 rows + f32 row scale, both forms:

- decode (`moe()`): kernels 3 and 6 on `k8core::run` (k8_core.cuh: K0's mma sequence on the exactly decoded int8
  weights, 8 warps per CTA, 2 steps per load); the stores apply the row scales: hs = bf16(silu(s_g g) (s_u u)) with
  s_g, s_u the scales of the gate and up rows, then s = s_d (W_d hs) into the same combine.
- prompt (`moe_prompt()`): kernels shared gate+up and shared down + combine run on the int8 tiles of tile_core.cuh
  (`TileCfg<kInt8, 8>` / `<kInt8, 4>`, as `prod8_rows`: the codes decoded to q as bf16 in shared memory, the same mma
  operands and K-plan as the BF16 tiles on the expanded weights), with the row scales in their stores
  (`SharedGuT<FMT>::scale`, `SharedDnT<FMT>::scale`; null for BF16 weights, bits unchanged). No expansion, no
  scratch for it. Until M9b both matrices were first expanded to bf16 (`prod8_expand`) into a 6 MiB
  `MoePromptScratch::w16` and run on the BF16 tiles; that path stays as the tests' reference: a caller that sets
  `w16` to its own 6 MiB buffer gets it (`moe_prompt_scratch()` leaves it null and its bytes no longer include it).
- The K-plans must be the BF16 ones of `moe_plans()` (sh_gu 8, sh_down 4: the prompt tiles are built for them);
  `moe()` and `moe_prompt()` return cudaErrorInvalidValue otherwise. The gate vector (4 KB) stays BF16 with the router.
- The engine converts in place (`convert_stage2`, kStageShared): `prod8_quantize` of the two BF16 matrices, codes and
  scales over the front of their bytes, chains set to `moe_plans()`.

Tests (`tests/gate/moe8_tests [check|speed]`, layer 0): integer shared weights times 2^-6 (row scale exactly 2^-6)
give the BF16 block's bits in `moe()` (1,024 rows) and `moe_prompt()` (300 rows); with the real weights quantized,
every row of `moe()` n = 1..32 equals the row alone and `moe_prompt` (f32 and x16 rows, n = 33, 300, 1,024, n_live in a
PDL graph twice) equals `moe()` per row, and the int8 tiles equal the expansion path (`w16`) in 7 cases (n = 33,
300, 1,024, f32 and x16 rows; both paths alternating twice in a PDL graph with n_live): 0 differing values. Block
output error against BF16 (1,024 random rows): rel. rms 1.4e-2.

Speed (moe8_tests speed, 2026-12-08, graph of 40 calls with their own dense weights): decode N = 1 84.0 -> 76.1 us
per layer, N = 8 356 -> 349, N = 32 861 -> 854 (3.15 MB fewer bytes per layer: 0.32 ms per 40-layer pass at N = 1).
Prompt (x16 rows, best of 5): N = 256 1,790 -> 1,825 us, 1,024 2,666 -> 2,698, 4,096 6,336 -> 6,497 (the expansion
and the scale loads in the tile stores).

M9b (int8 tiles instead of the expansion; moe8_tests speed, three processes, median of their medians, us per layer):

| N | BF16 shared | K8 int8 tiles | K8 expanded (M9) |
| --- | --- | --- | --- |
| 256 | 1,800 | 1,793 | 1,828 |
| 1,024 | 2,663 | 2,671 | 2,695 |
| 4,096 | 6,405 | 6,406 | 6,468 |

nsys at 4,096 rows (kernel durations, PDL overlap included): the two expansion kernels 91 us; shared gate+up int8
tiles 318-322 us vs 300-302 on BF16 tiles (the decode before the barrier weighs more with 8 chains of 4 steps
and little mma work per step), shared down + combine equal (1,535-1,554 vs 1,542-1,569: bound by the y reads).
Tried for the int8 tiles, bits equal, not kept: gate+up as 128 x 64 (339 us: all 256 threads decode one unit each,
so not a load imbalance) and 128 x 128 (352, spills with 8 chains); down as 128 x 64 (1,528, noise) and 128 x 128
(1,770). End to end (forward_tests prompt speed 4096 11738, stage 2 with and without shared, old and new binary,
6 interleaved rounds): the medians within 2 % (4,096) and 4.3 % (11,738) of each other in no consistent order, the
run-to-run spread 5 % and more (one round fell to 3,300 tok/s for every binary), so the
expected gain (about 60 us x 20 layers per 4,096-row chunk, 0.1-0.2 %) is not visible there.

## Shared expert as NVFP4 (stage 2 modifier `dense_w4`, 2026-12-09, branch pr-w4dec)

`MoeLayer::sh_gu4` / `sh_dn4` (`ProdMatrix`, WFmt::nvfp4, K3 fragment order): with `dense_w4` the engine makes the
shared expert NVFP4 instead of K8 (layers 0..19, the kStageShared layers): gate+up [1024][2048] (rows interleaved by
8 as `moe_interleave_gate_up`; the side file's gate_proj / up_proj share one weight_scale_2 c) and down [2048][512]
(c_d). K-plans: gate+up 8 chains of 4 steps, down 2 chains of 4 steps (`prod_chains`). `sh_gu8` must be unset.

- Arithmetic (one form for every path): hs = f16(silu(c g) (c u)) (as the routed experts' h), s = c_d (W_d hs) into
  the same combine; x as f16 at the mma input (the routed experts' `xh`).
- decode (`moe()`): kernel 3 is `start_kernel<..., kSfNvfp4>` (prod_core's K3 loop, 4 steps per load, `SharedGu4P`:
  f32 rows rounded to f16 in the tile, XHalf still writes `xh`), kernel 6 `stage<kNVFP4, uint16_t>` on the f16 hs
  (`SharedDn4P`).
- prompt (`moe_prompt()`): tile_core's NVFP4 tiles (`TileCfg<kNVFP4, 8>` / `<kNVFP4, 2>`, `shared_tile<kNVFP4>`) on
  `xh` and hs, scale2 in the stores of `SharedGuT` / `SharedDnT`.
- `shared4_ok`: the shapes and K-plans above, else cudaErrorInvalidValue. The router and gate vector stay BF16.

Bytes (20 layers): 3.15 M weights per layer, K8 3.16 MB -> NVFP4 1.77 MB; 63.2 -> 35.4 MB per pass.

Quality (branch pr-w4def, own GPTQ values from the shared expert's own Hessians, src/kern/prod README "W4
defaults"): on top of the other dense_w4 matrices the shared expert adds +0.004 forced output dNLL and +0.0044 KLD
(about as much as the whole GDN in_proj), and with attn_v and the index q/k the free gate fails. It is in the
default skip list: the served shared expert stays K8 (`NIBBLER_W4_SKIP` without `shared` makes it NVFP4).

## Measurement M-A: activation forms of the routed experts (design A8, 2026-12-09)

The measurement code of this section (the emulation `MoeLayer::afake`, the A4 prototype, tile_core `kFP4x2`,
kern_moe_tests `prompta4` / `prompta4n`) is not on master: it lives on branch pr-moe8 (commit 12aaa64). Below, as
it is there.

`MoeLayer::afake` (debug, engine `NIBBLER_GATE_AFAKE`, tests/gate README "M-A"): `moe_prompt()` rounds x (after the
shared gate+up, into `xh` of the scratch) and h (between a gate+up-only and a down-only run of the routed kernel,
`ExpertFusedT` MODE 1 and 2) to an emulated form, quantised and dequantised to f16 (`p_afake_kernel`). `moe()` ignores
it. Result: A16 stays (the table and the reasons are in tests/gate/README.md).

### A4 prototype (two NVFP4 terms on mxf4nvf4; not a stage-2 group)

`MoeLayer::a4` (engine: `NIBBLER_GATE_AFAKE=k4x2`, prompt path only; `moe()` has no A4 form, so prompt and decode
rows differ and the identity tests do not hold with it): the a4x2c form on the tensor cores.
- x: `p_a4x_kernel` writes each row in the A4 row form (moe.h `moe_a4_row_bytes`: per K step 64 code bytes in the
  mxf4nvf4 B fragment order, lane t's 16 bytes = term 0 values 8t..8t+7 and 32+8t..39+8t, then term 1; per 4 steps 32
  bytes of E4M3 block scales) into `MoePromptScratch::xq` (a scratch sized with `a4`).
- Routed kernel: `ExpertFusedT<YF, 0, true>` on `ExpA4Cfg` (tile_core `kFP4x2`: the NVFP4 weight tiles as for K3,
  the A scale word of each lane from the K3 scale order by one `prmt`, `fp4_sfa`; per K step and n8 tile two
  mxf4nvf4, term 0 then term 1, into the same accumulator; same chains and tree as K3). The gate+up epilogue writes
  the job's h (f16, 64 values per column = one K step of down) into the policy's shared memory (tile_core
  `kXSmem`, `epilogue(job, xs)`), and `tile_out` quantises it into the A4 rows of h (in the h buffer, 576 bytes per
  slot). The scales: weight_scale_2 times the unit (input_scale of gate/up, down) per product.
- The quantiser (`a4_term`, `a4_put`): spec 04 4.4 in the producer's order, twice; the emulation's arithmetic, so the
  kernel and the emulation differ only by the emulation's f16 rounding and the products' order (kern_moe_tests
  prompta4: out vs emulation rel. rms 0.0022 at layers 0 and 20, A16 vs emulation 0.0126; gate: k4x2 = a4x2c).

Speed (ncu, layer 0, 4,096 rows, y f16; the clock 2.2-2.3 GHz in all runs):

| Routed stage | ms | SASS instructions | mma |
| --- | --- | --- | --- |
| A16 (K3, `ExpCfg`) | 3.67-3.82 | 658 M | 50.9 M HMMA |
| A4, two terms (`ExpA4Cfg`) + x quantisation 0.077 ms | 3.08-3.12 + 0.08 | 534 M | 25.4 M OMMA |
| A4, one term (speed probe: term 1's mma left out) | 2.86 + 0.08 | 520 M | 12.7 M |

So two terms make the stage 1.17-1.22x faster, one term about 1.3x. The block (kern_moe_tests prompta4, x16 rows,
best of 5): 256 rows 1,075 -> 1,070 us, 1,024 rows 1,600 -> 1,556, 4,096 rows 5,284-5,394 -> 4,708-4,721 (-11 %).
Read speed (forward_tests prompt speed 4096 32768, the serving set, master build int22 (A) against k4x2 (B), A B B A
A B, medians): 4,096 tokens 5,664 -> 5,766 tok/s (+1.8 %), 32,768 tokens 5,216 -> 5,235 (+0.4 %; best 5,252 ->
5,289, +0.7 %; the last B run fell to 4,270 at both lengths, a slow GPU state).

Why so little: the mma and the FP4 decode were not what set the pace. Per 2 K steps a warp runs about 184 SASS
instructions besides the compute block (cp.async address arithmetic, the shared window base rematerialised with
S2R in every step, reconvergence, the barrier), in both kernels; A4 removes the 32 decode instructions and half the
mma per step, i.e. 20 % of the instructions. Issue slots are 39 % busy, the tensor pipe 30 %; stalls per issued
instruction: wait 2.4, barrier 1.9, long scoreboard 1.0. Tried, not better: tiles of 128 x 64 (8 x 2 warps, 512
threads, 1 CTA per SM: block 4.80 against 4.72 ms); warps of 32 x 32, 4 per CTA, 3 CTAs per SM (168 registers;
2.4x fewer instructions but 3.22 ms); 5 stages (3.12 ms). Before A4 could pay, the tile loop itself needs fewer
instructions per K step (that would also speed up A16).

## W4A8: routed experts on the 8-bit tensor rate (stage 2 `moe_a8`, 2026-12-09, branch pr-ea8)

A budgeted quality loss for speed (the user's decision of 2026-12-09; quality is judged by the emulation run
elsewhere, not here). `MoeLayer::a8` (engine: stage-2 group `moe_a8`, `NIBBLER_STAGE2=...,moe_a8`; in
`kStageAvailable`, in `kStageServe` since int28) runs the routed experts as W4A8, decode and prompt alike: `moe()` in calls
of 1..32 rows gives every row the bits of `moe_prompt()` (A1). Code: `moe_a8.cuh` (arithmetic, x quantiser, decode
kernels), `moe_a8_prompt.cuh` (prompt kernel).

One form today, H4. Two more, E2 and E1 (`MoeLayer::a8form`, engine `NIBBLER_MOE_A8=gu` / `=full`), were removed
on 2026-12-22 with their kernels (`ExpertDnGatedT`, the f16-h and MXFP8-h epilogues); the sections below keep their
record. The routed gate+up is W4A8 (MXFP8 x, transcoded weights) in all three; they differ in h and the down product:
- H4, the default since the later 2026-12-09 section below: h as int8 with a power of two per 32 values, the down
  weights as int8 with a power of two per 32 values (transcoded in registers), s8 x s8 mma with the block scales
  applied in f32. Inside the budget (emulation, branch pr-q8emu ed30a80, tests/gate/README.md "h forms for the down
  product": forced output dNLL +0.0001; with the dense W8A8 (D2) and E2 it passes the cumulative gate).
- E2 (`NIBBLER_MOE_A8=gu`, removed): h is stored as f16, as in A16, and down runs on the A16 kernels (NVFP4 x f16 h).
  Inside the quality budget on every measure (pr-q8emu, tests/gate/README.md "W8A8 / W4A8 emulation": forced output
  dNLL -0.0024, free -0.0055).
- E1 (`NIBBLER_MOE_A8=full`, removed; for comparison): down W4A8 as well, h as MXFP8. Over the budget in free generation
  (output dNLL +0.0124, KLD 0.0138), mostly from h in MXFP8.

Arithmetic (`moe_a8.cuh` header; the form of the leading engine Flux, MXFP8 activations and transcoded weights):
- x (the f16 rows) and, in E1, h (silu(c g) (c u) in f32) as MXFP8: per 32 values k = ceil(log2(amax / 448))
  (frexp of amax / 448 in f32, as Flux / b12x), UE8M0 byte k + 127, each value E4M3(v 2^-k) RN satfinite. E1's h is
  not rounded to f16; E2's h is f16(silu(c g) (c u)) as in A16.
- Weights: NVFP4 as stored, transcoded in registers per K step: e = floor(log2(max(s_a, s_b))) of the two E4M3
  block scales of a 32-value block, r = E4M3(s 2^-e) per 16-value block, weight = E4M3(code r) RN (a 64-entry LUT of
  `prmt` byte selects, sign by a second `prmt`). The mma gets 2^e (A) and 2^k (B) as UE8M0 block scales.
- mma `kind::mxf8f6f4.block_scale.scale_vec::1X` e4m3 x e4m3 m16n8k32, ONE chain over K (per 64-value step the
  values 0..31, then 32..63, steps ascending; no K-plan tree). Inside an mma the K slots are permuted (lane t holds
  values 8t..8t+7 of the half step for A and B alike), so the code words load as stored in fragment order.
- 8-bit rows in "lane order": per 64-value step 64 bytes, chunk t = values 8t..8t+7 and 32+8t..39+8t, so a lane's
  B fragments of a step's two mma are one 16-byte load. x: `MoePromptScratch::xq` / `MoeScratch::xq` (2,048 + 64 B
  per row; written by `a8::xq_kernel` in prompt chunks, by kernel 3's `XHalf` in decode); h: 512 + 16 B per slot
  (prompt) or pair (decode) inside the h buffer.

Kernels:
- Prompt: one persistent kernel with the job list, lag and `qdone` waits of `ExpertFusedT` (column tiles of 64 from
  the plan kernel, `p_plan_kernel(bn)`), a 4-stage cp.async ring (2 steps per barrier), the A scales in a ring per 4
  steps and the x/h scales per 8. Warp tile 32 rows x 64 columns (4 warps x 2 m16 tiles, 208 registers, 2 CTAs per
  SM; `a8 = 2`, the engine's). The gate+up epilogue reduces the block maxima of h over the 4 m16 tiles of a block
  through shared memory and writes the 8-bit h rows directly. In E2 (template `FULL = false`, removed 2026-12-22) the
  list holds only the gate+up jobs (tile-major, the same rotation), the epilogue stores f16 h by slot, and the down
  product follows as `ExpertDnGatedT`: `ExpertFusedT`'s down jobs (`dn_only`, each 64-column plan tile as 2 jobs of
  32 columns) in a kernel without PDL wait. Its CTAs take the SMs as the gate+up kernel's CTAs leave; its plan reads
  wait for a go word that the gate+up kernel sets after its PDL wait (`tilecore::Gate`, the last two words of
  `qdone`, zeroed by the plan kernel), its down jobs wait per tile for `qdone` as before, and its last CTA waits for
  the gate+up kernel (`Gate::exit`) so the PDL chain stays transitive. No deadlock: the gate+up CTAs are all resident
  and wait for nothing.
- Decode: `a8::dec_kernel<NI, DOWN, SC5>`, items of 4 m16 tiles of a job (one 32-unit h block), each warp its 16 rows
  over the whole K; the weights in double-buffered groups of 4 steps (`ld.global.nc`), the 8-bit x/h from L2. E2
  (removed): the gate+up kernel stores f16 h by pair and the A16 down stage (`ExpertDnP`) follows, as in A16. The H4
  down at 9..32 rows launches the same body as `dec_dn3_kernel`, at least 3 CTAs per SM ("Routed grids at decode
  sizes").

Tests (`kern_moe_tests prompta8q`, `prompta8`, `reala8`; first written for E1, the E2 numbers below): y of the 128 pairs of 16 rows against a host emulation
(float64 sums of the emulated operands): rel. rms 2.1e-4 (layers 0 and 20; the f16 y and h flips); `moe()` in 61
calls of 1..32 rows equals `moe_prompt` per row for 1,024 rows (0 differing values, every tile shape). Block output
vs A16 (random and fixture rows): rel. rms 0.047. The A16 paths are unchanged (`check`, `prompt16` pass).
Engine with the serving set + moe_a8: `forward_tests window` (17,968 checks) and `prompt identity short long` (27):
pass.

mma rate first (lab/mma `mma_rate fp8`): every 8-bit spelling issues 0.24-0.25 mma/clk/SM like f16, so k32 is 2x the
f16 FLOPs: f16 122-125 TFLOPS, e4m3 without kind 221-242, kind::f8f6f4 e4m3 221-229, mxf8f6f4.block_scale unit scale
215-228. Flux's claim that the block-scaled form runs at 2x plain e4m3 does not hold here.

Speed, routed stage alone (`moe_prompt_routed`: x quantisation + the kernel, layer 0, y f16, two interleaved rounds,
round medians):

| Rows | A16 | A8 8 x 16 (a8 = 1) | A8 4 x 32 (a8 = 2) | A8 2 x 64 (a8 = 3) |
| --- | --- | --- | --- | --- |
| 4,096 | 4,539 / 4,436 us | 3,255 / 3,103 (1.43x) | 3,035 / 3,039 (1.46x) | 3,285 / 3,287 (1.35x) |
| 8,192 | 7,771 / 8,911 | 5,683 / 6,123 (1.37x) | 5,792 / 5,483 (1.42x) | 6,357 / 6,153 (1.26x) |

Block (moe_prompt, x f32): 4,096 rows 5,863 / 5,680 -> 4,536 / 4,541 us (1.25x), 8,192 rows 10,691 / 12,164 ->
8,983 / 8,609 (1.24x). ncu at 4,096 rows (8 x 16 shape): 4.05 -> 2.79 ms, 601 M -> 434 M instructions, tensor pipe
35 % busy; the stalls are the CTA barrier (2.25 per issue), wait (2.1) and the cp.async data (1.9).
Decode (`kern_moe_tests reala8`, y f16 both, two rounds): us per layer at N = 4 / 8 / 16 / 32 A16 134.0-135.9 /
193.7-194.1 / 287.2-289.4 / 397.9-402.4, A8 137.0-137.7 / 197.7-199.5 / 286.9-287.6 / 402.4-403.1 (0 to +3 %; the
x quantisation in kernel 3 and the transcode cost a little where the weight stream bounds the block).
End to end (`forward_tests prompt speed 4096 32768`, master int25 with the serving set (A) against this branch with
moe_a8 added (B), A B B A): 4,096 tokens 5,883 / 5,735 -> 6,315 / 6,195 tok/s (+7.7 %), 32,768 tokens 5,319 /
5,219 -> 5,994 / 5,742 tok/s (+11 %).

Tried, not kept:
- Warp tile 16 x 64 (8 warps, the first version) and 64 x 64 (2 warps x 4 m16 tiles, 255 registers): see the table.
- The first decode kernel (items of 8 m16 tiles, 256 threads, loads not prefetched): 3-8 % slower than A16 (N = 4
  146 vs 135 us); items of 4 tiles and loads double-buffered per 4 steps brought it to 0-3 %.
- E2 with the down kernel launched plainly after the gate+up kernel (PDL wait, no gate): routed stage about
  4.0 ms at 4,096 rows (one noisy run, A16 4.9); the gated start (above) gave 3.7.
- Not tried yet: warp specialization (Flux V31: producer warps transcoding into shared memory, consumer warps with
  large register tiles); a faster silu in the h epilogue; a larger column tile (128) for long prompts.

### E2 as the default (2026-12-09, later)

Tests with E2: y vs the host emulation (gate+up as E1, h rounded to f16, down with the NVFP4 weights exact) rel. rms
2.07e-4 (layers 0 and 20, every tile shape; worst pair 2.2e-4); `moe()` in 61 calls equals `moe_prompt` per row
(1,024 rows, 0 differing values, every shape, E1 too). Block output vs A16: rel. rms 0.0375 (E1 0.047).
`forward_tests window` (17,968 checks) and `prompt identity short long` (27) pass with E2; `check`, `prompt16` pass.

Routed stage alone (`moe_prompt_routed`, now launched with PDL as in the engine; two interleaved rounds):

| Rows | A16 | E2 8 x 16 | E2 4 x 32 (engine) | E2 2 x 64 | E1 4 x 32 |
| --- | --- | --- | --- | --- | --- |
| 4,096 | 4,790 / 4,798 us | 3,766 / 3,737 (1.28x) | 3,679 / 3,709 (1.30x) | 3,894 / 3,923 (1.23x) | 3,006 / 3,017 (1.59x) |
| 8,192 | 9,476 / 8,609 | 6,684 / 6,698 (1.29x) | 6,459 / 6,477 (1.33x) | 7,120 / 7,149 (1.21x) | 5,042 / 5,041 (1.71x) |

Block (moe_prompt): 4,096 rows 6,067 / 6,074 -> E2 5,144 / 5,213 us (1.18x), E1 4,499 / 4,519 (1.35x); 8,192 rows
11,493 / 11,541 -> E2 9,432 / 9,463 (1.22x), E1 8,002 / 8,034 (1.44x).
Decode (`reala8`, us per layer at N = 4 / 8 / 16 / 32, two rounds): A16 134.0-134.3 / 193.6-193.7 / 281.1-281.6 /
398.0 (one 454 outlier), E2 134.9 (one 143 outlier) / 196.1-196.5 / 286.0-286.3 / 402.2-403.3, E1 136.7-136.9 /
197.6-197.7 / 286.7-286.8 / 402.3-408.8.
End to end (`forward_tests prompt speed 4096 32768`, master int25 with the serving set (A) against this branch with
moe_a8 (E2), alternating A B B A twice; median of 3 inside each run): A 5,926 / 5,892 / 5,848 / 5,859 tok/s at
4,096 tokens, E2 6,045 / 5,500 (outlier) / 6,042 / 6,047 (+3 %); 32,768 tokens A 5,804 / 5,406 / 5,491 / 5,447, E2
5,656 / 5,665 / 5,591 / 5,582 (+2 %). E1 in the same session: 6,331 / 6,029 (+8 % / +10 %).
E2 keeps about a third of E1's prompt gain: the A16 down costs E2 0.7 ms of routed stage at 4,096 rows over E1's
W4A8 down (3.7 vs 3.0 ms; 1.4 ms at 8,192).

### H4 as the default (2026-12-09, later)

The quality emulation (pr-q8emu ed30a80, tests/gate/README.md "h forms for the down product") lets the down product
run on 8 bits if h is int8, not E4M3. H4 (`a8::kH4`, the moe_a8.cuh header):
- h: the gate+up epilogue rounds silu(c g) (c u) to f16, then takes per 32 units the smallest 2^k >= amax / 127 and
  code = RN(h 2^-k) clamped to +-127 (the emulation's kAfI8G). k comes from the bits of amax (`i8_k`); for values with
  at most 11 significant bits this equals pow2_at_least(RN(amax / 127)). Scale byte k + 127 (127 for a zero block).
  Same h rows as E1 (512 code bytes + 16 scale bytes per slot / pair).
- Down weights: transcoded in registers per K step (`tc_i8`; nothing stored). The 32-value block of a row lies in a
  quad: each lane takes the largest code magnitude of its 8 codes (`cvt` E2M1 -> f16, `max`), times its E4M3 scale
  (exact in f16), max over the quad (2 shuffles, both rows in one f16x2): amax; 2^e = the smallest power of two
  >= amax / 127 (the emulation's wfake_i8). Codes RN(code s 2^-e) through a 97-entry LUT indexed by the residual
  s 2^-e (3 mantissa bits, exponent -4..7; below that every code rounds to 0); the sign by two `prmt` (the code of
  positive nibbles, the code of negative ones) and -q per byte = (0x80 - q) ^ 0x80.
- Product: s8 x s8 m16n8k32 per 32-value block with C = 0x4B400000, so the s32 sum reads as the f32 1.5 2^23 + sum
  (|sum| < 2^22); acc = fma(fma(that, 2^e, -1.5 2^23 2^e), 2^k, acc): the first fma is exact, one rounding per block,
  blocks ascending. Decode (`dec_kernel<NI, true, SC5>`) the same per element (A1). The prompt kernel issues the
  mma of an n8 tile first, then their scaling (1-2 % faster than mma and scaling interleaved).

Rate first (lab/mma `mma_rate fp8`, now with s8): s8 k32 issues 0.249-0.250 mma/clk/SM like every 8-bit spelling
(229-241 TOPS).

Tests (`prompta8q`, `prompta8`): y of 128 pairs vs the host emulation (gate+up as E1, h f16 then kAfI8G, the down
weights by wfake_i8's rule, float64 sums): rel. rms 2.08e-4 (worst pair 2.25e-4; layers 0 and 20, every tile shape;
the f16 y); `moe()` in 61 calls equals `moe_prompt` per row (1,024 rows, 0 differing values, H4 / E2 / E1). Block
output vs A16: rel. rms 0.0397. Engine with the serving set + moe_a8 (H4): `forward_tests window` (17,968 checks)
and `prompt identity short long` (27) pass.

Routed stage alone (`storea8`, one run at 60 C after a quiet GPU, two interleaved rounds, us):

| Rows | A16 | H4 (transcode) | H4, down stored int8 | H4, gate+up stored E4M3 | H4, both stored | E1 |
| --- | --- | --- | --- | --- | --- | --- |
| 4,096 | 4,791 / 4,804 | 3,429 / 3,443 (1.40x) | 3,155 / 3,130 (1.53x) | 3,176 / 3,188 (1.51x) | 2,998 / 3,004 (1.60x) | 3,011 / 3,023 (1.59x) |
| 8,192 | 8,564 / 8,630 | 6,136 / 6,161 (1.40x) | 5,424 / 5,458 (1.58x) | 5,639 / 5,633 (1.52x) | 4,979 / 4,983 (1.72x) | 5,036 / 5,042 (1.70x) |

Block (moe_prompt) at 4,096 / 8,192 rows: A16 6,038 / 11,482 us, H4 4,920 / 9,184 (1.23x / 1.25x), down stored
4,610 / 8,488, gate+up stored 4,685 / 8,634, both 4,502 / 7,961. Earlier runs with E2 in the same table: E2 at
1.32x / 1.36x (routed stage), so H4 gains 5-8 % of stage over E2.
The stored variants are simulations (`MoeLayer::a8sim`, expert_kernel SIM, tests only): every A chunk is loaded twice
(2x the code bytes, the second copy from the neighbouring step), a lane reads two 16-byte fragments, no transcode;
the values are garbage. Extra memory over the 10,240 routed experts (40 layers x 256), computed: down as int8 +
exponent bytes 1,081,344 B per expert vs 589,824 NVFP4: +4.7 GiB if it replaces the NVFP4 down, +10.3 GiB beside it
(decode or other forms still reading NVFP4); gate+up as E4M3 + UE8M0 2,162,688 B vs 1,179,648: +9.4 GiB replacing,
+20.6 GiB beside it. Not wired into the engine.
Why H4's transcode costs that much (ncu, 4,096 rows, 4 x 2): 255 registers (8-byte spill), 497 M instructions (E1
8 x 1: 434 M), issue slots 30-38 % busy, tensor pipe 31 %: latency-bound with 2 warps per scheduler; per mma the
down path adds 8 FFMA (the block scaling) and about 9 instructions of transcode (per K step and row block: the code
maximum, the exponent, the LUT index, 2 x 4 `prmt`).
Decode (`reala8`, us per layer at N = 4 / 8 / 16 / 32, two rounds): A16 134 / 193-194 / 282-285 / 398-399, H4
137.8-137.9 / 198-200 / 285.5-285.9 / 414-416 (+1.5 to +4.5 %), E2 134.7-135.2 / 196.4-196.6 / 286-292 / 403-404,
E1 136.6-137.6 / 197.6 / 286.8-287.1 / 401.8-402.7.
End to end (`forward_tests prompt speed 4096 32768`, master int25 with the serving set (A) vs H4, A B B A twice,
30 s pauses, 50-53 C before every run, median of 3 inside each run): 4,096 tokens A 5,972 / 5,311 / 5,843 / 5,935,
H4 5,703 / 5,544 / 6,121 / 6,232 tok/s (medians 5,889 vs 5,912: no clear gain); 32,768 tokens A 4,997 / 5,386 /
4,900 / 5,786, H4 5,546 / 5,714 / 5,953 / 6,034 (medians 5,192 vs 5,834: +12 %). The spread between runs of the
same build (up to 15 %) is larger than the 4,096-token difference.
Not tried yet for H4: 128-column tiles (half the transcode per mma), a cheaper code maximum (integer max over the
nibbles instead of the conversions), fewer registers for the down path.

## Memory access of the prompt path (2026-12-16, built in 09588c7; tested exact, no speed number of its own)

W4A8 down epilogue (`a8::expert_kernel`, f16 y = stage 2 moe_y): a lane holds rows g and g + 8 of two columns, so
each 2-byte store instruction wrote 16 of a column's 32 bytes (every y sector asked for twice: about 2,048 store
requests per row and layer for 32 KB of y). Now each lane packs its two f16 values (to_f16 as `y_store`), takes rows
2 g, 2 g + 1 of one column from two lanes by `__shfl_sync` and stores one 4-byte word: an instruction writes 4 whole
column sectors (1,024 requests per row and layer, half the store instructions, 4 shuffles per tile pair more). f32 y
keeps the old stores (already whole sectors). Covered by `kern_moe_tests` (prompt against decode bits, moe_a8 forms)
and `forward_tests prompt` identity.

Checked, not changed: the x quantiser (`quant_x8`) writes 8-byte codes, 8 lanes fill a 64-byte step block. The H4 h
codes (4-byte words, 8 bytes per warp and pair of a 64-byte block, filled by 8 warps: 4 requests per sector, ~0.5K
extra requests per row and layer; fixing it needs a CTA exchange). Shared expert and ExpertFusedT stores go through
tile_core's epilogue: f32 outputs fill whole sectors (8 rows of a column per instruction), 16-bit h rows half
sectors completed by the next m16 tile. The combine reads y as 8 adjacent values per column (L1 serves the second
half).

## k4x2 routed experts in K8 prompt chunks (`MoeLayer::a4`, engine `prompt_k4x2`, 2026-12-16; option, on by default since 2026-12-17)

docs/research/basalt-0.8-experts.md change 1, prompt side only. `moe_prompt()` with `MoeLayer::a4` set runs the routed
experts with x and h as two NVFP4 terms each, both products on `kind::mxf4nvf4` m16n8k64 with the weights exactly as
stored (codes and E4M3 scales of the checkpoint, K3 fragment order: no transcode, no LUT). `moe()` ignores it: the
engine sets it only in its K8 prompt chunks (`CoreOptions::prompt_k4x2`), whose numerics already differ from decode,
so no decode kernel exists. It takes precedence over `a8` in `moe_prompt()`.

- Arithmetic (moe_a8.cuh "k4x2"): per 16-value block with largest magnitude m and the layer's input_scale s (sx for
  x, sh for h; one value for all 256 experts, checked at load), r6 = RN(1 / (6 s)) on the host: k = E4M3(m r6) (RN,
  satfinite), q = k s, inv = RN(1 / q), code = E2M1(v inv) (RN, satfinite), residual RN(v - value(code) q) (one fma);
  term 1 is the same on term 0's residual. x is the f16 row; h = f16(silu(c g) (c u)) as A16 rounds it. Per K step
  term 0's mma, then term 1's, one chain over K; the epilogue multiplies by weight_scale_2 s. This is the pr-moe8
  prototype's a4x2c form except r6 (a product instead of the division m / 6s; ties may round differently).
- Row form (moe.h `moe_a4_row_bytes`): K code bytes (per step 64 bytes, lane t's 16: term 0 values 8t.., 32+8t..,
  then term 1), then K / 8 scale bytes (per step term 0's 4 blocks, term 1's 4). x: 2,304 B per row in `s.xq`
  (`xq4_kernel`, one CTA per row); h: 576 B per slot in `s.h`. The scratch's `xq` is now sized for the larger of the
  W4A8 and k4x2 rows (2,304 instead of 2,112 B per row).
- Kernel: `a8::expert_kernel` in form `kK4` (moe_a8_prompt.cuh; same job list, lag, `qdone` waits, 4 warps x 32 rows,
  64-column tiles, 2 CTAs per SM, 202-204 registers (246-248 since lever 25's early epilogue reads, below), no stack,
  43 KB of shared memory). The activations' block scales (64 columns x 32 B per 4 steps) ride in the A scale ring's
  cadence. h is quantised in the gate+up epilogue inside the
  warp: its two m16 tiles are one 16-unit block of down's K step, so the block maximum is 3 shuffles; each lane packs
  its 8 nibbles of an n8 tile (4 term + 2 pp + mi) and an 8 x 8 nibble transpose among the lanes of one t (3
  shuffles) gives every lane one 4-byte word of the row. No shared memory, no CTA barrier in the epilogue.

Tests (`kern_moe_tests promptk4`, layers 0 and 20, 1,024 rows): y of the 128 pairs of 16 rows against a host
emulation of the same arithmetic (float64 sums of the exact operands): rel. rms 2.08e-4 / 2.07e-4 (worst pair 2.2e-4:
the f16 y rounding, as H4's 2.08e-4); a second call gives the same bits. Block output against A16: rel. rms 0.0126 /
0.0120 (H4: 0.0402 / 0.0393). `check`, `prompt16`, `prompta8q` pass unchanged (the scratch change).

Speed (`kern_moe_tests speedk4`, layer 0, y f16, H4 and k4x2 in A B B A order twice, best of each run's 5; the routed
stage = x quantiser + kernel):

| Rows | routed stage H4 | k4x2 | block H4 | k4x2 |
| --- | --- | --- | --- | --- |
| 4,096 | 3,112-3,755 us | 3,011-3,046 (-3 % to -19 %) | 5,298-5,384 | 4,608-4,722 (-13 %) |
| 8,192 | 6,110-7,070 | 4,702-5,170 (-23 %) | 9,209-10,105 | 7,708-8,325 (-16 %) |
| 16,384 | 12,994-13,069 | 9,812-10,843 (-24.5 %) | 19,009-19,296 | 16,100-16,416 (-15 %) |

(H4's first run at 4,096 rows, on a cool GPU, was 3,112; its other three 3,658-3,755.) In the engine (nsys of
`forward_tests prompt speed 32768 chunk=16384` with the serving set, kv8, `prompt_r16`, `prompt_gdnc`; exclusive time,
two reads each): `expert_kernel` 29.7 -> 20.2 us per token, the x quantiser 1.0 in both; the other stages also ran
5-7 % faster in the k4x2 profile (GPU clock), so about -8 us per token from k4x2.

Engine (`CoreOptions::prompt_k4x2` 1 / 0 / -1 = `NIBBLER_PROMPT_K4X2=1`; always on in the server, whose switches
for it were removed 2026-12-22): the K8 chunk graphs (`pk8` in `record_chunk`, reads of `prompt_k8_min`
tokens and more; score graphs with `NIBBLER_SCORE_FORM=prompt`) pass `moe_prompt` a copy of the layer with `a4` set;
`describe_layers` fills `sx`, `sh` from the experts' input_scale (the start fails with the option on if a layer's
experts do not share them). Rows are quantised one by one, so a K8 read does not depend on where its chunks are cut:
`forward_tests cache k8` passes 59/59 with it on and off (with `NIBBLER_PROMPT_K8_MIN=0`, so the reads are K8).

Reads (`forward_tests prompt speed 4096 32768 chunk=16384`, serving set + kv8, `prompt_r16` and `prompt_gdnc` on,
median of 3 per run; three series, other agents' GPU jobs ran between the runs, so the spread is 5-10 %):

| Series | H4 (k4x2 off) 4K / 32K tok/s | k4x2 4K / 32K tok/s |
| --- | --- | --- |
| A B B A | 7,197 / 6,715 (57 C), 4,670 / 5,884 (outlier) | 7,598 / 6,954, 7,394 / 6,785 (73-76 C) |
| A B B A B A A B | 7,361 / 7,337 (53 C), 6,968 / 6,485, 7,050 / 6,653, 6,839 / 6,595 | 6,575 / 7,033, 7,203 / 6,950, 7,293 / 6,720, 6,783 / 6,815 |
| B A A B | 7,165 / 6,782, 6,586 / 6,936 | 7,649 / 7,566 (56 C), 7,610 / 7,254 |

Runs at the same temperature (64-67 C): 32K H4 6,485-6,936, k4x2 6,720-7,254, about +4-5 %; 4K from no gain to
+10 %. The first run of a series is cooler and faster whichever form it is.

Gate (`NIBBLER_SCORE_FORM=prompt`, serving set without kv8, against F, cumulative bounds):

| | forced KLD < 2048 (95 %) | p99 | top-1 decided | forced dNLL (95 %) | free dNLL output (95 %) | safe steps lost |
| --- | --- | --- | --- | --- | --- | --- |
| S (k4x2 off) | 0.0185 (0.0221: over 0.02) | 0.182 | 0.99721 | -0.0230 (-0.0191) | -0.0064 (+0.0045) | 0.43 % |
| k4x2 | 0.0115 (0.0144) | 0.104 | 0.99842 | -0.0127 (-0.0093) | -0.0104 (-0.0010) | 0.36 % |
| k4x2 + prompt_r16 + prompt_gdnc | 0.0108 (0.0131) | 0.099 | 0.99821 | -0.0111 (-0.0078) | -0.0018 (+0.0065) | 0.41 % |

k4x2 moves the K8 prompt form towards F (KLD -38 %, dNLL nearer 0), as the M-A measurement predicted.

## Router in 8 bits (`router8`, docs/LEVERS.md 8, 2026-12-21, branch pr-lv8): dropped

The router (256 x 2048 BF16) and the gate vector are read in every layer: 40 x 1 MiB per pass, inside `start_kernel`.
Tried: both as one K8 matrix of 272 rows (router rows, the gate vector as row 256, 15 zero rows; `prod8_quantize`,
one f32 scale per row, made at load over the router's own bytes), K-plan 8 as the BF16 router. Decode ran the router
CTAs of `start_kernel` on `k8core::run` (2 steps per load, the row scale in the store), prompt chunks on the int8
tiles (`TileCfg<kInt8, 8>`); a stage-2 group `router8` (not served), `NIBBLER_ROUTER8=1`, server `--router8`. Exact
where it should be: integer weights times 2^-6 gave the BF16 router's bits (moe() 1,024 rows, moe_prompt 300 rows),
moe() rows equal the row alone (n = 1..32), moe_prompt (f32, x16, n_live in a PDL graph) equals moe() per row, with
the K8 and the BF16 shared expert: 0 values differ. The code was not kept.

Why it is not kept:

- **The weights do not suit one scale per row.** amax / rms of a router row: median 4.6-8.6, up to 44 (layer 39).
  Relative weight error of int8 with a row scale: 3.4 % (layer 0), 1.2 % (10), 1.3 % (20), 1.9 % (30), 3.8 % (39);
  int8 with a scale per 32 would be 0.6-0.8 %, E4M3 with a power-of-two scale per 32 (the Mistral fork's plan) 2.7 %
  in every layer, no better than the row form. Router logits on random rows (layer 0): 3.4 % rel. rms error.
- **Routing flips are not rare.** gate_run on G (34,860 positions), router8 in one layer only
  (`NIBBLER_GATE_LAYERS`, all earlier layers identical, so these are flips on the same real hidden states): another
  expert set at 16.1 % of the positions in layer 0, 11.1 % in layer 20, 15.8 % in layer 39 (1.4-2.0 % of the 8
  choices: mostly one expert at the edge); another rank order at 38-46 %.
- **It fails the gate on top of the serving set** (S = gdn, hc, head, attn_q, attn_k, attn_o, shared, moe_y,
  dense_a8, moe_a8, dense_w4, kv8; against S, forced with S's experts; S forced with its own experts gives 0 exactly):
  forced KLD < 2048 0.0088 (95 % 0.0101; bound 0.005), p99 0.105 (0.05), top-1 decided 0.99895 (0.999), dNLL -0.0072
  (-0.0047); free output dNLL +0.0012 (95 % +0.0115; bound 0.01), safe steps lost 0.38 %. Alone against stage 1 it
  passes, narrowly free: forced KLD 0.0011 (0.0013), p99 0.015, free output dNLL +0.0031 (+0.00995), safe steps lost
  0.48 % (bound 0.5 %).
- tools/kld (against the BF16 original, RadixArk checkpoint, serving set + kv8 with and without it): wiki mean KLD
  0.06279 -> 0.06284, same top token 90.19 -> 89.89 %; code 0.02728 -> 0.02723, 95.91 -> 95.77 %: no change beyond
  the noise (+-0.0013). The flips are noise around a model already 0.03-0.06 from BF16, but the gate holds S's own
  bar.
- **The gain is small.** `nibbler-run --profile 300` (one decode pass, W = 1, served checkpoint, A B B A B A A B):
  MoE family 3.208 / 3.181 / 3.498 / 3.521 ms (A) against 3.108 / 3.119 / 3.130 / 3.446 (B), per pair -0.06 to -0.10
  ms (-0.37 in one hot pair), as the byte model says (797.3 -> 777.5 MB, -0.071 ms at 280 GB/s); full pass -0.03 to
  -0.17 ms of 10.1-11.0. On a 17 ms round that is about 0.5 %. `moe8_tests` (40 calls, K8 shared expert, A B A B):
  us per layer N = 1 67.84 -> 67.94, 2 114.31 -> 112.65, 4 194.41 -> 191.68, 8 331.04 -> 329.95, 32 820.47 ->
  818.95; at one row the router CTAs are not the start kernel's critical path. End to end the gain is below the
  noise: `batch_probe same 1 8` A B B A 218.5 / 216.0 / 225.4 / 222.6 tok/s at 1, 590 / 527 / 588 / 652 at 8;
  `batch_probe rounds` legs of the same form differed by 5-10 %.

The only form left that could pass the gate is int8 with a power-of-two scale per 32 values (a quarter of the row
form's error; decode q 2^e is exact in bf16), a new weight format for k8_core and the int8 tiles, for the same 0.5 %.
Not worth it.

### 128-column jobs (lever 25, 2026-12-21, branch pr-lv25): dropped; the epilogue reads moved before the K loop

docs/research/basalt-0.8-experts.md change 3, "not tried yet" above. Built and measured, then removed (the patch is
not kept; the description below is enough to redo it):

- Form: `expert_kernel` kK4 with 2 column warps: 8 warps per CTA, warp w the rows of warp w % 4 (32 rows) and the
  column half w / 4 (64 columns), a job 128 weight rows x 128 columns on a plan of 128-column tiles (`p_plan_kernel`
  with bn = 128). A tile's n8 tiles split evenly between the halves (a tail tile of 64 columns or fewer keeps both
  halves busy), each warp's epilogue stores only its own columns. Same mma order per output: the bits of 64-column
  jobs (checked with a test mode not kept, `promptk4w`: y and the block output bit for bit equal at 1, 2, 7, 16, 33,
  100, 257, 1,000 and 4,096 rows, layers 0 and 20, h and y set to NaN before each call). 210-211 registers, no stack;
  one CTA per SM (two of 256 threads would need 128 registers or fewer), 4 or 6 stages (6: 88 KB of shared memory).
- Why it does not pay: a weight stage serves twice the columns, so the bytes from L2 per step and column fall by a
  quarter, but the SM now runs one CTA of 8 warps instead of two of 4. Every CTA barrier (every 2 K steps), a down
  job's wait for its h and each epilogue stall all 8 warps, where the second CTA used to keep the tensor pipe busy.
  Six stages instead of four changed nothing measurable.
- Kernel (`kern_moe_tests speedk4`, layer 0, y f16, H4 / k4x2 64 / k4x2 128 in A B C C B A twice per run, best of
  each; 6 runs on a GPU shared with other agents' jobs): routed stage 128 vs 64 +4.7 to +10.0 % at 4,096 rows, +7.2 to
  +10.3 % at 8,192, +3.7 to +13.6 % at 16,384; block +1.0 to +6.8 % (one outlier +21.8 %).
- Engine (`forward_tests prompt speed 8192 32768`, serving set + kv8, NVIDIA checkpoint, median of 3, one process per
  leg, A B C C B A with A = 64 with the epilogue prefetch below, B = 128 with it, C = 64 as before): 8K 6,570 / 5,044 /
  6,253, 6,890 / 6,640 / 6,961 tok/s; 32K 6,212 / 5,342 / 5,860, 6,139 / 5,743 / 6,381. 128 against C: 8K -11 %,
  32K -8 %.

Kept from it (exact, same bits): the kK4 epilogue's global reads are issued before the K loop instead of after it. The
job's tile comes from the Prep slot (thread 0 of `prepare` copies it there with the job; all forms), and in form kK4
the epilogue's scale (weight_scale_2 times sx or sh) and a down job's 16 pair indices per lane are loaded into
registers at the job's start, so their latency hides behind the K loop (202-204 -> 246-248 registers, still 2 CTAs per
SM, no stack). Measured the same day: `kern_moe_tests speedk4` with the old epilogue as the third form, interleaved in
one process, two runs: routed stage old vs new +4.0, +1.4, +3.6, +5.7, -1.3 % (and +16.5 % once, a clock step), block
+0.4 to +4.2 % and -1.9 % once. Engine reads could not resolve it on the shared GPU that day: A against C in the A B C
C B A above 8K +3.0 %, 32K +4.9 %; a second A B B A (old, new, new, old) 8K 6,878 / 5,997 / 4,764 / 7,079 tok/s, 32K
5,855 / 5,918 / 6,161 / 6,779 (new -23 % / -4 %, legs swinging by 30 %). The kernel is about 21 of 140 us per token of
a K8 read (the nsys numbers above), so the kernel numbers predict +0.2-0.8 %. Bits: 64-column jobs with and without
the early reads equal bit for bit (the same promptk4w check, 18 row counts in layers 0 and 20).
Tests with it (serving set + kv8): `kern_moe_tests promptk4` (rel. rms 2.08e-4 / 2.07e-4 as before), `check`,
`prompt16`, `prompta8q` pass; `forward_tests prompt identity short` 51/51; `cache k8` (NIBBLER_PROMPT_K8_MIN=0) 58/59,
the same output as master e333c4e, which fails the same check (fork case, branch 1: the cached read resumes 273
tokens where the check expects a read from nothing; not this change).

### Producer/consumer schedule (lever 24, 2026-12-21, branch pr-lv24): dropped after the lab

The kK4 routed experts as a warp-specialised kernel was built in `lab/moetma` (docs/research/basalt-0.8-experts.md
change 2). Producer warps fill a ring of shared-memory stages, by cp.async or bulk copies, with completion on mbarriers.
Consumer warps only compute and release a stage with one mbarrier arrive: no CTA barrier anywhere. It ran at the real
shapes on random layer-sized experts with forced routing, against this kernel in the same process. Nothing in the
library was changed.

- **Bits.** Every form is exact: x rows, h and y byte for byte equal to `moe_prompt`'s in all 21 checks (7 forms, 3
  routings). The library's epilogues and K chain carry over unchanged.
- **Speed.** Every form is slower.
  - Routed stage at 8,192 rows, A B .. B A twice, best: library 4,385 / 4,350 / 4,661 us (uniform / speedk4-like / skewed
    routing).
  - Best contenders: 128 x 64 tiles with 4 consumer + 2 producer warps, 2 CTAs per SM, +18 to +23 %; 128 x 128 with
    8 + 4 warps, 1 CTA, +17 to +26 %.
  - Worst: one producer warp +31 to +39 %.
- **Why.** With the copies switched off, the consumers' gate+up still takes 2.46-2.59 ms: 50 % of the tensor peak,
  13.6 M mma per ms. This kernel already averages 12.5 M per ms over gate+up and down with every barrier, h wait and
  y store. So the barriers and copy work this schedule removes from the computing warps are worth at most about 9 %
  of the rate. That bound is about 1 us per token of a K8 read, for a rewrite plus a fused down: as separate kernels,
  down alone costs 2.1-2.5 ms, mostly its 268 MB of y stores, which this kernel hides under gate+up compute.
- **Copies.** One producer warp cannot issue the copies (copy-only gate+up 2.8 ms; 2-4 warps 2.1-2.4 ms).
  - Bulk copies of the weights per m16 tile were slower than cp.async (6.9 against 6.4 ms), and an evict-first hint on
    the weights slower still (7.0 ms).
  - L2 to SM with 48 SMs is 1.82-1.88 TB/s (lab/l2req, same day). It was never the limit.
- **Stage size.** Two-term activations make a K = 256 stage of 128 x 128 tiles 54 KB, so the lever's K = 256 stages do
  not fit twice in 99 KB.
- **Registers.** Nine or more warps per CTA cap a thread at 168 registers. So 256-row tiles with 64 x 64 warp tiles
  spill.
- **mma order.** Issuing every term-0 mma of a step before the term-1 mma (same order per output) is already what ptxas
  does here: the variant changed 8 of 5,096 SASS lines of this kernel (248 registers either way). Not kept.

Table, diagnosis and the forms tried: lab/moetma/README.md.

## Scale codes (sc5, docs/LEVERS.md 66, 2026-12-22, branch pr-l66)

The routed experts' E4M3 block scales are 2,013 MB of the 18.1 GB of expert bytes, and a decode round reads them with
every expert it touches. At load the engine re-codes them in place as sc5 codes (src/kern/prod README "Scale codes
(sc5)"): a base byte per row and tile, 5-bit offsets, and the K3 bytes of the few tiles whose rows span more than 31
codes in a side table behind the codes. `Core::Impl::sc5_layer` runs after `relayout_experts`. It encodes into the KV
pool (scratch), copies codes and side table back over the E4M3 bytes (one copy), and decodes every word against the
loaded bytes with the kernels' device functions. A layer that does not decode exactly keeps its E4M3 scales. Start log
with the NVIDIA checkpoint: `expert scales: sc5 codes in 40 of 40 layers, 2013.3 MB -> 1336.5 MB (3.34 % of the
gate+up tiles and 0.30 % of the down tiles kept as E4M3 beside them; the same bits, 3.73 % fewer routed expert bytes
per read; 677 MB of the scale region unused)`. The start's re-layout step (the expert permutation and the codes) took 0.37 s. The 677 MB stay in the region:
the loader plans it before the codes exist. Handing them back to the share would need the plan to know the coded
size first. Always on: the server's `--no-sc5` (`CoreOptions::expert_sc5`) was removed 2026-12-23; the E4M3 path
stays for a layer that does not decode exactly, a KV pool too small for the encoder's scratch, and the tests.

Every form reads the codes, and each has a test that equals its K3 form bit for bit (`kern_moe_tests sc5`, RadixArk
layers 0 and 20; layer 0 is the worst case, 9.07 % of its gate+up tiles escape):
- `moe()`: A16, A16 y16, H4 at n = 1..32 (E2 and E1 too until they were removed, 2026-12-22).
- `moe_prompt`: the same and k4x2 at 1,000 and 300 rows, and at 4,096 rows in `sc5prompt`.
- The encoder: GPU bytes equal `sc5::encode_host`'s, and every tile decodes on the host.

How each kernel reads them:
- **Decode, `dec_kernel` (served, H4).** The header loads once per tile with group 0, the nibbles every group and
  the plane word every other group, two groups ahead. A group's words are expanded at the end of the group before it,
  so the expansion is off the path from its loads to its mma. An escaped tile is warp-uniform: it waits once at group
  0, reloads groups 1 and 2 raw, and loads raw from then on.
- **Decode, `prodcore::run` (A16).** The coded words, header included, load with their unit's weights and expand
  when they arrive. On an escaped tile the word and the tile's next unit reload raw.
- **Prompt tiles (`a8::expert_kernel`, `tile_core`).** A ring slot entry gets nibbles, plane word and header word
  (3 copies instead of one 16-byte copy). At a group's first step each copying thread expands its own entries in place,
  before the barrier that publishes the slot.

Speed. `kern_moe_tests sc5speed`, `sc5speed20`, `sc5wide`, `sc5prompt(20)`, RadixArk layers 0 / 20 (the codes save 3.29 /
3.94 % of their expert bytes). Each line is K3, codes, codes, K3 in one process, best of each, on a GPU shared with
other agents' jobs. Decode is the layer time with router and shared expert, so the routed part's gain is larger than the
column:

| decode (moe(), layer time) | 1 row | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| H4 (served), L0, two runs | -1.1 / -1.4 % | -0.6 / -1.5 | -0.7 / -0.6 | -1.0 / 0.0 | -1.6 / -1.6 | -0.4 / -0.3 |
| H4 (served), L20, two runs | -2.0 / -1.9 | -1.3 / -1.0 | -1.1 / -0.8 | -1.7 / -1.8 | -2.1 / -2.2 | +0.6 / -1.2 |
| A16, L0 | -2.8 | -1.8 | -2.5 | -2.7 | -1.6 | -1.0 |
| A16, L20 | -2.4 | -3.6 | -2.6 | -3.5 | -2.7 | -2.3 |

| moe_prompt routed stage | H4 (served) | k4x2 (K8 chunks) | A16 y16 |
|---|---|---|---|
| 64 rows (wide rounds), L0 / L20 | -1.9 / -1.7 % | -1.9 / -2.7 | -2.0 / -2.4 |
| 128 rows, L0 / L20 | -1.0 / -1.2 | -2.0 / -1.8 | -2.5 / -2.3 |
| 4,096 rows, L0 / L20, three runs | +0.7 / -1.6, +3.5 / +2.3, +3.8 / (noise) | +1.1 / +0.7, +1.7 / +1.4, +3.4 / -0.5 | (noise) |

What the numbers say:
- **Decode.** At one row the routed experts are about two thirds of the layer time, so the A16 form gets the bytes'
  share or a little more (-2.4 to -2.8 %). The served H4 form gets
  about half of it, -0.3 to -2.2 %, and at 32 rows it is close to even.
- **Long prompt chunks** are bound by the tensor pipe, not by bytes. There the three copies and the expansion cost
  +1 to +3 % of the routed stage, which is about 15 % of a K8 read, so about 0.2-0.5 % of a long read.
- **Rounds.** The MoE layers are about 6.4 ms of a 22 ms one-slot round (40 layers at 5-6 rows; `batch_probe`: 22.2
  ms per round). So the decode gain is about 0.3-0.4 % per round, below the lever's estimate of 1-1.6 %, which counted the bytes alone.

Tried and dropped:
- **Expanding in `dec_kernel` when the words arrive**, with the header and plane loaded every group. H4 changed by
  -1.4 to +0.5 % at 1-16 rows and lost +0.1 to +2.8 % at 32.
- **Expanding at the end of the group before, but still loading the header and plane every group.** 1-16 rows -0.9 to
  -2.2 %, 32 rows +1.5 / +2.7 %. The gate+up kernel for 32 rows went from 133 to 168 registers, the same 3 CTAs per
  SM.
- **Coded tiles padded to 128-byte lines** (1,408 / 384 bytes). No gain at any row count (H4 +2.3 to -1.3 %), and the
  saving falls from 3.3 to 2.5 % of the expert bytes.

Not tried:
- Copying the prompt tiles' codes with 16-byte copies into a staging area, which would need fewer copies than K3.
- The header words in the job's Prep slot instead of the ring.
