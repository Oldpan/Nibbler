# src/kern/qsa - full-attention block with the QSA indexer (spec 03, design A3, A11, A17, A19 stage 1)

Everything of one of the 10 full-attention layers between its input products (`q_proj`, `k_proj`, `v_proj`,
`index_qk_proj`, done by the prod family, f32) and `o_proj` (prod again): it writes u = attention x sigmoid(gate),
[rows][4096] f32. Library `fp4_kern_qsa`, header `qsa.h`, tests `tests/kern/qsa` (target `kern_qsa_tests`).

## Kernels

| Call | Grid | Does |
| --- | --- | --- |
| `prep` | rows_cap x 736 (23 warps) | q, k RMSNorm (gain 1+w, eps 1e-6) + rotation; K (rotated) and V cells as BF16 at the row's position; index queries (only rows that select); raw index key -> `rwin`; group key (mean of 4 raw keys, norm, rotation at the group's first position, f32) when the row closes a group, members from TAIL or earlier window rows of its slot; zeroes `hist` |
| `score` | 192 x 128, template R in {1,2,4,8} | per slot, rows in batches: score[g] = sum_h ReLU(iq_h . KG[g]) unscaled for every complete group; counts the top byte of each row's scores into `hist` |
| `bound` | (tile rows / 64, 96 / that) x 256 (2 CTAs per SM) | prompt tiles: per (row, group) a lower bound lb of the score from one f16 tensor-core product (proof in qsa.cu), f16 in the tile scratch; counts lb's top byte into `hist`; the row's norms (A1, A2) and the tile's largest key norms (M1, M2) into `hist` words 252-255. `bound2_kernel` (2026-12-17: one error term per row and group, section "One error term per pair") takes the keys from `kg16` (one launch per chunk, before the tiles: the slot's group keys converted to f16 with their norms into `Layer::kg16`, which prompt() requires) by cp.async into a 3-stage mbarrier ring (section "Keys once per chunk"). The per-head `bound_kernel` and the bound forms without `kg16` were removed 2026-12-22 |
| `pick` | selecting rows x 1024 | prompt tiles: L = the budget-th largest lb (2 radix rounds, round 1 from `hist`), candidates = groups whose upper bound U(lb) = next f16 above lb x (1 + 2^-19) + W reaches L (W from A1, A2, M1, M2); those with lb > U(L) are selected whatever their scores (sure), the others' (uncertain) exact scores (8 lanes per group, the bits of `score`) and their ranks among themselves pick the rest: the selection of `select`. Over 4,096 candidates: every group exactly, then `select`'s steps. Rows past 8,192 groups (32K positions) read their bounds once (`gather_wave`, section "Deep rows") |
| `pick_part` | partitions x rows x 256 | decode launches of up to 4 rows, before `pick`: the one-pass gather's pass over partitions of each row past 256K positions, S's members per partition into the scratch's upper half; pick concatenates them (section "Partitioned pass in decode windows") |
| `select` | selecting rows x 1024 | exact radix top-k (4 byte rounds, round 1 from `hist`), ties to the lower group, output ascending in `sel`. Round 1's candidates (the scores in the threshold's top-byte bin, at most 8,192) go to shared memory and rounds 2-4 count only them; more candidates: per-warp histograms over all scores as before |
| `attend` | (rows_cap, 2 kv heads, 33 chunks) x 128, 32 KB | per chunk of 64 cells: scores x 0.0625, chunk maximum, sum, partial output (tensor cores). Dense rows of a slot in groups of 4 share one load of the cells (a warp per row); a lone row or a row that selects uses all 4 warps (split layout). One buffer holds K, then V (2 CTAs per SM) |
| `merge` | (rows_cap, 16 heads) x 256 | the chunks by the merge recurrence in ascending order, / l, x sigmoid(gate) -> `out` |
| `prompt` | prep; kg16; per tile: bound, pick; `prompt_dense` (rows/8, 2) x 256; `prompt_sel` (rows, 2) x 128 (kv8: `prompt_sel8`, same grid, section "kv8") | a prompt chunk (A16) of up to 4,096 rows of one slot: the rows' u, the same bits as one row at a time. Dense rows: 8 rows per CTA share the chunk loads, merge in registers. Selecting rows: one CTA per (row, kv head), chunks in order, merge in registers, 32 KB buffer of two 16 KB halves (K dims 0-127, K dims 128-255, V cells 0-31, V cells 32-63 stream through them) |
| `commit` | (max_slots, 10 layers) x 128 | after accept: TAIL <- raw keys of positions 4 floor(n'/4)..n'-1 from `rwin`; keep = 0 is a no-op |
| `bound16` | 96 x 256 (2 CTAs per SM) | Key16 only (`Layer::ikey16`, section "Key16"): per selecting window row and group bound2's lower bound lb from the f16 copy of the group keys, f16 at the row's scratch, counted into `hist`; A1, A2, M1, M2 into `hist` words 252-255. Then `pick` (the prompt tiles' kernel) selects |

`forward` = prep, score, select, attend, merge (windows, up to 32 rows); with `Layer::ikey16` prep, bound16, pick, attend,
merge (the same bits). `prompt` = the chunk form (below). A row's cells: all 0..T-1 while T/4 <= budget (short contexts, up to
2,051 cells), else its 512 selected groups plus the open group's T mod 4 cells (up to 2,051).

## Attention arithmetic (A3, F4: the same in every kernel and layout)

Per chunk z of 64 cells and head (tensor cores, mma m16n8k16 BF16 with f32 accumulation): S^T = K q with the cells as
M and the 8 heads of a kv head as N; q split hi = bf16(q), lo = bf16(q - hi), two accumulator chains over the 16
k-steps, s = 0.0625 (hi + lo). m_z = max over the chunk's valid cells; e = expf(s - m_z) (0 for cells past the row);
l_z = per 16-cell tile e[g] + e[g+8], xor butterfly over g (4, 8, 16), tiles added in ascending order; o_z = V^T P
with V^T by ldmatrix.trans, P split hi/lo, one chain over k-steps ascending, hi then lo. Merge, z ascending:
M' = max(M, m_z), a = expf(M - M'), b = expf(m_z - M'), l = fma(l_z, b, l a), o = fma(o_z, b, o a); u = o / l x
sigmoid(gate). Each mma output depends only on its own row and column (lab/mma), so how many rows share a load, the
layout (warp per row or split) and the prompt tiling change no bit (tested).

## Exactness (design section 3)

`--fmad=false`, every multiply-add an explicit `__fmaf_rn`, fixed reduction trees (per-lane ascending chains, xor
butterfly 16..1). Rotation angles: f32 (float)p x inv_freq (inv_freq = correctly rounded 1e7^(-i/32), table), cos/sin
in double rounded to f32. The chunk plan depends only on the row's own T. The batch template R of `score` and the
window layout do not change bits (tested: window rows, cells, group keys and TAILs bit-identical to single rows).
Chunk 64 instead of A3's 512: measured, gives 33 CTAs per (row, kv head) for parallelism at N = 1.

Prompt tiles score in two passes (`bound`, `pick`, 2026-12-09). The selection needs the exact score s only of the
groups that can make the cut: `bound` gives every group a rigorous lower bound lb <= s (q and the group key rounded
to f16, one mma; the error |D - d| <= a' B1 + a B2 from the norms of q, k and of their f16 rounding errors, PTX's
accumulation guarantee and the f32 chain's 9 roundings, all evaluated rounded up; the proof is the two-pass comment
above `bound2_kernel`), and with the row's width W an upper bound U(lb) >= s. At least budget groups have s >= lb >= L, so
every selected group, and every group that ties with the last one, has U >= s >= L: the exact top budget of the
candidates, ties to the lower group, is the selection of `select` over all scores. Most candidates need no exact
score: one with lb > H = U(L) is selected whatever the scores (every group that ranks before it has U >= its s >= lb
> U(L), so its lb > L, and fewer than budget groups have lb > L). These sure ones (fewer than budget) are selected,
the rest of the selection is the top of the other candidates by s (ties to the lower group), found by ranking them
among themselves. Their exact scores use `score`'s chains and butterfly tree (8 lanes per group: levels 1-2 in a
lane, 3-5 the xor steps 4, 2, 1), so every score that is computed has the same bits. Real text (`tprompt`): 540-570
candidates per row, 58 (8K), 66 (16K), 77 (32K) and 110 (128K) of them scored exactly. Tested: lb <= s <= U for every
group of sampled rows, U < L for every non-candidate, every sure candidate with lb > U(L) and selected, the uncertain
candidates' scores bit-equal to the twin, the selections equal to single rows' (`forward`), with near-ties, exact
ties, keys in f16's subnormal range, on f16 rounding midpoints and beyond f16, and rows with more than 4,096
candidates.

## Layout and contracts

- Page (A17): 256 positions x 10 layers; per layer K [2][256][256] BF16 | V same | KG [64 groups][128] f32 =
  557,056 B; page 5,570,560 B (21,760 B per token). Page of position t: `pages[state * ld_pages + t / 256]`.
- kv8 page (`Layer::kv8`, stage-2 group kv8, A19 stage 2; section "kv8" below): per layer K8 [2][256][256] u8 | V8
  same | KE [2][256][4] i8 | VE same | KG as above = 299,008 B; page 2,990,080 B (11,680 B per token).
- TAIL per slot: [10][4][128] f32 (`kTailFloats`), entry q mod 4; written only by `commit`.
- `Slot` table (device or mapped): row0, nrows, pos0, state written by the host before the graph launch and read
  before `griddepcontrol.wait`; `keep` may come from accept in the same graph. max_slots <= 32.
- Pages must be mapped for every window position before the launch. Strides multiples of 4 floats.
- Scratch (`scratch_*`): qn, iq may be shared by all layers; `rwin` one per layer and alive until `commit`; `hist`
  [rows][256]; `part_o` 2.2 MB per row; `ld_scores` >= groups of the longest row.
- KV-only prep (`qn == nullptr`, `iq == nullptr`) appends prompt rows without output (tests fill histories this way
  in 4,094-row windows).

## kv8: int8 K and V (A19 stage 2, 2026-12-09)

Format (qsa.h). Every K and V value of a cell is an int8 code c in -127..127 times 2^e, one e (int8, -100..122) per 64
values of the cell (4 per cell and kv head): e is the smallest exponent with amax <= 127 2^e over the 64 values,
c = rint(x 2^-e) (exact scaling, RN even). Codes are stored biased (c + 128). Why this form:
- c 2^e has at most 8 significant bits, so it is exactly a bf16: the kernels decode a cell to bf16 in shared memory
  and run the unchanged arithmetic (A3, the mma chains above) on it. Every path reads the same stored bytes, written
  once by prep (window, prompt and leaf alike), so window, chunk and decode stay bit-identical (A1).
- For the same reason `Layer::kvq = 64` (prep rounds K, V to these values and stores them as BF16 cells; the
  engine's NIBBLER_KV8_EMU) gives the same logits as kv8 bit for bit: the gate measured the format through it.
- int8 rather than E4M3: a dot product's error is dominated by the largest values, where int8 keeps 7-8 bits and
  E4M3 only 4. A power-of-two scale (not an f32 scale applied after the sum) keeps the decode exact; it costs up to
  one bit of the code range. 64 values per scale (Basalt's granularity; S12: KLD +0.0016) for K's per-dimension
  magnitudes (norm gain and rotation) and V's outlier channels; 1 byte per 64 values.
- Decode: f = f32 bits 0x4B000000 | b (= 2^23 + b), x = fma(f, 2^e, -(2^23 + 128) 2^e) (exact), RN to bf16 (exact):
  per 16 values 16 PRMT + 16 FFMA + 8 F2F.
Kernels (`attend<true>`, `prompt_dense<true>`; selecting prompt rows `prompt_sel8`, below): the same shared-memory
layouts and steps as BF16; the cells come through registers (`Stage8`: 16 codes + exponent per item, loaded with
ld.global.cg one step before the buffer they go to is free, decoded into it then; cp.async cannot convert).
prompt_dense loads K and V of a chunk (16 KB of codes each). (The kv8 `prompt_sel<true>` of 2026-12-09 streamed
prompt_sel's four pieces per chunk this way, one in flight; prompt_sel8 replaced it 2026-12-16, and it was removed
2026-12-22.) The score, kg16 and pick kernels read the group keys (f32, unchanged) at
`layer_kg(kv8)`. Leaves: `leaf_kv` holds kv8 cells at c' = 2 r + j (qsa.h); commit copies codes and exponents.

prompt_sel8 (2026-12-16, built in 09588c7 / readgap5; `kern_qsa_tests prompt` 0 bits off; kernel per layer at 32K
11.84 ms against 13.76 old kv8 and 14.10 BF16, docs/research/basalt-0.8-plan.md): since then kv8 rows that
select run `prompt_sel8_kernel` instead of `prompt_sel<true>` (selectable with `NIBBLER_SEL8=old` until it was
removed 2026-12-22). Same chunks, same QK and PV chains, same softmax and merge on the same decoded values, so the
same bits as `prompt_sel<true>` gave and as the decode path (`attend`, `merge`) gives. What changed:
- Warp w reads only its own K tile (cells 16 w .. 16 w + 15) and its own V slice (dims 64 w .. 64 w + 63, which is V
  exponent group w). So each warp copies its own four pieces per chunk (K dims 0-127, 128-255, V cells 0-31, 32-63:
  2 KB of codes plus the cells' exponent words) as stored, by cp.async, through a private ring of 3 slots, two pieces
  ahead. It syncs with cp.async.wait_group and __syncwarp. Gone: register staging (`Stage8`), the bf16 copy in shared
  memory, its ldmatrix, the per-item exponent loads. CTA barriers per chunk: 2 (the softmax exchange), was 5.
- Each lane decodes exactly its own mma A fragments, once, from the codes: PRMT to 2^23 + b, the exact FFMA, and a
  PRMT of the two upper halves instead of the bf16 conversion (exact values, so the same bits as RN).
- PV's mma rows are dims 64 w + 8 g + 2 jj and + 1 instead of 16 m + g and + 8. A lane's 8 dims of a cell are then 8
  adjacent bytes: one 64-bit load. An mma output depends only on its own row, column and accumulator (lab/mma), so
  which dims share an mma changes no bit. The epilogue stores each value at its own dim.
- Cells past the row: zero-filled codes with scale 0 decode to +0, the value the other paths give them.
- 31.5 KB of shared memory (26,112 B dynamic), `__launch_bounds__(128, 3)` (at most 168 registers; q stays in
  registers): 3 CTAs, 12 warps per SM instead of 8.
Instructions per (cell, kv head), estimated by hand (not measured): the decode itself stays 2.5 per value (PRMT,
FFMA, half a PRMT), 40 of them per cell, in any exact form of this format I found. So the count only falls from ~107
to about 95-105. The expected gain is from issue efficiency: the old kernel issued ~38 % of the slots at 8 warps per
SM with 5 barriers per chunk and loads that block on use. To check: ncu instructions, issue-slot use and registers
(spills) at `tprompt 32768`, then the engine's 32K read with kv8 on.

### A16: prompt_sel8 at the reference's precision (prompt_a16, 2026-12-16, option off by default)

docs/research/basalt-0.8-attention.md R2, for prompt chunks only. `Layer::a16` (engine: `CoreOptions::prompt_a16`,
`NIBBLER_PROMPT_A16=1`, always on in the server; only in the K8 chunk graphs, as prompt_gdnc, and only with kv8) runs
`prompt_sel8_kernel<true>`: the same pieces, ring, chunks, tiles and merge order, but
- q rounded once to bf16 (`load_qfrag16`, 32 registers instead of 64) and P once to bf16: one mma per k-step for QK
  and for PV instead of the hi + lo pair;
- the softmax in the log2 domain: the score scale is 1/16 x log2(e) (one f32 constant), the chunk exponents and the
  merge factors are `ex2.approx.ftz` (MUFU) instead of the accurate `expf`; l sums the f32 exponentials as before.
Decode (`attend`, `merge`), the windows, `prompt_dense` (rows that do not select) and `prompt_sel` (BF16 pages)
are unchanged, so with the option on a selecting prompt row is not the bits of the same row decoded; off, nothing
changes (`kern_qsa_tests prompt` 0 bits off, kv8 and BF16). `prompt_sel()` launches this last kernel alone (timing).
R4 (folding the 0-3 open-group cells into chunk 31) was not done: a fifth tile needs those cells' K and V beside the
ring, about 1.6 KB more shared memory per CTA, which drops the kernel from 3 to 2 CTAs per SM (31.75 KB + 1 KB
reserved each today), or a rework of the piece ring; the estimate was ~3 % of the kernel.

Measured (Surface N1X, other agents' GPU jobs between runs, so warm):
- `kern_qsa_tests tsel` (NIBBLER_STAGE2=kv8; one 4,096-row chunk ending at ctx, the kernel alone for 10 layers,
  launches A B B A in one process, 12 rounds): 32K exact 11,287 us per layer median (best 9,612), A16 9,518 (best
  7,937), A16/exact per round 0.843 (0.745 .. 0.879); 128K 13,932 (12,806) -> 13,243 (12,163), 0.948 (0.861 ..
  0.995). Registers 166 (exact form 168), no spills.
- `kern_qsa_tests prompt16` (kv8; seven of the prompt cases with a16): selecting rows' u within 7.5e-4 .. 3.9e-3 of
  float64 (relative to the row's largest |u|; bound 2^-7, the exact form's bound is 1e-4), and the same distance from
  the exact form's u; everything else (q, K, V, scores, selection, dense rows' u, cells, group keys, TAIL) bit-equal
  to the single rows. PASS, 28 checks.
- A lab variant K16 (QK on the codes as f16 integers: PRMT under 0x64, one HSUB2 of 1152, q in f16, 2^e applied per
  64-dim group to the f32 partial sums; 1 instead of 2.5 instructions per K value) measured 0.814 of exact against
  A16's 0.849 at 32K and 0.940 against 0.940 at 128K (`tsel`, same process): ~4 % of the kernel at 32K, ~0.3 % of a
  read, below what a read can show, so not kept.
- Gate, prompt form (`NIBBLER_SCORE_FORM=prompt`, R16 + GDNC, stage S + dense_a8, moe_a8, dense_w4, kv8; against F,
  cumulative bounds), A16 off -> on: forced KLD < 2048 0.01680 (0.01940) both (A16 changes only rows that select,
  past position 2,051, so these positions are bit-identical), mean KLD all positions 0.0244 -> 0.0236, top-1 decided
  0.99716 -> 0.99779, dNLL -0.0201 (-0.0163) -> -0.0226 (-0.0190); free: dNLL output -0.0033 (+0.0083) -> -0.0035
  (+0.0079), safe steps lost 0.55 % both, mean KLD 0.160 -> 0.166 (no bound; routing chaos). Both PASS.
- Reads (`forward_tests prompt speed`, NIBBLER_STAGE2 = S + dense_a8, moe_a8, dense_w4, kv8, R16 + GDNC, the test's
  8K chunks: it has no switch for 16K; one process per read, interleaved off/on, other agents' GPU jobs between):
  32K off 4,954 / 5,275 / 5,320 / 5,087 / 4,895 ms, on 5,139 / 5,066 / 4,844 / 4,940 / 5,014 (median -1.4 %, mean
  -2.1 %; the kernel saving predicts ~2-3 %); 128K (reps=1) off 21,118 / 19,772 / 23,222, on 21,045 / 21,014 / 20,856:
  no difference visible through that noise (the kernel saving predicts ~1 %).

Speed (2026-12-09, Surface N1X). Decode (`kern_qsa_tests time`, one layer, BF16 -> kv8, attend / whole layer in us):
ctx 2,048 N 1 17.0 -> 6.9 / 25.5 -> 16.3; ctx 10,000 N 1 20.7 -> 15.6 / 37.6 -> 32.7, N 8 67.8 -> 43.9 / 97.1 -> 78.1;
ctx 100,000 N 1 20.5 -> 15.0 / 95.6 -> 91.2, N 8 140.0 -> 87.4 / 237.4 -> 188.4 (ctx <= 100: +0.5-1 us). attend
reads half the bytes and gains where it is bound by them. Prompt: prompt_sel does not gain (`tprompt 32768` 14,011
-> 13,804 us per layer; nsys median per launch 11.04 -> 10.87 ms; prompt_dense 17.0 -> 15.9 us). ncu: L2 read
sectors halve (544M -> 284M), but instructions grow 1.10G -> 1.80G and shared wavefronts 338M -> 527M (the decode
and the st.shared of the decoded cells), at 255 registers and 2 CTAs x 4 warps per SM: the kernel turns from
memory/latency-bound to issue-bound and keeps its time. An L1 prefetch of the next piece (ld.ca) and a larger
carveout did not help (14,158 us); not kept. Whole read (`forward_tests prompt speed`, S vs S + kv8) is the same
within the run-to-run spread (+-5 %); decode at short context (`forward_tests speed`, position 490) +0.1 ms per
round (0.5 %).

### prompt_sel8 v3: what v1 waited on (2026-12-21, docs/LEVERS.md 31, branch pr-lv31)

Where the time went (ncu `--set full` on one A16 launch of `kern_qsa_tests tsel 32768`: 4,096 selecting rows, the
test's synthetic history; ncu clocks 2.28 GHz): v1 6.95 ms, 1.776G warp instructions (103 per cell and kv head),
issue slots 58 % busy at 3 warps per scheduler, L2 hit rate 96 %, 0.94-1.2 TB/s of cell bytes against the 1.85 TB/s
L2 load bound (lab/l2req). Stall cycles per issued instruction: fixed-latency dependencies 0.92, shared-memory
results 0.83, barrier 0.43, global loads 0.43. Per SASS line: 10.5 % of the instructions were MOVs (the decode's
PRMT had both the selector and 0x4B000000 as constants; ptxas put the selector in a register that the PRMT result
overwrote, so one MOV per decoded V value); the largest single stall was threads 0..63 using a selection entry right
after loading it (4.5 % of the samples), which made warps 0 and 1 late at the softmax barrier (7.6 %); a further
~9 % sat in the copy issue, each cell offset read from shared memory just before its cp.async. In the engine
(served set, 8,192-row chunks, CUPTI trace with lab/ktrace) prompt_sel8 takes 13.5-15.6 ms per chunk and layer at
8K-32K: about 15 us per token of a 127 us/token 32K read (12 %), 1.67 us per row and layer for 2.13 MB, 69 % of the
L2 bound.

v3 (`prompt_sel8_kernel`, the same arithmetic, pieces, ring, chunks and merge order as v1):
- the magic word in a register (a runtime value from `L.layer`), so PRMT takes its selector as an immediate;
- every warp loads the selection and page entries of its own 16 cells a whole chunk before it uses them and writes
  their offsets (v1: threads 0..63, used at once);
- a piece's four offsets read before its four copies are issued;
- the chunk's exponent words copied once per CTA (warp w its 16 cells' K and V words, one 4-byte copy per lane, in
  K piece A's group) into `Sel8Shared::ex`, read there by QK (own cells) and PV (after the softmax barrier); the
  ring slots hold codes only.
Registers 158 (A16) / 168 (exact), no spills, 33.5 KB of shared memory, 3 CTAs per SM as before. v1 stayed for A/B
(`NIBBLER_SEL8=v1`, `qsa::set_sel8_form(1)`) until it was removed 2026-12-22; v3's helpers then took the plain names
(`Sel8Shared`, `qk8`, `pv8`, `dec8`, `kSel8Smem`).

Measured:
- ncu, same launch: 5.69 ms (-18 %), 1.532G instructions (-13.8 %), issue slots 63 % busy, barrier 0.22 and global
  load 0.21 cycles per instruction (both halved). What is left is issue: the decode (PRMT + FFMA) is 46 % of the
  instructions.
- `kern_qsa_tests tsel` (then v1 and v3 in both forms, launched A B C D D C B A, 8 rounds; NIBBLER_TSEL_FORMS picked
  the forms), v3 / v1 per round, three runs with other agents' jobs between them: 32K exact 0.837 / 0.837 / 0.859,
  A16 0.852 / 0.853 / 0.872; 128K exact 0.948 / 0.993 / 0.957, A16 1.033 / 1.046 / 1.032. Every selecting row's u
  of all 10 layers bit-equal between v1 and v3 in both forms (40,960 rows per context and form, every run).
- At 128K the test's kernel waits on DRAM: L2 hit rate 66 %, ~257 GB/s from DRAM, the stalls on the pieces (KB the
  largest) and the barrier behind them; v1 and v3 read the same L2 sectors (283.7M / 283.3M). Why A16 v3 is 3 %
  slower there was not found (the exponent words moved to piece VB of the chunk before: no change, 1.037).
- Engine kernel times (ktrace, served set, one 32K read per process): per 8,192-row chunk and layer v1 15.5-15.6 ms,
  v3 13.5-14.0 ms (first chunk 10.0 -> 8.3).
- Reads (`forward_tests prompt speed <n> ab=sel8`: four engine openings in one process, v1 v3 v3 v1; NIBBLER_STAGE2
  = the serving list + kv8, R16, hc2, GDNC, A16; NVIDIA's checkpoint; 8,192-row chunks), before master's lever 26:
  32K (best of 2 per opening) 4,488 / 4,417 / 4,411 / 4,491 ms: 7,299 -> 7,423 tok/s, +1.7 % (137.0 -> 134.7 us per
  token); 128K (1 read per opening) 22,966 / 19,441 / 22,258 / 19,427 ms: mean +1.7 %, best -0.1 %, legs 15 % apart,
  no difference visible. On master with lever 26 (the fused int8 writer in `store_sel8_u`, on; v1 and v3 share it),
  32K after a minute's cooling: 4,207 / 4,124 / 4,173 / 4,325 ms: 7,681 -> 7,898 tok/s, +2.8 % (best +2.0 %); the run
  before it, hot, drifted 14 % from leg to leg (4,512 / 4,694 / 5,126 / 5,156: -1.6 %) and decides nothing.
- Tests on master with lever 26: `kern_qsa_tests prompt` and `prompt16` (kv8), `check` and `prompt` (BF16) PASS, 0
  failed checks; `forward_tests prompt identity` with the serving list + kv8 (RadixArk's checkpoint) 57 passed, 0
  failed.
- Tried and dropped: an L2 prefetch (`prefetch.global.L2`) of chunk z + 2's K and V rows during chunk z: 32K +3-5 %,
  128K +42-48 % slower.
- Not tried: R1 c (a sign-magnitude format for a bf16x2 decode). After v3 the decode is most of the issue, but the
  exact forms of this format cost 2.5 instructions per value and a sign-magnitude form ~2.1 (PRMT for the magnitudes,
  one HFMA2.BF16, PRMT + LOP3 for the signs), so ~7 % of the instructions, with the format changed in prep, commit,
  the leaves, attend, prompt_dense, both prompt_sel8 forms and the test twins. The K16 lab variant (above: 1 instead
  of 2.5 instructions per K value) measured 4 % of the kernel at 32K and 0 at 128K.
- lab/ktrace on the engine: only the first prompt_sel8 node of a chunk graph has timestamps (the others 0), and a
  128K read under the tracer did not end within 150 s (twice).

## Leaves (the draft tree, M9)

A leaf is a slot entry of its own (`Slot{row, 1, pos0 = p + 1, keep 0, state, anchor = 1 + row0, take 0}`, entries
after the window's slots; `Layer::max_slots` counts them): one row at the position of the chain's row 1, whose only
earlier window row is its anchor (window row `anchor - 1`, the chain's row 0).
- prep writes a leaf's K, V cell and (when p + 1 closes a group) its group key into `Layer::leaf_kv`
  (`kLeafKvBytes` per layer: 32 entries of K|V and KG), never into the pages; group-key members before the leaf come
  from the anchor's row and the pool as for a chain row at p + 1.
- score and attend read the leaf's own cell and group key from `leaf_kv` (`cell_offsets` redirects position p + 1),
  every other position from the pool and TAIL as usual. So a leaf's output equals a chain row 1 holding its token.
- commit (`Commit::leaf_kv`, `pool`, `pages`, `ld_pages` new): the window slot's `take` (written by the accept: 1 +
  the window row of the taken leaf) makes TAIL position p + 1 come from that leaf's row and
  copies its K/V cell (and group key) from `leaf_kv` into the page. `take = 0`: as before.
- `Slot` gained `anchor` and `take` (zero for every non-tree use).

## Three-axis positions and the slot delta (2026-12-11, branch pr-vision; spec 16, design vision W1)

Only `prep` computes rotary angles, so it is the only kernel that changed. A row's cell (KV cell, page, group, TAIL
entry, the dense/selecting border) stays `pos0 + i`; its rotary position is new:
- `Slot::delta` (was `pad[0]`; the Slot stays 32 bytes): own position `cell + delta`, group key at
  `(cell & ~3) + delta` (a group starts at a cell; `(cell + delta) & ~3` would be wrong, and the test checks that the
  kernel does not do it). Leaves carry their slot's delta in their own entry. 0 for text.
- `Layer::pos3` / `pos3_on` (both nullptr in window graphs): `pos3` [rows][8] int32 per window row: own (t, h, w),
  the group's first cell's (t, h, w), 2 spare; `pos3_on` one device word. With the word nonzero every row of the
  launch takes its triples from the table and `delta` is ignored. Frequency i (lane i) takes axis i mod 3 (0 t,
  1 h, 2 w; mrope_section [11, 11, 10] interleaved), then the one-axis arithmetic (`rope_lane3` -> `rope_lane`), so
  t = h = w = p is position p bit for bit.
- Both are read before `griddepcontrol.wait`, like the slot table: written before the graph launch.

Tests (`kern_qsa_tests rope3`, part of `all`; BF16 and kv8): prep with the table on against a host twin of prep's
arithmetic (rope per axis, norm, rotation, group-key mean; float32 products as one rounding of the exact double
product), bit for bit: an image layout by the closed form of spec 16 3.3 (spans of 4 x 16 and 8 x 5 rows, groups
that straddle image borders; 102 of 256 rows and 26 of 64 group starts with distinct axes) and random triples up to
140,000 (128 rows from cell 5,002): q, K, iq and group keys 0 values differ. Two slots with deltas -47 and -5 in one
window (`forward`): 0 differ from the twin at `cell + delta` / group `(cell & ~3) + delta`, none equal to the twin at
`(cell + delta) & ~3`; the same window with the table holding those positions (slot deltas junk) gives every output
(qn, iq, u, rwin, sel, cells, group keys) bit for bit. A fixed window (ctx 2,060, 8 rows) and prompt chunk
(1,901..2,200, tiles of 100), with a junk table and flag 0 and with the table on at t = h = w = cell: 0 of 24.4 MB
differ from the run without a table; delta -47 by slot equals delta -47 by table. Against the build before the change
(`dump <file>` there, `cmpdump <file>` here; BF16 and kv8): no table, junk table with flag 0, t = h = w = cell: 0
bytes differ.

Speed (`tprep`: prep alone, graph of 10 layers at position 10,000, us per layer, median of 45 launches; A B B A twice
against the build before): 1 row 2.96 before / 2.87 now; 8 rows 3.32 / 3.21; 4,096 rows 718-757 before, 717-732 now
without a table and 715-734 with the table set and flag 0 (the chunk graphs' text path), one outlier run of 816 / 819
each. Equal within the run-to-run spread.

## Prompt chunks (`prompt(L, rows_cap, tile_rows, s)`, new beside `forward`)

One slot's chunk of rows_cap <= 4,096 rows (slot table as for a window: row0 0, nrows, pos0, state). Writes the
chunk's K, V cells and group keys, then u of every row. Scratch: `qn`, `iq`, `sel` ([rows][512]), `rwin`, `out` for
rows_cap rows; `scores` and `hist` for tile_rows rows only (scores and selection run tile by tile; `ld_scores` >=
groups of the chunk's last row); `part_o`, `part_ml` unused. Afterwards `commit` with keep = nrows (for all 10
layers at once, as for a window). Graph-capturable; launches 3 + 2 ceil(rows / tile_rows) kernels (per tile `bound`,
`pick`).
`Layer::out16` (optional, 2026-12-08): u rounded once (RN) to bf16 into `out16` (stride `ld_out16`) instead of f32
into `out`: the o_proj input as `prod_round_rows` made it, so the engine needs no rounding pass. `out16_h`: f16(bf16(u))
instead (an NVFP4 o_proj, engine dense_w4). Since 2026-12-09 (branch pr-fuse2) `forward()` honours it too: the window
merge writes u to `out` AND the 16-bit value to `out16` (one more 2-byte store per value), so a decode round with an
NVFP4 o_proj has no `prod_round_rows_bh` pass (7 of the 10 attention layers in the serving set: 7 kernels per round
fewer, round_bh 47 us per round at 1 request gone, the merge +~9 us). Same values as the pass (`kern_qsa_tests check`:
"forward() with out16", 32,768 values against f16(bf16(u)), u unchanged).

## Tests (`kern_qsa_tests [check|prompt|prompt16|rope3|time [ctx [n ...]]|tprompt [ctx [tile]]|tsel [ctx ...]|tdecode [ctx [n ...]]|tprep|dump <file>|cmpdump <file>|all]`, exit 1 on any mismatch)

`tdecode`: section "Key16" below. `time <ctx> [n ...]` sizes the pool and the score rows for deep contexts (as
`tprompt`) and takes window sizes up to 32 rows (2026-12-17; the test's window scratch has 32 rows since then).

`prompt16`: section "A16" above (kv8 only, NIBBLER_STAGE2=kv8). `tsel [ctx ...]` (default 32,768 and 131,072; BF16
or kv8): `prompt_sel` alone for one 4,096-row chunk ending at ctx, 10 layers in one graph, the exact form and with
kv8 the A16 form, launched A B B A; then every selecting row's u of every layer: the exact form against `attend` +
`merge` over the same qn, sel, gates and pool (windows of 32 chunk rows) bit for bit, A16 against the exact u within
2^-7 of the row's largest |u|. (Until 2026-12-22 it compared prompt_sel8 v1 with v3, both since removed.)

`rope3`, `tprep`, `dump` / `cmpdump`: section "Three-axis positions" above (`all` with them: 116 checks, 2026-12-11).

Fixture `tests/kern/qsa/fixture.bin` (4.3 MB, `make_fixture.py`): real norm weights and projection bases of layers 3
and 23, spec 03 4.14 anchors. 104 checks pass. `check` (68): anchors (budget 512 and 1), contexts 1, 100, 1,000,
2,048, 2,051, 2,052, 2,060 and 9,000 with forced ties, 10,000, 100,000, two slots; per case q 2.6e-7, KG 2.7e-7,
iq 2.4e-7, u 5.7e-6 max error vs f64 (bound 1e-4); K/V within BF16; scores bit-equal to a CPU twin (4e-8 vs f64);
selection 0 off; window vs single rows 0 bits differ. Commit gets its keep from a kernel earlier in the stream
that releases its dependents at once and writes keep about 1 ms later; `commit` (PDL) reads keep only after
griddepcontrol.wait (SASS: the load follows ACQBULK; before 2026-12-08 it preceded it, a race the test did not
reproduce on this machine, so the SASS order is the proof). `prompt` (36): chunks 0..299 (tiles of 64), 1,901..2,200
(tiles of 100, across the 2,051 border), 2,047..2,058 (tiles of 5), 9,001..10,000 (128), 30,001..34,096 (4,096 rows,
256), 30,001..34,059 (4,059 rows with rows_cap 4,096, as the engine runs a chunk that ends early), and with planted
history keys for the two passes: 9,001..10,000 with near-ties (a key twice with 1-ulp noise), exact ties, keys in
f16's subnormal range and on f16 rounding midpoints (1,350-1,480 candidates per row, 1,050-1,290 of them uncertain,
37-39 ties at the cut),
30,001..30,500 with every key one key with 1-ulp noise (more than 4,096 candidates: every group exactly), 9,001..9,200
with keys beyond f16 (+-1e5) and near its top (6e4): sampled rows
(chunk, tile and 8-row edges, the border, random) against f64 and against the same row run alone with `forward` (qn,
iq, sel, out, rwin, cells, group keys: 0 bits differ); the last tile's scratch rows: lb <= s <= U(lb) for every
group, U < L for every group that is not a candidate, every sure candidate's lb > U(L) (and fewer than budget of
them, all selected), the uncertain candidates' scores bit-equal to single rows', every selected group a candidate;
TAIL after commit exact. `tprompt <ctx> [tile]`: one 4,096-row chunk ending at ctx (any depth: beyond 131,072 it sizes
the pool and the score rows for ctx; 1M positions take 12 GB with kv8), tiles of 256 rows by default, two forms of
pick (section "Deep rows") one graph each, launched A B B A: A every row with the older gathers (the threshold above
every row's groups), B the threshold of the run (`NIBBLER_AB=parts`: B with partitions, A without); it also checks
the bounds of every 32nd row of the last tile (layer 9) against the twin and prints the candidates and exact scores
per row (`CAND`), and compares both forms' selections and u of every row and layer bit for bit.
`NIBBLER_PICK_WAVE_MIN=<groups>` (>= 0) sets pick's one-pass gather threshold for every mode (512: the one-pass gather
for every row that selects). The pick of 2026-12-09 (-1) and `NIBBLER_BOUND_FORM` / `NIBBLER_TPROMPT_AB=bound<A>`
were removed 2026-12-22.
`tests/forward/long` (`prompt_long_tests [reps=R] n ...`, default 4,096, 32,768, 131,072 tokens of real text): the
engine's whole prompt speed.
Timing: graphs of 10 layers; a kernel's time is the difference of the graphs of the first k and k - 1 kernels of
`forward` (graphs of one kernel alone read stale histograms and selections).

## Speed (us per layer, graph of 10 layers, best; byte model at 280 GB/s)

| ctx | N=1 before | N=1 now | model | N=8 before | N=8 now | model |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10.2 | 10.7 | 0 | 20.6 | 20.6 | 0.1 |
| 100 | 14.8 | 11.2 | 0.7 | 20.8 | 20.0 | 0.7 |
| 2,048 | 27.1 | 24.8 | 15.0 | 66.9 | 40.1 | 15.0 |
| 2,051 | 27.0 | 24.7 | 15.0 | 71.1 | 40.1 | 15.0 |
| 10,000 | 40.1 | 38.1 | 19.6 | 105.8 | 96.8 | 63.2 |
| 100,000 | 95.7 | 93.7 | 60.7 | 239.6 | 230.5 | 157.9 |

2,048, N=8: prep 3.1, score 6.7, select 0.6, attend 18.9 (was 52.5), merge 10.8. 100K, N=1: prep 2.9, score 50.1
(KG 12.8 MB), select 17.5, attend 19.5, merge 3.7.

Prompt (`tprompt`, tile 256, median of 5, us per layer; 4,096 rows ending at ctx; before = ff6ec62, same session):
4,096: 11,053 -> 8,799; 8,192: 18,110 -> 13,873; 32,768: 23,501 -> 17,520; 65,536: 35,259 -> 28,304; 131,072:
59,739 -> 44,858 (10.9 us per row). nsys at 64K (16 chunks): `score` 1.93 s -> 0.68 s (`score_prompt`: 32 rows per
CTA share each KG block, 48 group slices), `select` 0.42 -> 0.22 s (rounds 2-4 over the candidates of round 1 only),
`prep` 1,013 -> 740 us per call (rope once per row); `prompt_sel` (2.0 s, 60% of QSA) is unchanged: each selecting
row reads its own 2,051 cells (17 GB per layer at 32K, L2-bound, see Missing). One 32 KB buffer with 2 CTAs per SM
measured 17-20% faster than 64 KB with overlapped loads; the max-shared carveout another 16-20%. Whole prompt
(`prompt_long_tests`, engine, real text, ff6ec62 and now alternating, 2 runs each, tok/s): 4,096: 4,571 -> 4,676;
32,768: 4,144 -> 4,258 (best runs); 131,072: 3,682 -> 3,975.

Prompt attention, 2026-12-09 (branch pr-attn; before = b6b577c; A/B in one session, alternating):
- `prompt_sel` streams each chunk through two 16 KB halves (K dims 0-127, K dims 128-255, V cells 0-31, V cells 32-63;
  a half is refilled as soon as every warp has read it; QK k-steps 0-7 then 8-15, PV tiles ascending: same chains,
  same bits). ncu, `tprompt 32768`: 12.2 -> 11.2 ms per launch, L2 66.6 -> 73.0 % of peak; engine (`forward_tests
  prompt speed 32768`, serving stage set), a launch late in the read: 11.80 -> 10.36 ms, L2 68.7 -> 78.3 % (94.5 %
  hits).
- `score_prompt`: levels 4-5 of the tree only for the group a lane keeps (transposed, groups rotated per lane, above):
  the 4-group step 792 -> 732 instructions (32 -> 12 shuffles, 156 -> 127 FADD, 16 -> 4 FMNMX); ncu 217 -> 195 us
  per tile (32K).
- Engine, nsys of one 32K read (8 chunks, 10 layers; the machine drifts by up to 10 % between runs, so also as a
  share of all kernel time): `prompt_sel` 1,062 -> 999 ms (8.8 -> 8.2 %), 896 -> 819 ms (8.3 -> 7.4 %);
  `score_prompt` 207 -> 181 ms, 165 -> 154 ms; `select` unchanged (69 / 57 ms).
- Whole read (`forward_tests prompt speed`, serving stage set, tok/s): 32,768 tokens, 3 rounds alternating, median
  of 3 each: 4,743 / 4,526 / 4,705 -> 4,610 / 4,565 / 4,642 (the ~1 % the kernels save is inside the run-to-run noise
  of +-3 %; three earlier rounds: 4,659 / 4,496 / 4,392 -> 4,569 / 4,318 / 4,578); 131,072 tokens, one read each:
  4,236 -> 4,308 (+1.7 %).
- Tried, not kept: (a) the chunk's cell offsets one chunk ahead (the selected group two chunks ahead, the page one
  chunk ahead, stored before the K request): no gain. (b) A ring of 8 KB pieces (K dim quarters, V 16-cell tiles; one
  barrier per piece; every warp forms the e and P fragments of all 4 tiles from shared scores, no extra barrier):
  5 slots (40 KB, 2 CTAs per SM) 12.5 ms vs 11.3 (L2 65 %); 3 slots (24 KB, 3 CTAs per SM) 10.35 vs 11.33 ms under
  ncu and 9.92 vs 10.39 late in the engine, but equal in the whole graph (`tprompt`) and in the engine's nsys totals
  (827 vs 810 ms per 32K read): not worth 8 barriers per chunk. (c) `score_prompt` with 8 lanes per row and 2 groups
  per step (64 queries in registers: 125 registers, 16 warps per SM instead of 8): 19 % more instructions, issue
  stays at 63 % of the slots, 222 vs 195 us: the kernel is not latency-bound (FP32 pipes ~57 % busy, dispatch
  stalls). (d) Packed f32x2 FMAs (`__ffma2_rn`): sm_121a has no FFMA2, ptxas emits two FFMA. (e) Tensor cores for the
  scores: an mma's accumulation does not round after every product as the f32 FMA chain does, so the bits cannot be
  the same; not tried.

Prompt scores in two passes, 2026-12-09 (branch pr-attn; before = 1da153c; A/B in one session, alternating, medians):
- `tprompt <ctx>` (one 4,096-row chunk ending at ctx, us per layer): 131,072: 44,817 / 44,937 -> 36,958 / 36,531
  (-18 %); 32,768: 17,904 / 17,284 -> 15,780 / 17,445 (noisy; another session 17,031 / 16,246 -> 15,125 / 15,451).
  Two passes against one in the same binary (`tprompt <ctx> 256 0` vs a huge `two_pass_groups`): 16,384: 13,400 /
  13,244 vs 13,127 / 13,555 (equal); 24,576: 14,538 / 14,398 vs 14,980 / 14,850 (-3 %); 32,768: 15,494 / 15,445 vs
  16,503 / 16,304 (-6 %); 8,192 with two passes: 13,796 / 13,432 vs 12,684 / 12,735 before (+8 %), hence one pass
  up to 4,096 groups (16K positions).
- nsys totals of a `tprompt` run (ms): 131,072: `score_prompt` 750 + `select` 262 = 1,012 -> `bound` 259 + `pick` 266
  = 525; 32,768: 261 + 75 = 336 -> 91 + 144 = 235; 8,192: 76 + 38 = 114 -> 44 + 126 = 170 (`pick` loads each row's
  ~550 candidate keys alone from L2: the same cost per row at any context, while one pass grows with it).
  Candidates per row of real text: 541 of 2,012 groups (8K), 545 of 4,060 (16K), 553 of 8,192 (32K), 570 of 32,768
  (128K).
- Whole read (`forward_tests prompt speed`, serving stage set, tok/s): 32,768 tokens, 3 rounds: 4,766 / 4,588 / 4,508
  -> 4,593 / 4,623 / 4,517 (equal; with two passes for every row 4,494 / 4,495 / 4,253 -> 4,457 / 4,464 / 4,419);
  131,072 tokens, one read each: 4,066 -> 4,408 (+8.4 %; two passes for every row: 4,159 -> 4,439).
- The first version kept lb as u32 (f32 bits): at 128K a 256-row tile's keys (32 MB) overflowed L2: `bound` 297 +
  `pick` 401 ms, `tprompt` 39.1 ms per layer; f16 keys (16 MB) 259 + 266 ms, 36.7 ms.
- Tried, not kept: (a) smaller score tiles at long context (the old Missing item: 128 rows at 64K, 64 at 128K). The
  DRAM reads ncu showed for `select` came from ncu's cache flush (`--cache-control none`: L2 hits); one pass with
  tiles of 64 at 128K: `select` 270 -> 320-390 ms, `score_prompt` 830 -> 945-1,156 ms; two passes (u32 version)
  with tiles of 128 / 96 / 64: `bound` 308 / 392 / 439 ms, `pick` 405 / 366 / 337 ms against 297 + 401 at 256. The
  engine keeps one tile of 256 rows. (b) One thread per candidate in `pick` (a whole dot per thread, under the
  64-register cap of 1,024 threads): slower than 8 lanes per group. (c) Two 4-group steps in flight per warp in
  `pick`: slower. (d) B1, B2 per group instead of the tile's maxima (emulated on the host): 530-560 instead of
  535-575 candidates per row, not worth a second f16 per group.

Prompt scores, second round, 2026-12-09 (branch pr-attn2; before = a1b072f, one pass up to 16K; A/B alternating):
- Shared candidate loads (the first idea for short contexts) do not pay: the candidates of neighbouring rows hardly
  overlap. Union of R neighbouring rows' candidates (`tprompt`, last tile, ~545 per row): R = 2: 925 / 1,010 / 1,056,
  R = 8: 1,810 / 2,644 / 3,308, R = 32: 2,019 / 3,925 / 6,698 groups at 8K / 16K / 32K (of 2,047 / 4,095 / 8,191).
- `pick`'s time per row (globaltimer per phase, 1 CTA per SM; 8K / 32K / 128K, us): before: loads 0.8 / 0.9 / 1.7,
  gather 3.3 / 5.3 / 17.0, exact scores 9.0 / 8.8 / 12.9, radix 2.8 / 2.7 / 3.3, emit 0.9 / 0.9 / 0.7. The exact
  phase loaded ~550 x 512 B per row from L2 (~65 % of the L2 peak while it ran).
- Sure candidates (lb > U(L), above): only 58 / 66 / 77 / 110 of ~550 candidates per row (8K / 16K / 32K / 128K) get
  exact scores; exact phase 9.0 -> 1.9 (8K), 8.8 -> 2.2 (32K), 12.9 -> 4.4 us (128K). Their selection by rank among
  themselves (one pass over <= 1,024 values in shared memory) instead of 4 radix rounds: 3.0 -> 1.3 us. The candidate
  classes by two thresholds on lb (found once by a 32-ary search of warp 0) instead of U per key: gather 5.9 -> 5.2
  (32K), 19.6 -> 17.8 us (128K).
- With that two passes pay at every context where rows select: `tprompt` in one binary, two passes vs one (us per
  layer): 4,096: 8,085 / 8,145 vs 8,301 / 8,149; 8,192: 12,599 / 12,521 vs 12,800 / 12,531; 12,288: 12,678 / 12,536
  vs 13,530 / 12,945. nsys totals (ms, scoring kernels without the empty launches): 4K 43 vs 47, 8K 91 vs 118, 16K
  119 vs 200, 32K 179 vs 335. So `score_prompt` and `Layer::two_pass_groups` are gone (one launch fewer per tile; an
  empty `score_prompt` launch cost 7-23 ms per `tprompt` run).
- Against a1b072f, nsys totals of a `tprompt` run (ms): 8K `score_prompt` 76 + `pick` 31 + empty `bound` 8 = 116 ->
  `bound` 35 + `pick` 54 = 88 (-24 %); 32K `bound` 67 + `pick` 140 + empty `score_prompt` 23 = 230 -> 83 + 76 = 158
  (-31 %). `prompt_sel` (750-870 ms) is now 5x the scoring.
- Whole read (`forward_tests prompt speed`, serving stage set, tok/s, alternating; another agent's GPU jobs ran in
  between): 8,192: 5,257 / 5,277 / 5,250 / 5,218 / 5,217 -> 5,284 / 5,282 / 5,249 / 5,279 / 5,306 (median 5,250 ->
  5,282, +0.6 %); 16,384: 4,761 / 5,144 / 5,044 -> 5,212 / 5,177 / 5,194 (median +3.0 %); 32,768: 5,155 / 4,859 /
  4,847 -> 5,171 / 4,935 / 4,847 (median +1.6 %); 131,072 (one read each): 4,572 -> 4,717 (+3.2 %).
- Not done: B1, B2 per group (one huge key then widens only its own bound). U would no longer be monotone in lb:
  candidates and sure ones would need the budget-th largest U over all groups (a second radix selection per row) and
  a per-group scratch of the norms (a new buffer for the engine). Not cheap; on real text W stays small (540-570
  candidates per row at every context).


## Deep rows: pick reads its bounds once (2026-12-16)

At 1M positions a row has ~262,000 groups: 512 KB of f16 bounds. The pick of 2026-12-09 walked them past 32,768
groups with `radix_scan` and `compact` over global memory: one 2-byte load per thread and step, ~250 dependent loads
per pass, two to three passes, one 1,024-thread CTA per SM. That is latency, not bandwidth: nsys of a 1M read (16K
chunks) gave pick 155 us and bound 63 us of ~360 us per token, pick 75.6 s of ~214 s of GPU time.

More CTAs per row (a cluster, or partitions plus a merge, Basalt's way) would not help here: a tile has 256 rows for 48
SMs, so every SM is already busy with rows of its own; what was missing was memory-level parallelism inside the CTA.
`gather_wave` (rows with more than `kPickWaveMin` = 8,192 groups, in `pick_kernel`):
- Round 1 as before, from `hist` (bound counts lb's top byte): L's top byte B and L's rank in bin B. c0 = the first lb
  with U(lb) >= f16(B << 8) (class_bounds' search). Every candidate has lb >= c0 (L >= f16(B << 8), U non-decreasing)
  and every group of bin B and above too (U(lb) >= f16(lb)).
- One pass over the row in waves of 8,192 bounds, 16 bytes per thread, 4 waves in flight: the groups with lb >= c0
  (the set S) go to shared memory in group order (per wave a warp scan, one barrier, a scan of the 32 warp counts),
  their group in `whist`, their bound over the page table's space (loaded after the gather).
- Round 2 (L's low byte) counts bin B's members of S; class_bounds, the compaction in group order (8 entries of S per
  thread, read into registers before the scan's barrier, because cidx and uidx overlay S) and everything after are the
  same as before. So L, the candidates, their classes and the selection are the same bits (proof in qsa.cu).
- S at most kWaveCap = 8,192 groups: more, and the row takes the older gather (with the histogram untouched): at once
  when the bins above c0's already hold more, else after the pass. Real text (tprompt, every 32nd row of the last
  tile): |S| 1,235 per row at 128K, 1,614 at 256K (max 3,118), 1,772 at 512K (max 2,486), 1,546 at
  1M (max 2,308): never more than 8,192. The count of the bins from c0's up (6,190-6,429 at 512K-1M, up to 10,765) is
  no usable test: c0's bin lies mostly below c0.
- Round 2 in bound: not possible, B is known only when every slice of the row is counted;
  and with the one pass pick no longer reads the bounds twice. bound writes each bound once and pick reads it once:
  the least a stored lb array allows (bound's writes and pick's reads, 128 MB each per 256-row tile at 1M, plus bound's
  KG reads).

Measured (Surface N1X, NIBBLER_STAGE2=kv8, `tprompt <ctx>`: one 4,096-row chunk ending at ctx, tile 256, 10 layers
per graph, both forms in one process A B B A, us per layer for the whole QSA chunk (prep, bound, pick, prompt_dense,
prompt_sel), median; ratio = now / 12-09 per round):

| ctx | pick 12-09 | pick now | ratio median (range) |
| --- | --- | --- | --- |
| 131,072 | 19,595 | 19,276 | 0.976 (0.889 .. 1.004) |
| 262,144 | 42,644 | 28,873 | 0.679 (0.676 .. 0.680) |
| 524,288 | 78,964 | 46,925 | 0.573 (0.558 .. 0.597) |
| 1,048,576 | 128,008 | 69,921 | 0.536 (0.528 .. 0.592) |

nsys of `tprompt 1048576` (per launch of one 256-row tile): the pick of 2026-12-09 (`pick_kernel<false>`, removed
2026-12-22; `tprompt`'s A is now today's pick with the older gathers for every row) 4.28 ms (16.7 us per row and
layer), today's 0.667 ms (2.6 us; 128 MB of bounds read at ~190 GB/s), `bound` 1.33 ms. With the gather for every
selecting row (NIBBLER_PICK_WAVE_MIN=512): 8K 1.021, 16K 1.011, 32K 0.998, 64K 0.981, 128K 0.981: hence 8,192 groups.
Exactness: `tprompt` 256K, 512K, 1M: both forms' selections and u of all 40,960 selecting rows (4,096 rows x 10
layers) 0 differ; CAND bounds 0 off, exact 0 off, the same candidates per row (575-577, 118-123 exact). `check` 69
and `prompt` 48 checks (BF16 and kv8, default and NIBBLER_PICK_WAVE_MIN=512) PASS; `prompt` has three new cases past
8,192 groups (40,001..: keys near f16's top, one key, infinite f16 keys) that take the wave path and both fallbacks
(seen in a build with device printf, not kept). `forward_tests prompt identity short long` (serving set as below):
the same output before and after, timings aside (33 checks pass, 24 fail by design with R16/GDNC, in both; those
reads stay below 8,192 groups).
Whole reads (`forward_tests prompt speed <n> chunk=16384`, NIBBLER_STAGE2 = gdn, hc, head, attn_q, attn_k, attn_o,
shared, moe_y, dense_a8, moe_a8, dense_w4, kv8, NIBBLER_PROMPT_R16, GDNC, K4X2, A16 = 1; both binaries built with
pr-longread's 120 s chunk timeout (0df31d6), without which a 1M read of the old build stops at "done word 1 not seen
after 5000 ms"; ms, one read per process, in the order run):
- 1,000,000 tokens, B A A B: 248,634 / 188,969 / 187,357 / 255,756: before 4,022 / 3,910 tok/s, now 5,292 / 5,337
  (-25 % time, +33 % tok/s).
- 32,768 (reps=3, median), B A A B then A B B A: before 4,118 / 4,262 / 4,182 / 4,281, now 4,311 / 4,286 / 4,105 /
  4,301 (means 4,211 and 4,251: the place in the sequence decides, not the build; no row there has more than 8,192
  groups, so pick runs the old gather in today's `pick_kernel`).
- 131,072 (reps=1), same orders: before 17,932 / 19,657 / 18,048 / 18,047, now 18,848 / 19,122 / 17,648 / 17,962
  (means 18,421 and 18,395: equal).

## One error term per pair: bound2 (2026-12-17)

docs/research/qsa-deep-select.md section 5 found `bound` limited by its instructions per (row, group) pair. SASS of
`bound_kernel` per 32-group block and warp (256 pairs): ~911 instructions, ~3.56 per pair (ncu at 256K: 60.0M per
256-row tile, 16.8M pairs): the per-pair epilogue ~380 (per head two FFMA.RP for E_h, FADD.RM, max, then the head
sum; the row norms reloaded from shared memory for every pair, a 2-byte store, the histogram atomic with its address),
key conversion ~270, key fetch ~100 (a page lookup and 64-bit address per 16 bytes), mma ~160 (32 HMMA, 8 LDSM, 3
address instructions per LDSM for the XOR swizzle).
`bound2_kernel` (proof above it in qsa.cu): lb = RD(c P - E), c = 1 - 2^-22, P = the RD sum of the 4 heads'
relu(D_h), E = A1 B1 + A2 B2 + 2^-98 rounded up (A1, A2 the row's sums already in `hist` words 252-253): one error
term per pair instead of one per head (sum_h E_h is exactly A1 B1 + A2 B2 + 4 2^-100: B1, B2 are per group).
Looser only where a head lies below its E_h. The upper bound U(lb) of `pick` holds unchanged (proof). Beside it:
- a lane holds two adjacent groups of a row (ldmatrix row m of a 16-group tile holds group 2 (m & 7) + (m >> 3)): one
  `cvt.rz.satfinite.f16x2.f32` and one 4-byte store per two pairs (slice edges even);
- key rows padded to 272 B instead of XOR-swizzled: the 8 LDSM per tile take immediate offsets;
- a lane fetches 64 B of one group (one page lookup, 4 x 16-byte loads at immediate offsets), converts two values
  per `cvt.rn.f16x2.f32` with the subnormal flush on both halves (and, add, prmt, and: f16_bits' bits), norms reduced
  over 8 lanes;
- histogram rows 65 words apart (64: the 4 rows of a warp instruction in one bank; ncu bank conflicts 4.05M -> 2.72M
  per tile, tprompt 256K 0.977 -> 0.948), counted by `red.shared` from one row address (keeping per-row pointers and
  per-lane M1, M2 in registers spilled 24 bytes at the 128-register cap; M1, M2 now by shared atomics per block,
  which ptxas turns into REDUX + one atomic per warp).
Not kept: both 16-group tiles in one k loop (8 independent accumulator chains): 24-byte spill, the same time (nsys
median 339 vs 340 us per tile at 256K).

Measured (Surface N1X, NIBBLER_STAGE2=kv8, other agents' GPU jobs in between):
- ncu `tprompt 262144`, one 256-row tile: 60.0M -> 38.5M instructions (3.58 -> 2.29 per pair and warp), 128
  registers, no spills, issue slots 44 % -> 30 %; the kernel is now latency-bound (stalls per issue: tensor pipe
  throttle 2.6, short scoreboard 2.3, wait 2.2, long scoreboard 1.2, barrier 0.9; 4 warps per scheduler at the
  register cap).
- nsys, both forms in one process (`NIBBLER_TPROMPT_AB=bound`), us per launch, mean (median): 256K `bound_kernel`
  484 (436) -> `bound2_kernel` 400 (384), 0.83 (0.88); 1M 2,117 (2,158) -> 1,663 (1,757), 0.79 (0.81).
- `tprompt <ctx>` with `NIBBLER_TPROMPT_AB=bound` (whole QSA chunk, 10 layers, A B B A in one process, median of the
  per-round ratios): 131,072 0.976, 262,144 0.949, 524,288 0.932, 1,048,576 0.948. Selections and u of all 40,960
  selecting rows bit-identical to `bound_kernel` at every depth; CAND (layer 9, every 32nd row of the last tile):
  569 / 574 / 577 / 578 candidates per row against 570 / 575 / 577 / 577, 111 / 121 / 124 / 119 exact against 110 /
  122 / 123 / 118; bounds 0 off.
- `kern_qsa_tests prompt` (BF16, kv8, NIBBLER_PICK_WAVE_MIN default and 512) and `check` (BF16, kv8): PASS. The
  planted cases keep their candidate counts within 2 per row (adversarial 1,350 / 1,482 against 1,348 / 1,480;
  infinite and huge keys unchanged).
- Whole reads (`forward_tests prompt speed <n> chunk=16384 reps=1`, serving set as in "Deep rows", one process per
  read, master = B, all RESULT PASS): 524,288 B 84,855 / A 88,981 / A 85,005 / B 88,461 ms (means 86.7 / 87.0 s:
  equal); 1,000,000 B 196,157 / A 194,925 / A 185,800 / B 200,161 ms (means 198.2 / 190.4 s, -3.9 %, 5,045 -> 5,254
  tok/s; both A reads faster than both B reads, but inside the spread of single 1M reads). An earlier build of bound2
  (24-byte spill): 131,072 (reps=3) B 23,883 / A 19,620 / A 19,418 / B 19,050 ms, 524,288 B 85,000 / A 96,144 / A
  85,610 / B 89,116 ms. Run to run the reads spread up to +-6 % (other agents' jobs between them), more than the
  1-2 % the chunk saving can give at 128K-512K: no difference visible there.

The per-head `bound_kernel` (`set_bound_form(0)` / `NIBBLER_BOUND_FORM=0`, `NIBBLER_TPROMPT_AB=bound`) was removed
2026-12-22: it selected the same groups bit for bit and was never served after bound2.

## Keys once per chunk: bound form 3 (2026-12-17)

What and why. ncu of `bound2_kernel` (form 1) at 256K: 38.4M instructions per 256-row tile, tensor pipe 54 % busy,
stalls per issue math-pipe (tensor) throttle 2.4, short scoreboard 2.4, wait 2.3, long scoreboard 1.8, barrier 1.4.
Two steps, both exact (the same lb bits, histograms, M1, M2; `set_bound_form` / `NIBBLER_BOUND_FORM=<0..3>` picked
the form, so one binary A/B'd them; forms 0-2 and the selector were removed 2026-12-22, form 3 is the only one):
- Form 2, `bound2_kernel<3>`: a 3-stage key ring with full / empty mbarriers per stage instead of one __syncthreads
  per 32-group block (warp w converts block b + 2 into the stage of block b - 1 once every warp is done with it;
  warps may drift a block apart). Barrier stalls 1.38 -> 0.06 per issue, but the time did not follow: ncu at locked
  base clock (739 MHz) 556K -> 537K cycles per launch (-3.4 %), at free clock 682K -> 675K (-1 %, 2.24 GHz both,
  480 launches each, interleaved); `tprompt 262144` whole chunk 1.000. Form 3 runs on this ring.
- Form 3, `bound2_kernel` (then `<3, true>`) after `kg16_kernel`: each 64-row CTA used to load 512 B of f32 per group
  and convert it (per 256-row tile every group 4 times, per 4,096-row chunk 64 times). `kg16_kernel` converts once per chunk
  and layer (the same lanes, sums in the same order, the same 8-lane reduction: the same f16 bits and B1, B2) into
  `Layer::kg16` ([ld_scores][128] f16, then [ld_scores][2] f32: 264 B per group). bound takes 256 B per group by
  cp.async straight into the stage (zero-filled past the slice), the copies arrive on the stage's full barrier
  (`cp.async.mbarrier.arrive.noinc`), no prefetch registers are live across the mma (124 registers, no spills,
  44.7 KB shared, 2 CTAs per SM); M1, M2 from the stage's norms by warp b % 8 (groups past the slice with the norms
  of a zero key, as the conversion gives them). The chunk's slot is the first slot with rows (prompt chunks are one
  slot, as bound already assumed). prompt() requires `kg16` (cudaErrorInvalidValue without it; until 2026-12-22 it
  fell back to form 2).
- Memory: scratch_kg16(ld_scores) = 66 B per position of max_context in the engine's prompt scratch (34.6 MB at
  524,288, 69 MB at 1M; always allocated). Output: the same bits (below).

Measured (Surface N1X, NIBBLER_STAGE2=kv8, other agents' GPU jobs between the runs):
- ncu, one tile at 256K: instructions 38.4M (form 1) -> 26.6M (form 3), tensor pipe 54 % -> 74 % of the cycles, long
  scoreboard 1.77 -> 0.51, short scoreboard 2.39 -> 0.35, math-pipe throttle 2.4 -> 5.3 per issue: now mostly waiting
  for the tensor pipe (the mma floor of a 256K tile is ~350K cycles; 4 warps per scheduler at 124-128 registers).
- nsys, both forms in one process (`NIBBLER_TPROMPT_AB=bound1`, form 3), us per launch, mean (median): 256K form 1
  379 (361) -> form 3 320 (307), `kg16_kernel` 230 per chunk and layer (14 us per tile): per tile 0.89; 1M form 1
  1,604 (1,726) -> 1,367 (1,383), `kg16_kernel` 899 per chunk and layer (56 us per tile): per tile 0.83-0.89.
- `tprompt <ctx>` (whole QSA chunk, 10 layers, A B B A in one process, median of the per-round ratios form 3 / form 1):
  131,072 0.988, 262,144 0.987, 524,288 0.981, 1,048,576 0.994. Far less than the kernel's 11-17 %: in the tight graph
  runs the GPU sits at its power cap (nvidia-smi: clocks_event_reasons SW power cap, ~48-50 W, SM clock 1.8-2.0 GHz
  during the runs, 2.5 GHz idle; ncu read 1.0-2.2 GHz for the same kernel in different runs), so fewer cycles in bound
  buy little time; the chunk is mostly prompt_sel8 (62 % at 256K, 41 % at 1M in nsys) and pick.
- Exactness: `tprompt` 131K, 256K, 512K, 1M: selections and u of all 40,960 selecting rows of form 3 equal to form 1
  bit for bit, the same CAND counts per row (569 / 574 / 577 / 578 candidates, 111 / 121 / 124 / 119 exact), bounds 0
  off. `kern_qsa_tests check` and `prompt` (BF16, kv8, kv8 with NIBBLER_PICK_WAVE_MIN=512) with form 3: PASS.
  `forward_tests prompt identity short long` (serving set): form 1 and form 3 print the same lines, timings aside
  (33 checks pass, 24 fail by design with R16/GDNC in both).
- Whole reads (`forward_tests prompt speed <n> chunk=16384 reps=1`, serving set as in "Deep rows", one binary,
  NIBBLER_BOUND_FORM per read, B = form 1, A = form 3, all four reads of a length in one GPU lock, all RESULT PASS):
  524,288 B 81,917 / A 83,467 / A 81,638 / B 83,649 ms (means 82.8 / 82.6 s: equal); 1,000,000 B 179,809 / A 173,331 /
  A 172,713 / B 178,410 ms (means 179.1 / 173.0 s, -3.4 %, 5,583 -> 5,780 tok/s; both A reads faster than both B).

`NIBBLER_TPROMPT_AB=bound<A>` (`tprompt`'s two graphs in bound form A vs the current form) was removed 2026-12-22
with forms 0-2.

## Key16: decode selects from an f16 copy of the group keys (2026-12-17, option, off by default)

Engine option `qsa_key16` (`CoreOptions::qsa_key16`, `NIBBLER_QSA_KEY16=1`, server `--qsa-key16`, settings.json
`"qsaKey16": true`); in the kernels `Layer::ikey16` / `ikey16_leaf`, `Commit::ikey16` / `ikey16_leaf`. Without it nothing
changes: no memory, the same launches (score + select), the same bits.

Why: in a decode window `score` reads every group key of the slot in f32 (512 B per group) once per batch of up to 8
rows, and `select` runs the 2026-12-09 radix passes over each row's f32 scores. Both grow with the context. Profile of
one layer (`kern_qsa_tests time <ctx> <n>`, kv8, us, graph of 10 layers):

| ctx | rows | score | select | whole layer |
| --- | --- | --- | --- | --- |
| 131,072 | 8 / 16 | 75 / 130 | 21 / 20 | 204 / 342 |
| 524,288 | 8 / 16 | 285 / 554 | 151 / 201 | 573 / 982 |
| 1,048,576 | 1 / 8 / 16 | 517 / 557 / 1,094 | 279 / 317 / 432 | 906 / 1,037 / 1,739 |

At 1M and 8 rows score + select take ~8.7 ms of the 10 layers, about 30 % of a round.

What: the prompt tiles already select exactly from f16 lower bounds (bound2 + pick, sections "Exactness" and "One error
term per pair"). Key16 keeps those bounds' inputs ready for decode: next to every KV page a block of the group keys in
f16, in the mma A-fragment order, and the two norms B1, B2 per group (format in qsa.h). `prep` writes it wherever it
writes the f32 key (window rows, the history form), `commit` copies a kept leaf's group (below). `forward` with
`Layer::ikey16` then runs prep, `bound16`, `pick`, attend, merge:
- `bound16_kernel` (96 CTAs x 8 warps, 2 per SM): each CTA takes a slice of every selecting slot's 16-group tiles; per
  pass of up to 32 rows of a slot it puts the rows' f16 q fragments and their A1, A2 (rounded up) in shared memory, a
  lane loads two adjacent groups (4 x 16 B each, straight into its A fragments, no conversion), 32 mma per 8-row block,
  then bound2's epilogue (lb = RZ_f16(max(RD(c P - E), 0)), one error term per pair), one 4-byte store of two bounds
  into the row's score scratch (as u16) and the histogram count. A1, A2 go to `hist` words 252-253 (the CTA that holds
  tile 0), the largest B1, B2 of the slot's groups by atomicMax to words 254-255. Groups past a row's count are not
  stored or counted. It reads 264 B per group once per 32 rows instead of 512 B per 8 rows.
- `pick_kernel` unchanged except for leaves: the prompt tiles' selection (candidates by U(lb), the sure ones, the
  uncertain ones scored exactly from the f32 keys, `gather_wave` for deep rows), so the 512 groups and their order are
  those of score + select (the proof above bound2_kernel holds: same rounding of q and keys, same norms, same mma
  chains; it needs only that every norm is at least its real value).
- Leaves (draft tree, anchor > 0): a leaf that closes its group has that group's key in `leaf_kv`, not in the page. prep
  writes the leaf's copy into block `ikey16_leaf` (one block past the pool's pages) at group slot = its window row (the
  windows with leaves have at most 32 rows, the block 64 slots), bound16 reads it from there, pick's exact rescoring
  reads `leaf_kv` for that group (prompt rows have anchor -1: unchanged). `commit` with `take` copies the leaf's 264 B
  into the page block, as it copies the f32 key.

Memory: 660 B per token over the 10 layers (256 B of f16 key + 8 B of norms per group of 4 tokens and layer;
168,960 B per 256-token page): +5.6 % on a kv8 page (2,990,080 B), +3.0 % on a BF16 page. The engine takes
(kv_pages + 1) x 168,960 B and counts it inside `kv_gib`, so at the same `kv_gib` the pool holds 5.3 % fewer kv8
tokens (1/1.056); about 0.64 GiB at 1M tokens. Snapshots do not hold the copy (they hold TAIL and pages by reference;
the resume's copy-on-write page copy copies the block too).

Exactness (`kern_qsa_tests tdecode`, NIBBLER_STAGE2=kv8 and BF16, PASS both): per case forward() without and with the
copy, all 10 layers, every selecting row's selection and u bit for bit, and for layers 0 and 9 every bound against the
host's exact scores (`check_tile_row`), and the copy against a host twin of the f32 keys (history, window rows, the
leaf after the commit). Cases: ctx 2,060 / 10,002 with 8 rows + leaf, 40,001 1 row, 40,033 31 rows + a leaf closing its
group, 131,074 16 rows + leaf, 40,072 72 rows and 131,072 128 rows (the wide copy rounds: bound16 in 3 and 4 passes),
and the planted keys at 40,001 (adversarial: 5,283 candidates per row; one key and infinite f16 keys: all groups
candidates, so all scored exactly; keys beyond f16). 0 selections, 0 u, 0 bounds differ; random keys give 514-566
candidates per row. The `tdecode <ctx> [n ...]` timing runs below check the same at their depth.

Kernel speed (`kern_qsa_tests tdecode <ctx> 1 8 16`, kv8, us per layer, a graph of 10 layers, old / Key16 in one process
A B B A, ratio):

| ctx | 1 row | 8 rows | 16 rows |
| --- | --- | --- | --- |
| 4,096 | 25.8 / 28.2 (1.08) | 64.8 / 62.2 (0.96) | 109.3 / 102.2 (0.935) |
| 16,384 | 37.6 / 38.1 (1.00) | 103.8 / 95.2 (0.92) | 182.6 / 159.4 (0.87) |
| 32,768 | 44.7 / 41.1 (0.917) | 112.1 / 99.3 (0.881) | 206 / 177.7 (0.863) |
| 131,072 | 112 / 71.8 (0.643) | 221 / 162 (0.733) | 384 / 275 (0.716) |
| 524,288 | 512 / 204 (0.398) | 711 / 314 (0.443) | 1,213 / 435 (0.362) |
| 1,048,576 | 917 / 334 (0.365) | 1,072 / 451 (0.424) | 1,786 / 583 (0.327) |

At 1M: bound16 267-338 us against score 520-1,200, pick 50-58 against select 274-473. Below ~16K one row costs 2.4 us
per layer more (pick's fixed cost; ~0.2 % of a round), so no depth threshold.

Engine (tests/forward/long `prompt_long`, `decode=512 nolookup chunk=16384` with the serving set; the engine opened
twice in one process, `key16ab` = off then on, `key16ba` = on then off; DFlash drafts only, greedy, the same 512
tokens in every pair: token hashes equal):

| ctx | off: ms per round, tok/s | on: ms per round, tok/s | round | tok/s | read off / on (s) |
| --- | --- | --- | --- | --- | --- |
| 131,072 | AB 16.63, 123.1; BA 16.40, 124.9 | AB 15.93, 128.6; BA 15.72, 130.3 | -4.2 % | +4.4 % | 21.2, 19.5 / 18.5, 18.5 |
| 524,288 | AB 19.26, 88.0; BA 18.99, 89.3 | AB 16.60, 102.1; BA 16.37, 103.5 | -13.8 % | +16.0 % | 84.0, 84.8 / 86.0, 83.8 |
| 1,000,000 | AB 23.01, 65.4; BA 23.01, 65.4 | AB 17.56, 85.0; BA 17.53, 85.1 | -23.8 % | +30.1 % | 180.7, 181.4 / 180.6, 180.2 |

Rows per round: 3.36 / 3.31 at 128K, 2.98 / 2.87 at 512K, 2.83 / 2.58 at 1M (the window policy prices rounds by their
measured time and drafts a little less when rounds are cheaper; tokens per round 2.05, 1.70, 1.51 / 1.49). Token
hashes a133b712fd47c03a, f4e1b0ec1f7b7eeb, 356769b8cb68bde0 in both forms. With prompt-lookup copy rounds (~31 rows,
repeated text, 128K, separate processes): 39.16 -> 35.66 ms per round, 726 -> 797 tok/s, the same tokens. The reads
do not change (the copy is written by prep beside the f32 key).

Not done: wide rounds at long context were checked in the kernel test only (engine_wide_tests' copies are short); a
third `Core::open` in one process (an earlier `key16ab` form with 4 opens) wrote a 1-token answer from the third open
on, with and without Key16 (so not Key16's; not investigated: the test now opens twice per process).

## merge in batches of 11 chunks (2026-12-21, lever 6, branch pr-lv6)

merge kept all 33 chunks' (m, l) and o in registers: 136 registers x 256 threads, one CTA per SM. A device probe
(release time and end of every CTA, layer 3, 1 slot) showed attend ending at 10.06 us and the 128 merge CTAs starting
between 10.59 and 13.87 us, in waves, for 1.4 us of work each. Now the chunks go in batches of `kMB = 11`, the next
batch's loads in flight while one merges, the gate's value loaded first: 90 registers, the merge order unchanged (the
same bits; `kern_qsa_tests` PASS, 0 failed checks). Own CUPTI trace of the round (src/engine README "Zero-byte
kernels: shorter chains"), same session, base -> new: merge at 4 rows 113.3 -> 40.4 us per round; at 8 rows 107.8 ->
127.0 and both attends +25 to +42 us in that pair (the new run was the hotter one, every kernel of it slower). The
round as a whole: see the A B B A there (all lever 6 changes together).

## Partitioned pass in decode windows (lever 32, 2026-12-21)

The lever as planned (docs/research/basalt-0.8-attention.md R3): split pick's gather over several CTAs per row at 128K
for the prompt. Measured, the prompt does not gain; deep decode windows of a few rows do, so that is where it runs.

What: with Key16 a decode window selects through `bound16` + `pick`, and a deep row's one-pass gather (`gather_wave`,
section "Deep rows") streams its bounds through the row's one 1,024-thread CTA: one SM per row (1M positions: 512 KB of
bounds; pick ~50-57 us per layer at 1 row). `pick_part_kernel` (grid partitions x rows, 256 threads) now runs that
pass over partitions of the row before `pick`: each CTA computes B, c0 and the bound from the row's histogram as
gather_wave does (`wave_start`, shared by both), streams its groups [e_p, e_p+1) (at least 2,048, edges multiples of
8) and writes its members of S into the free upper half of the row's scratch (the bounds use the lower half): partition
p owns u32 words [ld/2 + e_p/2, ld/2 + e_p+1/2), its count, then (group - e_p) << 16 | lb per member in group order.
`pick` (`gather_parts`) reads the counts, concatenates the lists into S in shared memory and continues with gather_wave's
round 2 and compaction (`wave_finish`, shared): the same S in the same order, so the same L, candidates, classes,
selection and u. A partition whose members outgrow its slot makes pick run gather_wave itself; S over kWaveCap makes it
take the older gather, as before. Policy (`pick_parts`, `part_min`): decode launches (`forward`, `pick`) of up to 4
rows (window buckets 1, 2, 4) get min(64, 96 / rows) partitions per row, for rows of more than 65,536 groups (256K
positions); prompt tiles and wider windows none. An engine whose context cannot reach that depth (scratch rows of
at most 65,536 groups: a context of up to 256K positions) launches nothing new; above it every such launch costs ~1 us per layer
when no row is deep enough (the table's first two lines: ~10 us per round, under 0.1 % of a round). Test hooks: `set_pick_parts`
(`kern_qsa_tests` takes it from `NIBBLER_PICK_PARTS=<n>`: n partitions per row for every launch, prompt tiles too; 0
none), `NIBBLER_PICK_PARTS_MIN=<groups>`; `kern_qsa_tests` with `NIBBLER_AB=parts` makes tprompt's and tdecode's two graphs
"without" and "with" (tdecode both with Key16).

Measured (`kern_qsa_tests tdecode <ctx> <rows ...>`, kv8, `NIBBLER_AB=parts`, a graph of 10 layers, A B B A in one
process, ratio of the whole layer with / without, median of 8 rounds; pick = its prefix-graph share, us per layer;
`NIBBLER_PICK_PARTS_MIN=0` for the rows below 256K):

| ctx | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | --- | --- | --- | --- | --- |
| 4,096 (no row deep enough: the launch alone) | 1.034 | | 1.016 | 1.003 | |
| 32,768 (the same) | 1.022 | | 1.017 | 1.011 | |
| 131,072 | 1.003 | 1.010 | 1.014 | 1.030 | |
| 262,144 | 0.969 | 0.991 | 1.002 | 1.011 | |
| 524,288 | 0.945 (pick 32.7 -> 19.6) | 0.964 (31.3 -> 21.6) | 0.984 (31.5 -> 21.6) | 0.996 (31.3 -> 23.6) | 1.015 (38.2 -> 35.2) |
| 1,048,576 | 0.927 | 0.957 | 0.962 | 0.975 | |

At 1M and 1 row, partitions per row 8 / 16 / 32 / 64 (first form, separate CTAs of 2,048+ groups): 0.948 / 0.941 /
0.934 / 0.937; pick 56.8 -> 25.7-28.3 us. What is left of pick (~20-26 us at 512K-1M) is its fixed chain: loads, round
2, classes, exact scores, rank, emit. With more rows the pick share still drops by ~10 us, but attend's prefix-graph
share grows by 4-8 us (likely residency: pick's 1,024-thread CTA needs a whole SM's registers, and the partition CTAs
spread over every SM delay it; not proven), so the gain shrinks with the rows: hence up to 4 rows and 256K.
With the policy as built (final build, 1M, `NIBBLER_AB=parts`): 1 / 2 / 4 / 8 rows 0.929 / 0.950 / 0.967 / 0.999 (8
rows: no partitions, the same graph).

Engine (`prompt_long_tests 524288 decode=512 nolookup noread chunk=16384`, serving set with kv8, R16, GDNC, K4X2, A16,
HC2 and Key16, NVIDIA checkpoint, DFlash drafts only, ~3 rows per round = bucket 4; `NIBBLER_PICK_PARTS=0` = off; one
process per leg, A B B A): ms per round 17.26 / 16.69 / 16.43 / 18.28 (off / on / on / off), tok/s 100.9 / 104.3 /
104.9 / 95.6; the same tokens in all four (hash f4e1b0ec1f7b7eeb, Key16's 512K hash above). The kernel numbers predict
~0.04-0.1 ms per round at 4 rows; the two off legs differ by 6 % (the reads by 80.8-97.6 s), so the session does not
resolve it: read it as "not slower, same tokens".

Not kept:
- The prompt: `tprompt 131072` with 2 / 4 / 8 partitions per row (forced), whole chunk with / without 1.010 / 1.013
  (1.006 .. 1.019) / 1.023; `tprompt 524288` with 4: 0.993 (0.989 .. 1.017). A tile has 256 rows for 48 SMs, every SM
  already busy with rows of its own (as section "Deep rows" expected); at 128K the pass is a small part of pick
  (S ~1,220 per row), past 512K the bound array is DRAM-bound either way.
- One kernel (grid rows x partitions of 1,024-thread pick CTAs, the last to arrive at a histogram word does the merge):
  no extra launch, but slower at depth (512K: 1 / 2 / 4 rows 0.966 / 0.997 / 1.010 against 0.945 / 0.964 / 0.984).
- 256 partition CTAs per launch instead of 96: the same at 1 row, worse with rows (256K 8 rows 1.022, 16 rows 1.015).

Exactness: `kern_qsa_tests check` (BF16, kv8), `prompt` with `NIBBLER_PICK_PARTS=4 NIBBLER_PICK_WAVE_MIN=512
NIBBLER_PICK_PARTS_MIN=0` (BF16, kv8: partitions on every row past 4,096 groups, including the planted keys at 40,001+:
near-ties, one key, keys near f16's top, infinite f16 keys), `tdecode` (the 11 exactness cases: kv8 with the policy and
`NIBBLER_PICK_PARTS_MIN=0`, kv8 and BF16 with 8 partitions forced), every tdecode / tprompt timing run above (selection
and u of every row and layer, with against without): PASS, 0 differ; the final build again `check` (kv8) and `tdecode`
(policy). The overflow fallback (slot capacity cut to 1/64
in a test build): `tdecode` and the forced `prompt` cases PASS.

## Key8: an int8 copy for the decode bounds (lever 33, 2026-12-21, dropped)

The lever (docs/research/qsa-deep-select.md section 3): fewer bytes per group for the deep selection. Measured first
where a deep decode row's time goes now (`kern_qsa_tests tdecode`, kv8, Key16, master with lever 32), us per layer:
512K 1 / 4 / 8 rows 182.8 / 229.9 / 286.3, of it bound16 133.8 / 136.2 / 143.7, pick 21.2 / 24.2 / 33.5; 1M 1 / 4
rows 313.2 / 367.6, bound16 262.1 / 270.5, pick 24.6 / 27.8; 560-580 candidates per row, 96-136 of them exactly
scored. So past 512K bound16 (264 B per group from DRAM) is half to four fifths of the layer, and an exact copy with
fewer bytes per group was the form to try. The prompt (nsys `tprompt 1048576`, kv8): bound form 3 1.81 ms and pick
0.75 ms per 256-row tile; form 3 is tensor-pipe-bound (section "Keys once per chunk"), an exact int8 bound with f16
queries keeps its mma count, and int8 tensor cores need int8 queries, whose exact bound leaves 2.1-4.7K candidates per
row (the study's section 3): 256 rows x ~3K x 512 B of exact keys per tile is several times the tile's key bytes. A
rough (non-exact) form would change the selection; it was not built.

What was built (exact, in the decode path; code not kept, see below): per group 128 B of int8 codes in fragment order,
8 f16 scales (one per 16 dims, 7 significant bits, at least 2^-14) and the two norms: 152 B per group (380 B per
token, Key16 660). bound16 decoded the codes in registers (byte permute to the f16 1024 + b, one HFMA2 with exact
operands: f16(code x scale) in one rounding) and ran its mma and bound2's error term unchanged with kh = the int8
value, B2 = |k - k8| rounded up plus the f16 rounding; pick's proof is the same. Offline first (a 512K read of
src/ text dumped with `NIBBLER_DUMP_QSA`, attention layers 0 / 4 / 8, 16-48 rows each at 128K-512K): W / L grows
from 0.007-0.01 (f16) to 0.09-0.15, candidates per row 555-571 (f16) against 1.3-2.0K (int8 per 16, max 3.2K;
per 32 1.5-2.8K, max 4.7K; one scale per group 2.9-8.7K, max 17K, over pick's 4,096 cap), and nearly all of them
uncertain: each needs its exact 512-B f32 key, about 1 MB per row and layer whatever the depth.

Measured (`kern_qsa_tests tdecode <ctx> <rows>`, kv8, A = Key16, B = Key8, a graph of 10 layers, A B B A in one
process, ratio of the whole layer B / A; every run PASS, selections and u of every row and layer equal):

| ctx | 1 row | 4 rows | 8 rows |
| --- | --- | --- | --- |
| 131,072, exact scores in pick's CTA | 1.147 | 1.143 | 1.125 |
| 524,288, the same | 0.838 | 0.911 | 0.992 |
| 131,072, exact scores in a kernel of their own | 0.952 | 1.070 | 1.122 |
| 524,288, the same | 0.736 (181.6 -> 133.3 us) | 0.862 | 0.987 |
| 1,048,576, the same | 0.699 (312.5 -> 218.6) | 2 rows 6.76, 4 rows 6.41 | |

bound16 itself drops by 40-42 % (512K 134 -> 80 us, 1M 261 -> 159). The exact scores take it back with rows: at 512K
and 8 rows pick 25 us, the exact kernel 48 us (8 rows x ~2.5K x 512 B, DRAM-bound), the final select ~9 us, together
82 against Key16's 33. At 1M some row of a 2- or 4-row window has more than 4,096 candidates and takes pick's "all" path
(every group scored by one CTA: ~2 ms per layer). Wide copy rounds (128 rows) would add ~128 MB of exact keys per
layer, more than Key16's whole copy even at 1M (69 MB).

Verdict: dropped. It pays only for 1-4 rows past ~300K (0.70-0.86 of the QSA layer at 512K-1M), loses at 8 rows and
at 128K (1.07-1.12), and at 1M needs a new fallback for rows over the candidate cap. A safe form would keep both
copies (+380 B per token in the cache), pick per launch by rows and depth, and add a global-list fallback, for an
estimated +2 % per decode round at 512K (bucket 4: ~0.3 of ~16.4 ms) and +4-5 % at 1M, decode only. The gain is
bounded by the exact f32 rescoring, not by the bound: a coarser copy saves bytes the candidates spend again. The diff
(Key8 copy at commit, bound16<K8>, deferred exact kernel, two-pass gather fallback, tests with `NIBBLER_QSA_KEY8=1` /
`NIBBLER_AB=key8`) was kept outside the repo by the lever's agent; nothing of it is in the code.

## Missing

- `bound`: form 3 (section "Keys once per chunk") keeps the tensor pipe 74 % busy; the rest is the epilogue phases of
  all 4 warps of a scheduler at once (an acc double buffer to overlap mma and epilogue inside a warp needs 16 more
  registers: spills at the 128 cap, qf alone takes 64). Under the power cap the chunk gains little from it anyway;
  fewer mma (fewer bits per product: a new bound proof) or fewer selecting-row bytes in prompt_sel8 would.
- `pick`: per row (32K) loads 0.6, gather 5.2 (key loads 0.8, radix 2.6, classes and compaction), exact 2.2, rank
  1.6, emit 0.7 us, one 1,024-thread CTA per SM, mostly barriers and latency; two smaller CTAs per SM would overlap
  the phases but need the gather's keys in fewer registers (E doubles). At 128K the gather (17.8 us: loading the
  row's 64 KB of bounds 6.4, radix 6.0) dominates (the one-pass gather is only 2 % faster there; past 128K it pays,
  section "Deep rows"; partitions over several CTAs do not help the prompt tiles, section "Partitioned pass in decode
  windows"). `bound`: tensor pipe 35 % busy at 2 CTAs per SM; at 1M it is now twice pick (1.33 vs 0.67 ms
  per tile), both near the DRAM bandwidth with the lb array (128 MB per tile) written and read once.
- One key with a huge norm widens W for its whole tile (M1, M2 are the tile's maxima): every group becomes a
  candidate (correct, but over 4,096 candidates each row scores every group with its own key loads, slower than the
  old one pass); per-group B1, B2 would keep such a key's effect local (see the second round above).
- `prompt_sel` is at ~78 % of the L2 peak in the engine; fewer bytes need int8 KV (A19 stage 2) or shared loads for
  neighbouring rows (below).

- merge not fused into attend (needs a per-(row, head) arrival counter in scratch, a `Layer` field); merge is 10.8 us
  at N=8 (2.6 at N=1). A merge with 4x more, smaller CTAs measured no gain.
- select 17.5 us at 100K (one CTA per row, latency-bound: barrier and load-throttle stalls; dropping 3 of 4 radix
  rounds saves 3.6 us). Next: keep a row's scores in registers across the rounds, finer first histogram.
- score and select cost 3-7 us per layer even when no row selects (launch and PDL chain at N=8).
- Selected prompt rows read their own 2,051 cells (17.4 GB per layer at 32K; ncu: 70% of L2 peak, 98% L2 hits,
  tensor pipe 25%: L2-bound). Shared loads were measured on real text (raw selections of a 128K read, layer 0) and
  not built. Distinct groups of R neighbouring rows over one row's 512 (whole selection): R = 2: 1.33-1.39,
  4: 1.78-1.99, 8: 2.41-2.89, 16: 3.25-4.30 (28K .. 125K). Per 16-group chunk at the same rank (what a chunk-
  synchronous union loads): R = 8: 5.08 of 8, R = 4: 3.03 of 4 (32K): the selections differ by shifts of many
  groups, so rank-aligned unions save little. Exploiting the whole-selection overlap needs a stream in position
  order where a chunk's V stays in shared memory from its first to its last group (a row's chunk spans 28-31 union
  groups for R = 4 on average, p99 64-70, 2 KB each per kv head): a simulation with dense union scoring and a V ring
  of 32 groups (64 KB) gives 0.62-0.70 of today's bytes with 35-45% of the chunks falling back to own loads, and 1.8-
  1.9x the QK tensor work; 48 groups (96 KB) would give 0.47-0.52 but does not fit beside the K stream (99 KB per
  SM). Not worth its complexity on this GPU; int8 KV (A19 stage 2) halves these bytes directly.
- N=1 at 2K-10K still 1.6-1.9x the byte model (attend 15.7 us for 4.2 MB at 2,048); a BF16 KG would halve score bytes
  (format change).

## Memory access of the prompt kernels (2026-12-16, built in 09588c7; tested exact, no speed number of its own)

`prompt_sel8`'s epilogue (`store_sel8_u`) wrote u one value per access with lanes 32 bytes apart (8 store requests
per sector, also 8 gate loads per sector), although each lane holds 8 adjacent dims of each of its two heads. Now
the gates come as two 16-byte loads and u goes out as one 16-byte store (out16, bf16 or f16(bf16)) or two (f32):
the same values and roundings as `store_u`. Needs ld_q, ld_out, ld_out16 multiples of 8 (engine 12,352 / 4,096,
tests 9,856 / 4,096). Covered by `kern_qsa_tests prompt` (kv8 rows) and `forward_tests prompt` identity with kv8.

Checked, not changed: prep's loads and stores are 16 or 32 bytes per lane, contiguous. `prompt_sel` / `prompt_dense`
store u as 8 adjacent dims per instruction and head (half a sector, the other half by the next instruction: 2
requests per sector, against ~2 MB of cell loads per row: negligible). `bound_kernel` (removed 2026-12-22) stored its
f16 bounds as 2-byte values, 8 groups contiguous per row (2 requests per sector; the mma loop dominated);
`bound2_kernel` stores two groups per 4-byte store. `prompt_sel8`'s cell
pieces are whole 128-byte (K) and 64-byte (V) runs per cell; the K exponent words are loaded for both K halves (64 of
2,112 bytes per piece). `commit` copies 16-byte pieces.

## Deep prompt selection on GB10

The engine uses tiles of up to 1,024 rows for KV8 with Key16 when the score stride exceeds 32,768 groups.
Set `NIBBLER_QSA_TILE_ROWS` to `256`, `512` or `1024` before opening the engine to compare tile sizes.
Each 64-row block still slices the key range independently. The slice count stays high enough that even a
single histogram bin containing every group in a slice fits in 16 bits. At a 1,048,576-token context,
1,024 rows reserve 1 GiB of full-score scratch, compared with 256 MiB for 256 rows.

On the production prompt path, a row with more than 32,768 groups can store each nonnegative half code
`x` as a high byte and bits 4 through 7. One lane owns each even-aligned pair, including the final partial pair.
The high-byte plane occupies `ld_scores` bytes at the beginning of the row. The second plane packs two
nibbles per byte, earlier group first. This reduces active bound traffic by 25%. Full FP32 rows remain
available for fallback. Shorter rows, decode, diagnostics that export bounds or candidates, partitioned
selection and unaligned strides keep the 16-bit format. Set `NIBBLER_QSA_BOUND12=0` to disable packing.

For a stored lower endpoint `a = x & ~15`, the exact score lies between `f16(a)` and `U(a | 15)`.
Rounding down preserves order, so the upper byte histogram still identifies the bin containing the budget-th
lower endpoint `L`. The first eligible code in each inclusive upper-bound search rounds down to its bin.
Sure winners must exceed `U(L | 15)`. Uncertain groups are rescored from FP32 keys in the existing order,
with lower group ID winning ties. If a wave outgrows shared memory, the second scan reads the same packed
intervals. Nonfinite width or a candidate list over 4,096 entries triggers the original full-score selection.
