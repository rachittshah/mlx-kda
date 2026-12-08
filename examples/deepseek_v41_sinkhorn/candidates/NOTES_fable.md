# Sinkhorn kernel candidates (Fable)

Machine: Apple M4 Max, 32-core GPU (applegpu_g16s), MLX 0.32.5. Date: 2026-12-08.
All timings come from `bench.py` or `timing.time_many`, inside the shared GPU lock.
Raw output is in `bench_log_fable.txt` in this folder.

## Verdict

Ship `c4_adaptive`. It is correct on all 19 workloads (holdouts included) and on 325 extra
oracle cases plus 7 special checks. In each of the three final benchmark runs it is faster than upstream on all
38 rows (19 workloads, warm and cold) by `min`. Its worst row in any single run is 1.07x. In the
combined table below the speedups run from 1.16x to 39x.

| workload (warm, min us) | upstream | c4_adaptive | speedup |
|---|---:|---:|---:|
| HC4_N1_IT20 (shipping config, decode) | 4.8 | 3.8 | 1.26x |
| HC4_N1024_IT20 | 8.8 | 4.0 | 2.2x |
| HC4_N16384_IT20 (shipping config, prefill) | 123 | 4.3 | 28x |
| HC8_N16384_IT10 | 239 | 15.2 | 15.7x |
| HC16_N1024_IT10 | 46.0 | 4.5 | 10.2x |
| HC16_N16384_IT10 | 1056 | 84.5 | 12.5x |
| HC32_N129_IT4 (holdout) | 39.4 | 4.3 | 9.1x |

About half of the workloads sit at the launch floor (about 5 us per call for upstream), where
the kernel body hardly matters. There c4 gains 1.16x to 1.3x, which is about 1 us per call.
Roughly 0.3 us of that is the two reshape nodes the c4 wrapper no longer builds (measured A/B).
I did not isolate the rest. It also shows up in c1, which keeps upstream's kernel structure but
has the new wrapper, and not in c7, which keeps upstream's wrapper. Float4 against scalar loads
does not explain it (measured A/B at the floor). The large gains are on the shapes that are
compute bound in upstream.

I did not edit `kernels.py` (it is outside the folder I was allowed to touch). To ship, point
`kernels.sinkhorn_positional` at `candidates/c4_adaptive.py:sinkhorn`.

## What I found

1. **MLX 0.32.5 does not compile custom kernels with fast math.** The brief says Metal uses fast
   math by default. The `mx.fast.metal_kernel` docstring in this build says the default
   `math_mode` is `"safe"`, and the measurements agree: upstream matches the IEEE oracle bit for
   bit on every HC=4 workload (error 0.0e+00), and `1.0f / x` costs the same as
   `precise::divide(1.0f, x)`. So upstream's `m[k] / d` is a correctly rounded division, and so is
   a plain `1.0f / x` reciprocal. Writing the reciprocal as `fast::divide(1.0f, x)` is 1.2x to 1.6x
   faster on compute bound shapes and leaves the rest of the kernel in safe math. The error does
   not change in any way that matters (3.0e-07 against 2.4e-07 max abs).
2. **The division is not upstream's main cost.** Changing only the arithmetic (c1, c7) gains 1.0x
   to 1.9x. The main cost is the run time index select `rows ? a * HC + b : b * HC + a` into
   `float m[HC * HC]`. It stops the compiler from keeping the matrix in registers. Separate row
   and column passes with static indexing, with the matrix in float4 values, gain 6x to 39x at
   N=16384 for HC=4 and HC=8 with no cooperation between threads at all.
3. **A thread can hold about 64 floats (16 float4 values) before it slows down.** At 128 floats
   per thread the HC=16 kernel is 3x slower than at 64, and at 256 floats it is back to upstream
   speed. This is where cooperative lanes pay off: HC=16 and HC=32 matrices are split over 4 and
   16 lanes so that each lane stays at 64 floats.
4. **More lanes than needed is slower, not faster.** Every extra lane per matrix adds
   `simd_shuffle_xor` work and repeated reciprocals. For HC=4 at N=16384 the one thread layout
   takes 4.3 us, one row per lane 6.8 us, one element per lane 13.6 us. At small N every layout
   is at the launch floor, so the extra parallelism buys nothing there.
5. **Two reshape nodes cost about 0.3 us per call.** The kernels index the flat buffer, so the
   wrapper passes `comb` with its batch shape and asks for the output in that shape. That takes
   the launch bound rows from about 4.25 us to about 3.9 us.
6. **Things that made no measurable difference:** threadgroup size (32, 256, 1024), float4 loads
   and stores against four scalar loads and stores in the same lane layout, and the `relaxed` or
   `fast` math mode once the reciprocal already uses `fast::divide`.

## Candidates

All candidates use the upstream half step order (columns, then rows and columns `iters - 1`
times) and return float32 in the shape of `comb`. Files c2 to c6 share one Metal source
generator, copied into each file so that every candidate is self-contained. They differ only in
the layout table and the reciprocal at the bottom of the file. The generator splits a matrix of
HC x HC floats over `L = HC*HC / E` neighbouring lanes of one 32-lane simdgroup, `E` floats per
lane in row-major order, so lane `slot` loads and stores floats `[slot*E, slot*E + E)` as float4.
Sums that cross lanes are `simd_shuffle_xor` butterflies on registers. There is no threadgroup
memory and no barrier. The grid is rounded up so every simdgroup is full. Lanes past the end run
the same shuffles on a copy of matrix 0 and skip the store. The lane index comes from
`threadgroup_position_in_grid`, `simdgroup_index_in_threadgroup` and `thread_index_in_simdgroup`,
not from `thread_position_in_grid`. A one-launch probe at import checks that simdgroups have 32
lanes, and the scalar fallback is used if they do not.

**c1_recip_scalar (reject).** Upstream's layout and loop, kept exactly, with two changes: each
sum is followed by one `1.0f / (s + e)` and HC multiplies in place of HC divisions, and the
matrix is loaded and stored as float4. This isolates the arithmetic change. Result: 1.2x to 1.9x
faster where upstream is compute bound (HC4_N16384_IT20 warm 91.7 us against 123 us, HC8_N16384
123 us against 239 us), and no gain on HC16_N16384 (1064 us against 1056 us). It leaves the
real problem in place: the matrix still lives in a stack array behind a run time index select.
Rejected because c4 is 8x to 21x faster on those three rows.

**c2_row_per_lane (reject).** One lane per matrix row (`E = HC`), HC lanes per matrix. Row sums
are local to the lane. Column sums are a `log2(HC)` step `simd_shuffle_xor` butterfly on the
lane's float4 values, after which every lane of the matrix holds all HC column sums. Correct
everywhere, and it beats upstream on every row in two of three runs (worst 0.94x by min on a launch bound row in the noisy run). HC4_N16384_IT20 warm 6.8 us (18x),
HC8_N16384 33.6 us (7.1x), HC16_N16384 121 us (8.7x), HC32_N129 4.4 us (8.9x). Rejected because
it uses more lanes than HC=4, 8 and 16 need: on those three N=16384 rows c4 is 1.4x to 2.2x
faster warm. For HC=8 cold it ties c4 (32.8 us against 29.7 us).

**c3_elem_per_lane (reject).** As many lanes per matrix as one simdgroup allows: HC=4 uses 16
lanes with one float each, HC=8 uses 32 lanes with 2 floats each, HC=16 uses 32 lanes with 8
floats each. Row sums and column sums are both shuffle butterflies (low lane bits walk along a
row, high lane bits walk down a column). HC=32 cannot go below one row per lane in a 32-lane
simdgroup, so it uses the c2 layout there. Correct everywhere. It is the slowest cooperative
layout at large N: HC4_N16384_IT20 warm 13.6 us (9x), HC8_N16384 38.4 us (6.2x), HC16_N16384 139
us (7.6x), and 214 us against c4's 130 us for HC16_N16384 cold. Rejected: it does the most
shuffles and the most repeated reciprocals, and the extra parallelism does not help at small N
because those shapes are launch bound.

**c4_adaptive (ship).** Keeps 16 to 64 floats per lane: HC=4 one thread per matrix (16 floats),
HC=8 two lanes per matrix (4 rows each), HC=16 four lanes per matrix (4 rows each), HC=32
sixteen lanes per matrix (2 rows each). The reciprocal is `fast::divide(1.0f, s + e)`. The
wrapper builds no reshape nodes. HC that is not a power of two, HC below 4 and HC above 32 use
the scalar fallback: one thread per matrix, `float m[HC * HC]`, separate row and column passes
with static indexing, the same reciprocal, float4 loads when HC*HC is divisible by 4. fp16 and
bf16 inputs are read element by element and converted to float in the kernel. Result: faster
than upstream on all 38 rows by min in each of the three final runs (worst row 1.07x, 1.16x and
1.15x). By median, two launch bound rows in the noisiest run (run 2) were slower (worst 0.91x,
HC8_N73_IT7 warm), and none in runs 3 and 4. Max abs error 3.0e-07, which is 0.01 of the
tolerance. First call (Metal compile) takes 50 to 90 ms per (HC, ITERS), about the same as
upstream (64 to 76 ms).

**c5_vec_thread (reject).** One thread per matrix for every HC, with the three scalar-code fixes
and no cooperation: static row and column passes, the matrix in HC*HC/4 float4 values, one
`fast::divide` reciprocal per sum. For HC=4 this is the kernel c4 uses, and for HC=8 it is within
noise of c4 warm (15.2 us against 15.2 us) and behind it cold (36.6 us against 29.7 us). It
fails for larger HC: HC=16 needs 64 float4 values per thread and runs at upstream speed (1022 us
against 1056 us warm, 0.88x cold), and HC32_N129 cold is 0.68x. Its first call for HC=32 takes
about 1 second to compile. Rejected: slower than upstream on HC=32 cold and no gain on HC=16.

**c6_adaptive_ieee (reject, keep as an option).** The c4 layouts and wrapper with the reciprocal
written as `1.0f / (s + e)`, which is a correctly rounded division in MLX's safe math mode.
Correct everywhere and never slower than upstream by min in the three final runs. It is slower
than c4 where the kernel
is compute bound: HC4_N16384_IT20 warm 6.2 us against 4.3 us, HC8_N16384 21.5 us against 15.2
us, HC16_N16384 126 us against 84.5 us. Its error against the oracle is not lower than c4's
(3.0e-07 for both), so the IEEE reciprocal buys no accuracy here. Use it only if a correctly
rounded reciprocal is a hard requirement.

**c7_upstream_fastdiv (reject).** Upstream's Metal source with one token changed:
`m[k] = m[k] / d` becomes `m[k] = fast::divide(m[k], d)`. Upstream's wrapper is kept too. This
measures the IEEE division alone. Result: 1.3x to 1.6x on the compute bound HC=4 and HC=8
rows, nothing at the launch floor, and it lost to upstream by min on 8 to 10 of 38 rows in each run
(worst 0.72x on HC16_N16384 warm in run 2). Rejected. It shows that the division is a small part
of upstream's cost.

## Results

Three full runs of `bench.py --candidates --no-kernels` on the files as shipped (runs 2, 3 and 4
in the log). Each cell is the smallest `min` over the three runs, then the median of the three
per-run `median` values. The speedup tables divide the baseline `min` by the candidate `min`.
Generated by `table_fable.py --tag final`.

### Warm, microseconds per call (min / median)

| workload | baseline | c1_recip_scalar | c2_row_per_lane | c3_elem_per_lane | c4_adaptive | c5_vec_thread | c6_adaptive_ieee | c7_upstream_fastdiv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HC4_N1_IT20 | 4.8 / 5.1 | 4.1 / 4.3 | 3.9 / 4.1 | 3.9 / 4.1 | 3.8 / 4.0 | 3.9 / 4.0 | 3.9 / 4.0 | 4.7 / 5.0 |
| HC4_N32_IT20 | 5.1 / 5.2 | 4.2 / 4.4 | 4.1 / 4.2 | 4.1 / 4.2 | 4.0 / 4.1 | 4.0 / 4.1 | 4.0 / 4.1 | 5.0 / 5.1 |
| HC4_N1024_IT20 | 8.8 / 11.3 | 6.4 / 7.7 | 4.2 / 4.4 | 4.2 / 4.3 | 4.0 / 4.2 | 3.9 / 4.2 | 4.0 / 4.2 | 6.5 / 8.7 |
| HC4_N16384_IT20 | 123 / 234 | 91.7 / 169 | 6.8 / 12.6 | 13.6 / 24.3 | 4.3 / 7.6 | 4.2 / 7.5 | 6.2 / 11.5 | 89.6 / 182 |
| HC4_N32_IT5 | 4.9 / 5.2 | 4.2 / 4.4 | 4.1 / 4.3 | 4.1 / 4.3 | 3.9 / 4.2 | 3.9 / 4.2 | 3.9 / 4.2 | 4.8 / 5.1 |
| HC4_N1024_IT5 | 5.0 / 6.2 | 4.2 / 4.6 | 4.1 / 4.4 | 4.1 / 4.3 | 4.0 / 4.2 | 3.9 / 4.1 | 4.0 / 4.2 | 5.0 / 5.6 |
| HC4_N16384_IT5 | 27.9 / 67.0 | 20.6 / 48.1 | 4.4 / 5.2 | 8.7 / 13.8 | 4.2 / 4.5 | 4.1 / 4.3 | 4.1 / 4.5 | 20.3 / 46.3 |
| HC8_N32_IT10 | 5.1 / 5.7 | 4.3 / 4.6 | 4.1 / 4.3 | 4.1 / 4.4 | 4.1 / 4.3 | 4.0 / 4.2 | 4.1 / 4.4 | 5.0 / 5.2 |
| HC8_N1024_IT10 | 8.6 / 15.8 | 5.5 / 8.7 | 4.2 / 4.4 | 4.2 / 4.7 | 4.2 / 4.4 | 4.0 / 4.3 | 4.3 / 4.5 | 5.7 / 9.8 |
| HC8_N16384_IT10 | 239 / 354 | 123 / 189 | 33.6 / 36.5 | 38.4 / 54.7 | 15.2 / 19.2 | 15.2 / 20.8 | 21.5 / 32.7 | 147 / 246 |
| HC16_N32_IT10 | 5.9 / 11.8 | 4.5 / 6.5 | 4.2 / 4.5 | 4.1 / 4.3 | 4.2 / 4.4 | 4.3 / 4.7 | 4.2 / 4.4 | 5.2 / 7.3 |
| HC16_N1024_IT10 | 46.0 / 76.9 | 42.5 / 70.3 | 4.6 / 11.1 | 4.4 / 14.8 | 4.5 / 8.0 | 35.5 / 60.8 | 4.5 / 8.8 | 42.6 / 76.3 |
| HC16_N16384_IT10 | 1056 / 1763 | 1064 / 1276 | 121 / 172 | 139 / 197 | 84.5 / 121 | 1022 / 1350 | 126 / 178 | 1198 / 1612 |
| HC4_N73_IT7 | 5.0 / 5.2 | 4.2 / 4.4 | 4.1 / 4.4 | 4.1 / 4.3 | 4.0 / 4.2 | 4.0 / 4.2 | 4.0 / 4.2 | 4.9 / 5.2 |
| HC8_N73_IT7 | 5.4 / 10.9 | 4.4 / 9.0 | 4.1 / 9.3 | 4.1 / 11.8 | 4.1 / 12.0 | 4.0 / 10.0 | 4.2 / 10.3 | 5.0 / 10.6 |
| HC16_N73_IT7 | 9.3 / 15.2 | 5.5 / 10.1 | 4.3 / 4.4 | 4.2 / 4.4 | 4.3 / 4.5 | 4.5 / 6.2 | 4.3 / 4.6 | 6.8 / 9.8 |
| HC4_N5000_IT1 | 5.2 / 5.3 | 4.4 / 4.6 | 4.3 / 4.6 | 4.4 / 9.9 | 4.1 / 4.4 | 4.1 / 4.4 | 4.0 / 4.4 | 5.1 / 5.3 |
| HC6_N300_IT3 | 5.2 / 5.4 | 4.3 / 4.5 | 4.0 / 4.3 | 4.0 / 4.3 | 4.1 / 4.2 | 4.0 / 4.3 | 4.0 / 4.3 | 5.0 / 5.3 |
| HC32_N129_IT4 | 39.4 / 54.0 | 26.8 / 39.5 | 4.4 / 6.8 | 4.3 / 6.6 | 4.3 / 6.7 | 31.9 / 43.1 | 4.5 / 7.1 | 28.5 / 42.4 |

### Cold, microseconds per call (min / median)

| workload | baseline | c1_recip_scalar | c2_row_per_lane | c3_elem_per_lane | c4_adaptive | c5_vec_thread | c6_adaptive_ieee | c7_upstream_fastdiv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HC4_N1_IT20 | 5.4 / 5.5 | 4.7 / 4.8 | 4.5 / 4.7 | 4.6 / 4.7 | 4.4 / 4.5 | 4.3 / 4.5 | 4.4 / 4.6 | 5.4 / 5.6 |
| HC4_N32_IT20 | 5.4 / 5.7 | 4.8 / 5.0 | 4.6 / 4.8 | 4.7 / 4.8 | 4.5 / 4.6 | 4.5 / 4.7 | 4.5 / 4.6 | 5.5 / 5.7 |
| HC4_N1024_IT20 | 8.0 / 8.9 | 6.0 / 6.7 | 4.5 / 4.8 | 4.6 / 4.8 | 4.4 / 4.5 | 4.4 / 4.5 | 4.4 / 4.5 | 6.2 / 6.8 |
| HC4_N16384_IT20 | 235 / 274 | 150 / 187 | 11.0 / 13.0 | 20.6 / 28.8 | 6.0 / 9.9 | 6.1 / 11.3 | 11.0 / 19.8 | 178 / 289 |
| HC4_N32_IT5 | 5.6 / 5.7 | 4.8 / 5.0 | 4.7 / 4.8 | 4.6 / 4.8 | 4.5 / 4.8 | 4.5 / 4.7 | 4.5 / 4.7 | 5.6 / 5.7 |
| HC4_N1024_IT5 | 5.5 / 5.6 | 4.7 / 4.9 | 4.6 / 4.7 | 4.6 / 4.7 | 4.4 / 4.7 | 4.2 / 4.6 | 4.4 / 4.6 | 5.6 / 5.8 |
| HC4_N16384_IT5 | 37.2 / 75.4 | 30.5 / 46.4 | 5.9 / 6.7 | 11.2 / 13.8 | 5.6 / 5.7 | 5.6 / 6.0 | 5.6 / 8.1 | 50.5 / 93.4 |
| HC8_N32_IT10 | 5.5 / 5.7 | 4.8 / 4.9 | 4.7 / 4.8 | 4.7 / 4.8 | 4.6 / 4.8 | 4.6 / 4.7 | 4.7 / 4.8 | 5.5 / 5.6 |
| HC8_N1024_IT10 | 10.4 / 19.5 | 6.5 / 12.1 | 4.5 / 6.4 | 4.4 / 6.3 | 4.5 / 5.9 | 4.3 / 5.0 | 4.4 / 5.2 | 7.2 / 12.4 |
| HC8_N16384_IT10 | 297 / 338 | 163 / 186 | 32.8 / 41.4 | 53.9 / 81.3 | 29.7 / 49.2 | 36.6 / 58.3 | 50.6 / 59.5 | 243 / 291 |
| HC16_N32_IT10 | 5.5 / 5.9 | 4.7 / 4.8 | 4.7 / 4.8 | 4.6 / 4.7 | 4.6 / 4.8 | 4.6 / 4.8 | 4.7 / 4.8 | 5.5 / 6.6 |
| HC16_N1024_IT10 | 95.3 / 132 | 69.9 / 76.3 | 7.5 / 9.8 | 10.0 / 13.7 | 6.0 / 15.1 | 83.1 / 114 | 9.1 / 16.2 | 85.2 / 137 |
| HC16_N16384_IT10 | 1139 / 1917 | 1083 / 1327 | 132 / 206 | 214 / 285 | 130 / 195 | 1291 / 1610 | 120 / 166 | 1177 / 1628 |
| HC4_N73_IT7 | 5.5 / 5.7 | 4.8 / 5.0 | 4.8 / 4.8 | 4.7 / 4.9 | 4.5 / 4.8 | 4.5 / 4.7 | 4.5 / 4.8 | 5.5 / 5.8 |
| HC8_N73_IT7 | 5.5 / 6.9 | 4.8 / 6.3 | 4.7 / 5.8 | 4.7 / 5.5 | 4.7 / 5.6 | 4.5 / 5.6 | 4.7 / 5.5 | 5.6 / 6.3 |
| HC16_N73_IT7 | 6.5 / 9.2 | 4.7 / 7.2 | 4.6 / 6.8 | 4.7 / 7.2 | 4.8 / 7.1 | 4.7 / 7.3 | 4.7 / 6.9 | 5.5 / 8.0 |
| HC4_N5000_IT1 | 5.3 / 5.6 | 4.6 / 4.9 | 4.5 / 5.2 | 4.5 / 8.1 | 4.3 / 4.8 | 4.3 / 4.8 | 4.3 / 5.1 | 5.3 / 6.2 |
| HC6_N300_IT3 | 5.4 / 5.7 | 4.7 / 4.9 | 4.5 / 4.7 | 4.5 / 4.8 | 4.5 / 4.8 | 4.5 / 4.7 | 4.5 / 5.0 | 5.4 / 6.2 |
| HC32_N129_IT4 | 38.5 / 54.0 | 38.1 / 46.1 | 5.2 / 6.4 | 4.6 / 5.5 | 4.6 / 5.3 | 56.9 / 64.8 | 5.1 / 7.2 | 43.3 / 49.2 |

### Warm speedup over baseline (baseline min / candidate min)

| workload | c1_recip_scalar | c2_row_per_lane | c3_elem_per_lane | c4_adaptive | c5_vec_thread | c6_adaptive_ieee | c7_upstream_fastdiv |
|---|---:|---:|---:|---:|---:|---:|---:|
| HC4_N1_IT20 | 1.17x | 1.22x | 1.22x | 1.26x | 1.24x | 1.23x | 1.01x |
| HC4_N32_IT20 | 1.21x | 1.24x | 1.24x | 1.28x | 1.29x | 1.29x | 1.02x |
| HC4_N1024_IT20 | 1.37x | 2.11x | 2.11x | 2.21x | 2.24x | 2.23x | 1.35x |
| HC4_N16384_IT20 | 1.34x | 18.04x | 9.05x | 28.48x | 28.95x | 19.84x | 1.37x |
| HC4_N32_IT5 | 1.17x | 1.19x | 1.19x | 1.24x | 1.24x | 1.25x | 1.01x |
| HC4_N1024_IT5 | 1.21x | 1.22x | 1.23x | 1.26x | 1.28x | 1.28x | 1.01x |
| HC4_N16384_IT5 | 1.36x | 6.33x | 3.20x | 6.68x | 6.74x | 6.78x | 1.38x |
| HC8_N32_IT10 | 1.18x | 1.25x | 1.24x | 1.24x | 1.26x | 1.24x | 1.02x |
| HC8_N1024_IT10 | 1.55x | 2.06x | 2.03x | 2.01x | 2.11x | 2.01x | 1.51x |
| HC8_N16384_IT10 | 1.94x | 7.09x | 6.21x | 15.72x | 15.66x | 11.09x | 1.62x |
| HC16_N32_IT10 | 1.31x | 1.41x | 1.44x | 1.40x | 1.37x | 1.40x | 1.12x |
| HC16_N1024_IT10 | 1.08x | 10.09x | 10.48x | 10.23x | 1.29x | 10.14x | 1.08x |
| HC16_N16384_IT10 | 0.99x | 8.72x | 7.61x | 12.50x | 1.03x | 8.36x | 0.88x |
| HC4_N73_IT7 | 1.17x | 1.21x | 1.20x | 1.24x | 1.25x | 1.24x | 1.01x |
| HC8_N73_IT7 | 1.24x | 1.32x | 1.33x | 1.31x | 1.34x | 1.29x | 1.08x |
| HC16_N73_IT7 | 1.67x | 2.16x | 2.20x | 2.17x | 2.07x | 2.16x | 1.36x |
| HC4_N5000_IT1 | 1.17x | 1.20x | 1.16x | 1.25x | 1.27x | 1.28x | 1.02x |
| HC6_N300_IT3 | 1.20x | 1.28x | 1.29x | 1.28x | 1.30x | 1.29x | 1.04x |
| HC32_N129_IT4 | 1.47x | 8.93x | 9.05x | 9.07x | 1.23x | 8.83x | 1.38x |

### Cold speedup over baseline (baseline min / candidate min)

| workload | c1_recip_scalar | c2_row_per_lane | c3_elem_per_lane | c4_adaptive | c5_vec_thread | c6_adaptive_ieee | c7_upstream_fastdiv |
|---|---:|---:|---:|---:|---:|---:|---:|
| HC4_N1_IT20 | 1.17x | 1.21x | 1.19x | 1.24x | 1.25x | 1.23x | 1.00x |
| HC4_N32_IT20 | 1.14x | 1.18x | 1.17x | 1.22x | 1.21x | 1.22x | 0.99x |
| HC4_N1024_IT20 | 1.33x | 1.75x | 1.73x | 1.81x | 1.82x | 1.82x | 1.28x |
| HC4_N16384_IT20 | 1.57x | 21.38x | 11.40x | 39.03x | 38.65x | 21.32x | 1.32x |
| HC4_N32_IT5 | 1.17x | 1.19x | 1.21x | 1.24x | 1.25x | 1.24x | 1.01x |
| HC4_N1024_IT5 | 1.15x | 1.18x | 1.20x | 1.24x | 1.29x | 1.24x | 0.98x |
| HC4_N16384_IT5 | 1.22x | 6.31x | 3.34x | 6.66x | 6.63x | 6.61x | 0.74x |
| HC8_N32_IT10 | 1.14x | 1.17x | 1.17x | 1.19x | 1.20x | 1.17x | 1.00x |
| HC8_N1024_IT10 | 1.61x | 2.34x | 2.36x | 2.33x | 2.41x | 2.35x | 1.44x |
| HC8_N16384_IT10 | 1.83x | 9.08x | 5.52x | 10.02x | 8.12x | 5.88x | 1.22x |
| HC16_N32_IT10 | 1.16x | 1.17x | 1.20x | 1.18x | 1.18x | 1.17x | 1.00x |
| HC16_N1024_IT10 | 1.36x | 12.76x | 9.55x | 15.76x | 1.15x | 10.45x | 1.12x |
| HC16_N16384_IT10 | 1.05x | 8.63x | 5.31x | 8.78x | 0.88x | 9.47x | 0.97x |
| HC4_N73_IT7 | 1.14x | 1.15x | 1.17x | 1.21x | 1.21x | 1.21x | 0.99x |
| HC8_N73_IT7 | 1.15x | 1.17x | 1.18x | 1.16x | 1.21x | 1.16x | 0.98x |
| HC16_N73_IT7 | 1.39x | 1.41x | 1.40x | 1.37x | 1.38x | 1.38x | 1.19x |
| HC4_N5000_IT1 | 1.16x | 1.17x | 1.19x | 1.23x | 1.24x | 1.24x | 1.00x |
| HC6_N300_IT3 | 1.16x | 1.21x | 1.20x | 1.20x | 1.21x | 1.21x | 1.01x |
| HC32_N129_IT4 | 1.01x | 7.48x | 8.45x | 8.34x | 0.68x | 7.61x | 0.89x |

### Per run: rows where a candidate is slower than baseline, and its worst row

| run | impl | rows | slower by min | slower by median | worst min speedup | worst median speedup |
|---|---|---:|---:|---:|---|---|
| 2 | c1_recip_scalar | 38 | 2 | 1 | 0.85x (HC16_N16384_IT10 warm) | 0.84x (HC8_N32_IT10 warm) |
| 2 | c2_row_per_lane | 38 | 1 | 2 | 0.94x (HC4_N32_IT5 warm) | 0.87x (HC6_N300_IT3 cold) |
| 2 | c3_elem_per_lane | 38 | 1 | 3 | 0.80x (HC4_N5000_IT1 cold) | 0.69x (HC4_N5000_IT1 cold) |
| 2 | c4_adaptive | 38 | 0 | 2 | 1.07x (HC8_N73_IT7 warm) | 0.91x (HC8_N73_IT7 warm) |
| 2 | c5_vec_thread | 38 | 2 | 2 | 0.73x (HC16_N16384_IT10 warm) | 0.82x (HC32_N129_IT4 cold) |
| 2 | c6_adaptive_ieee | 38 | 0 | 0 | 1.00x (HC16_N32_IT10 cold) | 1.06x (HC8_N73_IT7 warm) |
| 2 | c7_upstream_fastdiv | 38 | 8 | 1 | 0.72x (HC16_N16384_IT10 warm) | 0.90x (HC4_N5000_IT1 cold) |
| 3 | c1_recip_scalar | 38 | 0 | 0 | 1.01x (HC32_N129_IT4 cold) | 1.13x (HC4_N32_IT20 cold) |
| 3 | c2_row_per_lane | 38 | 0 | 0 | 1.15x (HC4_N73_IT7 cold) | 1.17x (HC4_N73_IT7 cold) |
| 3 | c3_elem_per_lane | 38 | 0 | 0 | 1.14x (HC4_N73_IT7 cold) | 1.16x (HC4_N73_IT7 cold) |
| 3 | c4_adaptive | 38 | 0 | 0 | 1.16x (HC8_N73_IT7 cold) | 1.17x (HC8_N73_IT7 cold) |
| 3 | c5_vec_thread | 38 | 2 | 1 | 0.61x (HC32_N129_IT4 cold) | 0.80x (HC32_N129_IT4 cold) |
| 3 | c6_adaptive_ieee | 38 | 0 | 0 | 1.17x (HC8_N32_IT10 cold) | 1.15x (HC8_N73_IT7 cold) |
| 3 | c7_upstream_fastdiv | 38 | 10 | 5 | 0.74x (HC4_N16384_IT5 cold) | 0.94x (HC32_N129_IT4 cold) |
| 4 | c1_recip_scalar | 38 | 0 | 0 | 1.07x (HC32_N129_IT4 cold) | 1.07x (HC16_N1024_IT10 warm) |
| 4 | c2_row_per_lane | 38 | 0 | 0 | 1.15x (HC4_N73_IT7 cold) | 1.15x (HC4_N5000_IT1 cold) |
| 4 | c3_elem_per_lane | 38 | 0 | 1 | 1.15x (HC8_N32_IT10 cold) | 0.54x (HC4_N5000_IT1 warm) |
| 4 | c4_adaptive | 38 | 0 | 0 | 1.15x (HC8_N32_IT10 cold) | 1.15x (HC8_N32_IT10 cold) |
| 4 | c5_vec_thread | 38 | 1 | 1 | 0.80x (HC32_N129_IT4 cold) | 0.85x (HC32_N129_IT4 cold) |
| 4 | c6_adaptive_ieee | 38 | 0 | 0 | 1.14x (HC8_N32_IT10 cold) | 1.15x (HC6_N300_IT3 cold) |
| 4 | c7_upstream_fastdiv | 38 | 9 | 9 | 0.80x (HC16_N1024_IT10 cold) | 0.81x (HC4_N16384_IT5 cold) |

### Accuracy against the FP32 oracle (worst case over all workloads and runs)

| impl | max abs error | max error / tolerance | workload of the worst case |
|---|---:|---:|---|
| baseline | 2.4e-07 | 0.00 | HC8_N16384_IT10 |
| c1_recip_scalar | 2.4e-07 | 0.01 | HC4_N1024_IT20 |
| c2_row_per_lane | 3.0e-07 | 0.01 | HC4_N16384_IT20 |
| c3_elem_per_lane | 3.6e-07 | 0.01 | HC16_N16384_IT10 |
| c4_adaptive | 3.0e-07 | 0.01 | HC4_N16384_IT20 |
| c5_vec_thread | 3.0e-07 | 0.01 | HC4_N16384_IT20 |
| c6_adaptive_ieee | 3.0e-07 | 0.01 | HC16_N16384_IT10 |
| c7_upstream_fastdiv | 2.4e-07 | 0.01 | HC4_N16384_IT20 |

## Layout sweeps

`sweep_fable.py` builds variants from the c4 generator and times them round-robin with the
baseline through `timing.time_many`. `E` is the number of floats per lane, so a matrix uses
`HC*HC / E` lanes. All numbers are `min` microseconds from the `===== sweep` sections of the
log, with the `fast::divide` reciprocal. "scalar" is the any-HC fallback kernel.

| HC=16, N=16384, IT10 | E=8 | E=16 | E=32 | E=64 | E=128 | E=256 | scalar | baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lanes per matrix | 32 | 16 | 8 | 4 | 2 | 1 | 1 | 1 |
| warm | 173 | 130 | 95.7 | 84.1 | 267 | 1041 | 1104 | 1193 |
| cold | 203 | 203 | 146 | 129 | 383 | 1255 | 1418 | 1867 |

| HC=8, N=16384, IT10 | E=8 | E=16 | E=32 | E=64 | scalar | baseline |
|---|---:|---:|---:|---:|---:|---:|
| lanes per matrix | 8 | 4 | 2 | 1 | 1 | 1 |
| warm | 20.7 | 14.3 | 12.3 | 12.7 | 31.4 | 134 |
| cold | 33.4 | 26.5 | 30.8 | 41.3 | 47.5 | 178 |

| HC=4, N=131072, IT20 | E=1 | E=2 | E=4 | E=8 | E=16 | scalar | baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| lanes per matrix | 16 | 8 | 4 | 2 | 1 | 1 | 1 |
| warm | 129 | 98.6 | 107 | 82.0 | 77.1 | 68.7 | 990 |

| HC=32, N=2048, IT10 | E=32 | E=64 | E=128 | E=256 | scalar | baseline |
|---|---:|---:|---:|---:|---:|---:|
| lanes per matrix | 32 | 16 | 8 | 4 | 1 | 1 |
| warm | 133 | 82.1 | 190 | 476 | 1159 | 1355 |

How c4's table was picked from this:

* HC=16 and HC=32: E=64 is the fastest in every sweep.
* HC=8: E=32 and E=64 tie warm. Cold, E=64 (one thread per matrix) is 34% slower in the logged
  sweep (41.3 us against 30.8 us). Two earlier sweeps that I did not save to the log pointed the
  same way at N=16384 and N=65536 and the other way at N=4096. The three final bench runs agree
  with the logged sweep: HC8_N16384 cold is 29.7 us for c4 (E=32) and 36.6 us for c5 (E=64).
  So c4 uses E=32. E=16 is as good as E=32 cold and a little slower warm.
* HC=4: E=16 (one thread per matrix) and the scalar fallback are within noise of each other.
  Both keep the 16 floats in registers. c4 uses E=16.

Other knobs, same tool:

| reciprocal, default (safe) math mode | `1.0f / x` | `fast::divide(1.0f, x)` | `precise::divide(1.0f, x)` |
|---|---:|---:|---:|
| HC=4, N=131072, IT20, E=16, warm (15 rounds) | 48.7 | 30.8 | 48.2 |
| HC=16, N=16384, IT10, E=64, warm (15 rounds) | 76.4 | 64.5 | 66.7 |

| math mode, HC=16, N=16384, E=64, warm | default (safe) | relaxed | fast |
|---|---:|---:|---:|
| `1.0f / x` | 121 | 66.7 | 79.0 |
| `fast::divide(1.0f, x)` | 65.8 | 71.4 | 83.6 |

The `relaxed` and `fast` math modes make a plain `1.0f / x` as fast as `fast::divide`, and add
nothing on top of it. c4 stays in the default safe mode and uses `fast::divide` for the
reciprocal only, so nothing else in the kernel is reordered. The HC=16 shape is memory bound,
so its numbers move by 20% between runs. The HC=4 row is the cleaner measurement.

| wrapper, HC=4, IT20, E=16, warm | with two reshape nodes | no reshape |
|---|---:|---:|
| N=1 | 4.23 | 3.88 |
| N=32 | 4.30 | 4.01 |

| HC=16, N=16384, E=64, warm | threadgroup 32 | threadgroup 256 | threadgroup 1024 |
|---|---:|---:|---:|
| float4 loads and stores | 66.7 | 66.4 | 67.1 |
| scalar loads and stores | 67.3 | 68.7 | 67.7 |

## Accuracy notes

* Tolerance is atol 1e-5 plus rtol 1e-4 against the FP32 oracle (CPU, IEEE division).
* Upstream: max abs error 2.4e-07. It is bit identical to the oracle on every HC=4 and HC=6
  workload (0.0e+00).
* c4_adaptive: max abs error 3.0e-07 over all workloads and runs. That is 0.01 of the tolerance
  at the worst element (HC4_N16384_IT20). No candidate went above 3.6e-07 (c3 on
  HC16_N16384_IT10) or above 0.01 of the tolerance.
* The reciprocal multiply and `fast::divide` each add an error of the order of one float32
  rounding step per half step. Sinkhorn steps renormalize, so the error does not grow in
  proportion to the iteration count. For c4, one column pass (HC4_N5000_IT1) gives 1.8e-07, 5
  iterations give 1.8e-07 and 20 iterations give 3.0e-07 (both HC=4, N=16384).
* `precise::divide` was not needed.
* The cooperative layouts add in a different order from upstream (balanced trees and xor
  butterflies). Every lane of a matrix gets the same bits for a shared sum, because float
  addition is commutative and each lane adds the same pairs.
* `verify_fable.py` runs 325 oracle cases per candidate with no failures (worst 0.0058 of the
  tolerance for c4): every workload with two seeds, N from 1 to 4097 around the 32 and 256 lane
  boundaries with iters 1, 2 and 7, extra batch dimensions, a bare [HC, HC] matrix, fp16 and
  bf16 inputs, views at a buffer offset (including one that is not 16-byte aligned), transposed,
  strided and broadcast views, and HC of 1, 2, 3, 5, 6, 12 and 64 for the fallback.
* It also applies the special cases of `../test_sinkhorn.py` to every candidate, and all pass:
  max abs error below 2e-6 on peaked inputs (logits scaled by 4), agreement with the upstream
  kernel at atol 1e-6 and rtol 1e-5, empty input, `iters=0` (one column pass, as upstream) and a
  CPU default device (upstream's non-Metal loop, float32 output).
* One assertion in `../test_sinkhorn.py` cannot pass for any implementation:
  `test_converges_to_doubly_stochastic` wants row sums within 1e-3 of 1 after 50 iterations. On
  its input the FP32 oracle and the upstream kernel are both off by 1.12e-03 (one matrix
  converges slowly). The test fails today with `kernels.py` calling upstream. c4 matches the
  oracle to 2.7e-07 on that input. I did not edit the test. My checker compares row sums with
  the oracle's instead.

## How to reproduce

```
.venv/bin/python examples/deepseek_v41_sinkhorn/candidates/verify_fable.py
.venv/bin/python examples/deepseek_v41_sinkhorn/bench.py --candidates --no-kernels
.venv/bin/python examples/deepseek_v41_sinkhorn/candidates/table_fable.py --tag final
.venv/bin/python examples/deepseek_v41_sinkhorn/candidates/sweep_fable.py --hc 16 --e 8 16 32 64 128 256 --recip fast --workloads HC16_N16384 --modes warm cold
.venv/bin/python examples/deepseek_v41_sinkhorn/candidates/verify_fable.py --first-call
```

## Limits and open points

* The numbers are noisy. Blender was using the GPU and other agents were benchmarking through
  the same lock. The `min` of a compute bound row moved by up to 2.2x between the three final
  runs (HC4_N16384_IT20 warm baseline: 123 us to 275 us). Speedups above 2x are stable across
  runs. Differences of a few percent between candidates at the launch floor are not.
* Run 1 in the log used earlier versions of c2 to c6 and is not in the tables. Run 2 was cut off
  by a time limit before its last row group (HC32_N129 cold). A second invocation ran that
  group, and it is logged as a continuation of run 2.
* `fast::divide` is not correctly rounded. I measured it only on positive, finite inputs
  (softmax output plus eps). I did not test zeros with eps = 0, infinities or NaN inputs. c6 is
  the same kernel with an IEEE reciprocal for anyone who needs one.
* HC above 32, or not a power of two, takes the scalar fallback. It is correct (HC of 1, 2, 3, 5,
  6, 12 and 64 are in the checker) and HC6_N300_IT3 is 1.2x faster than upstream, but I only
  timed HC=6 and HC=32 outside the main sizes. A large odd HC would run at about upstream
  speed. HC=64 would need two simdgroups per matrix, which this design does not do.
* The cooperative path needs 32-lane simdgroups. That is checked once at import with a
  one-thread probe kernel. If the check fails every HC uses the scalar fallback.
* The DRAM-cold numbers for N=16384 are memory bound for c4 (HC16: 130 us for 33.6 MB of
  traffic). I did not find a layout that improves on that.
* The first-call (compile) times quoted above were measured once, on the first run after the
  kernels were written. Metal caches compiled kernels on disk, so every later process shows
  about 0.5 ms and I could not repeat the measurement. The run in the log is a warm cache run.
* `kernels.py` still calls upstream. I was not allowed to edit it.
