# TileWalk

**Dissecting Neighbor Vector Layouts in Matrix-Accelerated HNSW Search on RISC-V**

This initial release contains measurements from a SpacemiT K3 processor and a Python script for recomputing the main comparisons. The measurements cover single-worker search over hierarchical navigable small world (HNSW) graphs on SIFT1M, Deep1M and Turing2M. The search implementation, graph construction tools and dataset setup are pending release.

## Recompute the results

Run the following from the repository root with Python 3.9 or newer. The script uses the standard library and reads the recorded measurements. Reanalysis works on a machine without RISC-V hardware.

```sh
python scripts/summarize.py
```

The script checks batch times, recall and matched outputs, then regenerates four CSV files under `results/`. Each row in the input timing tables records the three batch durations in nanoseconds, the number of true top-ten neighbors returned across 384 queries, and a digest of the query IDs, answer hashes and hit counts. The reported 95th-percentile latency comes from separate per-query measurements.

| Question | Input | Recomputed result |
|---|---|---|
| How much of the time saving comes from storing additional neighborhoods? | [Layout runs](data/allocation.csv) | [Five query blocks](results/allocation.csv) |
| How much does matrix execution add when all neighborhoods have local copies? | [Layout runs](data/allocation.csv) | [Two matched comparisons](results/full.csv) |
| How does the system compare with single-precision Faiss HNSW at the same index size limit? | [Search-width sweeps](data/equal_cap.csv) | [Five query blocks](results/equal_cap.csv) |
| How sensitive are the results to graph parameters, budgets and placement policies? | [Additional runs](data/supplement/runs.csv) | [128 paired comparisons](results/paired.csv) |

## Reading the measurements

One worker ran on logical CPU 8. A timed search starts with an in-memory query and ends with ten results. It includes encoding, graph traversal, candidate checks, distance computation, queue operations and any final reranking. Loading, index construction and 32 warm-up requests precede timing. `ds` identifies the collection and `first` gives the first zero-based query ID. `ef` is the HNSW search width. Each block has 384 queries.

- Throughput in queries per second (QPS) is `384 * 1e9 / median(batch0_ns, batch1_ns, batch2_ns)`.
- Recall@10 in percent is `100 * hits / (384 * 10)`.
- For `p95_us`, take the median of three timings of each query, sort the 384 medians and take the 365th value in microseconds. The CSVs contain this process-level statistic. The script uses it to compute relative changes.
- Throughput gain is `100 * (QPS_other / QPS_baseline - 1)`. Tail latency reduction is `100 * (1 - p95_other / p95_baseline)`. A positive value indicates an improvement in each case.

### Space allocation and full replication

`B` is the size of the graph, one copy of the encoded vectors, the fields for distance recovery and the data for reranking. At `budget=4`, the total index may occupy up to `4B`. All three layouts use the same matrix kernel. `round` (Whole) reserves complete eight-row blocks per neighborhood. `same` (Same) removes padding while keeping the same vertices. `exact` (Compact) packs one row per neighbor and uses the available space to store additional neighborhoods. Coverage is the fraction of eligible neighbors served by these local copies.

For each layout we take median QPS over processes and compute mean query time as `1e6 / QPS` in microseconds. Two processes per layout ran on each block starting at 5760 and one on each of the remaining blocks. The coverage share is `(Same - Compact) / (Whole - Compact)` using these times. For example, on SIFT1M starting at 5760, the three times are 506.45, 505.57 and 487.36 microseconds. The second step accounts for 95.4% of the 19.09 microseconds saved. Across all five blocks the share is 86.4% to 97.6%.

`budget=0` denotes full replication. At the same membership and index size, matrix execution (`exact`) improves throughput over vector execution (`rvv`) by 13.02% on SIFT1M and 13.87% on Deep1M for the blocks starting at 5760. Each operating point uses two processes.

### Equal index size limit

For each query block, the single-precision Faiss index sets the byte limit for TileWalk. Each system independently selects the highest median QPS among its tested search widths meeting a common Recall@10 floor. The floor is 96% for SIFT1M and Deep1M and 95% for Turing2M. Each point uses seeds 17 and 29. The data include the refined Faiss width grid and the corresponding compact matrix and vector sweeps. The allocation study uses query start 7808 for its second SIFT1M and Deep1M blocks. This comparison uses 6784.

| Collection | First query | Faiss QPS | TileWalk QPS | Gain | Matrix vs. matched vector |
|---|---:|---:|---:|---:|---:|
| SIFT1M | 5760 | 1,668.7 | 1,954.0 | 17.1% | +0.45% |
| SIFT1M | 6784 | 1,444.1 | 1,698.3 | 17.6% | +0.05% |
| Deep1M | 5760 | 1,573.2 | 1,838.4 | 16.9% | -0.83% |
| Deep1M | 6784 | 1,323.6 | 1,520.8 | 14.9% | +0.60% |
| Turing2M | 9344 | 126.6 | 147.7 | 16.7% | +0.98% |

The Faiss comparison measures the complete implementations. TileWalk uses translated integer coordinates on SIFT1M (`shift`) and eight-bit codes plus four-bit residuals for reranking twenty candidates on Deep1M and Turing2M (`residual`). The last column compares the Integrated Matrix Extension (`ime`) with the RISC-V Vector Extension (`rvv`) at the matrix operating point, holding the encoding, replicated vertices and search width fixed.

### Additional paired measurements

[The supplemental data](data/supplement/) cover 1,020 process timings, 274 recorded trace checks, 225 hardware counter readings, placement decisions and query splits. `config_id` encodes the collection, graph connectivity parameter M and budget. The final field 2 through 6 denotes the multiple of B, 0 denotes full replication, and 32 denotes a separate fixed-width direct-search experiment. `block_id` is the first query ID. `pair_id` matches processes within that configuration and block. The script compares query order, answers, hits and seeds within each round.

- `W` pads each neighborhood to a whole block. `S` keeps those vertices and removes padding. `Cplus` retains them and spends the released rows on additional neighborhoods. `C` independently selects compact neighborhoods by the training count of eligible neighbors. `V` uses the same placement as `C` with vector execution.
- `frequency`, `degree`, `density` and `random42` through `random44` rank vertices by expansion frequency, degree, eligible count per byte and seeded random order, respectively. [Admission](data/supplement/admission.csv) reports calibration coverage as a fraction. [Checks](data/supplement/checks.csv) distinguishes calibration (`verify`) and test (`trace`) records, including repeated checks. Coverage is `served / eligible`.
- `V0` is the single-copy vector path. `V32` and `M32` use fixed 32-row copies with vector and matrix execution. `G` and `L` compare global and co-located distance recovery fields in direct search. [Counters](data/supplement/counters.csv) report events per query from separate instrumented runs.

Each comparison takes the median of per-round percentage changes. Five paired rounds extend to ten when a throughput or tail-latency difference changes sign in the group. Repetitions share the same queries. `wins` counts positive throughput changes and `tail_wins` counts positive latency reductions. Filter `results/paired.csv` to `block_id=4736`, `baseline=W` and `variant=Cplus` for the nine graphs at two budgets. The primary supplemental block starts at 3200. Query ranges and known historical overlaps appear in [splits.csv](data/supplement/splits.csv). Earlier exposure outside the recorded history is uncertain.
