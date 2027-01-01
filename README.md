# TileWalk

**Dissecting Neighbor Vector Layouts in Matrix-Accelerated HNSW Search on RISC-V**

TileWalk studies how to store neighbor vectors for hierarchical navigable small world (HNSW) search. It can store one row per neighbor even when the matrix kernel operates on groups of rows. A fixed storage budget then admits additional neighborhoods. The experiments separate three effects: changing the spacing of the same lists, changing which lists are stored, and changing the instructions that consume those lists.

[Paper-to-artifact map](docs/PAPER.md) · [K3 setup and commands](docs/K3.md) · [Source release](https://github.com/jxgxxx/TileWalk/releases/tag/pvldb-v20-20270101-r1) · [Data bundles](https://github.com/jxgxxx/TileWalk/releases/tag/pvldb-v20-20270101) · [File hashes](SHA256SUMS)

## Start with the recorded data

Use Python 3.11 or newer from the repository root. The table scripts use the standard library. The cross-platform analysis works without a K3 or the original vector datasets.

```sh
python scripts/reproduce.py
```

This writes five CSVs to `recomputed/`. In Table 2 the median paired throughput changes from Whole to Compact are **3.34%, 2.93% and 1.59%** on SIFT1M, Deep1M and Turing2M. The shares attributed to changing membership are **86.3%, 94.6% and 84.0%**. In Table 4 the five matched-target comparisons with Faiss give **19.8% to 38.4%**. This comparison changes encoding, layout and execution together. The same table includes the prefetched single-copy vector path, which wins on three of the five sets. Table 5 keeps the chosen widths on new queries. Two of five pairs meet both targets.

### Regenerate the data figures

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r figures/requirements.txt
python figures/src/draw.py
```

The plotting environment used Python 3.12. The script writes eleven vector PDFs under `recomputed/figures/`. [Reference artwork](figures/reference) contains the fourteen figures in paper order, including the three explanatory diagrams. Figure 2 is redrawn with the same measurements and a simplified arrangement. Compare the data and axes, since PDF metadata, font rendering and manual typesetting vary.

### Audit the underlying K3 measurements

```sh
python scripts/fetch.py paper-runs
python scripts/reproduce.py --records records
python scripts/fetch.py controls placement training-traces replay-inputs
python scripts/audit.py
```

The first audit checks 400 process outputs against their SHA-256 values, then reconstructs batch throughput, query p95 and recall. The deeper audit checks 965 distinct linked CSV hashes, rebuilds 18 placement arrays and recomputes Table 3 from visit masks. It also checks paired traces and the original width-selection protocol. Use `scripts/reproduce.py` for the final five-round Table 4.

### Run on hardware

Follow [K3.md](docs/K3.md) for the compiler, patched Faiss baseline, public data sources and commands. The [K3 sources](k3) include the vector and matrix kernels, traversal, allocation and baseline implementations, plus historical experiment drivers. `scripts/run_k3.py` is the portable entry point for the supported live schedules. The original board programs also record the launch order, placement controls and counter protocols. The [paper map](docs/PAPER.md) distinguishes the original schedules from fresh replay commands.

## Release contents

The source tag `pvldb-v20-20270101-r1` pins the code and compact measurements. The downloader uses the nine archives published under `pvldb-v20-20270101` and the hashes included with this source version. Run `python scripts/fetch.py all` for all nine data bundles (1.50 GB download, 3.39 GB extracted, decimal units). The downloader checks each archive against `SHA256SUMS` before extracting it. Manual downloads can be placed in `cache/` and verified with the same command. It replaces previously extracted files of the same name. Fresh timings go to `work/`.

| Bundle | Contents |
|---|---|
| `paper-runs` | Per-process outputs, calibration, final layouts, held-out sets, hardware and baseline diagnostics |
| `controls` | Earlier online preparation, locality, width and graph sweeps, queue and counter controls |
| `training-traces` | Slot masks, training prefixes, degree arrays, rankings and test traces |
| `placement` | Placement plans and binary per-vertex statistics |
| `replay-inputs` | Nine final width arrays, 24 exact-neighbor files and three training profiles |
| `sift-graphs`, `deep-graphs` | Four frozen graph topologies each, with M = 8, 16, 24 and 32 |
| `turing-graphs`, `gist-graphs` | Frozen M = 16 topologies for Turing2M and GIST1M |

The upstream datasets remain available from their respective providers. Instructions specify the exact prefixes and zero padding. File locations in archived commands have been normalized. `measurements/` contains the paper tables and run summaries. `data/`, `results/` and `scripts/summarize.py` preserve the [earlier pilot](docs/PILOT.md).

## Dependencies and attribution

See [Faiss](k3/LICENSE.faiss), [hnswlib](k3/LICENSE.hnswlib), [Knowhere](k3/src/ime-original/LICENSE.knowhere), [llama.cpp](k3/LICENSE.llama.cpp) and the [font notices](figures/fonts). The code retains upstream attributions. Third-party dataset terms apply at the source. The source and data tags above identify the experimental snapshot. Use the issue tracker for reproduction questions and include the dataset, command, compiler version and failing check.
