"""Build a K3 physical BFS control with python3 -B build_physical.py.

Use ROW_PHYSICAL=1 with rvv_row_inline@20, optionally ROW_PREFETCH=1.
Leave ROW_BFS and SLAB unset. With all flags unset this binary runs the
original controls. The Faiss frontier still uses the internal IDs for ties.
"""
import json
from pathlib import Path
import subprocess

import build_strong as strong
from build_strong import replace_once, sha256
from layouts import BASE, WORK, check, get_lock

BUILD = WORK / 'physical' / 'build'
BINARY = BUILD / 'bench'


def patch_scorer(text):
    text = strong.patch_scorer(text)
    text = replace_once(text, '    void arrange_rows(const faiss::HNSW& graph, size_t n) {', '''
    std::vector<uint32_t> original_ids;

    uint32_t original_id(uint32_t id) const {
        return original_ids.empty() ? id : original_ids[id];
    }

    void arrange_rows(faiss::HNSW& graph, size_t n, bool physical_ids) {
        require(graph.entry_point >= 0 && size_t(graph.entry_point) < n &&
                graph.levels.size() == n && graph.offsets.size() == n + 1 &&
                graph.offsets.front() == 0 && graph.offsets.back() == graph.neighbors.size(),
                "invalid HNSW graph for BFS");''')
    text = replace_once(text, 'const auto order = bfs_order(graph, row_positions);',
                        'auto order = bfs_order(graph, row_positions);')
    text = replace_once(text, '        inline_data.swap(physical);', '''        inline_data.swap(physical);
        if (!physical_ids) return;

        // Keep slot order, upper levels and sentinels. Physical IDs address
        // the rows directly, so the forward map can be freed after the build.
        original_ids.swap(order);
        const auto levels = graph.levels;
        const auto offsets = graph.offsets;
        const auto* edges = graph.neighbors.data();
        const std::vector<faiss::HNSW::storage_idx_t> neighbors(edges, edges + graph.neighbors.size());
        graph.entry_point = row_positions[graph.entry_point];
        for (size_t pos = 0; pos < n; ++pos) {
            const size_t id = original_ids[pos];
            graph.levels[pos] = levels[id];
            const size_t begin = offsets[id], end = offsets[id + 1];
            const size_t target = graph.offsets[pos];
            require(end >= begin && end <= neighbors.size() &&
                    end - begin == size_t(graph.cum_nb_neighbors(levels[id])),
                    "invalid HNSW level span");
            graph.offsets[pos + 1] = target + (end - begin);
            for (size_t j = begin; j < end; ++j) {
                const auto other = neighbors[j];
                require(other < 0 || size_t(other) < n, "invalid neighbor ID");
                graph.neighbors[target + (j - begin)] = other < 0 ? other :
                        static_cast<faiss::HNSW::storage_idx_t>(row_positions[other]);
            }
        }
        require(graph.offsets.back() == neighbors.size(), "changed HNSW edge capacity");
        std::vector<uint32_t>().swap(row_positions);''')
    # Hash canonical IDs and unchanged distance bits. Keep the internal slot
    # masks in traversal ID space for the runner's expansion consistency check.
    text = replace_once(text, 'scored.push_back((uint64_t(id) << 32)',
                        'scored.push_back((uint64_t(original_id(id)) << 32)')
    return replace_once(text, 'expansions.push_back((uint64_t(level) << 32) | uint32_t(id));',
                        'expansions.push_back((uint64_t(level) << 32) | original_id(id));')


def patch_serving(text):
    text = strong.patch_serving(text)
    text = replace_once(text, '    const bool row_bfs = control("ROW_BFS");', '''    const bool physical_ids = control("ROW_PHYSICAL");
    const bool indirect_bfs = control("ROW_BFS");
    require(!physical_ids || (!indirect_bfs && !training && !std::getenv("MASK_FILE")),
            "physical BFS requires an unmodified single-copy evaluation");
    const bool row_bfs = indirect_bfs || physical_ids;''')
    text = replace_once(text, 'scorer.arrange_rows(index->hnsw, n);',
                        'scorer.arrange_rows(index->hnsw, n, physical_ids);')
    text = replace_once(text, '    const size_t map_bytes = scorer.row_positions.size() * sizeof(uint32_t);', r'''    const size_t map_bytes = (scorer.original_ids.size() + scorer.row_positions.size()) * sizeof(uint32_t);
    require(map_bytes == (row_bfs ? n * sizeof(uint32_t) : 0), "unexpected BFS map size");
    std::fprintf(stderr, "physical_control physical=%d map_bytes=%zu\n", int(physical_ids), map_bytes);''')
    anchor = '                rerank_top(query, shortlist_ids.data(), shortlist, rerank_codes, dim, answer);'
    return replace_once(text, anchor, '''                // The final FP16 table and tie-breaking use original IDs.
                // Translation is part of both query and reranking time.
                if (physical_ids) {
                    for (size_t i = 0; i < shortlist; ++i) {
                        auto& id = shortlist_ids[i];
                        if (id >= 0) id = scorer.original_ids[id];
                    }
                }
''' + anchor)

def build():
    """Build in an isolated directory under the caller's CPU8 lock."""
    source = BASE / 'build'
    command = strong.compile_command()
    command[command.index(str(strong.BUILD / 'bench.cpp'))] = str(BUILD / 'bench.cpp')
    command[-1] = str(BUILD / 'bench.new')
    replay_src = BASE.parent / 'generalization/replay_prepare.cpp'
    inputs = [source / name for name in ('bench.cpp', 'trial.inc', 'options.h')]
    inputs.extend([replay_src, Path(__file__).resolve(), Path(strong.__file__).resolve(),
                   BASE / 'scripts/study.inc', BASE / 'scripts/support.h'])
    inputs.extend(Path(arg) for arg in command if arg.endswith(('.o', '.a')))
    checksums = {str(path): sha256(path) for path in inputs}
    manifest = BUILD / 'manifest.json'
    if manifest.exists() or BINARY.exists():
        check(manifest.exists() and BINARY.exists(), 'incomplete prior physical build')
        prior = json.loads(manifest.read_text())
        check(prior['sha256'] == checksums and prior['command'] == command and
              prior['binary_sha256'] == sha256(BINARY), 'physical build changed, preserve prior run')
        return BINARY

    # Preserve the same fixed 32-slot ABI and asset sizes as build_strong.py.
    replay = replace_once(replay_src.read_text(), 'constexpr size_t kMaxNeighbors = 64;',
                          'constexpr size_t kMaxNeighbors = 32;')
    scorer = patch_scorer((source / 'trial.inc').read_text())
    serving = patch_serving((source / 'bench.cpp').read_text())
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / 'replay_prepare.cpp').write_text(replay)
    (BUILD / 'trial.inc').write_text(scorer)
    (BUILD / 'bench.cpp').write_text(serving)
    (BUILD / 'options.h').write_bytes((source / 'options.h').read_bytes())
    with (BUILD / 'compile.log').open('w') as log:
        subprocess.run(command, cwd=BASE, stdout=log, stderr=subprocess.STDOUT, check=True)
    output = BUILD / 'bench.new'
    info = dict(command=command, cwd=str(BASE), sha256=checksums, binary_sha256=sha256(output))
    temp = manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(info, indent=2) + '\n')
    output.replace(BINARY)
    temp.replace(manifest)
    return BINARY


if __name__ == '__main__':
    with get_lock():
        print(build(), flush=True)
