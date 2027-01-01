"""Build the fixed-32 controls on K3 with python3 -B build_strong.py.

For rvv_row_inline@20 only, ROW_BFS=1 reorders the D+16-byte records and
ROW_PREFETCH=1 prefetches eligible records before their batched RVV dot products.
Run every variant without SLAB. Keep the original 1064/1080 queue settings.
"""
import hashlib
import json
import subprocess
from pathlib import Path

from layouts import BASE, WORK, check, get_lock

BUILD = WORK / 'strong32' / 'build'
BINARY = BUILD / 'bench'


def replace_once(text, original, replacement):
    check(text.count(original) == 1, 'unexpected K3 source', original)
    return text.replace(original, replacement, 1)


def patch_scorer(text):
    # Reuse the existing BFS traversal, including entry point and disconnected roots.
    # The serving path loads inline_data directly and has no base.codes to reorder.
    begin = text.index('        std::vector<uint32_t> order;', text.index('struct BfsRows {'))
    end = text.index('        for (size_t i = 0; i < order.size(); ++i)', begin)
    walk = text[begin:end]
    text = replace_once(text, walk, '        const auto order = bfs_order(graph, position);\n')
    text = replace_once(text, 'struct BfsRows {', '''std::vector<uint32_t> bfs_order(
        const faiss::HNSW& graph, std::vector<uint32_t>& position) {
''' + walk + '''    require(order.size() == position.size(), "incomplete BFS permutation");
    return order;
}

struct BfsRows {''')
    text = replace_once(text, '    std::vector<uint64_t> inline_data;', '''    std::vector<uint64_t> inline_data;
    std::vector<uint32_t> row_positions;
    bool prefetch_rows = false;

    void arrange_rows(const faiss::HNSW& graph, size_t n) {
        const size_t stride = base.dimension + 16;
        require(n < UINT32_MAX && n * stride == inline_data.size() * sizeof(uint64_t),
                "unexpected row count or stride");
        row_positions.assign(n, UINT32_MAX);
        const auto order = bfs_order(graph, row_positions);
        std::vector<uint64_t> physical(inline_data.size());
        const auto* src = reinterpret_cast<const int8_t*>(inline_data.data());
        auto* dst = reinterpret_cast<int8_t*>(physical.data());
        for (size_t pos = 0; pos < n; ++pos) {
            const uint32_t id = order[pos];
            require(id < n && row_positions[id] == pos, "invalid BFS permutation");
            std::memcpy(dst + pos * stride, src + size_t(id) * stride, stride);
        }
        inline_data.swap(physical);
    }''')
    # Both the upper-level distance computer and the level-0 scorer call record().
    anchor = '        return reinterpret_cast<const int8_t*>(inline_data.data()) + id * (base.dimension + 16);'
    text = replace_once(text, anchor, '''        if (!row_positions.empty()) id = row_positions[id];
''' + anchor)
    anchor = '            rvv_scores(query.row(0), rows.data(), count, base.dimension, dot.data(), true);'
    return replace_once(text, anchor, r'''            if (prefetch_rows) {
                // Eligible rows only. Cover code bytes and both local recovery fields.
                for (size_t i = 0; i < count; ++i) {
                    const int8_t* row = rows[i];
                    asm volatile("prefetch.r 0(%0)\n\t"
                                 "prefetch.r 64(%0)\n\t"
                                 "prefetch.r 0(%1)"
                                 :: "r"(row), "r"(row + base.dimension));
                }
            }
''' + anchor)


def patch_serving(text):
    anchor = '    if (shortlist) load("rerank.fp16", rerank_codes, n * dim);'
    return replace_once(text, anchor, anchor + '''
    const auto control = [](const char* name) {
        const char* value = std::getenv(name);
        if (!value) return false;
        const std::string_view flag(value);
        require(flag == "1" || flag == "0", "invalid row control flag");
        return flag == "1";
    };
    const bool row_bfs = control("ROW_BFS");
    scorer.prefetch_rows = control("ROW_PREFETCH");
    if (row_bfs || scorer.prefetch_rows) {
        require(method == "rvv_row_inline" && shortlist == 20 && !slab_mode &&
                !pair_mode && !native_mode && !fused_mode && (dim == 96 || dim == 128),
                "row controls require the single-copy rvv_row_inline@20 path");
    }
    const double bfs_begin = ns();
    if (row_bfs) scorer.arrange_rows(index->hnsw, n);
    const double bfs_ns = row_bfs ? ns() - bfs_begin : 0;
    const size_t map_bytes = scorer.row_positions.size() * sizeof(uint32_t);
    bytes += map_bytes;
    std::fprintf(stderr, "row_control bfs=%d prefetch=%d map_bytes=%zu bfs_ns=%.0f\\n",
                 int(row_bfs), int(scorer.prefetch_rows), map_bytes, bfs_ns);''')


def compile_command():
    # Preserve the original include paths, objects, queue flags and static library.
    # The Zicbop extension enables the explicit prefetch.r instructions on K3.
    command = None
    with (BASE / 'commands.jsonl').open() as stream:
        for line in stream:
            if 'build/bench.cpp' in line:
                argv = json.loads(line)[1]
                if argv[0] == 'g++' and 'build/bench.cpp' in argv:
                    command = argv
    check(command and command[-2:] == ['-o', 'build/bench.new'], 'K3 build command missing')
    command[command.index('-march=rv64gcv_zvfhmin')] = '-march=rv64gcv_zvfhmin_zicbop'
    command[command.index('build/bench.cpp')] = str(BUILD / 'bench.cpp')
    command[-1] = str(BUILD / 'bench.new')
    return command


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def build():
    """Caller holds the shared CPU8 lock. Publish the binary only after linking."""
    BUILD.mkdir(parents=True, exist_ok=True)
    source = BASE / 'build'
    command = compile_command()
    inputs = [source / name for name in ('bench.cpp', 'trial.inc', 'options.h')]
    replay_src = BASE.parent / 'generalization/replay_prepare.cpp'
    inputs.extend([replay_src, Path(__file__).resolve(), BASE / 'scripts/study.inc', BASE / 'scripts/support.h'])
    inputs.extend(Path(arg) for arg in command if arg.endswith(('.o', '.a')))
    manifest = BUILD / 'manifest.json'
    checksums = {str(path): sha256(path) for path in inputs}
    if manifest.exists() and BINARY.exists():
        prior = json.loads(manifest.read_text())
        check(prior['sha256'] == checksums and prior['command'] == command,
              'build inputs changed; preserve the previous run in its own directory')
        check(prior['binary_sha256'] == sha256(BINARY), 'strong binary changed')
        return BINARY
    # Original fixed-stride assets have exactly 32 slots. The generalization build defaults to 64.
    replay = replace_once(replay_src.read_text(), 'constexpr size_t kMaxNeighbors = 64;',
                          'constexpr size_t kMaxNeighbors = 32;')
    (BUILD / 'replay_prepare.cpp').write_text(replay)
    (BUILD / 'trial.inc').write_text(patch_scorer((source / 'trial.inc').read_text()))
    (BUILD / 'bench.cpp').write_text(patch_serving((source / 'bench.cpp').read_text()))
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
