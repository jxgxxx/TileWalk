"""K3-only, single-pass CAR setup costs. Run python3 -B offline.py after layouts.py.

C and Cd share training, degree statistics and the initial seed-42 ordering. Cd
additionally sorts the zero-score suffix by degree, then ID. Each variant packs
its own 4B layout in memory. Output totals exclude validation and serialization.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from layouts import BASE, WORK, check, freeze, get_lock, hw

OUT = WORK / 'offline'
BUILD = OUT / 'build'
BINARY = BUILD / 'bench'
FLAGS = dict(SLAB='4', RANK='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')

# The original study.inc preamble provides trace_one(), the search parameters
# and the same queue mode. Keep file I/O out of the timed training loop.
OFFLINE = r'''
static_assert(kMaxNeighbors == 64 && sizeof(Tiles::Chunk) == 128);
require(task == "offline" && start == 0 && std::getenv("RANK") &&
        std::string_view(slab_mode) == "4" && method == "rvv_row_inline" &&
        shortlist == 20 && graph.nb_neighbors(0) == 32 && sched_getcpu() == 8,
        "unexpected offline configuration");
const auto verify = [](const fs::path& file, const auto& values) {
    const size_t len = values.size() * sizeof(values[0]);
    require(fs::file_size(file) == len, "reference length mismatch");
    const auto* src = reinterpret_cast<const char*>(values.data());
    std::ifstream stream(file, std::ios::binary);
    std::vector<char> buffer(4 * 1024 * 1024);
    for (size_t pos = 0; pos < len; pos += buffer.size()) {
        const size_t count = std::min(buffer.size(), len - pos);
        stream.read(buffer.data(), count);
        if (!stream || std::memcmp(src + pos, buffer.data(), count) != 0)
            throw std::runtime_error("reference mismatch: " + file.string());
    }
};
const double begin = ns();
std::vector<tw::Stats> stats(n);
for (size_t v = 0; v < n; ++v) {
    auto& d = stats[v].degree;
    while (d < unsigned(graph.nb_neighbors(0)) && graph.neighbors[graph.offsets[v] + d] >= 0) ++d;
    stats[v].cost = d * (dim + 16);
}
const double degree_end = ns();
double train_ns = 0;
for (size_t q = 0; q < kTrainCount; ++q) {
    const double before = ns();
    trace_one(q);
    train_ns += ns() - before;
    for (auto visit : visits) {
        auto& st = stats[visit.node];
        require(std::bit_width(visit.mask) <= st.degree, "degree");
        ++st.frequency;
        st.eligible += std::popcount(visit.mask);
    }
}
const double train_end = ns();
std::vector<unsigned> ranking(n);
std::iota(ranking.begin(), ranking.end(), 0);
std::shuffle(ranking.begin(), ranking.end(), std::mt19937(42));
std::stable_sort(ranking.begin(), ranking.end(), [&](unsigned a, unsigned b) {
    return stats[a].eligible > stats[b].eligible;
});
const double sort_end = ns();
const std::string original = std::string(argv[13]) + "/" + g + "-";
for (const std::string variant : {"C", "Cd"}) {
    const double tie_begin = ns();
    if (variant == "Cd") {
        const auto zeros = std::find_if(ranking.begin(), ranking.end(), [&](unsigned v) {
            return stats[v].eligible == 0;
        });
        std::sort(zeros, ranking.end(), [&](unsigned a, unsigned b) {
            if (stats[a].degree != stats[b].degree) return stats[a].degree > stats[b].degree;
            return a < b;
        });
    }
    const double admit_begin = ns();
    const double tie_ns = variant == "Cd" ? admit_begin - tie_begin : 0;
    size_t left = (3 * bytes - 4 * (n + 1) - 256) / (dim + 16);
    std::vector<uint8_t> widths(n);
    for (unsigned node : ranking) {
        const unsigned degree = stats[node].degree;
        if (degree && degree <= left) {
            widths[node] = degree;
            left -= degree;
        }
    }
    const double pack_begin = ns();
    Layout layout;
    layout.init(graph, reinterpret_cast<const int8_t*>(scorer.inline_data.data()), dim, widths, false);
    const double packed = ns();
    require(bytes + layout.bytes() <= 4 * bytes && sched_getcpu() == 8, "capacity or CPU mismatch");
    if (variant == "C") {
        verify(original + "vertices.bin", stats);
        verify(original + "eligible.ranking", ranking);
    }
    const std::string path = prefix + "4-" + variant;
    verify(path + ".widths", widths);
    verify(path + ".payload", layout.data);
    const double verified = ns();
    const auto members = std::count_if(widths.begin(), widths.end(), [](uint8_t w) { return w != 0; });
    const double offline_ns = (sort_end - begin) + tie_ns + (packed - admit_begin);
    std::cout << "offline," << variant << ',' << params.efSearch << ',' << kTrainCount << ','
              << sched_getcpu() << ',' << bytes << ',' << bytes + layout.bytes() << ',' << members << ','
              << layout.offsets.back() << ',' << begin - load_begin << ',' << degree_end - begin << ','
              << train_ns << ',' << train_end - degree_end - train_ns << ',' << sort_end - train_end << ','
              << tie_ns << ',' << pack_begin - admit_begin << ',' << packed - pack_begin << ','
              << offline_ns << ',' << offline_ns + (begin - load_begin) << ',' << verified - packed
              << std::endl;
}
return;
'''
FIELDS = ('ef query_count cpu base_bytes index_bytes members stored_rows load_ns degree_ns '
          'train_ns accumulate_ns sort_ns tie_ns admit_ns pack_ns offline_ns with_load_ns verify_ns').split()


def compile_command():
    command = None
    with (BASE / 'commands.jsonl').open() as stream:
        for line in stream:
            if 'build/bench.cpp' in line:
                argv = json.loads(line)[1]
                if argv[0] == 'g++' and 'build/bench.cpp' in argv:
                    command = argv
    check(command and command[-2:] == ['-o', 'build/bench.new'], 'missing K3 compiler command')
    check(not (BASE / 'build/study.inc').exists(), 'unexpected local header overrides offline build')
    command.insert(command.index('-Iscripts'), '-I' + str(BUILD))
    command[-1] = str(BUILD / 'bench.new')
    return command


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    command = compile_command()
    preamble, marker, _ = (BASE / 'scripts/study.inc').read_text().partition('if(task=="rank"){')
    check(marker and 'const auto trace_one=' in preamble, 'unexpected study preamble')
    freeze(BUILD / 'study.inc', (preamble + OFFLINE).encode())
    sources = [Path(__file__).resolve(), WORK / 'layouts.py', Path(hw.__file__), hw.LAUNCHER,
               BASE / 'build/bench.cpp', BASE / 'build/trial.inc', BASE / 'build/options.h',
               BASE / 'scripts/support.h', BASE / 'scripts/study.inc', BUILD / 'study.inc',
               BASE.parent / 'generalization/replay_prepare.cpp']
    sources.extend(BASE / arg for arg in command if arg.endswith(('.o', '.a')))
    design = dict(command=command, cwd=str(BASE), flags=FLAGS, training=[0, 2047], budget_B=4,
                  sha256={str(p): hw.sha256(p) for p in sources}, datasets=hw.DATASETS,
                  shared=['load_ns', 'degree_ns', 'train_ns', 'accumulate_ns', 'sort_ns'],
                  variant_order=['C', 'Cd'], excludes=['verification', 'serialization', 'graph construction'])
    freeze(OUT / 'design.json', json.dumps(design, indent=2, sort_keys=True).encode())
    if not BINARY.exists():
        with (BUILD / 'compile.log').open('w') as log:
            subprocess.run(command, cwd=BASE, stdout=log, stderr=subprocess.STDOUT, check=True)
        (BUILD / 'bench.new').replace(BINARY)
    freeze(BUILD / 'bench.sha256', hw.sha256(BINARY).encode())


def parse(dataset, path):
    with (WORK / 'checks' / f'{dataset}-plan.csv').open() as stream:
        reference = {row['variant']: row for row in csv.DictReader(stream)}
    rows = []
    with path.open() as stream:
        for line in csv.reader(stream):
            if not line or line[0] != 'offline':
                continue
            variant = line[1]
            row = dict(zip(FIELDS, map(int, line[2:]), strict=True))
            check(row['cpu'] == 8 and row['query_count'] == 2048, dataset, variant, 'CPU or training')
            for key in ('ef', 'base_bytes', 'index_bytes', 'members', 'stored_rows'):
                check(row[key] == int(reference[variant][key]), dataset, variant, key)
            stages = ('degree_ns', 'train_ns', 'accumulate_ns', 'sort_ns', 'tie_ns', 'admit_ns', 'pack_ns')
            check(abs(sum(row[k] for k in stages) - row['offline_ns']) <= 5, 'timing sum', dataset, variant)
            check((row['tie_ns'] > 0) == (variant == 'Cd'), 'tie timing', dataset, variant)
            rows.append(dict(dataset=dataset, variant=variant, **row, widths_match=1, payload_match=1))
    check([r['variant'] for r in rows] == ['C', 'Cd'], dataset, 'incomplete output')
    return rows


def measure(dataset):
    dim, ef = hw.DATASETS[dataset]
    graph = dataset + '-16'
    assets = WORK / 'assets' / f'{graph}-3072'
    command = list(map(str, [hw.LAUNCHER, BINARY, 'serve', dim, assets / 'graph.faiss',
                            assets / 'query.fvecs', assets, 0, 'rvv_row_inline@20', 419,
                            'measure', ef, graph, 'offline', BASE / 'plan']))
    raw = OUT / f'{dataset}.csv'
    if raw.exists():
        return parse(dataset, raw)
    print(hw.utc_now(), dataset, 'starting', flush=True)
    partial = raw.with_suffix('.part')
    record = dict(command=command, cwd=str(WORK), started=hw.utc_now(), before=hw.readings())
    start = time.monotonic()
    with partial.open('w') as output, raw.with_suffix('.log').open('w') as log:
        process = subprocess.run(command, cwd=WORK, env=dict(os.environ, **FLAGS), stdout=output, stderr=log)
    record.update(exit_code=process.returncode, wall_seconds=time.monotonic() - start, after=hw.readings())
    raw.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')
    process.check_returncode()
    rows = parse(dataset, partial)
    partial.replace(raw)
    print(hw.utc_now(), dataset, 'validated', [(r['variant'], r['offline_ns'] / 1e9) for r in rows], flush=True)
    return rows


if __name__ == '__main__':
    with get_lock():
        check((WORK / 'PREPARED').exists(), 'run layouts.py before offline.py')
        build()
        results = []
        for dataset in hw.DATASETS:
            results.extend(measure(dataset))
            hw.save_csv(OUT / 'summary.csv', results)
        freeze(OUT / 'DONE', hw.sha256(OUT / 'summary.csv').encode())
