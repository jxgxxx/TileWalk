#!/usr/bin/env python3
"""Run the 2026-12-28 TileWalk supplements on K3 in an isolated directory."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import statistics
import struct
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('/opt/tilewalk/ime-study-20261223/TileWalk_results')
WORK = BASE / 'supplement_20261228'
OLD = BASE.parent / 'generalization'
DATA_ROOT = Path('/opt/tilewalk/replay/outputs')
FAISS_ROOT = Path('/opt/faiss')
LAUNCHER = Path('/opt/tilewalk/build/ai_exec')
LOCK = Path('/opt/tilewalk/hnsw-online-pack-20261211/input-layout-study/cpu8-layout.lock')
DATASETS = {'sift': (128, 64), 'deep': (96, 80), 'turing': (128, 640)}
PAYLOAD_SHA_CACHE: dict[tuple, str] = {}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def payload_sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_ino, stat.st_mtime_ns)
    if key not in PAYLOAD_SHA_CACHE:
        PAYLOAD_SHA_CACHE[key] = sha256(path)
    return PAYLOAD_SHA_CACHE[key]


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def link_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() == source.resolve():
            return
        target.unlink()
    elif target.exists():
        raise FileExistsError(f'Existing non-link path: {target}')
    target.symlink_to(source.resolve())


def readings() -> dict:
    candidates = [Path('/sys/devices/system/cpu/cpu8/cpufreq/scaling_cur_freq'),
                  Path('/proc/loadavg')]
    candidates.extend(sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp')))
    return {str(path): path.read_text().strip() for path in candidates if path.exists()}


def mapped_payload_range(pid: int, payload_path: Path) -> str | None:
    maps_path = Path(f'/proc/{pid}/maps')
    try:
        map_lines = maps_path.read_text().splitlines()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None

    payload_name = payload_path.name
    resolved_path = str(payload_path.resolve())
    for line in map_lines:
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and (payload_name in fields[5] or resolved_path == fields[5]):
            return fields[0]
    return None

def setup() -> None:
    for name in ('assets', 'plan', 'raw', 'logs', 'trace', 'checks', 'tables', 'scripts', 'build'):
        (WORK / name).mkdir(parents=True, exist_ok=True)

    for dataset in DATASETS:
        graph = f'{dataset}-16'
        source_plan = BASE / 'plan'
        for suffix in ('vertices.bin', 'eligible.ranking', 'degree.ranking',
                       'random42.ranking', 'random43.ranking', 'random44.ranking',
                       '4-C.widths', '4-C.payload', '6-C.widths', '6-C.payload',
                       '6-density.widths', '6-density.payload'):
            source = source_plan / f'{graph}-{suffix}'
            if source.exists():
                link_file(source, WORK / 'plan' / source.name)

        link_file(BASE / 'assets' / f'{graph}-3072', WORK / 'assets' / f'{graph}-3072')
        start = 3456
        asset = WORK / 'assets' / f'{graph}-{start}'
        source = OLD / graph
        asset.mkdir(parents=True, exist_ok=True)
        for name in ('graph.faiss', 'query.fvecs', 'rows', 'rerank.fp16'):
            link_file(source / name, asset / name)

    helper_source = Path(__file__).with_name('exact_truth.cpp')
    helper_binary = WORK / 'build' / 'exact_truth'
    helper_stamp = WORK / 'build' / 'exact_truth.source.sha256'
    source_hash = sha256(helper_source)
    if not helper_binary.exists() or not helper_stamp.exists() or helper_stamp.read_text().strip() != source_hash:
        compile_command = ['g++', '-O3', '-std=c++20', '-fopenmp',
                           f'-I{FAISS_ROOT}', str(helper_source),
                           str(FAISS_ROOT / 'build-rvv/faiss/libfaiss.a'),
                           '-lopenblas', '-o', str(helper_binary)]
        with (WORK / 'logs' / 'exact_truth_build.log').open('w') as output:
            subprocess.run(compile_command, cwd=WORK, stdout=output,
                           stderr=subprocess.STDOUT, check=True)
        helper_stamp.write_text(source_hash + '\n', encoding='utf-8')

    truth_rows = []
    manifest_path = WORK / 'checks' / 'truth_generation.csv'
    prior_rows = {}
    if manifest_path.exists():
        with manifest_path.open(newline='', encoding='utf-8') as stream:
            prior_rows = {row['dataset']: row for row in csv.DictReader(stream)}

    for dataset, (dimension, _) in DATASETS.items():
        graph = f'{dataset}-16'
        asset = WORK / 'assets' / f'{graph}-3456'
        base_vectors = DATA_ROOT / dataset / 'base.fvecs'
        query_path = asset / 'query.fvecs'
        probe_output = WORK / 'checks' / f'truth_probe_{dataset}.ids'
        target_temp = asset / 'truth.ids.generated'
        truth_path = asset / 'truth.ids'
        existing = prior_rows.get(dataset)
        inputs_match = bool(existing) and existing.get('helper_source_sha256') == source_hash \
            and int(existing.get('base_vectors_bytes', '-1')) == base_vectors.stat().st_size \
            and int(existing.get('base_vectors_mtime_ns', '-1')) == base_vectors.stat().st_mtime_ns \
            and existing.get('query_file_sha256') == sha256(query_path)
        if inputs_match and truth_path.exists() \
                and existing.get('truth_ids_sha256') == sha256(truth_path) \
                and truth_path.stat().st_size == 512 * 10 * 8 \
                and existing.get('probe_matches_existing_truth') == 'True':
            truth_rows.append(existing)
            continue

        target_count = 512
        command = [str(LAUNCHER), str(helper_binary), str(base_vectors),
                   str(query_path), str(dimension), '3072', '32',
                   str(probe_output), '3456', str(target_count), str(target_temp)]
        with (WORK / 'logs' / f'exact_truth_{dataset}.log').open('w') as output:
            subprocess.run(command, cwd=WORK, stdout=output,
                           stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))

        reference = (BASE / 'assets' / f'{graph}-3072' / 'truth.ids').read_bytes()
        probe = probe_output.read_bytes()
        assert len(probe) == 32 * 10 * 8, (dataset, 'probe length')
        assert probe == reference[:len(probe)], (dataset, 'exact truth probe mismatch')
        if target_count:
            assert target_temp.stat().st_size == 512 * 10 * 8, (dataset, 'target truth length')
            target_temp.replace(truth_path)
        else:
            assert truth_path.stat().st_size == 512 * 10 * 8, (dataset, 'existing target truth length')
        truth_rows.append({'dataset': dataset, 'query_ids': '3456-3967',
                           'measured_query_ids': '3584-3967',
                           'probe_query_ids': '3072-3103',
                           'probe_count': 32, 'probe_matches_existing_truth': True,
                           'base_vectors_path': str(base_vectors),
                           'base_vectors_bytes': base_vectors.stat().st_size,
                           'base_vectors_mtime_ns': base_vectors.stat().st_mtime_ns,
                           'query_file_sha256': sha256(query_path),
                           'helper_source_sha256': source_hash,
                           'truth_ids_sha256': sha256(truth_path),
                           'truth_ids_bytes': truth_path.stat().st_size})
    save_csv(manifest_path, truth_rows)
    query_rows = []
    for dataset in DATASETS:
        graph = f'{dataset}-16'
        target_start = 3456
        target_ids = set(range(target_start + 128, target_start + 512))
        known_used_starts = (3072, 4608)
        for used_start in known_used_starts:
            used_ids = set(range(used_start + 128, used_start + 512))
            assert target_ids.isdisjoint(used_ids), (graph, used_start)
        query_rows.extend({'dataset': dataset, 'query_id': query_id,
                           'block_start_argument': target_start,
                           'query_range': '3584-3967',
                           'overlaps_known_blocks': False}
                          for query_id in sorted(target_ids))
    save_csv(WORK / 'checks' / 'query_ids.csv', query_rows)

    input_manifest = WORK / 'checks' / 'identical_layout_inputs.csv'
    prior_input_rows = {}
    if input_manifest.exists():
        with input_manifest.open(newline='', encoding='utf-8') as stream:
            prior_input_rows = {row['path']: row for row in csv.DictReader(stream)}

    input_rows = []
    for dataset in ('sift', 'deep'):
        graph = f'{dataset}-16'
        dataset_inputs = {}
        for variant in ('C', 'density'):
            for suffix in ('widths', 'payload'):
                path = BASE / 'plan' / f'{graph}-6-{variant}.{suffix}'
                stat = path.stat()
                prior = prior_input_rows.get(str(path))
                unchanged = prior and int(prior['size_bytes']) == stat.st_size \
                    and int(prior['inode']) == stat.st_ino \
                    and ('mtime_ns' not in prior or not prior['mtime_ns'] \
                         or int(prior['mtime_ns']) == stat.st_mtime_ns)
                digest = prior['sha256'] if unchanged else sha256(path)
                PAYLOAD_SHA_CACHE[(str(path.resolve()), stat.st_size,
                                   stat.st_ino, stat.st_mtime_ns)] = digest
                dataset_inputs[variant, suffix] = digest
                input_rows.append({'experiment': 'same-layout', 'dataset': dataset,
                                   'variant': variant, 'artifact': suffix,
                                   'path': str(path), 'size_bytes': stat.st_size,
                                   'inode': stat.st_ino, 'mtime_ns': stat.st_mtime_ns,
                                   'sha256': digest})
        assert dataset_inputs['C', 'widths'] == dataset_inputs['density', 'widths'], graph
        assert dataset_inputs['C', 'payload'] == dataset_inputs['density', 'payload'], graph
    save_csv(input_manifest, input_rows)

def parse_rows(path: Path, kind: str) -> list[list[str]]:
    with path.open(newline='', encoding='utf-8') as stream:
        return [row[1:] for row in csv.reader(stream) if row and row[0] == kind]


def benchmark(dataset: str, budget: int, tag: str, start: int, task: str,
              seed: int, name: str, position: int = 0) -> tuple[Path, dict]:
    graph = f'{dataset}-16'
    dimension, ef = DATASETS[dataset]
    asset = WORK / 'assets' / f'{graph}-{start}'
    output_path = WORK / 'raw' / f'{name}.csv'
    sidecar = WORK / 'raw' / f'{name}.json'
    log_path = WORK / 'logs' / f'{name}.log'
    width_path = WORK / 'plan' / f'{graph}-{budget}-{tag}.widths'
    payload_path = WORK / 'plan' / f'{graph}-{budget}-{tag}.payload'

    command = [str(LAUNCHER), str(BASE / 'build/bench'), 'serve', str(dimension),
               str(asset / 'graph.faiss'), str(asset / 'query.fvecs'), str(asset),
               str(start), 'rvv_row_inline@20', str(seed), 'measure', str(ef),
               graph, task, tag]
    configuration = {
        'dataset': dataset,
        'budget_multiple_B': budget,
        'variant': tag,
        'task': task,
        'start_query_block': start,
        'query_ids': f'{start + 128}-{start + 511}',
        'seed': seed,
        'command': command,
        'width_file_sha256': sha256(width_path) if width_path.exists() else None,
        'truth_file_sha256': sha256(asset / 'truth.ids') if (asset / 'truth.ids').exists() else None,
        'script_sha256': sha256(Path(__file__)),
    }
    configuration_sha256 = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()).hexdigest()

    if output_path.exists() or sidecar.exists():
        if not (output_path.exists() and sidecar.exists()):
            raise RuntimeError(f'Incomplete cached result for {name}')
        cached = json.loads(sidecar.read_text())
        if cached.get('configuration_sha256') != configuration_sha256:
            raise RuntimeError(f'Cached result configuration mismatch for {name}')
        return output_path, cached

    environment = dict(os.environ, SLAB=str(budget), OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1')
    before = readings()
    tmp_path = output_path.with_suffix('.csv.part')
    payload_mapping = None
    with tmp_path.open('w', encoding='utf-8') as output, log_path.open('w', encoding='utf-8') as errors:
        started = time.monotonic()
        process = subprocess.Popen(command, cwd=WORK, env=environment,
                                   stdout=output, stderr=errors)
        while process.poll() is None:
            if task in ('time', 'trace') and payload_path.exists() and payload_mapping is None:
                payload_mapping = mapped_payload_range(process.pid, payload_path)
            time.sleep(0.002)
        return_code = process.wait()
        elapsed = time.monotonic() - started
    after = readings()
    if return_code != 0:
        raise RuntimeError(f'Benchmark failed for {name}; see {log_path}')
    tmp_path.replace(output_path)

    payload_info = {}
    if payload_path.exists():
        payload_stat = payload_path.stat()
        payload_info = {'payload_path': str(payload_path),
                        'payload_size_bytes': payload_stat.st_size,
                        'payload_inode': payload_stat.st_ino,
                        'payload_sha256': payload_sha256(payload_path),
                        'payload_mapping_range': payload_mapping}

    parsed = {
        'experiment': 'same-layout' if budget == 6 else 'zero-score-ties',
        'graph': graph,
        'position': position,
        'pair_or_round': name,
        'exit_code': return_code,
        'wall_seconds': elapsed,
        'cpu_environment_before': before,
        'cpu_environment_after': after,
        'raw': str(output_path),
        'stderr_log': str(log_path),
        'configuration': configuration,
        'configuration_sha256': configuration_sha256,
        **configuration,
        **payload_info,
    }

    if task == 'build':
        build_rows = parse_rows(output_path, 'build')
        assert len(build_rows) == 1, (name, build_rows)
        build_row = build_rows[0]
        parsed.update({'base_bytes': int(build_row[0]),
                       'index_bytes': int(build_row[1]),
                       'layout_hash': build_row[-1]})
    elif task == 'time':
        meta = parse_rows(output_path, 'meta')[0]
        batches = parse_rows(output_path, 'batch')
        latencies = parse_rows(output_path, 'lat')
        assert len(batches) == 3 and len(latencies) == 384 * 3, name
        by_query = defaultdict(list)
        hits = {}
        for pass_id, query, ns, answer_hash, hit_count in latencies:
            by_query[query].append(int(ns))
            hits[query] = int(hit_count)
        assert len(by_query) == 384 and all(len(values) == 3 for values in by_query.values()), name
        p95_us = sorted(statistics.median(values) for values in by_query.values())[364] / 1000
        batch_ns = statistics.median(int(row[1]) for row in batches)
        qps = 384 * 1_000_000_000 / batch_ns
        parsed.update({'pid': int(meta[0]), 'cpu': int(meta[1]),
                       'base_bytes': int(meta[2]), 'index_bytes': int(meta[3]),
                       'rss_kib': int(meta[4]), 'peak_kib': int(meta[5]),
                       'load_ns': int(meta[6]), 'queue_address_begin': int(meta[7]),
                       'queue_address_end': int(meta[8]), 'width_hash': meta[9],
                       'batch_hashes': '|'.join(row[2] for row in batches),
                       'query_order_hashes': '|'.join(row[3] for row in batches),
                       'median_batch_ns': batch_ns, 'qps': qps, 'p95_us': p95_us,
                       'recall_at_10_pct': 100 * sum(hits.values()) / (384 * 10)})
    elif task == 'trace':
        traces = parse_rows(output_path, 'trace')
        meta = parse_rows(output_path, 'meta')[0]
        assert len(traces) == 384, (name, len(traces))
        parsed.update({'trace_rows': traces,
                       'base_bytes': int(meta[2]),
                       'index_bytes': int(meta[3]),
                       'width_hash': meta[9]})
    else:
        assert task == 'build'

    sidecar.write_text(json.dumps(parsed, indent=2), encoding='utf-8')
    return output_path, parsed

def build_zero_tie_widths(dataset: str) -> dict:
    graph = f'{dataset}-16'
    stats_bytes = (WORK / 'plan' / f'{graph}-vertices.bin').read_bytes()
    assert len(stats_bytes) % 16 == 0
    stats = memoryview(stats_bytes).cast('I')
    node_count = len(stats) // 4
    baseline = (BASE / 'plan' / f'{graph}-4-C.widths').read_bytes()
    assert len(baseline) == node_count
    admission_path = BASE / 'admission.csv'
    with admission_path.open(newline='', encoding='utf-8') as stream:
        admission = next(row for row in csv.DictReader(stream)
                         if row['graph'] == graph and row['budget'] == '4' and row['variant'] == 'C')
    capacity = ((3 * int(admission['base_bytes']) - 4 * (node_count + 1) - 256)
                // (DATASETS[dataset][0] + 16))
    positive_members = {node for node in range(node_count)
                        if baseline[node] and stats[node * 4 + 2] > 0}
    eligible_order = [node for (node,) in struct.iter_unpack(
        '<I', (WORK / 'plan' / f'{graph}-eligible.ranking').read_bytes())]
    positive_order = [node for node in eligible_order if node in positive_members]
    assert len(positive_order) == len(positive_members)
    remaining = capacity - sum(baseline[node] for node in positive_members)
    assert remaining >= 0
    zero_nodes = {node for node in range(node_count)
                  if stats[node * 4] > 0 and stats[node * 4 + 2] == 0}
    seed_rankings = {}
    for seed in (42, 43, 44):
        path = WORK / 'plan' / f'{graph}-random{seed}.ranking'
        seed_rankings[seed] = [node for (node,) in struct.iter_unpack('<I', path.read_bytes())
                               if node in zero_nodes]
    degree_order = sorted(zero_nodes, key=lambda node: (-stats[node * 4], node))
    orderings = {42: seed_rankings[42], 43: seed_rankings[43],
                 44: seed_rankings[44], 'degree': degree_order}
    widths_by_name = {}
    for label, order in orderings.items():
        widths = bytearray(node_count)
        for node in positive_members:
            widths[node] = baseline[node]
        available = remaining
        for node in order:
            degree = stats[node * 4]
            if degree <= available:
                widths[node] = degree
                available -= degree
        tag = 'Z42' if label == 42 else 'Z43' if label == 43 else 'Z44' if label == 44 else 'Zdegree'
        assert sum(widths) <= capacity, (graph, tag, sum(widths), capacity)
        candidate_positive_order = [node for node in eligible_order
                                    if widths[node] and stats[node * 4 + 2] > 0]
        assert candidate_positive_order == positive_order, (graph, tag, 'positive order')
        assert all(widths[node] == baseline[node] for node in positive_members), (graph, tag, 'positive widths')
        path = WORK / 'plan' / f'{graph}-4-{tag}.widths'
        path.write_bytes(widths)
        widths_by_name[tag] = widths
    assert widths_by_name['Z42'] == baseline, f'{graph}: seed-42 reconstruction differs from C'
    return {'stats': stats, 'baseline': baseline, 'positive_members': positive_members,
            'positive_order': positive_order, 'eligible_order': eligible_order,
            'widths_by_name': widths_by_name, 'capacity_rows': capacity}

def trace_signature(trace_rows: list[list[str]]) -> dict:
    by_query = {row[0]: row for row in trace_rows}
    assert len(by_query) == 384
    ordered = [by_query[key] for key in sorted(by_query, key=int)]
    return {'answer_hash': hashlib.sha256('|'.join(row[1] for row in ordered).encode()).hexdigest(),
            'expansion_hash': hashlib.sha256('|'.join(row[2] for row in ordered).encode()).hexdigest(),
            'scored_hash': hashlib.sha256('|'.join(row[3] for row in ordered).encode()).hexdigest(),
            'eligible_neighbors': sum(int(row[5]) for row in ordered),
            'locally_served_neighbors': sum(int(row[6]) for row in ordered),
            'matrix_rows': sum(int(row[7]) for row in ordered),
            'local_expansions': sum(int(row[8]) for row in ordered),
            'recall_at_10_pct': 100 * sum(int(row[9]) for row in ordered) / (384 * 10)}

def experiment_one() -> list[dict]:
    all_runs = []
    pair_rows = []
    trace_check_rows = []
    for dataset in ('sift', 'deep'):
        graph = f'{dataset}-16'
        traces = {}
        for tag in ('C', 'density'):
            _, trace = benchmark(dataset, 6, tag, 3072, 'trace', 419,
                                 f'e1-{dataset}-trace-{tag}')
            traces[tag] = trace_signature(trace['trace_rows'])
        assert traces['C'] == traces['density'], f'{graph}: C/Density trace mismatch'
        trace_check_rows.append({'dataset': dataset, 'query_ids': '3200-3583',
                                 'C_answer_hash': traces['C']['answer_hash'],
                                 'density_answer_hash': traces['density']['answer_hash'],
                                 'C_expansion_hash': traces['C']['expansion_hash'],
                                 'density_expansion_hash': traces['density']['expansion_hash'],
                                 'C_scored_hash': traces['C']['scored_hash'],
                                 'density_scored_hash': traces['density']['scored_hash'],
                                 'hashes_identical': traces['C'] == traces['density']})

        for group in ('repeat_same_label', 'C_vs_density_label'):
            for pair in range(10):
                if group == 'repeat_same_label':
                    order = ['C', 'C']
                else:
                    order = ['C', 'density'] if pair < 5 else ['density', 'C']
                results = []
                for position, tag in enumerate(order):
                    name = f'e1-{dataset}-{group}-p{pair:02d}-pos{position}-{tag}'
                    _, record = benchmark(dataset, 6, tag, 3072, 'time', 419 + pair,
                                          name, position)
                    record['comparison_group'] = group
                    all_runs.append(record)
                    results.append(record)
                if group == 'repeat_same_label':
                    baseline, variant = results
                else:
                    pair_by_tag = {record['variant']: record for record in results}
                    baseline, variant = pair_by_tag['C'], pair_by_tag['density']

                assert baseline['width_hash'] == variant['width_hash'], (graph, group, pair, 'layout')
                assert baseline['payload_sha256'] == variant['payload_sha256'], (graph, group, pair, 'payload')
                assert baseline['index_bytes'] == variant['index_bytes'], (graph, group, pair, 'index bytes')
                assert baseline['batch_hashes'] == variant['batch_hashes'], (graph, group, pair, 'answers')
                assert baseline['query_order_hashes'] == variant['query_order_hashes'], (graph, group, pair, 'order')
                assert baseline['recall_at_10_pct'] == variant['recall_at_10_pct'], (graph, group, pair, 'recall')

                qps_gain = 100 * (variant['qps'] / baseline['qps'] - 1)
                p95_drop = 100 * (1 - variant['p95_us'] / baseline['p95_us'])
                pair_rows.append({'experiment': 'same-layout', 'dataset': dataset,
                                  'comparison_group': group, 'pair': pair,
                                  'order': '->'.join(order),
                                  'qps_gain_pct': qps_gain, 'p95_drop_pct': p95_drop,
                                  'variant_wins_qps': int(qps_gain > 0),
                                  'variant_wins_p95': int(p95_drop > 0),
                                  'baseline_pid': baseline['pid'], 'variant_pid': variant['pid'],
                                  'baseline_payload_sha256': baseline['payload_sha256'],
                                  'variant_payload_sha256': variant['payload_sha256'],
                                  'baseline_payload_inode': baseline['payload_inode'],
                                  'variant_payload_inode': variant['payload_inode'],
                                  'baseline_payload_mapping_range': baseline['payload_mapping_range'],
                                  'variant_payload_mapping_range': variant['payload_mapping_range'],
                                  'baseline_queue_address_begin': baseline['queue_address_begin'],
                                  'variant_queue_address_begin': variant['queue_address_begin'],
                                  'baseline_queue_address_end': baseline['queue_address_end'],
                                  'variant_queue_address_end': variant['queue_address_end'],
                                  'baseline_cpu_before': baseline['cpu_environment_before'],
                                  'variant_cpu_before': variant['cpu_environment_before']})
    save_csv(WORK / 'checks' / 'experiment1_trace_equivalence.csv', trace_check_rows)
    save_csv(WORK / 'tables' / 'experiment1_pairs.csv', pair_rows)
    save_csv(WORK / 'tables' / 'experiment1_runs.csv', all_runs)
    return pair_rows

def experiment_two() -> tuple[list[dict], list[dict]]:
    all_runs = []
    check_rows = []
    pair_rows = []
    for dataset in DATASETS:
        graph = f'{dataset}-16'
        constructed = build_zero_tie_widths(dataset)
        variants = ('C', 'Z43', 'Z44', 'Zdegree')
        build_records = {}
        for tag in variants[1:]:
            _, built = benchmark(dataset, 4, tag, 3072, 'build', 419,
                                 f'e2-{dataset}-build-{tag}')
            payload = WORK / 'plan' / f'{graph}-4-{tag}.payload'
            assert payload.exists() and payload.stat().st_size > 0
            build_records[tag] = built

        trace_records = {}
        trace_by_variant = {}
        for tag in variants:
            _, trace = benchmark(dataset, 4, tag, 3456, 'trace', 419,
                                 f'e2-{dataset}-trace-{tag}')
            trace_records[tag] = trace
            trace_by_variant[tag] = trace_signature(trace['trace_rows'])
            assert trace['index_bytes'] <= 4 * trace['base_bytes'], (graph, tag, 'budget')
            if tag in build_records:
                assert trace['width_hash'] == build_records[tag]['layout_hash'], (graph, tag, 'build/trace layout hash')
                assert trace['index_bytes'] == build_records[tag]['index_bytes'], (graph, tag, 'build/trace index bytes')

        reference = trace_by_variant['C']
        for tag in variants[1:]:
            candidate = trace_by_variant[tag]
            assert candidate['answer_hash'] == reference['answer_hash'], (graph, tag, 'answer')
            assert candidate['expansion_hash'] == reference['expansion_hash'], (graph, tag, 'expansions')
            assert candidate['scored_hash'] == reference['scored_hash'], (graph, tag, 'scored')
            assert candidate['recall_at_10_pct'] == reference['recall_at_10_pct'], (graph, tag, 'recall')

        positive_hash = hashlib.sha256(b''.join(struct.pack('<I', node)
                                  for node in constructed['positive_order'])).hexdigest()
        for tag in variants:
            summary = trace_by_variant[tag]
            trace = trace_records[tag]
            widths = constructed['baseline'] if tag == 'C' else constructed['widths_by_name'][tag]
            selected = [node for node, width in enumerate(widths) if width]
            zero_selected = sum(1 for node in selected
                                if constructed['stats'][node * 4 + 2] == 0)
            candidate_positive_order = [node for node in constructed['eligible_order']
                                        if widths[node] and constructed['stats'][node * 4 + 2] > 0]
            assert candidate_positive_order == constructed['positive_order'], (graph, tag, 'positive order')
            assert all(widths[node] == constructed['baseline'][node]
                       for node in constructed['positive_members']), (graph, tag, 'positive widths')
            check_rows.append({'experiment': 'zero-score-ties', 'dataset': dataset,
                               'variant': tag, 'query_ids': '3584-3967',
                               'positive_member_order_sha256': positive_hash,
                               'positive_member_order_preserved': candidate_positive_order == constructed['positive_order'],
                               'width_file_sha256': trace['width_file_sha256'],
                               'payload_sha256': trace['payload_sha256'],
                               'payload_mapping_range': trace['payload_mapping_range'],
                               'layout_hash': trace['width_hash'],
                               'index_bytes': trace['index_bytes'],
                               'budget_cap_bytes': 4 * trace['base_bytes'],
                               'within_budget': trace['index_bytes'] <= 4 * trace['base_bytes'],
                               'answer_hash': summary['answer_hash'],
                               'answer_equivalent_to_C': summary['answer_hash'] == reference['answer_hash'],
                               'expansion_hash': summary['expansion_hash'],
                               'scored_hash': summary['scored_hash'],
                               'recall_at_10_pct': summary['recall_at_10_pct'],
                               'eligible_neighbors': summary['eligible_neighbors'],
                               'locally_served_neighbors': summary['locally_served_neighbors'],
                               'coverage_pct': 100 * summary['locally_served_neighbors'] / summary['eligible_neighbors'],
                               'global_fetches_per_query': (summary['eligible_neighbors'] - summary['locally_served_neighbors']) / 384,
                               'matrix_rows_per_query': summary['matrix_rows'] / 384,
                               'local_expansions_per_query': summary['local_expansions'] / 384,
                               'selected_neighborhoods': len(selected),
                               'selected_zero_score_neighborhoods': zero_selected,
                               'zero_score_share_pct': 100 * zero_selected / len(selected)})

        for tag in variants[1:]:
            all_runs.append(build_records[tag])
        schedule = ('C', 'Z43', 'Z44', 'Zdegree')
        for round_id in range(8):
            order = list(schedule[round_id % len(schedule):] + schedule[:round_id % len(schedule)])
            result_by_tag = {}
            for position, tag in enumerate(order):
                name = f'e2-{dataset}-r{round_id:02d}-pos{position}-{tag}'
                _, record = benchmark(dataset, 4, tag, 3456, 'time', 419 + round_id,
                                      name, position)
                record['comparison_group'] = 'zero-score-admission'
                all_runs.append(record)
                result_by_tag[tag] = record
            hashes = {record['batch_hashes'] for record in result_by_tag.values()}
            orders = {record['query_order_hashes'] for record in result_by_tag.values()}
            recalls = {record['recall_at_10_pct'] for record in result_by_tag.values()}
            assert len(hashes) == len(orders) == len(recalls) == 1, (graph, round_id)
            for tag in variants[1:]:
                base = result_by_tag['C']
                candidate = result_by_tag[tag]
                gain = 100 * (candidate['qps'] / base['qps'] - 1)
                drop = 100 * (1 - candidate['p95_us'] / base['p95_us'])
                pair_rows.append({'experiment': 'zero-score-ties', 'dataset': dataset,
                                  'round': round_id, 'baseline': 'C(seed42)', 'variant': tag,
                                  'order': '->'.join(order), 'qps_gain_pct': gain,
                                  'p95_drop_pct': drop, 'variant_wins_qps': int(gain > 0),
                                  'variant_wins_p95': int(drop > 0),
                                  'baseline_index_bytes': base['index_bytes'],
                                  'variant_index_bytes': candidate['index_bytes'],
                                  'baseline_recall_at_10_pct': base['recall_at_10_pct'],
                                  'variant_recall_at_10_pct': candidate['recall_at_10_pct']})
        save_csv(WORK / 'tables' / 'experiment2_runs.csv', all_runs)
        save_csv(WORK / 'tables' / 'experiment2_pairs.csv', pair_rows)
        save_csv(WORK / 'tables' / 'experiment2_checks.csv', check_rows)

    summary_rows = []
    for dataset in DATASETS:
        for tag in ('Z43', 'Z44', 'Zdegree'):
            rows = [row for row in pair_rows if row['dataset'] == dataset and row['variant'] == tag]
            summary_rows.append({'dataset': dataset, 'baseline': 'C(seed42)', 'variant': tag,
                                 'rounds': len(rows),
                                 'median_qps_gain_pct': statistics.median(row['qps_gain_pct'] for row in rows),
                                 'min_qps_gain_pct': min(row['qps_gain_pct'] for row in rows),
                                 'max_qps_gain_pct': max(row['qps_gain_pct'] for row in rows),
                                 'qps_wins': sum(row['variant_wins_qps'] for row in rows),
                                 'median_p95_drop_pct': statistics.median(row['p95_drop_pct'] for row in rows),
                                 'p95_wins': sum(row['variant_wins_p95'] for row in rows),
                                 'recall_equal': all(row['baseline_recall_at_10_pct'] == row['variant_recall_at_10_pct'] for row in rows)})
    save_csv(WORK / 'tables' / 'experiment2_summary.csv', summary_rows)
    save_csv(WORK / 'tables' / 'experiment2_runs.csv', all_runs)
    save_csv(WORK / 'tables' / 'experiment2_pairs.csv', pair_rows)
    save_csv(WORK / 'tables' / 'experiment2_checks.csv', check_rows)
    return pair_rows, check_rows

def preflight() -> None:
    with LOCK.open('a') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        setup()
        rows = []
        for dataset in DATASETS:
            graph = f'{dataset}-16'
            constructed = build_zero_tie_widths(dataset)
            for tag, widths in constructed['widths_by_name'].items():
                rows.append({'dataset': dataset, 'variant': tag,
                             'width_sha256': sha256(WORK / 'plan' / f'{graph}-4-{tag}.widths'),
                             'selected_rows': sum(widths),
                             'capacity_rows': constructed['capacity_rows'],
                             'within_capacity': sum(widths) <= constructed['capacity_rows'],
                             'positive_members_preserved': all(
                                 widths[node] == constructed['baseline'][node]
                                 for node in constructed['positive_members']),
                             'positive_order_sha256': hashlib.sha256(
                                 b''.join(struct.pack('<I', node)
                                          for node in constructed['positive_order'])).hexdigest()})
        save_csv(WORK / 'checks' / 'layout_preflight.csv', rows)
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    print('PREFLIGHT PASS', utc_now(), flush=True)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.preflight:
        preflight()
        return

    with LOCK.open('a') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        print('CPU8 lock acquired', utc_now(), flush=True)
        setup()
        experiment_one()
        print('Experiment 1 complete', utc_now(), flush=True)
        experiment_two()
        print('Experiment 2 complete', utc_now(), flush=True)
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    (WORK / 'COMPLETE').write_text(utc_now() + '\n', encoding='utf-8')
    print('COMPLETE', utc_now(), flush=True)


if __name__ == '__main__':
    main()
