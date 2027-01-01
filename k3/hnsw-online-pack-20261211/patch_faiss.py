"""Add a whole-expansion scoring hook to the archived Faiss bounded search."""

from pathlib import Path
import hashlib
import re
import sys


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one Faiss anchor: {old!r}")
    return source.replace(old, new, 1)


src, dst = map(Path, sys.argv[1:])
original = src.read_bytes()
source = original.decode("utf-8")
start = source.index("int search_from_candidates_fixVT(")
end = re.search(r"^}", source[start:], re.MULTILINE)
if end is None:
    raise ValueError("cannot locate bounded search")
end = start + end.end()
body = source[start:end]
body = replace_once(
    body,
    "        hnsw.neighbor_range(v0, level, &begin, &end);",
    """        hnsw.neighbor_range(v0, level, &begin, &end);
        auto* hook = online_pack::active;
        if (hook != nullptr) {
            hook->expanded(level, v0);
        }""",
)
old = "        for (size_t j = begin; j < jmax; j++) {"
i = body.index(old)
j = body.index("        nstep++;", i)
original_loop = body[i:j].rstrip()
batch = """        if (hook != nullptr && hook->batch && level == 0) {
            std::array<uint32_t, 32> ids;
            std::array<uint8_t, 32> slots;
            std::array<float, 32> distances;
            size_t count = 0;
            for (size_t j = begin; j < jmax; j++) {
                const auto id = hnsw.neighbors[j];
                if (vt.set(id)) {
                    ids[count] = id;
                    slots[count] = j - begin;
                    ++count;
                }
            }
            if (count != 0) {
                hook->score(v0, ids.data(), slots.data(), count, distances.data());
                const double submit_start = hook->profile ? online_pack::clock_ns() : 0;
                for (size_t i = 0; i < count; ++i) {
                    add_to_heap(ids[i], distances[i]);
                }
                if (hook->profile) {
                    hook->submit_time(submit_start);
                }
                ndis += count;
            }
        } else {
"""
body = body[:i] + batch + "\n".join("    " + line if line else line
                                     for line in original_loop.splitlines()) + "\n        }\n\n" + body[j:]
source = source[:start] + body + source[end:]
source = replace_once(
    source,
    "        hnsw.neighbor_range(nearest, level, &begin, &end);",
    """        hnsw.neighbor_range(nearest, level, &begin, &end);
        if (online_pack::active != nullptr) {
            online_pack::active->expanded(level, nearest);
        }""",
)
dst.write_text('#include <array>\n#include "online_hook.h"\n' + source, encoding="utf-8")
print("faiss_hnsw_sha256=" + hashlib.sha256(original).hexdigest())
