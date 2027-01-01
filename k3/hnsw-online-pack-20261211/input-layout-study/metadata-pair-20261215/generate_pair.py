"""Use compact globally indexed scale/norm pairs as a stronger code-only control."""

from pathlib import Path
import sys

source, out = map(Path, sys.argv[1:])
sys.dont_write_bytecode = True
sys.path.insert(0, str(source.parent / "decision-20261215"))
from generate_decision import insert_once

kernels = (source / "serving_kernels.inc").read_text()
kernels = insert_once(kernels, "? record(ids[i]) + base.dimension",
    "? reinterpret_cast<const int8_t*>(this->metadata.data() + 2 * ids[i])")

benchmark = (source / "serving_decision.cpp").read_text()
benchmark = insert_once(benchmark,
    "            scorer.tile_fields_from_rows = codes_only || same_stride;",
    """            scorer.tile_fields_from_rows = codes_only || same_stride;
            if (scorer.tile_fields_from_rows) load("pair.metadata", scorer.metadata, n * 2);""")

(out / "serving_kernels.inc").write_text(kernels, encoding="utf-8")
(out / "serving_decision.cpp").write_text(benchmark, encoding="utf-8")
