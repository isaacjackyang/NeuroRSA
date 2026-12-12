"""Authoritative acceptance check of a dataset manifest: the project's own loaders."""
import argparse
import json
from pathlib import Path

from neurorsa.curriculum import GatePool, STAGES, load_stage

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--datasets", type=Path, default=Path("dataset/dataset_v4/manifest.json"),
                    help="course dataset manifest (datasets live under dataset/)")
parser.add_argument("--gate-pool", type=Path, default=Path("evaluation/gate_pool_v1"))
parser.add_argument("--gate-block", default="A", choices=("A", "B", "C", "D", "E"))
parser.add_argument("--stages", type=int, nargs="+", choices=STAGES, default=list(STAGES),
                    help="which capacity levels to check")
arguments = parser.parse_args()
manifest = arguments.datasets
stages = tuple(arguments.stages)
moduli = {}
table = []
for bits in stages:
    stage = load_stage(manifest, bits, 42, 8)
    moduli[bits] = stage.moduli
    table.append({"bits": bits, "train_relations": stage.fingerprint["train_relations"],
                  "validation_relations": stage.fingerprint["validation_relations"],
                  "unique_train_moduli": len(stage.moduli), "source": stage.fingerprint["file"],
                  "sha256": stage.fingerprint["sha256"][:16]})
pool = GatePool.load(arguments.gate_pool, arguments.gate_block, stages, moduli)
overlap = sum(1 for question in pool.questions if question.modulus in moduli[question.bits])
print(json.dumps({"stages": table,
                  "gate_block": pool.block, "gate_questions": len(pool.questions), "gate_total": pool.total,
                  "gate_overlap_with_train": overlap,
                  "train_min_per_stage": min(row["train_relations"] for row in table)},
                 ensure_ascii=False, indent=1))
if overlap:
    raise SystemExit("gate questions leaked into the training split")
