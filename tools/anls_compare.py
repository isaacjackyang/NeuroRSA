"""Run the ANLS V0.1 comparison: fixed-random, fixed-curriculum and adaptive at equal budgets.

The three policies share one data plan, one seed per comparison, one model shape, one loss and one
step budget, so the only difference is how the next teaching mix is chosen. Nothing here writes
weights; every run leaves run_plan.json, events.jsonl and run_report.json.

    ./.venv/Scripts/python.exe tools/anls_compare.py --seeds 42 43 --base runs/anls
"""
from argparse import ArgumentParser
from copy import deepcopy
from json import dumps, loads
from pathlib import Path
from tempfile import mkdtemp

import torch

from neurorsa.adaptive import AdaptiveConfig, run_adaptive

SCHEDULE = [(0, (0.8, 0.15, 0.05)), (20, (0.2, 0.65, 0.15)), (40, (0.1, 0.3, 0.6))]


def main() -> None:
    parser = ArgumentParser(prog="anls_compare")
    parser.add_argument("--config", type=Path, default=Path("configs/anls-starter-v1.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--policies", nargs="+", default=["fixed-random", "fixed-curriculum", "adaptive"])
    parser.add_argument("--base", type=Path, default=Path("runs/anls"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    base = loads(args.config.read_bytes())
    device = torch.device(args.device)
    rows = []
    for seed in args.seeds:
        for policy in args.policies:
            settings = deepcopy(base)
            settings["policy"] = policy
            settings["seed"] = seed
            settings["data_seed"] = seed
            if policy == "fixed-curriculum":
                settings["schedule"] = [[step, list(mix)] for step, mix in SCHEDULE]
            run_id = f"{policy}-seed{seed}"
            output = args.base / run_id
            report = run_adaptive(AdaptiveConfig.from_mapping(settings), device, output)
            dev = {row["bucket"]: row for row in (report["last_dev"] or [])}
            rows.append({
                "run": run_id, "status": report["status"], "steps": report["steps"],
                "dev_exact_match": {name: (None if row["exact_match"] is None else round(row["exact_match"], 4))
                                    for name, row in dev.items()},
                "dev_denominators": {name: row["numeric_examples"] for name, row in dev.items()},
                "held_out_exact_match": {row["bucket"]: (None if row["exact_match"] is None
                                                         else round(row["exact_match"], 4))
                                         for row in (report["held_out"] or [])},
                "exposed_rows": report["exposed_rows"],
                "unique_train_relations": report["unique_train_relations"],
                "wall_clock_seconds": report["resources"]["wall_clock_seconds"],
                "final_action": report["final_action"],
            })
            print(f"{run_id}: {report['status']} steps={report['steps']}", flush=True)
    print(dumps({"runs": rows}, indent=2))


if __name__ == "__main__":
    main()
