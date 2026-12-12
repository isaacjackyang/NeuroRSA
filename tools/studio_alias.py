"""Make CLI-launched course runs visible in the Studio run list.

Studio only lists run directories that contain one of NeuroRSA-Base.nrsa, metrics.json,
checkpoint.pt or studio.json. A course run writes those only at a gate/stop boundary, so a run that is
still training is invisible. This tool rebuilds the two non-weight files Studio reads (studio.json and
metrics.json) from progress.jsonl and gate.jsonl. It never touches weights, checkpoints or packages.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE_LOSS_HISTORY = 500


def records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()]


def alias(directory: Path, write: bool) -> dict:
    progress = records(directory / "progress.jsonl")
    steps = [record for record in progress if "step" in record and "event" not in record]
    events = [record for record in progress if "event" in record]
    gates = [record for record in records(directory / "gate.jsonl") if record.get("stage")]
    plan = json.loads((directory / "course_plan.json").read_text(encoding="utf-8")) if (
        directory / "course_plan.json").is_file() else {}
    last = steps[-1] if steps else {}
    stages_completed = [event["stage"] for event in events if event.get("event") == "promoted"]
    validations = [record for record in records(directory / "validation.jsonl") if record.get("stage")]
    last_event = events[-1] if events else {}
    terminal = {"stopped": "stopped_without_weights", "cancelled": "cancelled", "failed": "failed",
                "committed": "committed"}
    status = "running" if steps else "preparing"
    if terminal.get(last_event.get("event")):
        status = terminal[last_event["event"]]
    summary = {
        "schema_version": 1, "run_id": directory.name,
        "status": status,
        "step": last.get("step"), "stage": last.get("stage"), "stages_completed": stages_completed,
        "gate_block": (plan.get("configuration") or {}).get("gate_block"),
        "gate_total_questions": plan.get("gate_total_questions"),
        "final_review": None, "model_package": None, "failure": None, "finished": False,
        "launched_by": "cli-course", "weights_persisted": (directory / "checkpoint.pt").is_file(),
        "optimizer_updates": last.get("step"), "samples_drawn": sum(record.get("batch", 0) for record in steps),
        "gate_history_tail": [{key: gate.get(key) for key in ("stage", "step", "correct", "required", "passed")}
                              for gate in gates][-12:],
    }
    studio = {"name": directory.name, "launched_by": "cli-course",
              "stages": [stage["bits"] for stage in plan.get("stages", [])],
              "gate_block": summary["gate_block"], "steps_limit": plan.get("steps_limit"),
              "control_file": str(directory / "course.control"), "finished": False}
    try:
        existing = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}
    authoritative = {key: value for key, value in (existing.get("run") or {}).items()
                     if key in {"model_package", "failure", "final_review", "weights_persisted", "finished",
                                "samples_drawn", "gate_total_questions"} and value is not None}
    if authoritative.get("finished") is True:
        summary["status"] = "committed"
    metrics = {"run": {**summary, **authoritative}, "loss": steps[-LIVE_LOSS_HISTORY:],
               "gate_history": [{key: gate.get(key) for key in ("stage", "step", "correct", "required", "passed")}
                                for gate in gates],
               "validation_history": validations[-40:],
               "stages": stages_completed, "final_review": authoritative.get("final_review")}
    if write:
        for name, payload in (("studio.json", studio), ("metrics.json", metrics)):
            (directory / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"run": directory.name, "step": summary["step"], "stage": summary["stage"],
            "gates": len(gates), "wrote": write}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="*", help="only runs matching this glob, e.g. shape-v1-*")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for directory in sorted((ROOT / "runs").glob(args.pattern)):
        if not directory.is_dir() or not (directory / "course_plan.json").is_file():
            continue
        print(alias(directory, not args.dry_run), flush=True)


if __name__ == "__main__":
    main()
