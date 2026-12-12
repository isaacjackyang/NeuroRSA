"""Model-shape screening sweep for NeuroRSA: wide-shallow vs narrow-deep vs parameter sharing.

Exploratory only. Runs use the course trainer with a stage subset, so the locked gate questions score
every shape, and no weights are written (the course path writes nothing before a full final commit).
Results are shape comparisons, never curriculum claims.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv-cuda" / "Scripts" / "python.exe"
STAGES = "128 512"

# name -> course arguments (capacity is the largest stage = 512)
SHAPES = {
    "base-48x2": ["--hidden", "48", "--heads", "4", "--blocks", "2", "--kind", "standard"],
    "wide-512x2": ["--hidden", "512", "--heads", "16", "--blocks", "2", "--kind", "standard"],
    "wide-512x4": ["--hidden", "512", "--heads", "16", "--blocks", "4", "--kind", "standard"],
    # blocks is capped at 8192 by the CLI; the deep axis here stays small for sweep cost
    "deep-64x8": ["--hidden", "64", "--heads", "4", "--blocks", "8", "--kind", "standard"],
    "deep-32x8": ["--hidden", "32", "--heads", "4", "--blocks", "8", "--kind", "standard"],
    "mid-128x6": ["--hidden", "128", "--heads", "8", "--blocks", "6", "--kind", "standard"],
    "loop-128L4": ["--hidden", "128", "--heads", "4", "--blocks", "2", "--kind", "looped", "--loops", "4"],
}


def launch(name: str, seed: int, device: str, tag: str, budget: int, gate_every: int):
    output = ROOT / "runs" / f"{tag}-{name}-s{seed}"
    output.mkdir(parents=True, exist_ok=True)
    command = [str(PYTHON), "-u", "-m", "neurorsa.cli", "course", "--output", str(output),
               "--device", device, "--stages", *STAGES.split(), "--gate-every", str(gate_every),
               "--validation-every", str(budget), "--eval-relations", "16", "--report-every", "50",
               "--seed", str(seed), "--precision", "fp32", "--learning-rate", "0.0003", *SHAPES[name]]
    log = (output / "console.log").open("ab")
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return {"name": name, "seed": seed, "device": device, "output": output, "process": process,
            "budget": budget, "stopped": False}


def last_step(output: Path) -> int:
    path = output / "progress.jsonl"
    if not path.is_file():
        return 0
    step = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r'"step":\s*(\d+)', line)
        if match:
            step = int(match.group(1))
    return step


def summarize(job: dict) -> dict:
    output = job["output"]
    gates, steps, parameters = [], [], None
    if (output / "gate.jsonl").is_file():
        gates = [json.loads(line) for line in (output / "gate.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if (output / "progress.jsonl").is_file():
        steps = [json.loads(line) for line in (output / "progress.jsonl").read_text(encoding="utf-8").splitlines()
                 if '"step"' in line and '"event"' not in line]
    plan = json.loads((output / "course_plan.json").read_text(encoding="utf-8"))
    numeric = [record["numeric_loss"] for record in steps if record.get("numeric_loss") is not None]
    classes = [record["classification_loss"] for record in steps if record.get("classification_loss") is not None]
    stage_512 = [gate for gate in gates if gate.get("stage") == 512]
    return {
        "shape": job["name"], "seed": job["seed"], "device": job["device"],
        "parameters": (plan.get("model") or {}).get("parameters"),
        "steps": steps[-1]["step"] if steps else 0,
        "promoted": (output / "progress.jsonl").read_text(encoding="utf-8", errors="replace").count('"promoted"')
                    if (output / "progress.jsonl").is_file() else 0,
        "gate_128_attempts": len(gates) - len(stage_512),
        "gate_128_best": max((gate["correct"] for gate in gates if gate.get("stage") == 128), default=0),
        "gate_512_attempts": len(stage_512),
        "gate_512_best": max((gate["correct"] for gate in stage_512), default=0),
        "numeric_min": round(min(numeric), 4) if numeric else None,
        "numeric_last": round(numeric[-1], 4) if numeric else None,
        "classification_last": round(classes[-1], 4) if classes else None,
        "samples_per_second": round(steps[-1]["samples_per_second"], 1) if steps else None,
        "peak_mib": round(steps[-1]["memory_peak_mib"], 1) if steps and steps[-1].get("memory_peak_mib") else None,
        "weights_on_disk": (output / "checkpoint.pt").exists() or bool(list(output.glob("*.nrsa"))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=f"sweep-{time.strftime('%Y%m%d-%H%M%S')}")
    parser.add_argument("--budget", type=int, default=30_000, help="optimizer steps per run, then stop")
    parser.add_argument("--gate-every", type=int, default=250)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--shapes", nargs="+", choices=sorted(SHAPES), default=sorted(SHAPES))
    parser.add_argument("--devices", nargs="+", default=["cuda:1", "cuda:0"])
    parser.add_argument("--poll", type=float, default=20.0)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    if args.report_only:
        jobs = [{"name": path.name.split("-s")[0].split(f"{args.tag}-")[1], "seed": int(path.name.split("-s")[-1]),
                 "device": "?", "output": path, "budget": args.budget}
                for path in sorted((ROOT / "runs").glob(f"{args.tag}-*"))]
        rows = [summarize(job) for job in jobs]
    else:
        jobs, rotation = [], iter(range(10_000))
        for shape in args.shapes:
            for seed in args.seeds:
                device = args.devices[next(rotation) % len(args.devices)]
                jobs.append(launch(shape, seed, device, args.tag, args.budget, args.gate_every))
        print(f"launched {len(jobs)} runs -> runs/{args.tag}-* budget {args.budget} steps", flush=True)
        while any(job["process"].poll() is None for job in jobs):
            for job in jobs:
                if not job["stopped"] and last_step(job["output"]) >= job["budget"]:
                    (job["output"] / "course.control").write_text("stop", encoding="utf-8")
                    job["stopped"] = True
                    print(f"stop requested {job['name']} s{job['seed']} at {last_step(job['output'])} steps",
                          flush=True)
            time.sleep(args.poll)
        rows = [summarize(job) for job in jobs]

    rows.sort(key=lambda row: (-row["gate_128_best"], -row["gate_512_best"],
                               row["numeric_min"] if row["numeric_min"] is not None else 9))
    summary = ROOT / "runs" / f"{args.tag}-summary.json"
    summary.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"{'shape':<12} {'sd':>3} {'par':>9} {'steps':>7} {'128g':>5} {'512g':>5} "
          f"{'num_min':>8} {'num_last':>8} {'cls':>6} {'smp/s':>8} {'MiB':>7} {'disk':>5}")
    for row in rows:
        print(f"{row['shape']:<12} {row['seed']:>3} {row['parameters'] or 0:>9} {row['steps']:>7} "
              f"{row['gate_128_best']:>3}/3 {row['gate_512_best']:>3}/3 {str(row['numeric_min']):>8} "
              f"{str(row['numeric_last']):>8} {str(row['classification_last']):>6} "
              f"{str(row['samples_per_second']):>8} {str(row['peak_mib']):>7} {str(row['weights_on_disk']):>5}")
    print(f"summary: {summary}")


if __name__ == "__main__":
    sys.exit(main())
