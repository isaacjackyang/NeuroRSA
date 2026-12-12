import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import BadZipFile

from .adaptive_sampling import SAMPLING_POLICIES
from .curriculum import BATCH_SIZES, BLOCKS, STAGES, CourseConfig
from .data import DEFAULT_TRAIN_PRIMES, DEFAULT_VALIDATION_PRIMES, SPLITS
from .domain import MODULUS_PROFILES, parse_values
from .model import ModelConfig
from .quantization import PRECISIONS
from .runtime import Runtime, configure_device


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_expression(expression: str):
    fields = expression.strip().replace("×", "*").split("*")
    if len(fields) == 1:
        return parse_values(None, None, fields[0])
    if len(fields) == 2:
        return parse_values(fields[0].strip(), fields[1].strip(), None)
    raise ValueError("expression must be C or A*B")


def main() -> None:
    parser = argparse.ArgumentParser(prog="neurorsa")
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="train and export a model from synthetic or local ABC data")
    trainer.add_argument("--output", type=Path, default=Path("runs/demo"))
    duration = trainer.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=positive_integer, default=1000)
    duration.add_argument("--unlimited", action="store_const", const=None, dest="steps",
                          help="train until explicitly stopped (default control file: OUTPUT/training.control)")
    trainer.add_argument("--batch-size", type=positive_integer, help="default: 64 for synthetic or 1 for external data")
    trainer.add_argument("--learning-rate", type=float, default=0.0003)
    trainer.add_argument("--seed", type=int, default=42)
    trainer.add_argument("--data-seed", type=int)
    trainer.add_argument("--train-primes", type=positive_integer, default=DEFAULT_TRAIN_PRIMES)
    trainer.add_argument("--validation-primes", type=positive_integer, default=DEFAULT_VALIDATION_PRIMES)
    trainer.add_argument("--report-every", type=positive_integer, default=100, help=argparse.SUPPRESS)
    trainer.add_argument("--validation-every", type=positive_integer, default=250)
    trainer.add_argument("--accumulation-steps", type=positive_integer, default=1)
    trainer.add_argument("--precision", type=str.lower, choices=PRECISIONS, default="fp32")
    trainer.add_argument("--task", choices=("forward", "reverse", "complete_a", "complete_b", "validate"))
    trainer.add_argument("--held-out-c-bits", type=positive_integer)
    trainer.add_argument("--modulus-bits", type=int, choices=MODULUS_PROFILES, default=16)
    trainer.add_argument("--dataset", help="local ABC JSONL, CSV or CRoCS ZIP")
    trainer.add_argument("--eval-relations", type=positive_integer, default=16)
    trainer.add_argument("--control", type=Path, help="path for pause, stop, cancel and manual save requests")
    trainer.add_argument("--hidden", type=positive_integer, default=48)
    trainer.add_argument("--ffn-hidden", type=positive_integer)
    trainer.add_argument("--attention-hidden", type=positive_integer)
    trainer.add_argument("--experts", type=positive_integer, default=1)
    trainer.add_argument("--embedding-gain", type=str.lower, choices=("true", "false"), default="false",
                         help=argparse.SUPPRESS)
    trainer.add_argument("--loop-gate-indices", type=lambda value: tuple(map(int, value.split(","))), default=(),
                         help=argparse.SUPPRESS)
    trainer.add_argument("--heads", type=positive_integer, default=4)
    trainer.add_argument("--blocks", type=positive_integer, default=2)
    trainer.add_argument("--loops", type=positive_integer, default=2)
    trainer.add_argument("--kind", choices=("looped", "standard", "mlp"), default="looped")
    trainer.add_argument("--h0-alpha", type=float)
    trainer.add_argument("--state-slots", type=int, default=0,
                         help="working-memory state slots appended to the recurrent sequence (0 disables; requires looped)")
    training_source = trainer.add_mutually_exclusive_group()
    training_source.add_argument("--resume", action="store_true")
    training_source.add_argument("--initial-package", type=Path, help="start a new run from an existing .nrsa model")
    training_source.add_argument("--initial-checkpoint", type=Path,
                                 help="start a new run with weights and AdamW state from a training checkpoint")
    trainer.add_argument("--reshape-initial-weights", action="store_true",
                         help="warm-start a changed architecture with the overlapping weights")
    trainer.add_argument("--blocks-per-device", help="block counts in device order; omit with CPU and CUDA for automatic placement")
    trainer.add_argument("--offload-activations", action=argparse.BooleanOptionalAction,
                         help="store tensors saved for backward in system RAM")
    trainer.add_argument("--sampling", choices=SAMPLING_POLICIES, default="uniform",
                         help="adapt the training-task mix from validation metrics")
    # Jack 2026-12-08 授權：質數辨認任務（task=prime）為獨立研究軌子命令，不進七級流程。
    prime_task = commands.add_parser("prime", help="train the standalone primality task (research track; not the RSA ladder)")
    prime_source = prime_task.add_mutually_exclusive_group(required=True)
    prime_source.add_argument("--dataset", type=Path, help="primality dataset root containing manifest.json (schema 3)")
    prime_source.add_argument("--universe-bits", type=int, choices=MODULUS_PROFILES,
                              help="exhaustive universe of [0, 2**bits) instead of a dataset; must equal --modulus-bits")
    prime_task.add_argument("--output", type=Path, default=Path("runs/prime"))
    prime_task.add_argument("--modulus-bits", type=int, choices=MODULUS_PROFILES, default=1024)
    prime_task.add_argument("--seconds", type=float, default=600.0, help="wall-clock training budget in seconds")
    prime_task.add_argument("--batch-size", type=positive_integer, default=64)
    prime_task.add_argument("--learning-rate", type=float, default=0.0003)
    prime_task.add_argument("--seed", type=int, default=42)
    prime_task.add_argument("--split-seed", type=int, help="split seed; default: the manifest's split_seed (or 42)")
    prime_task.add_argument("--validation-every-seconds", type=float, default=60.0)
    prime_task.add_argument("--validation-subsample", type=positive_integer, default=4096)
    prime_task.add_argument("--report-every", type=positive_integer, default=100)
    prime_task.add_argument("--accumulation-steps", type=positive_integer, default=1)
    prime_task.add_argument("--sampling", choices=("balanced", "uniform"), default="balanced",
                            help="balanced: draw each batch half primes / half composites (default)")
    prime_task.add_argument("--precision", type=str.lower, choices=PRECISIONS, default="fp32")
    prime_task.add_argument("--hidden", type=positive_integer, default=48)
    prime_task.add_argument("--heads", type=positive_integer, default=4)
    prime_task.add_argument("--blocks", type=positive_integer, default=2)
    prime_task.add_argument("--loops", type=positive_integer, default=2)
    prime_task.add_argument("--kind", choices=("looped", "standard", "mlp"), default="looped")
    prime_task.add_argument("--h0-alpha", type=float)
    prime_task.add_argument("--state-slots", type=int, default=0,
                            help="working-memory state slots appended to the recurrent sequence (0 disables; requires looped)")
    course = commands.add_parser("course", help="run the seven-level curriculum with no step limit and a final-commit gate")
    course.add_argument("--output", type=Path, default=Path("runs/course"))
    course.add_argument("--datasets", type=Path, default=Path("dataset/dataset_v3/manifest.json"),
                        help="dataset v3 manifest listing the seven capacity sources")
    course.add_argument("--gate-pool", type=Path, default=Path("evaluation/gate_pool_v1"))
    course.add_argument("--gate-block", choices=BLOCKS, default="A", help="cumulative gate version to pass")
    course.add_argument("--gate-every", type=positive_integer, default=100, help="optimizer steps between gate attempts")
    course.add_argument("--validation-every", type=positive_integer, default=500)
    course.add_argument("--eval-relations", type=positive_integer, default=8)
    course.add_argument("--report-every", type=positive_integer, default=25)
    course.add_argument("--replay-ratio", type=float, default=0.0,
                        help="fixed share of each batch drawn from earlier stages' train splits")
    course.add_argument("--batch-size", type=positive_integer, help="override the batch size of every capacity")
    course.add_argument("--learning-rate", type=float, default=0.0003)
    course.add_argument("--seed", type=int, default=42)
    course.add_argument("--data-seed", type=int)
    course.add_argument("--accumulation-steps", type=positive_integer, default=1)
    course.add_argument("--precision", type=str.lower, choices=PRECISIONS, default="fp32")
    course.add_argument("--device", default="cpu")
    course.add_argument("--control", type=Path,
                        help="path for pause, stop and cancel requests; pause keeps weights in memory only")
    course.add_argument("--hidden", type=positive_integer, default=48)
    course.add_argument("--heads", type=positive_integer, default=4)
    course.add_argument("--blocks", type=positive_integer, default=2)
    course.add_argument("--loops", type=positive_integer, default=1)
    course.add_argument("--kind", choices=("looped", "standard"), default="standard")
    course.add_argument("--h0-alpha", type=float)
    course.add_argument("--state-slots", type=int, default=0,
                         help="working-memory state slots appended to the recurrent sequence (0 disables; requires looped)")
    course.add_argument("--stages", type=int, nargs="+", choices=STAGES, default=list(STAGES),
                        help="ascending subset of capacities; the model capacity is the largest stage")
    course.add_argument("--gpu-data-cache", action="store_true",
                        help="encode each capacity's training split once with CPU workers, keep it as int8 in VRAM "
                             "and sample on the GPU; the first step of each stage pays the build cost")
    course.add_argument("--cache-workers", type=int, default=8,
                        help="CPU processes used to build the VRAM data cache")
    adaptive = commands.add_parser("adaptive", help="run the adaptive curriculum loop (V0.1 research track; "
                                                    "no weights are written)")
    adaptive.add_argument("--config", type=Path, required=True, help="experiment JSON (schema_version 1)")
    adaptive.add_argument("--output", type=Path, required=True, help="run directory; must not exist yet")
    adaptive.add_argument("--control", type=Path,
                          help="path for stop and pause requests; default OUTPUT/adaptive.control")
    adaptive.add_argument("--device", default="cpu")
    adaptive_v1 = commands.add_parser("adaptive-v1", help="train and compare adaptive research branches")
    adaptive_v1.add_argument("--config", type=Path, required=True, help="adaptive-v1 experiment JSON")
    adaptive_v1.add_argument("--output", type=Path, required=True, help="research run directory")
    adaptive_v1.add_argument("--devices", default="cpu",
                             help="cpu, cuda:<index>, or a comma-separated list of explicit CUDA devices")
    adaptive_v1.add_argument("--control", type=Path, help="pause file; default OUTPUT/adaptive-v1.control")
    adaptive_v1.add_argument("--resume", action="store_true", help="resume an existing run or comparison")
    comparison = adaptive_v1.add_mutually_exclusive_group()
    comparison.add_argument("--compare", action="store_true", help="run paired A/B/C/D curriculum comparisons")
    comparison.add_argument("--compare-shapes", action="store_true", help="run paired A/B/C/D staged FFN comparisons")
    adaptive_v1.add_argument("--seeds", type=int, nargs="+", help="seeds for comparison, default to the config seed")
    dataset_check = commands.add_parser("dataset-check", help="validate and partition a local ABC source without training")
    dataset_check.add_argument("source", type=Path)
    dataset_check.add_argument("--modulus-bits", type=int, choices=MODULUS_PROFILES, required=True)
    dataset_check.add_argument("--data-seed", type=int, default=42)
    arithmetic_dataset = commands.add_parser(
        "arithmetic-dataset",
        help="generate or verify the frozen four-arithmetic (add/sub/mul/div) dataset family")
    arithmetic_dataset.add_argument("--output", type=Path, default=Path("dataset/arithmetic_v1"))
    arithmetic_dataset.add_argument("--seed", type=int, default=42)
    arithmetic_dataset.add_argument("--relations-per-operation", type=positive_integer, nargs=3,
                                    metavar=("TRAIN", "VALIDATION", "TEST"),
                                    help="default: 300 40 40")
    arithmetic_dataset.add_argument("--verify-only", action="store_true",
                                    help="fail unless the frozen dataset already exists and verifies")
    run = commands.add_parser("run", help="predict C or predict A and B")
    run.add_argument("package", type=Path)
    run_input = run.add_mutually_exclusive_group(required=True)
    run_input.add_argument("expression", nargs="?", help="C or A*B")
    run_input.add_argument("--values", nargs=3, metavar=("A", "B", "C"), help="use _ for a missing field")
    serve = commands.add_parser("serve", help="start the local HTTP API")
    serve.add_argument("package", type=Path, nargs="?")
    serve.add_argument("--models", type=Path, default=Path("models"), help="trusted directory for API model loads")
    serve.add_argument("--port", type=positive_integer, default=8088)
    serve.add_argument("--timeout", type=float, default=15.0, help="inference and queue timeout in seconds")
    serve.add_argument("--enable-inspect", action="store_true")
    serve.add_argument("--allow-legacy-model", action="store_true", help="allow a format-1 startup package")
    listing = commands.add_parser("list", help="list models loaded by the local API")
    loading = commands.add_parser("load", help="load a verified package through the local API")
    loading.add_argument("package", help="package path relative to the service's trusted model directory")
    unloading = commands.add_parser("unload", help="unload the current local API model")
    for command in (listing, loading, unloading):
        command.add_argument("--port", type=positive_integer, default=8088)
    research = commands.add_parser("research", help="run frozen-split model comparisons and representation checks")
    research.add_argument("--output", type=Path, required=True)
    research.add_argument("--steps", type=positive_integer, default=10)
    research.add_argument("--batch-size", type=positive_integer, default=32)
    research.add_argument("--hidden", type=positive_integer, default=16)
    research.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    research.add_argument("--data-seed", type=int, default=42)
    research.add_argument("--held-out-c-bits", type=positive_integer, default=16)
    studio = commands.add_parser("studio", help="open the local training and inference workbench")
    studio.add_argument("--runs", type=Path, default=Path("runs"))
    studio.add_argument("--datasets", type=Path, default=Path("dataset"))
    studio.add_argument("--models", type=Path, default=Path("models"), help="trusted directory for saved .nrsa models")
    studio.add_argument("--port", type=positive_integer, default=8088)
    studio.add_argument("--cluster-url", help="include a configured Orchestrator in the Studio session")
    coordinator = commands.add_parser("orchestrator", help="schedule independent workers")
    coordinator.add_argument("--shared-runs", type=Path, required=True)
    coordinator.add_argument("--state", type=Path, default=Path("runs/.cluster/state.json"))
    coordinator.add_argument("--host", default="127.0.0.1")
    coordinator.add_argument("--port", type=positive_integer, default=8089)
    relative_commands = {
        "worker": "run jobs assigned by an Orchestrator",
        "cluster-status": "list cluster runs and workers",
        "cluster-submit": "submit a JSON training configuration to the Orchestrator",
        "cluster-control": "pause, resume or cancel a cluster run",
    }
    cluster_args = {name: commands.add_parser(name, help=help_text) for name, help_text in relative_commands.items()}
    for argument_parser in cluster_args.values():
        argument_parser.add_argument("--url", default="http://127.0.0.1:8089")
    worker = cluster_args["worker"]
    worker.add_argument("--shared-runs", type=Path, required=True)
    worker.add_argument("--id", required=True)
    worker.add_argument("--node")
    worker.add_argument("--gpu-id")
    worker.add_argument("--device", default="auto")
    worker.add_argument("--once", action="store_true")
    cluster_args["cluster-submit"].add_argument("configuration", type=Path)
    cluster_args["cluster-control"].add_argument("run_id")
    cluster_args["cluster-control"].add_argument("action", choices=("pause", "resume", "cancel"))
    trainer.add_argument("--device", default="auto", help="auto, cpu, one CUDA device, or e.g. cuda:1,cuda:2,cpu")
    for command in (run, serve, studio, research, prime_task):
        command.add_argument("--device", default="auto")
    args = parser.parse_args()

    try:
        if getattr(args, "port", 0) > 65535:
            raise ValueError("--port must be at most 65535")
        if args.command == "dataset-check":
            from .external_data import load_relations, partition_relations

            widths = ModelConfig(modulus_bits=args.modulus_bits).widths
            splits = partition_relations(load_relations(args.source, widths), args.data_seed)
            print(json.dumps({"widths": widths, "relations": {name: len(rows) for name, rows in splits.items()}}, indent=2))
            return
        if args.command == "arithmetic-dataset":
            from .arithmetic import ensure_arithmetic_dataset

            per_operation = (dict(zip(SPLITS, args.relations_per_operation))
                             if args.relations_per_operation else None)
            _, manifest = ensure_arithmetic_dataset(args.output, args.seed,
                                                    relations_per_operation=per_operation,
                                                    verify_only=args.verify_only)
            print(json.dumps({
                "output": str(args.output),
                "operations": manifest["configuration"]["operations"],
                "widths": manifest["configuration"]["widths"],
                "relations": {name: entry["relations"] for name, entry in manifest["splits"].items()},
                "rows": {name: entry["rows"] for name, entry in manifest["splits"].items()},
                "sha256": {name: entry["sha256"] for name, entry in manifest["splits"].items()},
            }, indent=2))
            return
        if args.command in {"list", "load", "unload"}:
            suffix = "" if args.command == "list" else f"/{args.command}"
            body = {"path": args.package} if args.command == "load" else {}
            data = None if args.command == "list" else json.dumps(body).encode()
            headers = {"Content-Type": "application/json"}
            if key := os.environ.get("NEURORSA_ADMIN_KEY"):
                headers["X-API-Key"] = key
            request = Request(f"http://127.0.0.1:{args.port}/v1/models{suffix}", data=data, headers=headers)
            try:
                with urlopen(request, timeout=30) as response:
                    print(json.dumps(json.load(response), indent=2))
            except HTTPError as exc:
                parser.exit(1, f"neurorsa: {exc.read().decode('utf-8')}\n")
            return
        if args.command == "orchestrator":
            import uvicorn
            from .cluster import Orchestrator, cluster_app

            app = cluster_app(Orchestrator(args.state, args.shared_runs), os.environ.get("NEURORSA_CLUSTER_KEY", ""))
            uvicorn.run(app, host=args.host, port=args.port)
            return
        if args.command in cluster_args:
            from .worker import ClusterClient, run_worker

            client = ClusterClient(args.url, os.environ.get("NEURORSA_CLUSTER_KEY", ""))
            if args.command == "worker":
                run_worker(client, args.shared_runs, args.id, args.device, node_id=args.node, gpu_id=args.gpu_id,
                           once=args.once)
            elif args.command == "cluster-submit":
                print(json.dumps(client.request("/cluster/runs", json.loads(args.configuration.read_bytes())), indent=2))
            elif args.command == "cluster-control":
                print(json.dumps(client.request(f"/cluster/runs/{args.run_id}/{args.action}", {}), indent=2))
            else:
                print(json.dumps(client.request("/cluster/status"), indent=2))
            return
        if args.command == "adaptive-v1":
            from .adaptive_v1 import Experiment, run_comparison, run_experiment

            experiment = Experiment.from_json(args.config)
            devices = tuple(part.strip().lower() for part in args.devices.split(","))
            if args.seeds and not (args.compare or args.compare_shapes):
                raise ValueError("--seeds requires --compare or --compare-shapes")
            options = {"resume": args.resume, "control": args.control}
            if args.compare or args.compare_shapes:
                seeds = tuple(args.seeds or (experiment.learning.seed,))
                report = run_comparison(experiment, devices, args.output, seeds, shapes=args.compare_shapes, **options)
            else:
                report = run_experiment(experiment, devices, args.output, **options)
            print(json.dumps({"output": str(args.output), **report}, indent=2))
            if report["status"] == "failed":
                parser.exit(4, "neurorsa: research could not select a valid branch; see registry.json for details\n")
            return
        extra_devices = ()
        if args.command == "train":
            from .training import training_device_names

            device, *others = map(configure_device, training_device_names(args.device))
            extra_devices = tuple(others)
        else:
            device = configure_device(args.device)
        if args.command == "adaptive":
            from .adaptive import AdaptiveConfig, run_adaptive

            settings = AdaptiveConfig.from_json(args.config)
            report = run_adaptive(settings, device, args.output, args.control)
            print(json.dumps({"output": str(args.output), "status": report["status"],
                              "steps": report["steps"], "final_action": report["final_action"],
                              "final_reason": report["final_reason"], "last_dev": report["last_dev"],
                              "held_out": report["held_out"], "resources": report["resources"]},
                             indent=2, default=str))
            if report["status"] == "failed":
                parser.exit(4, f"neurorsa: adaptive run failed: {report['failure']}\n")
        elif args.command == "research":
            from .research import run_research

            report = run_research(args.output, device, seeds=args.seeds, steps=args.steps, hidden=args.hidden,
                                  batch_size=args.batch_size, data_seed=args.data_seed,
                                  held_out_c_bits=args.held_out_c_bits)
            print(json.dumps({"report": str(args.output / "research.json"), "runs": len(report["runs"])}, indent=2))
        elif args.command == "train":
            from .training import TrainingConfig, TrainingInterrupted, train

            if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
                raise ValueError("--learning-rate must be finite and positive")
            if not 0 <= args.seed < 2**63:
                raise ValueError("--seed must be in [0, 2**63)")
            if args.data_seed is not None and not 0 <= args.data_seed < 2**63:
                raise ValueError("--data-seed must be in [0, 2**63)")
            config = ModelConfig(args.hidden, args.heads, args.blocks, args.loops, args.kind, args.h0_alpha,
                                 args.modulus_bits, args.ffn_hidden, args.attention_hidden, args.experts,
                                 args.embedding_gain == "true", args.loop_gate_indices, args.state_slots)
            batch = args.batch_size if args.batch_size is not None else (1 if args.dataset else 64)
            settings = TrainingConfig(
                args.seed, batch, args.learning_rate, args.data_seed, args.train_primes,
                args.validation_primes, args.validation_every, args.accumulation_steps, args.precision, args.task,
                args.held_out_c_bits, args.dataset, args.eval_relations, args.sampling,
            )
            try:
                benchmark = train(config, settings, device, output=args.output, steps=args.steps, resume=args.resume,
                                  report_every=args.report_every, control=args.control, extra_devices=extra_devices,
                                  blocks_per_device=args.blocks_per_device, initial_package=args.initial_package,
                                  initial_checkpoint=args.initial_checkpoint, reshape_initial_weights=args.reshape_initial_weights,
                                  offload_activations=args.offload_activations)
            except TrainingInterrupted as exc:
                print(json.dumps({"event": exc.state, "step": exc.step}), flush=True)
                parser.exit({"paused": 75, "cancelled": 76, "halted": 77, "save_stopped": 78}[exc.state])
            print(json.dumps({"output": str(args.output), "test": benchmark["test"]["tasks"]}, indent=2))
        elif args.command == "prime":
            # Jack 2026-12-08 授權：質數任務獨立軌；wall-clock 預算訓練，不發布 .nrsa 套件。
            from .primality import PrimeSettings, train_prime

            config = ModelConfig(args.hidden, args.heads, args.blocks, args.loops, args.kind, args.h0_alpha,
                                 args.modulus_bits, state_slots=args.state_slots)
            settings = PrimeSettings(args.seed, args.batch_size, args.learning_rate, args.seconds,
                                     args.validation_every_seconds, args.validation_subsample, args.report_every,
                                     args.accumulation_steps, args.precision, args.split_seed, args.sampling)
            result = train_prime(config, settings, device, output=args.output, dataset=args.dataset,
                                 universe_bits=args.universe_bits)
            benchmark = result["benchmark"]
            print(json.dumps({"output": str(args.output), "steps": result["run"]["steps"],
                              "validation_exact_match": benchmark["validation"]["exact_match"],
                              "test_exact_match": benchmark["test"]["exact_match"]}, indent=2))
        elif args.command == "course":
            from .curriculum import run_course

            settings = CourseConfig(
                args.seed, args.data_seed if args.data_seed is not None else args.seed, args.hidden, args.heads,
                args.blocks, args.loops, args.kind, args.h0_alpha, args.state_slots, args.learning_rate, args.accumulation_steps,
                args.precision, args.gate_block, args.gate_every, args.validation_every, args.eval_relations,
                args.report_every, args.replay_ratio,
                {bits: args.batch_size for bits in args.stages} if args.batch_size else dict(BATCH_SIZES),
                tuple(sorted(set(args.stages))), args.datasets, args.gate_pool,
                args.gpu_data_cache, args.cache_workers,
            )
            print(json.dumps(run_course(settings, device, args.output, args.control), indent=2, default=str))
        elif args.command == "run":
            values = (parse_expression(args.expression) if args.expression is not None
                      else parse_values(*(None if value == "_" else value for value in args.values)))
            runtime = Runtime.from_package(args.package, device)
            print(json.dumps(asdict(runtime.solve(values)), indent=2))
        else:
            import uvicorn

            from .server import create_app

            if args.command == "studio":
                from .studio import Studio, mount_studio

                cluster_status = None
                if args.cluster_url:
                    from .worker import ClusterClient

                    cluster_client = ClusterClient(args.cluster_url, os.environ.get("NEURORSA_CLUSTER_KEY", ""))
                    cluster_status = lambda: cluster_client.request("/cluster/status")
                application = create_app()
                mount_studio(application, Studio(args.runs, device, cluster_status=cluster_status,
                                                dataset_root=args.datasets, model_root=args.models))
            else:
                if not math.isfinite(args.timeout) or args.timeout <= 0:
                    raise ValueError("--timeout must be finite and positive")
                runtime = Runtime.from_package(args.package, device, allow_legacy=args.allow_legacy_model) if args.package else None
                application = create_app(
                    runtime, model_root=args.models, device=device, timeout=args.timeout,
                    enable_inspect=args.enable_inspect, admin_key=os.environ.get("NEURORSA_ADMIN_KEY"),
                )
            uvicorn.run(application, host="127.0.0.1", port=args.port)
    except (BadZipFile, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(1, f"neurorsa: {exc}\n")


if __name__ == "__main__":
    main()
