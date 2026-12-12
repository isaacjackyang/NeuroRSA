"""GPU efficiency benchmark for course training at one capacity.

Isolates why utilisation is low for a 450k-parameter model: the project's
``ExternalDataset.batch`` builds every sample in Python and copies it to the GPU each step, so the
device idles between tiny kernels. Each measured configuration is printed as one JSON line.

Measured knobs: sampling path (python vs GPU-resident int8 cache), batch size, precision, torch.compile.
"""
from argparse import ArgumentParser
from json import dumps
from pathlib import Path
from threading import Thread
from time import perf_counter, sleep

import torch

from neurorsa.curriculum import TASKS, widths_for
from neurorsa.data import Dataset
from neurorsa.external_data import ExternalDataset, load_relations, partition_relations
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.training import losses

TASK_INDEX = {task: index for index, task in enumerate(TASKS)}


def gpu_utilisation(device_index: int, stop: list, samples: list) -> None:
    from subprocess import run
    while not stop[0]:
        try:
            out = run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                       f"--id={device_index}", "--format=csv,noheader,nounits"],
                      capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                util = int(out.split(",")[0])
                samples.append(util)
        except Exception:
            samples.append(-1)
        sleep(0.4)


def gpu_cache(dataset: ExternalDataset, width: int, chunk: int = 8192):
    """Precompute every (relation, task) sample once and keep it on the GPU as int8."""
    total = len(dataset)
    tokens, targets = [], []
    for start in range(0, total, chunk):
        rows = torch.arange(start, min(start + chunk, total))
        batch_tokens, _, batch_targets = dataset.batch(rows)
        tokens.append(batch_tokens.to(torch.int8))
        targets.append(batch_targets.to(torch.int8))
    return (torch.cat(tokens), torch.zeros(total, dtype=torch.int8), torch.cat(targets))


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-parent", type=Path, default=Path("dataset/dataset_128_v6"))
    parser.add_argument("--source", type=Path, default=Path("dataset/dataset_128_v6/128/rsa128_abc_v4.jsonl"))
    parser.add_argument("--bits", type=int, default=128)
    parser.add_argument("--relations", type=int, default=20000, help="relations to cache for the bench")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--configs", default="python:64:fp32:0,python:256:fp32:0,python:64:bf16:0,gpu:64:fp32:0,"
                                             "gpu:256:fp32:0,gpu:256:bf16:0,gpu:1024:bf16:0,gpu:2048:bf16:0,"
                                             "gpu:256:bf16:1,gpu:1024:bf16:1",
                        help="comma separated path:batch:precision:compile list")
    arguments = parser.parse_args()

    device = torch.device(arguments.device)
    widths = widths_for(arguments.bits)
    split = partition_relations(load_relations(arguments.source, widths), 42)["train"][: arguments.relations]
    dataset = ExternalDataset(split, widths)
    total = len(dataset)
    print(dumps({"phase": "ready", "bits": arguments.bits, "relations": len(split), "samples": total,
                 "token_length": sum(widths) + 1, "device": str(device),
                 "gpu": torch.cuda.get_device_name(device)}), flush=True)

    # Isolate the Python sampling cost alone (no model, no GPU).
    started = perf_counter()
    probe_rows = torch.randint(total, (64,))
    for _ in range(50):
        dataset.batch(probe_rows)
    python_batch_seconds = (perf_counter() - started) / 50
    print(dumps({"phase": "python_sampling", "batch": 64, "seconds_per_batch": round(python_batch_seconds, 5),
                 "samples_per_second": round(64 / python_batch_seconds, 1)}), flush=True)

    cache = gpu_cache(dataset, sum(widths) + 1)
    cache_gpu = tuple(tensor.to(device) for tensor in cache)
    print(dumps({"phase": "cache", "samples": total, "mib": round(sum(t.numel() * t.element_size()
                                                                     for t in cache_gpu) / 1024**2, 1)}),
          flush=True)

    generator = torch.Generator(device=device).manual_seed(7)
    for configuration in arguments.configs.split(","):
        path, batch, precision, compiled = configuration.split(":")
        batch = int(batch)
        util_samples: list[int] = []
        stop = [False]
        model = optimizer = None
        try:
            torch.manual_seed(42)
            model = NeuroRSA(ModelConfig(arguments.hidden, arguments.heads, arguments.blocks, 1,
                                         "standard", None, 512)).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            if path == "gpu" and compiled == "1":
                model = torch.compile(model, dynamic=False)
            watcher = Thread(target=gpu_utilisation, args=(device.index, stop, util_samples), daemon=True)
            watcher.start()
            model.train()
            started = perf_counter()
            first = last = None
            for step in range(arguments.steps):
                optimizer.zero_grad(set_to_none=True)
                if path == "python":
                    selection = torch.randint(total, (batch,))
                    tokens, labels, targets = dataset.batch(selection)
                    tasks = torch.tensor([TASK_INDEX[TASKS[int(row) % len(TASKS)]] for row in selection.tolist()])
                    tokens, labels, targets, tasks = (tokens.to(device), labels.to(device), targets.to(device),
                                                      tasks.to(device))
                else:
                    selection = torch.randint(total, (batch,), generator=generator, device=device)
                    tokens = cache_gpu[0][selection].long()
                    labels = cache_gpu[1][selection].long()
                    targets = cache_gpu[2][selection].long()
                    tasks = (selection % len(TASKS)).long()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
                    classes, bits = model(tokens, widths=widths)
                    classification, numeric = losses(classes, bits, labels, targets, tasks)
                    (classification + numeric).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                value = numeric.item()
                first = value if first is None else first
                last = value
            torch.cuda.synchronize()
            seconds = perf_counter() - started
            print(dumps({"config": configuration, "steps": arguments.steps, "seconds": round(seconds, 2),
                         "steps_per_second": round(arguments.steps / seconds, 2),
                         "samples_per_second": round(arguments.steps * batch / seconds, 1),
                         "numeric_first": round(first, 4), "numeric_last": round(last, 4),
                         "peak_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1),
                         "gpu_util_avg": round(sum(util_samples) / max(1, len(util_samples)), 1),
                         "gpu_util_max": max(util_samples) if util_samples else None}), flush=True)
        except Exception as error:
            print(dumps({"config": configuration, "error": f"{type(error).__name__}: {error}"}), flush=True)
        finally:
            stop[0] = True
            del model, optimizer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
