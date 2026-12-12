from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import torch

from .data import DATA_VERSION
from .dataset_store import ensure_dataset, write_json
from .encoding import IGNORE
from .model import ModelConfig, NeuroRSA
from .runtime import Runtime
from .training import TrainingConfig, train


def exact_matches(bits: torch.Tensor, expected: torch.Tensor) -> int:
    return int((bits.argmax(dim=-1).eq(expected) | expected.eq(IGNORE)).all(dim=1).sum())


@torch.inference_mode()
def representation_checks(model: NeuroRSA, train_data, test_data, device: torch.device) -> dict:
    def features(data, count):
        indices = [index for index, sample in enumerate(data.samples)
                   if data.tasks[index] == "reverse" and sample.answer is not None][:count]
        tokens = data.tokens[indices].to(device)
        expected = data.targets[indices].to(device)
        target = torch.tensor([data.samples[index].answer[2].bit_count() for index in indices], dtype=torch.float64)
        state = []
        _, logits = model(tokens, trace=state)
        return tokens, expected, target, state, logits

    _, _, train_target, train_state, _ = features(train_data, 128)
    tokens, expected, target, states, logits = features(test_data, 32)
    result = {"examples": len(target), "train_probe_examples": len(train_target),
              "exact_matches": exact_matches(logits, expected), "probe_mean_absolute_error": {}}
    baseline = train_target.mean()
    result["constant_probe_mean_absolute_error"] = (target - baseline).abs().mean().item()
    for name, index in (("input", 0), ("final", -1)):
        train_cls = train_state[index][:, 0].cpu().double()
        test_cls = states[index][:, 0].cpu().double()
        mean = train_cls.mean(dim=0)
        x = train_cls - mean
        penalty = torch.eye(x.shape[1], dtype=x.dtype) * 0.1
        weights = torch.linalg.solve(x.T @ x + penalty, x.T @ (train_target - baseline))
        result["probe_mean_absolute_error"][name] = ((test_cls - mean) @ weights + baseline - target).abs().mean().item()

    loop = 1
    _, replay = model(tokens, resume_state=states[loop], start_loop=loop)
    torch.testing.assert_close(replay, logits)
    patched = states[loop].clone()
    patched[:, 0, :] = states[loop].roll(1, dims=0)[:, 0, :]
    _, intervention = model(tokens, resume_state=patched, start_loop=loop)
    result["activation_patching"] = {
        "loop": loop, "site": "CLS", "control_exact_matches": exact_matches(replay, expected),
        "intervention_exact_matches": exact_matches(intervention, expected),
        "changed_candidates": int(intervention.argmax(dim=-1).ne(logits.argmax(dim=-1)).any(dim=1).sum()),
    }
    hook = model.blocks[0].register_forward_hook(lambda _module, arguments, _output: arguments[0])
    try:
        _, ablated = model(tokens)
    finally:
        hook.remove()
    result["block_ablation"] = {"block": 0, "exact_matches": exact_matches(ablated, expected),
                                "changed_candidates": int(ablated.argmax(dim=-1).ne(logits.argmax(dim=-1)).any(dim=1).sum())}
    latent = states[-1][0].cpu().double()
    centered = latent - latent.mean(dim=0)
    u, singular, _ = torch.linalg.svd(centered, full_matrices=False)
    rank = min(2, singular.numel())
    result["latent_geometry"] = {
        "token_ids": tokens[0].cpu().tolist(), "activation": latent.tolist(),
        "singular_values": singular.tolist(), "token_pca": (u[:, :rank] * singular[:rank]).tolist(),
        "fft_axis": "token position, averaged across hidden channels",
        "fft_magnitude": torch.fft.rfft(latent, dim=0).abs().mean(dim=1).tolist(),
    }
    first_block = model.blocks[0]
    if hasattr(first_block, "qkv"):
        original = states[0][:1]
        if hasattr(model, "reinject"):
            original = original + model.reinject(original)
        projections = first_block.qkv(first_block.attention_norm(original))
        q, k, _ = projections.reshape(1, projections.shape[1], 3, first_block.heads, -1).permute(2, 0, 3, 1, 4)
        result["first_block_attention"] = ((q @ k.transpose(-1, -2)) * q.shape[-1]**-0.5).softmax(dim=-1)[0].cpu().tolist()
    return result


def run_research(output: Path, device: torch.device, *, seeds: list[int], steps: int, hidden: int,
                 batch_size: int, data_seed: int = 42, held_out_c_bits: int = 16) -> dict:
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("research seeds must be nonempty and unique")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "research.json").exists():
        raise ValueError("research report already exists; use a new output directory")
    config = ModelConfig(hidden=hidden, heads=2, blocks=1, loops=2)
    settings = TrainingConfig(seeds[0], batch_size, 0.0003, data_seed=data_seed, held_out_c_bits=held_out_c_bits,
                              validation_every=min(steps, 250))
    arms = {
        "looped": (config, None), "looped_no_h0": (replace(config, h0_alpha=0.0), None),
        "standard_parameters": (replace(config, kind="standard", loops=1), None),
        "standard_depth": (replace(config, kind="standard", loops=1, blocks=2), None),
        "mlp": (replace(config, kind="mlp", loops=1), None),
        "single_factor": (config, "reverse"),
    }
    plan = {"seeds": seeds, "max_steps_per_run": steps, "device": str(device), "data_seed": data_seed,
            "held_out_c_bits": held_out_c_bits, "batch_size": batch_size,
            "test_roles": {"test_a": "unseen products", "test": "unseen primes (Test B)",
                           "test_c": "unseen C bit length", "test_d": "negative class shift"},
            "arms": list(arms), "validation_every": settings.validation_every}
    write_json(output / "research_plan.json", plan)
    results = []
    dataset_hash = None
    for seed in seeds:
        for name, (architecture, task) in arms.items():
            directory = output / f"{name}-seed-{seed}"
            arm_settings = replace(settings, seed=seed, task=task)
            print(json.dumps({"arm": name, "seed": seed}), flush=True)
            started = perf_counter()
            checkpoint_exists = (directory / "checkpoint.pt").exists()
            benchmark = train(architecture, arm_settings, device, output=directory, steps=steps,
                              resume=checkpoint_exists, report_every=steps)
            elapsed = perf_counter() - started
            config_fingerprint = json.loads((directory / "metrics.json").read_bytes())["run"]["dataset_sha256"]
            if dataset_hash is not None and config_fingerprint != dataset_hash:
                raise ValueError("research arms used different frozen datasets")
            dataset_hash = config_fingerprint
            runtime = Runtime.from_package(directory, device, allow_legacy=False)
            comparisons = {split: benchmark[split]["tasks"] for split in plan["test_roles"]}
            record = {"arm": name, "seed": seed, "run_id": directory.name,
                      "parameters": sum(parameter.numel() for parameter in runtime.model.parameters()),
                      "effective_blocks": architecture.blocks * architecture.loops,
                      "training_and_evaluation_seconds": elapsed,
                      "gpu_wall_hours": elapsed / 3600 if device.type == "cuda" else None,
                      "test_scores": comparisons}
            if name == "looped":
                splits, _ = ensure_dataset(directory / "dataset", data_seed, settings.train_primes,
                                           settings.validation_primes, DATA_VERSION, held_out_c_bits)
                diagnostics = representation_checks(runtime.model, splits["train"], splits["test"], device)
                write_json(directory / "representation.json", diagnostics)
                record["representation"] = directory.name + "/representation.json"
            results.append(record)
            write_json(output / "research_progress.json", {"plan": plan, "runs": results})
    report = {"plan": plan, "dataset_sha256": dataset_hash, "runs": results,
              "interpretation": "Matched budget controls are identified by measured parameter count and effective depth. A short run only verifies the evaluation pipeline."}
    write_json(output / "research.json", report)
    return report
