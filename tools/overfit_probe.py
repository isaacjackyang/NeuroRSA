"""Memorisation probe: can this architecture reproduce a handful of known factorisations?

One-shot diagnostic, not a course run. It trains on a tiny fixed set of relations and scores them
with the SAME decoding path the frozen gate uses (`factor_predictions`), so a zero here is a
statement about the model/encoding, not about data volume or sampling.

Nothing is written to disk except the log: no weights, no checkpoint, no deployment package.
"""
from argparse import ArgumentParser
from json import dumps
from pathlib import Path
from time import perf_counter

import torch

from neurorsa.curriculum import TASKS, factor_predictions, token_length, widths_for
from neurorsa.external_data import ExternalDataset, load_relations
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.training import losses
from neurorsa.curriculum import GateQuestion


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="ABC jsonl for the capacity")
    parser.add_argument("--bits", type=int, required=True, choices=(128, 256, 512, 1024))
    parser.add_argument("--max-bits", type=int, default=512, choices=(512, 1024, 2048, 3072, 4096),
                        help="model capacity profile (the model's fixed maximum); >= --bits")
    parser.add_argument("--relations", type=int, default=8, help="how many relations to memorise")
    parser.add_argument("--holdout", type=int, default=0,
                        help="unseen relations scored every --score-every (generalisation test)")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--kind", default="standard", choices=("standard", "looped"))
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--score-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:1")
    arguments = parser.parse_args()

    torch.manual_seed(arguments.seed)
    device = torch.device(arguments.device)
    widths = widths_for(arguments.bits)
    all_relations = load_relations(arguments.source, widths)
    relations = all_relations[: arguments.relations]
    if len(relations) < arguments.relations:
        raise SystemExit(f"source has fewer than {arguments.relations} relations")
    holdout = all_relations[arguments.relations: arguments.relations + arguments.holdout]
    if arguments.holdout and len(holdout) < arguments.holdout:
        raise SystemExit(f"source needs {arguments.relations + arguments.holdout} relations for train+holdout")
    dataset = ExternalDataset(relations, widths)
    samples = len(relations) * len(TASKS)

    def question_set(prefix: str, rows) -> tuple[tuple[GateQuestion, ...], dict]:
        items = tuple(GateQuestion(f"{prefix}{index}", arguments.bits, relation[2])
                      for index, relation in enumerate(rows))
        keys = {item.question_id: (min(relation[0], relation[1]), max(relation[0], relation[1]))
                for item, relation in zip(items, rows)}
        return items, keys

    questions, answers = question_set("train", relations)
    holdout_questions, holdout_answers = question_set("holdout", holdout)

    model = NeuroRSA(ModelConfig(arguments.hidden, arguments.heads, arguments.blocks, arguments.loops,
                                 arguments.kind, None, max(arguments.max_bits, arguments.bits))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.learning_rate)
    parameters = sum(value.numel() for value in model.parameters())
    task_index = {task: index for index, task in enumerate(TASKS)}
    generator = torch.Generator().manual_seed(arguments.seed + 1)
    print(dumps({"phase": "start", "bits": arguments.bits, "relations": len(relations), "samples": samples,
                 "parameters": parameters, "token_length": token_length(arguments.bits),
                 "device": str(device), "cuda_name": torch.cuda.get_device_name(device)
                 if device.type == "cuda" else None}), flush=True)

    def score_set(items, keys) -> dict:
        outcomes = factor_predictions(model, items, device)
        solved = 0
        for outcome in outcomes:
            expected = keys[outcome["id"]]
            outcome["exact_match"] = {outcome["predicted_a"], outcome["predicted_b"]} == {
                str(expected[0]), str(expected[1])}
            outcome["passed"] = outcome["exact_match"] and outcome["product_ok"] and outcome["candidate_verified"]
            solved += int(outcome["passed"])
        return {"solved": solved, "required": len(items),
                "products_ok": sum(int(outcome["product_ok"]) for outcome in outcomes),
                "predictions": [(outcome["predicted_a"], outcome["predicted_b"], outcome["passed"])
                                for outcome in outcomes]}

    def score() -> dict:
        model.eval()
        train_report = score_set(questions, answers)
        # Holdout relations are disjoint moduli from the training set (the generator dedupes moduli).
        holdout_report = score_set(holdout_questions, holdout_answers) if holdout_questions else None
        model.train()
        return {"train": train_report, "holdout": holdout_report}

    best = best_holdout = 0
    started = perf_counter()
    model.train()
    for step in range(1, arguments.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        selection = torch.randint(samples, (min(arguments.batch, samples),), generator=generator)
        tokens, labels, targets = dataset.batch(selection)
        tasks = torch.tensor([task_index[TASKS[int(row) % len(TASKS)]] for row in selection.tolist()])
        tokens, labels, targets, tasks = (tokens.to(device), labels.to(device), targets.to(device),
                                          tasks.to(device))
        classes, bits_out = model(tokens, widths=widths)
        classification, numeric = losses(classes, bits_out, labels, targets, tasks)
        (classification + numeric).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % arguments.score_every == 0 or step == arguments.steps:
            report = score()
            train_report = report["train"]
            best = max(best, train_report["solved"])
            line = {"step": step, "classification_loss": round(classification.item(), 6),
                    "numeric_loss": round(numeric.item(), 6), "solved": train_report["solved"],
                    "required": train_report["required"], "products_ok": train_report["products_ok"],
                    "train_best": best, "seconds": round(perf_counter() - started, 1),
                    "first_prediction": train_report["predictions"][0]}
            if report["holdout"]:
                best_holdout = max(best_holdout, report["holdout"]["solved"])
                line |= {"holdout_solved": report["holdout"]["solved"],
                         "holdout_required": report["holdout"]["required"], "holdout_best": best_holdout}
            print(dumps(line), flush=True)
            if train_report["solved"] == train_report["required"]:
                print(dumps({"phase": "memorised", "step": step, "train": train_report["solved"],
                             "holdout_solved": (report["holdout"] or {}).get("solved"),
                             "verdict": "architecture reproduces known factorisations"}), flush=True)
                if not holdout_questions:
                    return
    print(dumps({"phase": "finished", "train_best": best, "train_required": len(questions),
                 "holdout_best": best_holdout, "holdout_required": len(holdout_questions),
                 "seconds": round(perf_counter() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
