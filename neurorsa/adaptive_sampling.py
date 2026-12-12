from collections.abc import Mapping
import math

import torch
from torch import Tensor


SAMPLING_POLICIES = ("uniform", "adaptive")
MIN_VALIDATION_EXAMPLES = 4
BASE_SAMPLE_SHARE = 0.5


class AdaptiveSampler:
    """Adjust the mix of training tasks using metrics from the frozen validation split."""

    def __init__(self, tasks: Mapping[str, int], task_ids: Tensor, task: str | None = None):
        self.rows = {name: (task_ids == index).nonzero().flatten()
                     for name, index in tasks.items() if task is None or name == task}
        self.names = tuple(self.rows)
        total = sum(len(rows) for rows in self.rows.values())
        self.base = {name: len(rows) / total for name, rows in self.rows.items()}
        self.mix = self.base.copy()
        self.best = {}

    def sample(self, size: int, generator: torch.Generator) -> Tensor:
        weights = torch.tensor([self.mix[name] for name in self.names], dtype=torch.float64)
        picks = torch.multinomial(weights, size, replacement=True, generator=generator)
        rows = torch.empty_like(picks)
        for index in picks.unique().tolist():
            selected = (picks == index).nonzero().flatten()
            pool = self.rows[self.names[index]]
            rows[selected] = pool[torch.randint(len(pool), (len(selected),), generator=generator)]
        return rows

    def update(self, tasks: dict) -> dict:
        metrics, priority = {}, {}
        for name in self.names:
            report = tasks.get(name, {})
            metric, denominator = (("classification_accuracy", "examples") if name == "validate"
                                   else ("exact_match", "numeric_examples"))
            count, score = report.get(denominator, 0), report.get(metric)
            metrics[name] = {"metric": metric, "examples": count, "score": score}
            if score is None or count < MIN_VALIDATION_EXAMPLES:
                continue
            best = max(self.best.get(name, score), score)
            priority[name] = (1.0 - score) + (best - score)
            self.best[name] = best

        before = self.mix
        total_priority = sum(priority.values())
        self.mix = self.base.copy()
        if total_priority:
            eligible_share = sum(self.base[name] for name in priority)
            for name, weight in priority.items():
                self.mix[name] = (BASE_SAMPLE_SHARE * self.base[name]
                                  + (1 - BASE_SAMPLE_SHARE) * eligible_share * weight / total_priority)
        return {"action": "adjust" if self.mix != before else "hold", "metrics": metrics,
                "previous_mix": before, "next_mix": self.mix.copy()}

    def state_dict(self) -> dict:
        return {"mix": self.mix.copy(), "best": self.best.copy()}

    def load_state_dict(self, state: dict) -> None:
        mix, best = dict(state["mix"]), dict(state["best"])
        if (mix.keys() != self.base.keys() or not best.keys() <= self.base.keys()
                or not all(0 <= value <= 1 for value in (*mix.values(), *best.values()))
                or not math.isclose(sum(mix.values()), 1.0)):
            raise ValueError("adaptive sampling state does not match the training tasks")
        self.mix, self.best = mix, best
