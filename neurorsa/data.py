from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isqrt
from random import Random

import torch
from torch import Tensor

from .domain import WIDTHS, Values, is_prime, task_for
from .encoding import encode, masked_target

SPLITS = ("train", "validation", "test")
RESEARCH_SPLITS = ("test_a", "test_c", "test_d")
DATA_VERSION = 2
PRIMES = tuple(n for n in range(2, 1 << WIDTHS[0]) if is_prime(n))
DEFAULT_TRAIN_PRIMES = 38
DEFAULT_VALIDATION_PRIMES = 8


@dataclass(frozen=True)
class Sample:
    inputs: Values
    answer: Values | None
    negative_reason: str | None = None


@dataclass(frozen=True)
class Dataset:
    tokens: Tensor
    labels: Tensor
    targets: Tensor
    tasks: tuple[str, ...]
    primes: tuple[int, ...]
    samples: tuple[Sample, ...] = ()
    widths: tuple[int, int, int] = WIDTHS

    def __len__(self) -> int:
        return len(self.tokens)

    def batch(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.tokens[rows], self.labels[rows], self.targets[rows]


def negative_buckets(random: Random) -> dict[str, dict[tuple[int, int], list[int]]]:
    # Count prime factors with multiplicity within the fixed data domain.
    limit = 1 << WIDTHS[2]
    multiplicities = bytearray(limit)
    for prime in range(2, limit):
        if multiplicities[prime]:
            continue
        power = prime
        while power < limit:
            for multiple in range(power, limit, power):
                multiplicities[multiple] += 1
            power *= prime

    buckets = defaultdict(list)
    for c in range(2, limit):
        if multiplicities[c] != 2 or isqrt(c) ** 2 == c:
            buckets[c.bit_length(), c % 2].append(c)

    splits = {split: {} for split in SPLITS}
    for key, values in buckets.items():
        random.shuffle(values)
        splits["validation"][key] = values[0::8]
        splits["test"][key] = values[1::8]
        splits["train"][key] = [value for index, value in enumerate(values) if index % 8 >= 2]
    return splits


def negative_product(c: int, buckets: dict[tuple[int, int], list[int]], random: Random) -> int:
    width, parity = c.bit_length(), c % 2
    values = buckets.get((width, parity))
    if not values:
        closest = min((key for key, bucket in buckets.items() if bucket),
                      key=lambda key: (key[1] != parity, abs(key[0] - width)))
        values = buckets[closest]
    return random.choice(values)


def product_negative_reason(c: int) -> str:
    if is_prime(c):
        return "prime_product"
    root = isqrt(c)
    return "repeated_factor_product" if root * root == c and is_prime(root) else "multiple_factors"


def split_sizes(train: int, validation: int) -> tuple[int, int, int]:
    test = len(PRIMES) - train - validation
    if min(train, validation, test) < 2:
        raise ValueError(f"each split needs at least two of the {len(PRIMES)} available primes")
    return train, validation, test


def build_datasets(seed: int, *, train_primes: int = DEFAULT_TRAIN_PRIMES,
                   validation_primes: int = DEFAULT_VALIDATION_PRIMES,
                   version: int = DATA_VERSION, held_out_c_bits: int | None = None) -> dict[str, Dataset]:
    if version not in {1, DATA_VERSION}:
        raise ValueError("unsupported dataset generator version")
    random = Random(seed)
    split_sizes(train_primes, validation_primes)
    primes = list(PRIMES)
    random.shuffle(primes)
    cutoff = train_primes + validation_primes
    groups = (primes[:train_primes], primes[train_primes:cutoff], primes[cutoff:])
    buckets = negative_buckets(random)
    group_by_split = dict(zip(SPLITS, groups))
    pair_by_split = {name: list(combinations(sorted(group), 2)) for name, group in group_by_split.items()}
    if held_out_c_bits is not None:
        if version != DATA_VERSION or not 3 <= held_out_c_bits <= WIDTHS[2]:
            raise ValueError("research C bit length requires the current generator and a length in [3, 16]")
        observed, held_out = [], []
        for a, b in pair_by_split["train"]:
            partition = held_out if (a * b).bit_length() == held_out_c_bits else observed
            partition.append((a, b))
        if len(observed) < 9 or not held_out:
            raise ValueError("split has insufficient examples for the requested C length")
        pair_by_split["train"] = [pair for index, pair in enumerate(observed) if index % 8 >= 2]
        pair_by_split["test_a"] = observed[0::8]
        pair_by_split["test_c"] = held_out
        pair_by_split["test_d"] = observed[1::8]
        partitioned = defaultdict(dict)
        for key, values in buckets["train"].items():
            if key[0] == held_out_c_bits:
                partitioned["test_c"][key] = values
            else:
                partitioned["train"][key] = [value for index, value in enumerate(values) if index % 8 >= 2]
                partitioned["test_a"][key] = values[0::8]
                # Test D deliberately changes the C-only negative class and its frequency.
                partitioned["test_d"][key] = [value for value in values[1::8] if is_prime(value)]
        buckets.update(partitioned)
        group_by_split.update((name, groups[0]) for name in RESEARCH_SPLITS)
    composites = defaultdict(list)
    for n in range(4, 1 << WIDTHS[0]):
        if not is_prime(n):
            composites[n.bit_length(), n % 2].append(n)

    datasets = {}
    seen_inputs = set()
    for split, group in group_by_split.items():
        split_buckets = buckets[split]
        split_composites = composites
        if version == DATA_VERSION:
            excluded = set(PRIMES).difference(group)
            split_buckets = exclude_factors(split_buckets, excluded)
            split_composites = defaultdict(list, exclude_factors(composites, excluded))
        samples = []
        pairs = pair_by_split[split]
        for index, (a, b) in enumerate(pairs):
            c = a * b
            negative_c = negative_product(c, split_buckets, random)
            negative_reason = product_negative_reason(negative_c)
            wrong_a, wrong_b = pairs[(index + 1) % len(pairs)]
            inconsistent_c = wrong_a * wrong_b if index % 2 and len(pairs) > 1 else negative_c
            samples.extend((Sample((None, None, c), (a, b, c)),
                            Sample((None, None, negative_c), None, negative_reason)))
            for left, right in ((a, b), (b, a)):
                answer = (left, right, c)
                same_width_composites = split_composites[left.bit_length(), left % 2]
                invalid_left = random.choice(same_width_composites) if same_width_composites else right
                operand_reason = "composite_operand" if same_width_composites else "equal_factors"
                samples.extend((
                    Sample((left, right, None), answer), Sample((invalid_left, right, None), None, operand_reason),
                    Sample((None, right, c), answer), Sample((None, right, negative_c), None, negative_reason),
                    Sample((left, None, c), answer), Sample((left, None, negative_c), None, negative_reason),
                    Sample(answer, answer), Sample((left, right, inconsistent_c), None, "product_mismatch"),
                ))
        if version == DATA_VERSION:
            unique = {}
            for sample in samples:
                if held_out_c_bits is not None and sample.inputs in seen_inputs:
                    if sample.answer is not None:
                        raise ValueError("positive task input overlaps across research splits")
                    continue
                original = unique.setdefault(sample.inputs, sample)
                if original != sample:
                    raise ValueError("conflicting labels for the same task input")
            samples = list(unique.values())
            seen_inputs.update(unique)
        datasets[split] = make_dataset(samples, group)
    return datasets


def exclude_factors(buckets: dict, excluded: set[int]) -> dict:
    return {key: [value for value in values if all(value % prime != 0 for prime in excluded)]
            for key, values in buckets.items()}


def make_dataset(samples: list[Sample], group: list[int], widths: tuple[int, int, int] = WIDTHS) -> Dataset:
    encoded = [encode(sample.inputs, widths) for sample in samples]
    return Dataset(
        tokens=torch.tensor(encoded, dtype=torch.long).reshape(-1, sum(widths) + 1),
        labels=torch.tensor([int(sample.answer is not None) for sample in samples], dtype=torch.long),
        targets=torch.tensor([masked_target(tokens, sample.answer, widths) for tokens, sample in zip(encoded, samples)],
                             dtype=torch.long).reshape(-1, sum(widths) + 1),
        tasks=tuple(task_for(sample.inputs) for sample in samples),
        primes=tuple(sorted(group)),
        samples=tuple(samples),
        widths=widths,
    )
