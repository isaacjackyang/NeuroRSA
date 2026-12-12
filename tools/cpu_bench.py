"""CPU throughput benchmark: how much work can the multi-core side usefully feed the GPU?

Two costs matter for a stream-fed RSA trainer:
  generate  - GMP prime search producing a fresh (a, b, c) relation
  encode    - turning a relation into the 10 task samples (tokens/labels/targets)

Both are pure Python CPU work. Measured single-core and with a worker pool so the pool size can be
chosen to keep the GPU fed instead of guessed.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from json import dumps
from random import Random
from time import perf_counter


def worker(count: int, seed: int, bits: int, mode: str) -> dict:
    from random import Random as _Random
    import gmpy2
    from neurorsa.encoding import encode, masked_target
    from neurorsa.external_data import TASKS, samples_for

    widths = (bits // 2, bits // 2, bits)
    rng = _Random(seed)
    half = bits // 2

    def prime() -> int:
        value = rng.getrandbits(half) | (1 << (half - 1)) | 1
        return int(gmpy2.next_prime(value))

    started = perf_counter()
    relations = 0
    encoded = 0
    while relations < count:
        a = prime()
        b = prime()
        if a == b or (a * b).bit_length() != bits:
            continue
        relations += 1
        relation = (min(a, b), max(a, b), a * b)
        if mode == "encode":
            for sample in samples_for(relation):
                tokens = encode(sample.inputs, widths)
                masked_target(tokens, sample.answer, widths)
                encoded += 1
    return {"workers": 1, "mode": mode, "relations": relations, "encoded_samples": encoded,
            "tasks_per_relation": len(TASKS), "seconds": perf_counter() - started}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--relations", type=int, default=4000)
    parser.add_argument("--bits", type=int, default=128)
    parser.add_argument("--pools", default="1,4,8,16")
    arguments = parser.parse_args()

    from os import cpu_count
    print(dumps({"phase": "host", "logical_cpus": cpu_count()}), flush=True)
    for mode in ("generate", "encode"):
        for pool in [int(value) for value in arguments.pools.split(",")]:
            started = perf_counter()
            total = tasks = 0
            with ProcessPoolExecutor(max_workers=pool) as executor:
                for index, result in enumerate(executor.map(
                        worker, [arguments.relations] * pool,
                        [arguments.bits * 1_000_003 + 7_919 * index for index in range(pool)],
                        [arguments.bits] * pool, [mode] * pool)):
                    total += result["relations"]
                    tasks = result["tasks_per_relation"]
            seconds = perf_counter() - started
            print(dumps({"mode": mode, "bits": arguments.bits, "workers": pool, "relations": total,
                         "seconds": round(seconds, 2),
                         "relations_per_second": round(total / seconds, 1),
                         "samples_per_second": round(total * tasks / seconds, 1)}), flush=True)


if __name__ == "__main__":
    main()
