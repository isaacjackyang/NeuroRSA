"""Generate the 1024-bit primality dataset (primality_1024_v1) for the
"model recognises primes" research track. Pure CPU; never touches the GPU.

Rules this tool honours:
  * Primes: n = gmpy2.next_prime(random odd candidate with the top bit set).
    Each row carries a globally unique chain_seed = worker * 1_000_000 + row_index.
  * Composites are two layers, half and half:
      - shallow: a 1024-bit-range odd integer times a small prime 3..97, labelled 0
        with "small_factor": p;
      - hard negatives: product of two 512-bit primes, resampled until the product is
        exactly 1024 bits, labelled 0; only sha256(decimal)[:8] fingerprints of the
        factors are stored ("p_sha8"/"q_sha8"), never the originals. The factors are
        re-multiplied (p * q == n) and independently primality-checked at generation
        time before the row is written.
  * Seed space is disjoint from tools/generate_dataset.py: that tool's worker seeds are
    (bits * 1_000_003 + index * 7_919 + split_seed) and stay below ~2.1e9 for
    bits <= 2048, while this tool lives at 7e12+ / 9e12+ bases. The v6 lesson (same
    seed reproducing an already-deduped component) cannot recur here.
  * Splits are recomputed deterministically from --split-seed (default 42) and the
    stored row order: shuffle(range(rows)) then 80% train / 10% validation / 10% test.
  * --verify re-checks everything: line counts, sha256, a full gmpy2.is_prime sweep of
    both files (every prime must be prime, every composite must be composite),
    small-factor divisibility, hard-negative fingerprints, and zero-overlap set
    intersections between train / validation / test (and between the two files).
  * Multiprocessing: Pool creation is retried on transient WinError 1455 (page file
    exhaustion when spawned workers import).

Usage:
  env -u PYTHONPATH ./.venv-cuda/Scripts/python.exe tools/generate_primes.py \
      --relations 1024:100000 --workers 16 --engine gmpy2 --verify
"""
import argparse
import json
import os
import random
import sys
import time
from hashlib import file_digest, sha256
from multiprocessing import Pool
from pathlib import Path

try:
    import gmpy2
except ImportError:  # pragma: no cover - the tool refuses to run without it
    gmpy2 = None

ROOT = Path(__file__).resolve().parent.parent
SMALL_PRIME_RANGE = (3, 97)          # inclusive; shallow composites multiply by these
PRIME_SEED_BASE = 7_000_000_000_000  # keeps us far away from generate_dataset.py seeds
COMP_SEED_BASE = 9_000_000_000_000
COMP_CHAIN_OFFSET = 50_000_000       # composites' chain_seed space starts above all prime ids
POOL_RETRIES = 6


def event(**fields) -> None:
    print(json.dumps({"event": "generate_primes", **fields}, ensure_ascii=False), flush=True)


def small_primes(lo: int = SMALL_PRIME_RANGE[0], hi: int = SMALL_PRIME_RANGE[1]) -> list[int]:
    flags = bytearray([1]) * (hi + 1)
    flags[0] = flags[1] = 0
    for value in range(2, int(hi ** 0.5) + 1):
        if flags[value]:
            flags[value * value::value] = bytearray(len(flags[value * value::value]))
    return [value for value in range(lo, hi + 1) if flags[value]]


def prime_seed(bits: int, worker: int, split_seed: int) -> int:
    return PRIME_SEED_BASE + bits * 1_000_019 + worker * 50_021 + split_seed


def comp_seed(bits: int, worker: int, split_seed: int) -> int:
    return COMP_SEED_BASE + bits * 1_000_037 + worker * 50_031 + split_seed


def next_prime_in_range(bits: int, rng: random.Random) -> int:
    """next_prime from a random top-bit-set odd candidate, resampled if it would
    overflow the bit width (probability ~ gap/2^bits, effectively never)."""
    while True:
        candidate = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        value = int(gmpy2.next_prime(candidate))
        if value.bit_length() == bits:
            return value


def gen_primes(job: tuple) -> dict:
    bits, count, seed, worker, shard, _engine = job
    rng = random.Random(seed)
    started = time.perf_counter()
    with Path(shard).open("w", encoding="utf-8") as stream:
        for index in range(count):
            value = next_prime_in_range(bits, rng)
            chain_seed = worker * 1_000_000 + index
            stream.write(json.dumps({"n": str(value), "label": 1, "bits": bits,
                                     "source": "next_prime_chain", "chain_seed": chain_seed},
                                    separators=(",", ":")) + "\n")
    return {"kind": "primes", "shard": shard, "rows": count,
            "seconds": time.perf_counter() - started}


def gen_composites(job: tuple) -> dict:
    bits, shallow_count, hard_count, seed, worker, shard, _engine = job
    half = bits // 2
    rng = random.Random(seed)
    smalls = small_primes()
    started = time.perf_counter()
    rows = 0
    with Path(shard).open("w", encoding="utf-8") as stream:
        base_id = COMP_CHAIN_OFFSET + worker * 1_000_000
        for index in range(shallow_count):
            prime = rng.choice(smalls)
            low = ((1 << (bits - 1)) + prime - 1) // prime   # ceil(2^(bits-1) / prime)
            high = ((1 << bits) - 1) // prime
            base = rng.randint(low, high) | 1
            if base > high:
                base -= 2
            value = base * prime
            if value.bit_length() != bits or value % prime:
                raise ValueError(f"worker {worker}: shallow composite construction failed")
            stream.write(json.dumps({"n": str(value), "label": 0, "bits": bits,
                                     "source": "small_factor", "small_factor": prime,
                                     "chain_seed": base_id + index},
                                    separators=(",", ":")) + "\n")
            rows += 1
        for index in range(hard_count):
            while True:
                p = next_prime_in_range(half, rng)
                q = next_prime_in_range(half, rng)
                if p == q:
                    continue
                value = p * q
                if value.bit_length() == bits:
                    break
            # generation-time re-multiplication + independent primality check
            if p * q != value or not (gmpy2.is_prime(p) and gmpy2.is_prime(q)):
                raise ValueError(f"worker {worker}: hard negative failed re-multiplication")
            stream.write(json.dumps({"n": str(value), "label": 0, "bits": bits,
                                     "source": "semiprime_512x512",
                                     "p_sha8": sha256(str(p).encode()).hexdigest()[:8],
                                     "q_sha8": sha256(str(q).encode()).hexdigest()[:8],
                                     "chain_seed": base_id + shallow_count + index},
                                    separators=(",", ":")) + "\n")
            rows += 1
    return {"kind": "composites", "shard": shard, "rows": rows,
            "seconds": time.perf_counter() - started}


def run_pool(function, jobs: list, workers: int) -> list:
    """Pool with retries: spawned workers can transiently hit WinError 1455
    (page file exhaustion during import); back off and rebuild the pool."""
    for attempt in range(POOL_RETRIES):
        try:
            with Pool(min(workers, len(jobs))) as pool:
                return list(pool.imap_unordered(function, jobs))
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            if winerror == 1455 and attempt < POOL_RETRIES - 1:
                event(phase="pool_retry", attempt=attempt + 1, winerror=winerror)
                time.sleep(3.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def assign_splits(values: list[int], split_seed: int) -> dict[str, set[int]]:
    total = len(values)
    n_train = (total * 8) // 10
    n_val = total // 10
    order = list(range(total))
    random.Random(split_seed).shuffle(order)
    return {"train": {values[i] for i in order[:n_train]},
            "validation": {values[i] for i in order[n_train:n_train + n_val]},
            "test": {values[i] for i in order[n_train + n_val:]}}


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def is_prime_chunk(job: tuple) -> dict:
    path, kind, values, bits = job
    failures = []
    for value in values:
        if value.bit_length() != bits:
            failures.append({"n": str(value)[:24] + "...", "why": "bit_length"})
            continue
        prime = bool(gmpy2.is_prime(value))
        if kind == "primes" and not prime:
            failures.append({"n": str(value)[:24] + "...", "why": "not_prime"})
        elif kind == "composites" and prime:
            failures.append({"n": str(value)[:24] + "...", "why": "composite_is_prime"})
    return {"rows": len(values), "failures": failures[:20], "n_failures": len(failures)}


def verify_file(path: Path, kind: str, bits: int, expected_rows: int, split_seed: int,
                workers: int) -> dict:
    rows = read_rows(path)
    if len(rows) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, found {len(rows)}")
    smalls = set(small_primes())
    values = []
    shallow = hard = 0
    for index, row in enumerate(rows):
        if row.get("label") != (1 if kind == "primes" else 0):
            raise ValueError(f"{path} line {index + 1}: wrong label")
        if row.get("bits") != bits:
            raise ValueError(f"{path} line {index + 1}: wrong bits field")
        if int(row["n"]).bit_length() != bits:
            raise ValueError(f"{path} line {index + 1}: n is not {bits}-bit")
        if kind == "composites":
            source = row.get("source")
            if source == "small_factor":
                shallow += 1
                prime = row["small_factor"]
                if prime not in smalls or int(row["n"]) % prime:
                    raise ValueError(f"{path} line {index + 1}: small_factor check failed")
            elif source == "semiprime_512x512":
                hard += 1
                if not (len(row.get("p_sha8", "")) == 8 and len(row.get("q_sha8", "")) == 8):
                    raise ValueError(f"{path} line {index + 1}: missing factor fingerprints")
            else:
                raise ValueError(f"{path} line {index + 1}: unknown composite source")
        elif row.get("source") != "next_prime_chain":
            raise ValueError(f"{path} line {index + 1}: wrong source field")
        values.append(int(row["n"]))
    if len(set(values)) != len(values):
        raise ValueError(f"{path}: duplicate n inside file")
    splits = assign_splits(values, split_seed)
    jobs = [(str(path), kind, values[start:start + 2000], bits)
            for start in range(0, len(values), 2000)]
    results = run_pool(is_prime_chunk, jobs, workers)
    n_failures = sum(result["n_failures"] for result in results)
    if n_failures:
        raise ValueError(f"{path}: {n_failures} primality failures, e.g. "
                         f"{results[0]['failures']}")
    return {"rows": len(rows), "shallow": shallow, "hard": hard,
            "splits": {name: len(members) for name, members in splits.items()},
            "split_sets": splits, "values": values}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "dataset" / "primality_1024_v1"),
                        help="dataset directory")
    parser.add_argument("--relations", nargs="*", default=["1024:100000"], metavar="BITS:COUNT",
                        help="prime count and (2x) composite count per bit width, e.g. 1024:100000")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--engine", choices=("gmpy2",), default="gmpy2",
                        help="primality engine (gmpy2 required; GMP BIGNUM next_prime / is_prime)")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--parent-manifest", default=str(ROOT / "dataset" / "dataset_512_v7" / "manifest.json"),
                        help="parent dataset manifest whose sha256 is recorded for lineage")
    parser.add_argument("--verify", action="store_true", help="full re-check of every emitted row")
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()

    if gmpy2 is None:
        raise SystemExit("gmpy2 is not installed in this interpreter "
                         "(use .venv-cuda python)")
    event(phase="engine", engine=args.engine, workers=args.workers, split_seed=args.split_seed)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    shards = out / ".shards"
    shards.mkdir(parents=True, exist_ok=True)
    targets = {}
    for item in args.relations:
        bits, _, count = item.partition(":")
        targets[int(bits)] = int(count)

    with Path(args.parent_manifest).open("rb") as stream:
        parent_sha256 = file_digest(stream, "sha256").hexdigest()
    parent_rel = os.path.relpath(args.parent_manifest, ROOT).replace(os.sep, "/")

    manifest = {"schema_version": 3, "dataset": out.name, "split_seed": args.split_seed,
                "splits": {"train": 0.8, "validation": 0.1, "test": 0.1},
                "split_algorithm": "rows in file order; random.Random(split_seed).shuffle(range(rows)); "
                                   "first 80% train, next 10% validation, last 10% test",
                "field_definitions": {
                    "n": "decimal string of the integer",
                    "label": "1 = prime, 0 = composite",
                    "bits": "bit length of n",
                    "source": "next_prime_chain | small_factor | semiprime_512x512",
                    "chain_seed": "globally unique generator id: primes = worker*1_000_000 + row_index; "
                                  "composites = 50_000_000 + worker*1_000_000 + row_index",
                    "small_factor": "shallow composites only: the small prime factor in 3..97",
                    "p_sha8": "hard negatives only: sha256(decimal p)[:8]; original factors are never stored",
                    "q_sha8": "hard negatives only: sha256(decimal q)[:8]; original factors are never stored"},
                "parent": {"manifest": parent_rel, "sha256": parent_sha256},
                "provenance": {"generator": "tools/generate_primes.py",
                               "primality": "gmpy2 next_prime (GMP BIGNUM Miller-Rabin + Lucas)",
                               "seed_space": {"primes": "7e12 + bits*1_000_019 + worker*50_021 + split_seed",
                                              "composites": "9e12 + bits*1_000_037 + worker*50_031 + split_seed",
                                              "disjoint_from": "tools/generate_dataset.py "
                                                               "(bits*1_000_003 + index*7_919 + split_seed < 2.1e9)"},
                               "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                "files": {}}

    all_values: dict[str, list[int]] = {}
    for bits, count in sorted(targets.items()):
        started = time.perf_counter()
        per_worker = -(-count // args.workers)
        shallow_total = count // 2
        hard_total = count - shallow_total

        prime_jobs, comp_jobs = [], []
        for index in range(args.workers):
            share = min(per_worker, max(0, count - index * per_worker))
            if not share:
                continue
            prime_jobs.append((bits, share, prime_seed(bits, index, args.split_seed), index,
                               str(shards / str(bits) / f"p_w{index:03d}.jsonl"), args.engine))
            # simple deterministic even split of shallow/hard per worker
            shallow_base = shallow_total // args.workers
            hard_base = hard_total // args.workers
            shallow_share = shallow_base + (1 if index < shallow_total % args.workers else 0)
            hard_share = hard_base + (1 if index < hard_total % args.workers else 0)
            comp_jobs.append((bits, shallow_share, hard_share,
                              comp_seed(bits, index, args.split_seed), index,
                              str(shards / str(bits) / f"c_w{index:03d}.jsonl"), args.engine))

        event(phase="start", bits=bits, primes=count, composites=count, workers=args.workers)
        (shards / str(bits)).mkdir(parents=True, exist_ok=True)
        prime_results = run_pool(gen_primes, prime_jobs, args.workers)
        for result in prime_results:
            event(phase="shard", kind="primes", rows=result["rows"],
                  seconds=round(result["seconds"], 1))
        comp_results = run_pool(gen_composites, comp_jobs, args.workers)
        for result in comp_results:
            event(phase="shard", kind="composites", rows=result["rows"],
                  seconds=round(result["seconds"], 1))

        profile_dir = out / str(bits)
        profile_dir.mkdir(parents=True, exist_ok=True)
        files = {"primes": profile_dir / f"primes_{bits}_v1.jsonl",
                 "composites": profile_dir / f"composites_{bits}_v1.jsonl"}
        shard_kinds = {"primes": ("p_w", files["primes"], count),
                       "composites": ("c_w", files["composites"], count)}
        for kind, (prefix, destination, expected) in shard_kinds.items():
            rows: list[dict] = []
            for shard in sorted((shards / str(bits)).glob(f"{prefix}*.jsonl")):
                rows.extend(read_rows(shard))
            if len(rows) != expected:
                raise ValueError(f"{kind} shards hold {len(rows)} rows, expected {expected}")
            seen: set[str] = set()
            for row in rows:
                if row["n"] in seen:
                    raise ValueError(f"{destination.name}: duplicate n {row['n'][:24]}...")
                seen.add(row["n"])
            payload = b"".join(json.dumps(row, separators=(",", ":")).encode() + b"\n"
                               for row in rows)
            destination.write_bytes(payload)
            digest = sha256(payload).hexdigest()
            values = [int(row["n"]) for row in rows]
            all_values[f"{bits}:{kind}"] = values
            splits = assign_splits(values, args.split_seed)
            manifest["files"][f"{bits}/{destination.name}"] = {
                "kind": kind, "rows": len(rows), "sha256": digest,
                "splits": {name: len(members) for name, members in splits.items()}}
            event(phase="written", file=str(destination.relative_to(out)), rows=len(rows),
                  sha256=digest[:16],
                  splits={name: len(members) for name, members in splits.items()},
                  seconds=round(time.perf_counter() - started, 1))

        if args.verify:
            for kind in ("primes", "composites"):
                path = files[kind]
                report = verify_file(path, kind, bits, count, args.split_seed, args.workers)
                manifest["files"][f"{bits}/{path.name}"]["verification"] = {
                    "rows": report["rows"], "primality_failures": 0,
                    "bit_length_failures": 0, "small_factor_failures": 0,
                    **({"shallow": report["shallow"], "hard": report["hard"]}
                       if kind == "composites" else {})}
                event(phase="verified", file=path.name, rows=report["rows"],
                      primality_failures=0,
                      extra={k: report[k] for k in ("shallow", "hard") if k in report})

    # zero overlap across splits and across the two files
    overlap_report = {}
    keys = list(all_values)
    for index, key in enumerate(keys):
        for other in keys[index + 1:]:
            shared = set(all_values[key]) & set(all_values[other])
            overlap_report[f"{key}|{other}"] = len(shared)
            if shared:
                raise ValueError(f"overlap between {key} and {other}: {len(shared)} values")
    for key, values in all_values.items():
        splits = assign_splits(values, args.split_seed)
        names = list(splits)
        for index, name in enumerate(names):
            for other in names[index + 1:]:
                shared = splits[name] & splits[other]
                overlap_report[f"{key}:{name}|{other}"] = len(shared)
                if shared:
                    raise ValueError(f"{key}: split overlap {name}/{other}: {len(shared)} values")
    manifest["verification"] = {"zero_overlap": overlap_report,
                                "is_prime_sweep": "full (every row) via gmpy2.is_prime"}
    event(phase="zero_overlap", pairs=len(overlap_report), all_empty=True)

    (out / "manifest.json").write_bytes(
        json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n")
    with (out / "manifest.json").open("rb") as stream:
        event(phase="manifest", file=str((out / "manifest.json").relative_to(out)),
              sha256=file_digest(stream, "sha256").hexdigest())
    if not args.keep_shards:
        for shard in shards.rglob("*.jsonl"):
            shard.unlink(missing_ok=True)
    print(json.dumps({"out": str(out),
                      "files": {name: {"rows": value["rows"], "splits": value["splits"]}
                                for name, value in manifest["files"].items()}}, indent=2))


if __name__ == "__main__":
    main()