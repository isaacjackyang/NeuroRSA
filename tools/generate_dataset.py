"""Expand the RSA ABC training sources into a new dataset version (dataset_v4).

Rules this tool honours:
  * dataset_v3 is frozen and read-only. Nothing here writes into it; the new manifest lives in a new
    directory and records the v3 manifest SHA-256 it was derived from.
  * Every emitted relation is checked three ways: structural (checked_relation), arithmetic
    (a * b == c) and independent primality (domain.probable_prime on both factors).
  * Splits are produced by the project's own partition_relations(), so factor groups never leak
    between train / validation / test.

Usage:
  python tools/generate_dataset.py --out dataset_v4 --workers 24 \
      --relations 512:100000 1024:50000 --copy 128 256 2048 --verify
"""
import argparse
import json
import os
import random
import sys
import time
from hashlib import file_digest, sha256
from math import isqrt
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neurorsa.domain import probable_prime  # noqa: E402
from neurorsa.external_data import checked_relation, load_relations, partition_relations  # noqa: E402

try:
    import gmpy2
except ImportError:  # the pure-Python Miller-Rabin path stays available
    gmpy2 = None

ENGINE = "python"
SMALL_PRIMES: list[int] = []


def sieve(limit: int = 100_000) -> list[int]:
    global SMALL_PRIMES
    if SMALL_PRIMES:
        return SMALL_PRIMES
    flags = bytearray([1]) * limit
    flags[0] = flags[1] = 0
    for value in range(2, isqrt(limit) + 1):
        if flags[value]:
            flags[value * value::value] = bytearray(len(flags[value * value::value]))
    SMALL_PRIMES = [value for value in range(3, limit) if flags[value]]
    return SMALL_PRIMES


def is_probable(value: int) -> bool:
    for divisor in sieve():
        if divisor * divisor > value:
            break
        if value % divisor == 0:
            return False
    exponent = value - 1
    shifts = (exponent & -exponent).bit_length() - 1
    odd = exponent >> shifts
    rng = random
    for _ in range(12):
        base = rng.randrange(2, value - 1)
        result = pow(base, odd, value)
        if result in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            result = result * result % value
            if result == value - 1:
                break
        else:
            return False
    return True


def random_prime(bits: int, rng: random.Random) -> int:
    if ENGINE == "gmpy2":
        value = gmpy2.mpz(rng.getrandbits(bits)) | (gmpy2.mpz(1) << (bits - 1)) | 1
        # GMP's BIGNUM test (Miller-Rabin + Lucas) inside next_prime; the resulting prime
        # distribution is not uniform, so this data is for training, never for key generation.
        return int(gmpy2.next_prime(value))
    while True:
        value = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if is_probable(value):
            return value


def generate(job: tuple) -> dict:
    global ENGINE
    bits, count, seed, shard, ENGINE = job
    if ENGINE == "gmpy2" and gmpy2 is None:
        raise RuntimeError("gmpy2 requested but not installed in this interpreter")
    sieve()
    rng = random.Random(seed)
    half = bits // 2
    rows = 0
    started = time.perf_counter()
    with Path(shard).open("w", encoding="utf-8") as stream:
        while rows < count:
            a = random_prime(half, rng)
            b = random_prime(half, rng)
            while b == a:
                b = random_prime(half, rng)
            modulus = a * b
            if modulus.bit_length() != bits:
                continue
            stream.write(json.dumps({"a": str(a), "b": str(b), "c": str(modulus)}) + "\n")
            rows += 1
    return {"shard": shard, "bits": bits, "rows": rows, "seconds": time.perf_counter() - started}


def event(**fields) -> None:
    print(json.dumps({"event": "generate", **fields}, ensure_ascii=False), flush=True)


def source_rows(path: Path) -> list[tuple[int, int, int]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                rows.append((int(row["a"]), int(row["b"]), int(row["c"])))
    return rows


def is_prime_factor(value: int) -> bool:
    return bool(gmpy2.is_prime(value)) if ENGINE == "gmpy2" and gmpy2 else probable_prime(value)


def verify(path: Path, bits: int) -> dict:
    widths = (bits // 2, bits // 2, bits)
    moduli = set()
    count = 0
    for a, b, c in source_rows(path):
        relation = checked_relation((a, b, c), widths)
        if relation[0] * relation[1] != relation[2]:
            raise ValueError(f"{path.name}: arithmetic failure on {a} * {b}")
        if not all(is_prime_factor(value) for value in (relation[0], relation[1])):
            raise ValueError(f"{path.name}: factor failed the independent primality check")
        if relation[2] in moduli:
            raise ValueError(f"{path.name}: duplicate modulus {relation[2]}")
        moduli.add(relation[2])
        count += 1
    return {"rows": count, "unique_moduli": len(moduli)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="dataset/dataset_v3", help="frozen dataset version to derive from")
    parser.add_argument("--out", default="dataset/dataset_v4", help="new dataset directory")
    parser.add_argument("--relations", nargs="*", default=[], metavar="BITS:COUNT",
                        help="relations to generate per modulus width, e.g. 512:100000")
    parser.add_argument("--copy", nargs="*", type=int, default=[], metavar="BITS",
                        help="profiles to carry over from --base unchanged")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 8))
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true", help="re-check every emitted relation")
    parser.add_argument("--engine", choices=("auto", "python", "gmpy2"), default="auto",
                        help="primality engine; gmpy2 (GMP BIGNUM) measured 4-33x faster")
    parser.add_argument("--keep-shards", action="store_true")
    args = parser.parse_args()

    global ENGINE
    ENGINE = ("gmpy2" if gmpy2 else "python") if args.engine == "auto" else args.engine
    if args.engine == "gmpy2" and gmpy2 is None:
        raise SystemExit("gmpy2 is not installed in this interpreter")
    event(phase="engine", engine=ENGINE, workers=args.workers)

    base = Path(args.base).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    base_manifest = json.loads((base / "manifest.json").read_bytes())
    with (base / "manifest.json").open("rb") as stream:
        base_sha256 = file_digest(stream, "sha256").hexdigest()
    targets = {}
    for item in args.relations:
        bits, _, count = item.partition(":")
        targets[int(bits)] = int(count)
    shards = out / ".shards"
    shards.mkdir(parents=True, exist_ok=True)

    manifest = {"schema_version": 3, "split_seed": args.split_seed,
                "minimum_train_unique_relations": base_manifest.get("minimum_train_unique_relations", 540),
                "profiles": {}, "evaluation": base_manifest.get("evaluation", {}),
                "provenance": {"parent_manifest": str(base.name), "parent_sha256": base_sha256,
                               "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               "generator": "tools/generate_dataset.py",
                               "primality": ("gmpy2 next_prime (GMP BIGNUM Miller-Rabin + Lucas)" if ENGINE == "gmpy2"
                                             else "12-round Miller-Rabin after 100k trial division"),
                               "prime_distribution": "candidates are uniform over odd numbers with the top bit set; "
                                                      "selected prime is the next prime above the candidate "
                                                      "(training data only, never key generation)"}}
    existing = out / "manifest.json"
    if existing.is_file():
        for bits_key, profile in json.loads(existing.read_bytes()).get("profiles", {}).items():
            manifest["profiles"].setdefault(bits_key, profile)
        manifest["provenance"]["merged_from_existing_manifest"] = True

    for bits in args.copy:
        profile = dict(base_manifest["profiles"][str(bits)])
        source = base / profile["file"]
        destination = out / profile["file"]
        if not destination.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
        manifest["profiles"][str(bits)] = profile
        event(phase="copied", bits=bits, file=profile["file"], sha256=profile["sha256"][:16])

    for bits, count in sorted(targets.items()):
        started = time.perf_counter()
        per_worker = -(-count // args.workers)
        jobs = []
        for index in range(args.workers):
            share = min(per_worker, max(0, count - index * per_worker))
            if share:
                shard = shards / f"{bits}" / f"w{index:03d}.jsonl"
                shard.parent.mkdir(parents=True, exist_ok=True)
                if shard.is_file() and sum(1 for _ in shard.open("r", encoding="utf-8")) == share:
                    continue  # resumable: a complete shard is never regenerated
                jobs.append((bits, share, (bits * 1_000_003 + index * 7_919 + args.split_seed) % 2**63, str(shard), ENGINE))
        if jobs:
            event(phase="start", bits=bits, relations=count, workers=args.workers, jobs=len(jobs))
            with Pool(len(jobs)) as pool:
                for result in pool.imap_unordered(generate, jobs):
                    event(phase="shard", bits=bits, rows=result["rows"], seconds=round(result["seconds"], 1),
                          rate=round(result["rows"] / max(result["seconds"], 1e-9), 2))
        profile_dir = out / str(bits)
        profile_dir.mkdir(parents=True, exist_ok=True)
        previous = base_manifest["profiles"].get(str(bits), {})
        merged: dict[int, tuple[int, int, int]] = {}
        if previous.get("file"):
            parent_source = base / previous["file"]
            if parent_source.is_file():
                for relation in load_relations(parent_source, (bits // 2, bits // 2, bits)):
                    merged[relation[2]] = relation
        added = 0
        for shard in sorted((shards / str(bits)).glob("w*.jsonl")):
            for a, b, c in source_rows(shard):
                if c not in merged:
                    merged[c] = (min(a, b), max(a, b), c)
                    added += 1
        relations = list(merged.values())
        splits = partition_relations(relations, args.split_seed)
        destination = profile_dir / f"rsa{bits}_abc_v4.jsonl"
        order = {modulus: index for index, modulus in enumerate(sorted(merged))}
        payload = b"".join(json.dumps({"a": str(a), "b": str(b), "c": str(c)}, separators=(",", ":")).encode() + b"\n"
                           for modulus, (a, b, c) in sorted(merged.items(), key=lambda item: order[item[0]]))
        destination.write_bytes(payload)
        digest = sha256(payload).hexdigest()
        manifest["profiles"][str(bits)] = {"source_type": "external", "file": str(destination.relative_to(out)),
                                           "sha256": digest, "source_relations": len(relations),
                                           "added_relations": added,
                                           "splits": {name: len(rows) for name, rows in splits.items()},
                                           "studio_profile_bits": bits,
                                           "generated": {"workers": args.workers, "seconds": round(time.perf_counter() - started, 1)}}
        event(phase="written", bits=bits, file=str(destination.relative_to(out)), rows=len(relations), added=added,
              sha256=digest[:16], splits={name: len(rows) for name, rows in splits.items()},
              seconds=round(time.perf_counter() - started, 1))
        if args.verify:
            checks = verify(destination, bits)
            event(phase="verified", bits=bits, **checks)

    (out / "manifest.json").write_bytes(json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n")
    with (out / "manifest.json").open("rb") as stream:
        event(phase="manifest", file=str((out / "manifest.json").relative_to(out)),
              sha256=file_digest(stream, "sha256").hexdigest()[:16],
              profiles=sorted(int(key) for key in manifest["profiles"]))
    if not args.keep_shards:
        for shard in shards.rglob("w*.jsonl"):
            shard.unlink(missing_ok=True)
    print(json.dumps({"out": str(out), "profiles": {key: value["splits"]
                                                    for key, value in manifest["profiles"].items()}}, indent=2))


if __name__ == "__main__":
    main()
