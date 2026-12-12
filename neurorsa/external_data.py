from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

import torch

from .artifact import atomic_output
from .data import SPLITS, Dataset, Sample, make_dataset
from .dataset_store import json_bytes, write_json
from .domain import capacity_exceeded

Relation = tuple[int, int, int]
SOURCE_SUFFIXES = {".jsonl", ".csv", ".zip"}
# 已確定不是 RSA 因數資料的格式特徵：算術題（op）與標註樣本（input/target/label）。
FOREIGN_SOURCE_KEYS = frozenset({"op", "label", "input", "target"})


def source_format_supported(path: Path) -> bool:
    """資料集選單的格式嗅探：只看第一筆，明確認出是別種資料（算術／標註樣本）才排除。

    空檔、解不开、欄位不完整的檔案一律保留，讓 load_relations 交出逐行的可讀錯誤，
    避免把「還沒內容的暫存檔」或新格式從選單上變相藏起來。
    """
    suffix = path.suffix.lower()
    if suffix == ".zip":
        return True
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.strip():
                    continue
                if suffix == ".csv":
                    delimiter = ";" if line.count(";") > line.count(",") else ","
                    columns = {column.strip().lower() for column in next(csv.reader([line], delimiter=delimiter), [])}
                    if "op" in columns:
                        return False
                    return True
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    return True
                if not isinstance(row, dict):
                    return True
                keys = set(row)
                # 算術題也帶 a/b/c 欄位，所以 op 要先判，否則會把它誤當成因數資料。
                if "op" in keys:
                    return False
                if {"a", "b", "c"} <= keys:
                    return True
                return not FOREIGN_SOURCE_KEYS & keys
    except OSError:
        return True
    return True


TASKS = ("reverse", "reverse", "forward", "forward", "complete_a", "complete_a",
         "complete_b", "complete_b", "validate", "validate")


def checked_relation(fields, widths, base=10) -> Relation:
    a, b, c = (int(str(value), base) for value in fields)
    if min(a, b) < 3 or not (a & b & 1) or a == b or a * b != c:
        raise ValueError("expected distinct odd factors with A × B = C")
    if capacity_exceeded((a, b, c), widths):
        raise ValueError(f"ABC row exceeds the selected {widths[2]}-bit profile")
    return min(a, b), max(a, b), c


def json_row_hint(row: dict, missing: str) -> str:
    """把 KeyError('a') 這種只留欄位名的訊息翻成可操作的說明。"""
    keys = set(row)
    if isinstance(row.get("target"), dict) and missing in row["target"]:
        return (f"找不到 {missing} 欄位：它位在 target 裡層，這是指標註樣本格式"
                f"（頂層欄位：{', '.join(sorted(keys)[:6])}）；RSA 訓練只吃頂層小寫 a、b、c 的因數資料")
    if {"A", "B", "C"} & keys:
        return (f"找不到 {missing} 欄位：這行是大寫欄位，JSONL 需要頂層小寫 a、b、c"
                "（只有 CSV 會自動把欄位名轉小寫）")
    if "op" in keys:
        return f"找不到 {missing} 欄位：這行是算術題（op），不是 A × B = C 的因數資料"
    return f"找不到 {missing} 欄位：JSONL 每行需要頂層小寫 a、b、c 三個欄位（實收到 {', '.join(sorted(keys)[:6])}）"


def source_rows(stream, name: str, widths):
    if name.lower().endswith(".jsonl"):
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{name}:{number}: 這行不是合法 JSON（{exc.msg}，第 {exc.colno} 欄）；"
                                 "每行需要一個 a、b、c 物件") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{name}:{number}: 這行不是物件；JSONL 每行需要頂層小寫 a、b、c 三個欄位")
            try:
                yield checked_relation((row[key] for key in ("a", "b", "c")), widths)
            except KeyError as exc:
                raise ValueError(f"{name}:{number}: {json_row_hint(row, exc.args[0])}") from exc
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}:{number}: {exc}") from exc
        return
    header = stream.readline()
    delimiter = ";" if header.count(";") > header.count(",") else ","
    columns = [column.strip().lower() for column in next(csv.reader([header], delimiter=delimiter), [])]
    if {"id", "n", "e", "p", "q", "d", "t"} <= set(columns):
        fields, base = ("p", "q", "n"), 16
    elif {"a", "b", "c"} <= set(columns):
        fields, base = ("a", "b", "c"), 10
    else:
        raise ValueError(f"{name}: expected A/B/C columns or CRoCS n/p/q columns")
    if len(set(columns)) != len(columns):
        raise ValueError(f"{name}: duplicate column names")
    for number, row in enumerate(csv.DictReader(stream, fieldnames=columns, delimiter=delimiter), 2):
        try:
            yield checked_relation((row[key] for key in fields), widths, base)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name}:{number}: {exc}") from exc


def load_relations(source: Path, widths) -> list[Relation]:
    unique = {}

    def collect(stream, name):
        for relation in source_rows(stream, name, widths):
            if unique.setdefault(relation[2], relation) != relation:
                raise ValueError(f"{name}: conflicting factor labels for one modulus")

    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = sorted((item for item in archive.infolist() if not item.is_dir()
                              and Path(item.filename).suffix.lower() in {".csv", ".jsonl"}), key=lambda item: item.filename)
            for member in members:
                with archive.open(member) as compressed, io.TextIOWrapper(compressed, encoding="utf-8-sig", newline="") as stream:
                    collect(stream, member.filename)
    elif source.suffix.lower() in {".csv", ".jsonl"}:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            collect(stream, source.name)
    else:
        raise ValueError("dataset source must be a CSV, JSONL or ZIP file")
    return list(unique.values())


def partition_relations(relations: list[Relation], seed: int) -> dict[str, list[Relation]]:
    parents = list(range(len(relations)))
    factor_owners = {}

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, (a, b, _) in enumerate(relations):
        for factor in (a, b):
            first = factor_owners.setdefault(factor, index)
            parents[root(index)] = root(first)
    components = defaultdict(list)
    for index, relation in enumerate(relations):
        components[root(index)].append(relation)
    groups = list(components.values())
    if len(groups) < 3:
        raise ValueError("dataset requires at least three groups without shared factors")
    Random(seed).shuffle(groups)
    holdout = max(1, len(groups) // 10)
    partitions = (groups[2 * holdout:], groups[:holdout], groups[holdout:2 * holdout])
    return {name: [relation for group in partition for relation in group]
            for name, partition in zip(SPLITS, partitions)}


def samples_for(relation: Relation) -> tuple[Sample, ...]:
    a, b, c = relation
    bad_a, bad_b = max(4, a - 1), max(4, b - 1)
    return (
        Sample((None, None, c), relation), Sample((None, None, a * a), None, "square_modulus"),
        Sample((a, b, None), relation), Sample((bad_a, b, None), None, "composite_operand"),
        Sample((None, b, c), relation), Sample((None, bad_b, c), None, "composite_operand"),
        Sample((a, None, c), relation), Sample((bad_a, None, c), None, "composite_operand"),
        Sample(relation, relation), Sample((a, b, c ^ 2), None, "product_mismatch"),
    )


@dataclass(frozen=True)
class ExternalDataset:
    relations: list[Relation]
    widths: tuple[int, int, int]

    def __len__(self) -> int:
        return len(self.relations) * len(TASKS)

    @property
    def tasks(self) -> tuple[str, ...]:
        return TASKS * len(self.relations)

    def batch(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        selections = [divmod(index, len(TASKS)) for index in rows.tolist()]
        batch = make_dataset([samples_for(self.relations[index])[task] for index, task in selections], [], self.widths)
        return batch.tokens, batch.labels, batch.targets

    def evaluation(self, limit: int, seed: int) -> Dataset:
        indices = Random(seed).sample(range(len(self.relations)), min(limit, len(self.relations)))
        return make_dataset([sample for index in indices for sample in samples_for(self.relations[index])], [], self.widths)


def ensure_external_dataset(directory: Path, source: Path, widths, seed: int, *, resume: bool):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    configuration = {"source_mode": "external", "recipe": 1, "widths": list(widths), "seed": seed,
                     "split": "shared-factor-components", "positive_labels": "source_provided_factors"}
    if path.is_file():
        manifest = json.loads(path.read_bytes())
        if manifest.get("schema_version") != 2 or manifest.get("configuration") != configuration:
            raise ValueError("frozen external data configuration does not match this run")
        if not resume:
            with source.open("rb") as original:
                if file_digest(original, "sha256").hexdigest() != manifest["source"]["sha256"]:
                    raise ValueError("dataset source differs from the frozen import; use a new output directory")
        splits = {}
        seen_factors = set()
        for name in SPLITS:
            digest, relations, factors, moduli = sha256(), [], set(), set()
            with (directory / f"{name}.abc.jsonl").open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    relation = checked_relation(json.loads(line), widths)
                    if relation[2] in moduli:
                        raise ValueError("duplicate modulus in frozen external data")
                    moduli.add(relation[2])
                    factors.update(relation[:2])
                    relations.append(relation)
            entry = manifest["splits"][name]
            if (not relations or len(relations) != entry["relations"] or factors & seen_factors
                or digest.hexdigest() != entry["sha256"]):
                raise ValueError(f"frozen {name} external data failed its count, isolation or SHA-256 check")
            seen_factors.update(factors)
            splits[name] = relations
    else:
        if resume:
            raise ValueError("cannot resume without the frozen external dataset manifest")
        before = source.stat()
        splits = partition_relations(load_relations(source, widths), seed)
        with source.open("rb") as original:
            digest = file_digest(original, "sha256").hexdigest()
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("dataset source changed during import")
        manifest = {"schema_version": 2, "configuration": configuration,
                    "source": {"file": source.name, "sha256": digest}, "splits": {}}
        for name, relations in splits.items():
            fingerprint = sha256()
            with atomic_output(directory / f"{name}.abc.jsonl") as temporary, temporary.open("wb") as stream:
                for relation in relations:
                    line = json_bytes([str(value) for value in relation])
                    stream.write(line)
                    fingerprint.update(line)
            count = len(relations)
            manifest["splits"][name] = {"relations": count, "unique_count": count,
                                        "rows": count * len(TASKS), "sha256": fingerprint.hexdigest()}
        write_json(path, manifest)
    return {name: ExternalDataset(relations, widths) for name, relations in splits.items()}, manifest
