from hashlib import sha256
import json
from pathlib import Path

from .domain import ADAPTIVE_FACTOR_BITS
from .external_data import Relation, checked_relation


FACTOR_EVALUATION_ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "rsa_factor_16_32_64_v1"
FACTOR_DATASET_IDS = {f"factor-rsa-{bits}": bits for bits in ADAPTIVE_FACTOR_BITS}


def read_factor_manifest(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest.get("schema_version") != 1 or manifest.get("task") != "factor":
        raise ValueError("無法辨識分解評測索引版本")
    return manifest


def factor_catalog(root: Path) -> list[dict]:
    try:
        profiles = read_factor_manifest(root)["profiles"]
        return [{"id": name, "bits": bits, "validation_count": profiles[str(bits)]["splits"]["validation"]["count"],
                 "test_count": profiles[str(bits)]["splits"]["test"]["count"]}
                for name, bits in FACTOR_DATASET_IDS.items() if str(bits) in profiles]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def load_factor_evaluation(root: Path, bits: int) -> dict[str, list[Relation]]:
    profile = read_factor_manifest(root)["profiles"][str(bits)]
    widths = (bits // 2, bits // 2, bits)
    resolved_root = root.resolve()
    evaluation = {}
    for role, split in (("dev", "validation"), ("held_out", "test")):
        entry = profile["splits"][split]
        pair = []
        for key in ("questions", "answer_keys"):
            path = (root / entry[key]).resolve()
            if not path.is_relative_to(resolved_root):
                raise ValueError("分解評測檔案須位於指定題庫目錄")
            contents = path.read_bytes()
            if sha256(contents).hexdigest() != entry[f"{key}_sha256"]:
                raise ValueError("分解評測檔案的 SHA-256 與索引不符")
            pair.append([json.loads(line) for line in contents.splitlines() if line.strip()])
        if len(pair[0]) != entry["count"] or len(pair[1]) != entry["count"] or not pair[0]:
            raise ValueError("分解評測題數與索引不符")
        relations = []
        ids = set()
        for question, key in zip(*pair, strict=True):
            target = key["target"]
            a, b, c = checked_relation((target[field] for field in ("a", "b", "c")), widths)
            if (question["id"] != key["id"] or question["id"] in ids or key["label"] != "RSA"
                    or question["task"] != "factor" or question["modulus_bits"] != bits
                    or question["input"] != {"a": None, "b": None, "c": str(c)}):
                raise ValueError("分解評測題目和答案不相符")
            ids.add(question["id"])
            relations.append((a, b, c))
        evaluation[role] = relations
    return evaluation
