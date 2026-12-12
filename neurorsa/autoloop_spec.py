"""autoloop（兩條自轉）設定檔的契約：預設值、值域、路徑解析。

單一真相來源：
  * Studio UI（neurorsa/studio.py）用它驗證「調整」面板寫進 configs/autoloop-v1.json 的值。
  * Hermes 端的排程腳本 `neurorsa-autoloop.py` 用 importlib 載入同一份；載入不到時退回腳本內嵌
    的副本，並由腳本 selftest 比對兩邊預設值一致（漂移就會 SELFTEST FAIL）。

契約：設定檔缺席／JSON 損毀／值域外的鍵 → 一律退回這裡的預設值。發車器是無人值守的，
設定檔寫壞不允許造成「不發車」或「用怪值發車」。
"""
from __future__ import annotations

import json
from math import isfinite
from pathlib import Path

SCHEMA_VERSION = 1
CONFIG_BASENAME = "autoloop-v1.json"
PROPOSERS = ("grid", "llm", "hybrid")

# 迴路的檔案介面（與 tools/autoresearch.py、neurorsa.cli adaptive-v1 的實產物同名）
RUN_CONTROL_NAME = "run.control"
EVOLVE_CONTROL_NAME = "adaptive-v1.control"
LEASE_NAME = "gpu.lease.json"
STATE_NAME = "autoloop_state.json"
LEDGER_NAME = "results.tsv"
BEST_NAME = "best_trial.json"
PENDING_NAME = "pending_promotions.json"
LOCK_NAME = ".autoresearch.lock"
REGISTRY_NAME = "registry.json"
LIVE_ROUND_NAME = "live-round.json"
REPORT_NAME = "report.json"


def default_config() -> dict:
    """內嵌預設＝現行值（腳本常數一致：cycles 2、budget 600s/trial、max 45 分、卡閘門 12 GB…）。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "tuning": {"enabled": True, "cycles": 2, "budget_seconds": 600,
                   "max_minutes": 45, "proposer": "grid", "proposal_seed": 17,
                   "epsilon_primary": 0.01, "epsilon_gate": 0.0,
                   "dataset_manifest": "dataset/dataset_v3/manifest.json",
                   "gate_pool": "evaluation/gate_pool_v1",
                   "stall_minutes": 90.0, "dead_lock_minutes": 240.0},
        "evolve": {"enabled": True, "config": "configs/anls-evolve-v1.json",
                   "output": "runs/adaptive-v1/evolve-v1",
                   "stall_minutes": 240.0, "max_disk_gb": 80.0},
        "resources": {"min_free_vram_gb": 12.0, "prefer_model": "5070",
                      "min_disk_gb": 60.0, "lease_max_age_minutes": 720.0},
    }


# 鍵 → (型別, 下界, 上界)。"choice" 的下界槽放選項組；"text" 的下界是最短長度。
SPEC = {
    "tuning": {"enabled": ("bool", None, None), "cycles": ("int", 1, 8),
               "budget_seconds": ("int", 60, 7200), "max_minutes": ("int", 1, 1440),
               "proposer": ("choice", PROPOSERS, None), "proposal_seed": ("int", 0, 1000000),
               "epsilon_primary": ("float", 0.0, 1.0), "epsilon_gate": ("float", 0.0, 1.0),
               "dataset_manifest": ("text", 1, 300), "gate_pool": ("text", 1, 300),
               "stall_minutes": ("float", 10.0, 1440.0), "dead_lock_minutes": ("float", 10.0, 10080.0)},
    "evolve": {"enabled": ("bool", None, None), "config": ("text", 1, 300), "output": ("text", 1, 300),
               "stall_minutes": ("float", 10.0, 2880.0), "max_disk_gb": ("float", 1.0, 4000.0)},
    "resources": {"min_free_vram_gb": ("float", 1.0, 80.0), "prefer_model": ("text", 0, 40),
                  "min_disk_gb": ("float", 1.0, 4000.0),
                  "lease_max_age_minutes": ("float", 30.0, 10080.0)},
}


def clean_value(kind: str, low, high, value):
    """合格回值，不合格回 None（呼叫端保留預設）。int 不退化成 float。"""
    if kind == "bool":
        return value if isinstance(value, bool) else None
    if kind == "choice":
        return value if value in (low or ()) else None
    if kind == "text":
        text = str(value).strip()
        return text if low <= len(text) <= (high or 300) else None
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(number) or number < float(low) or number > float(high):
        return None
    return int(number) if kind == "int" else number


def tune_config(raw) -> dict:
    """白名單合併：只收 SPEC 裡的鍵，值域外一律退回預設。"""
    cfg = default_config()
    if not isinstance(raw, dict):
        return cfg
    for section, spec in SPEC.items():
        block = raw.get(section)
        if not isinstance(block, dict):
            continue
        for key, rules in spec.items():
            if key not in block:
                continue
            value = clean_value(*rules, value=block[key])
            if value is not None:
                cfg[section][key] = value
    return cfg


def config_path(repo_root: Path) -> Path:
    return Path(repo_root) / "configs" / CONFIG_BASENAME


def load_config(path: Path) -> dict:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        raw = None
    return tune_config(raw)


def evolve_paths(cfg: dict, repo_root: Path) -> dict:
    """evolve 的路徑全由設定檔決定（Studio 改輸出目錄／研究設定檔就換這組）。"""
    root = Path(repo_root)
    out = root / str(cfg["evolve"]["output"])
    return {"config": root / str(cfg["evolve"]["config"]), "out": out,
            "control": out / EVOLVE_CONTROL_NAME, "registry": out / REGISTRY_NAME,
            "live": out / LIVE_ROUND_NAME, "report": out / REPORT_NAME,
            "log": root / "runs" / "autoloop" / "evolve.log"}
