from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import json
import os
from math import isfinite
import shutil
from pathlib import Path
from pickle import UnpicklingError
import re
import subprocess
import sys
from threading import Lock
from time import monotonic, time, time_ns
from typing import Annotated, Literal
from uuid import uuid4
from zipfile import BadZipFile

from filelock import FileLock, Timeout
import torch
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response

from .artifact import MODEL_NAME, PACKAGE_NAME, atomic_output, export_model, package_summary, retry_shared_file, run_package
from .data import DEFAULT_TRAIN_PRIMES, DEFAULT_VALIDATION_PRIMES, PRIMES, split_sizes
from .adaptive_factor import FACTOR_DATASET_IDS, FACTOR_EVALUATION_ROOT, factor_catalog, load_factor_evaluation
from .domain import MODULUS_PROFILES, WIDTHS
from .external_data import SOURCE_SUFFIXES, load_relations, source_format_supported
from .model import ModelConfig, NeuroRSA
from .quantization import PRECISIONS
from .runtime import InspectionInputError, Result, Runtime
from .server import InspectRequest, SolveRequest
from .telemetry import gpu_telemetry, pci_location, task_manager_gpu_order
from .training import (FINAL_EVALUATION_FILE, SAVE_PROGRESS_FILE, block_partition, checkpoint_configuration,
                       save_request_path, training_device_names)
from .autoloop_spec import (EVOLVE_CONTROL_NAME, LEASE_NAME, STATE_NAME as AUTOLOOP_STATE_NAME,
                            SPEC as AUTOLOOP_SPEC, clean_value as autoloop_clean,
                            evolve_paths as spec_evolve_paths, load_config as load_autoloop_config,
                            tune_config as tune_autoloop_config)
from .adaptive_v1 import Experiment

STATIC = Path(__file__).with_name("static")
RUN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}")
TRIAL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}")
COURSE_LIVE_SECONDS = 180
RECENT_STEPS = 2000
CHART_POINTS = 600
# 一次訓練允許的目標總步數上限（留空＝不限步數，直到手動停止）
MAX_TRAINING_STEPS = 1_000_000
MAX_CHART_STEP = 2**53 - 1
ChartWindow = Literal["history", "recent", "custom", "range"]
PACKAGE = f"{MODEL_NAME}.nrsa"
CONTROL_FILE = "training.control"
ADAPTIVE_CONTROL_FILE = "adaptive-v1.control"
ADAPTIVE_COMPARISONS = {"comparison": "--compare", "shape-comparison": "--compare-shapes"}
ADAPTIVE_DEFAULT_ARCHITECTURE = {"kind": "looped", "hidden": 24, "heads": 4, "blocks": 2, "loops": 2}
ADAPTIVE_DECISIONS_PER_PAGE = 10
ControlAction = Literal["pause", "continue", "cancel", "save", "stop", "halt", "save_stop"]
# autoresearch 迴路的檔案介面（與 tools/autoresearch.py 同一組檔名）
AUTORESEARCH_LEDGER = "autoresearch"
RUN_CONTROL_NAME = "run.control"
AUTORESEARCH_LOCK = ".autoresearch.lock"
# 與前端 activeRunStatuses 同步：這些狀態代表有活程序在寫目錄，維護頁不得刪除。
ACTIVE_RUN_STATES = frozenset({"running", "pausing", "cancelling", "stopping"})
# 封存區：整包目錄搬進來後點目錄開頭＝不被掃描＝左側清單消失，可原路還原。
ARCHIVE_METADATA = "__archive.json"
# 自適應迴路（cron 驅動的兩條自轉）：第一條＝autoresearch 調參環，第二條＝adaptive-v1 模型進化。
# 檔案介面與 Hermes 端排程腳本 neurorsa-autoloop.py 共用（契約在 neurorsa/autoloop_spec.py）。
AUTOLOOP_DIRNAME = "autoloop"
AUTOLOOP_CONFIG_BASENAME = "autoloop-v1.json"
AUTOLOOP_SECTIONS = ("tuning", "evolve", "resources")
AUTOLOOP_LOOPS = ("tuning", "evolve")
AUTOLOOP_ACTIONS = ("pause", "stop", "clear", "launch")
AUTOLOOP_TTL_SECONDS = 5.0
AutoloopLoop = Literal["tuning", "evolve"]
AutoloopAction = Literal["pause", "stop", "clear", "launch"]

KIND_LABELS = {"looped": "Looped Transformer", "standard": "Standard Transformer", "mlp": "MLP Mixer"}
_SHAPE_CACHE: dict[tuple, dict | None] = {}


def parameter_count(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _float_or_none(value) -> float | None:
    """帳本欄位是字串（可能空字串）→ 收得到才收，收不到當沒有。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def human_scale(n: float) -> str:
    """參數量自動換算：K／M／B 取最大適單位（B＝十億）。"""
    for unit, divisor in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= divisor:
            return f"{n / divisor:.2f}{unit}"
    return f"{n:.0f}"


def shape_info(config: dict) -> dict | None:
    """Count the same module shapes used for training without allocating the weights."""
    stages = tuple(config.get("stages") or ())
    device, precision = config.get("device"), config.get("precision")
    key = (config.get("kind") or "looped", config.get("hidden"), config.get("heads") or 1,
           config.get("blocks"), config.get("loops") or 1, config.get("h0_alpha"),
           config.get("modulus_bits") or 16, config.get("ffn_hidden"), config.get("attention_hidden"),
           config.get("experts", 1), config.get("embedding_gain", False), tuple(config.get("loop_gate_indices", ())),
           config.get("state_slots", 0), stages, device, precision)
    if key in _SHAPE_CACHE:
        return _SHAPE_CACHE[key]
    if len(_SHAPE_CACHE) > 64:
        _SHAPE_CACHE.clear()
    kind, hidden, heads, blocks, loops, h0_alpha, bits, ffn, attention, experts, gain, gates, state_slots = key[:13]
    try:
        shape = ModelConfig(hidden, heads, blocks, loops, kind, h0_alpha, bits, ffn, attention, experts, gain, gates,
                           state_slots)
        with torch.device("meta"):
            model = NeuroRSA(shape)
    except (TypeError, ValueError, AttributeError):
        _SHAPE_CACHE[key] = None
        return None
    children = {name: parameter_count(child) for name, child in model.named_children()}
    total = parameter_count(model)
    block_model = model.blocks[0]
    intermediate = shape.intermediate_size
    attention_size = shape.attention_size
    if kind == "mlp":
        block_children = [["RMSNorm", parameter_count(block_model.norm)],
                          ["Token 混合（seq×seq）", parameter_count(block_model.mix)],
                          [f"通道 FFN（{intermediate:,}）", parameter_count(block_model.channels)]]
    else:
        labels = {"attention_norm": "Attention RMSNorm", "qkv": f"QKV 投影 {hidden:,}→3×{attention_size:,}",
                  "attention_out": f"注意力輸出 {attention_size:,}→{hidden:,}", "ffn_norm": "FFN RMSNorm",
                  "ffn_in": f"FFN 展開 {hidden:,}→{intermediate:,}", "ffn_out": f"FFN 收攏 {intermediate:,}→{hidden:,}",
                  "sparse_ffn": f"{experts} 個專家與路由器・每 token 啟用 1 個"}
        block_children = [[labels[name], parameter_count(child)]
                          for name, child in block_model.named_children()]
    sequence = 2 * bits + 1
    stage_note = ("課程階段 " + " · ".join(f"{stage}→{2 * stage + 1 + state_slots:,} tokens" for stage in stages)
                  if len(stages) > 1 else f"2×{bits}＋1（含 CLS）")
    if state_slots:
        stage_note += f" · 含 {state_slots} 個循環狀態槽"
    head_dimension = attention_size // heads if kind != "mlp" else None
    rows = [
        {"name": "Architecture", "zh": "架構類型", "value": KIND_LABELS.get(kind, kind), "seg": "block"},
        {"name": "Hidden Size", "zh": "模型寬度（隱藏維度）", "value": f"{hidden:,}",
         "seg": "embeddings", "knob": "hidden"},
        {"name": "Physical Blocks", "zh": "獨立區塊（深度）", "value": f"{blocks}",
         "note": (f"執行深度 {blocks}×{loops}＝{blocks * loops}，輪間共享權重"
                  if kind == "looped" and loops > 1 else "每塊獨立權重"),
         "seg": "block", "knob": "blocks"},
        {"name": "FFN Size", "zh": "FFN 展開維度", "value": f"{intermediate:,}",
         "seg": "block", "knob": "ffn_hidden"},
        {"name": "Attention Width", "zh": "注意力寬度", "value": f"{attention_size:,}" if kind != "mlp" else "—",
         "seg": "block", "knob": "attention_hidden"},
        {"name": "Attention Heads", "zh": "注意力頭數",
         "value": f"{heads}" if kind != "mlp" else "—（MLP 無注意力）",
         "seg": "block", "knob": "heads"},
        {"name": "KV Heads", "zh": "KV 頭數",
         "value": f"{heads}（＝Heads，標準 MHA）" if kind != "mlp" else "—", "seg": "block"},
        {"name": "Head Dimension", "zh": "頭維度",
         "value": f"{head_dimension:,}" if head_dimension else "—", "seg": "block"},
        {"name": "FFN Activation", "zh": "FFN 啟用函數", "value": "GELU"},
        {"name": "Normalization", "zh": "正規化層", "value": "RMSNorm"},
        {"name": "Loop Count", "zh": "循環輪數", "value": f"{loops}",
         "note": "權重在輪間共享，參數不隨輪數增加" if kind == "looped"
         else "非循環架構固定 1 輪", "seg": "block", "knob": "loops"},
        {"name": "Context Length", "zh": "序列長度", "value": f"{sequence + state_slots:,} tokens",
         "note": stage_note, "seg": "embeddings", "knob": "modulus_bits"},
        {"name": "Tokenizer", "zh": "分詞器（位元級）", "value": "Binary（逐位元 0／1 ＋ CLS）"},
        {"name": "Position Encoding", "zh": "位置編碼", "value": "Bit-aligned learned（position·field·width）"},
        {"name": "Core Parameters", "zh": "核心參數量", "value": human_scale(total),
         "note": f"確切 {total:,} 個參數 · ≈ {total / 1e9:.4g} B · 實建模型逐一計數"},
        {"name": "BF16 Core Weight Capacity", "zh": "BF16 核心權重容量",
         "value": f"{total * 2 / 1024 / 1024:.2f} MiB", "note": f"FP32 {total * 4 / 1024 / 1024:.2f} MiB"},
    ]
    if device:
        rows.insert(1, {"name": "Device", "zh": "訓練裝置", "value": str(device)})
    if precision:
        rows.insert(2, {"name": "Precision", "zh": "訓練精度", "value": str(precision).upper()})
    if experts > 1:
        rows.append({"name": "FFN Experts", "zh": "每區塊專家數", "value": f"{experts}（每 token 啟用 1 個）",
                     "seg": "block", "knob": "experts"})
    segments = [
        {"key": "input", "label": "輸入位元序列",
         "sub": f"CLS ＋ A·B·C 共 {sequence:,} tokens（MSB first）", "knobs": ["modulus_bits"],
         "knob_text": f"cap={bits}"},
        {"key": "embeddings", "label": "嵌入層",
         "params": children["tokens"] + children["positions"] + children["fields"] + children["widths"] + (hidden if gain else 0),
         "children": [["Token 嵌入（5×w）", children["tokens"]],
                      ["Position 嵌入（cap×w）", children["positions"]],
                      ["Field 嵌入（4×w）", children["fields"]],
                      ["Width 嵌入（cap+1×w）", children["widths"]]],
         "knobs": ["hidden", "modulus_bits"], "knob_text": f"w={hidden} · cap={bits}"},
        {"key": "pre_norm", "label": "初始 RMSNorm", "params": children["initial_norm"],
         "knobs": ["hidden"], "knob_text": f"w={hidden}"},
    ]
    if gain:
        segments[-2]["children"].append(["嵌入通道增益", hidden])
    if "reinject" in children:
        segments.append({"key": "reinject", "label": "H0 再注入投影 h→h",
                         "sub": "每輪注入共享區塊輸入", "params": children["reinject"],
                         "knobs": ["hidden"], "knob_text": f"w={hidden}"})
    if state_slots:
        state_embed = model.state_embedding.numel()
        state_gate_n = model.state_gate.numel()
        segments.append({"key": "state", "label": "循環狀態槽",
                         "sub": f"{state_slots} 個工作記憶槽・每輪 state_head 預測、殘差增量回寫",
                         "params": state_embed + children["state_head"] + state_gate_n,
                         "children": [["狀態嵌入 K×w", state_embed],
                                      ["state_head h→h（無 bias）", children["state_head"]],
                                      ["純量 gate", state_gate_n]],
                         "knobs": ["hidden"], "knob_text": f"K={state_slots} · w={hidden}"})
    segments.append({"key": "block",
                     "label": "MLP Mixer 區塊" if kind == "mlp" else "Transformer 區塊",
                     "sub": f"{'Token 混合' if kind == 'mlp' else '標準 MHA'}＋FFN {intermediate:,}",
                     "params": children["blocks"], "per_block": children["blocks"] // max(blocks, 1),
                     "count": blocks, "children": block_children,
                     "knobs": ["hidden", "blocks", "ffn_hidden"] + ([] if kind == "mlp" else ["heads", "attention_hidden", "experts"]),
                     "knob_text": f"w={hidden} · d={blocks}" + ("" if kind == "mlp" else f" · h={heads}"),
                     "loop": loops if kind == "looped" else None})
    segments += [
        {"key": "post_norm", "label": "最終 RMSNorm", "params": children["final_norm"],
         "knobs": ["hidden"], "knob_text": f"w={hidden}"},
        {"key": "heads", "label": "分類頭＋位元頭", "sub": "h→2 ×2",
         "params": children["classifier"] + children["bit_head"],
         "children": [["分類頭 h→2", children["classifier"]],
                      ["位元頭 h→2", children["bit_head"]]],
         "knobs": ["hidden"], "knob_text": f"w={hidden}"},
        {"key": "output", "label": "輸出质數／複合＋逐位元預測", "knobs": []},
    ]
    payload = {"tag": f"w{hidden}·d{blocks}·h{heads}·L{loops}·cap{bits}", "kind": kind,
               "device": device, "precision": precision,
               "total_params": total, "rows": rows, "segments": segments}
    _SHAPE_CACHE[key] = payload
    return payload


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False)

    name: str = Field(default="", max_length=48)
    device: str = "cuda:1"
    kind: Literal["looped", "standard", "mlp"] = "looped"
    hidden: int = Field(default=1024, ge=1, le=8192)
    ffn_hidden: int | None = Field(default=None, ge=1, le=32768)
    attention_hidden: int | None = Field(default=None, ge=1, le=8192)
    experts: int = Field(default=1, ge=1, le=16)
    embedding_gain: bool = False
    loop_gate_indices: list[int] = Field(default_factory=list)
    heads: int = Field(default=128, ge=1, le=128)
    blocks: int = Field(default=32, ge=1, le=8192)
    loops: int = Field(default=8, ge=1, le=16)
    h0_alpha: float | None = None
    state_slots: int = Field(default=0, ge=0, le=64)
    modulus_bits: Literal[16, 128, 256, 512, 1024, 2048, 3072, 4096] = 16
    steps: int = Field(default=1000, ge=1, le=MAX_TRAINING_STEPS)
    batch_size: int = Field(default=16, ge=1, le=256)
    learning_rate: float = Field(default=0.0003, gt=0)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    data_seed: int = Field(default=42, ge=0, le=2**32 - 1)
    train_primes: int = Field(default=DEFAULT_TRAIN_PRIMES, ge=2, le=len(PRIMES) - 4)
    validation_primes: int = Field(default=DEFAULT_VALIDATION_PRIMES, ge=2, le=len(PRIMES) - 4)
    validation_every: int = Field(default=250, ge=1, le=50_000)
    accumulation_steps: int = Field(default=1, ge=1, le=32)
    precision: str = "bf16"
    dataset: str | None = Field(default=None, max_length=512)
    eval_relations: int = Field(default=16, ge=1)
    sampling: Literal["uniform", "adaptive"] = "uniform"

    @model_validator(mode="after")
    def coherent_configuration(self):
        ModelConfig(self.hidden, self.heads, self.blocks, self.loops, self.kind, self.h0_alpha, self.modulus_bits,
                    self.ffn_hidden, self.attention_hidden, self.experts, self.embedding_gain, self.loop_gate_indices,
                    self.state_slots)
        if self.precision not in PRECISIONS:
            raise ValueError(f"訓練精度必須是 {', '.join(PRECISIONS).upper()} 其中之一")
        if not self.dataset:
            if self.modulus_bits != 16:
                raise ValueError("較大的 RSA 規格需要選擇外部資料集")
            split_sizes(self.train_primes, self.validation_primes)
        return self


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    steps: int | None = Field(default=None, ge=1, le=MAX_TRAINING_STEPS)
    device: str | None = None
    blocks_per_device: str | None = Field(default=None, max_length=256)
    offload_activations: bool | None = None


class StudioTrainingRequest(TrainingRequest):
    steps: int | None = Field(default=None, ge=1, le=MAX_TRAINING_STEPS)
    blocks_per_device: str | None = Field(default=None, max_length=256)
    offload_activations: bool | None = None
    model_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    checkpoint_run_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
    target_modulus_bits: int | None = None
    manual_model_shape: "AdaptiveModelShape | None" = None

    @model_validator(mode="after")
    def capacity_transfer(self):
        if self.model_id and self.checkpoint_run_id:
            raise ValueError("請選擇一個訓練來源")
        if self.target_modulus_bits is not None and (
            self.target_modulus_bits not in MODULUS_PROFILES or not (self.model_id or self.checkpoint_run_id)
        ):
            raise ValueError("請選擇有效的來源和目標容量")
        if self.manual_model_shape is not None and not (self.model_id or self.checkpoint_run_id):
            raise ValueError("請先選擇要調整的來源版本")
        return self


def training_cli_arguments(settings: dict) -> list[str]:
    arguments = []
    for field, value in settings.items():
        if field == "offload_activations":
            if value is not None:
                arguments.append("--offload-activations" if value else "--no-offload-activations")
            continue
        if field == "loop_gate_indices":
            value = ",".join(map(str, value)) if value else None
        if value is not None:
            arguments.extend(("--" + field.replace("_", "-"), str(value)))
    return arguments


class AdaptiveModelShape(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hidden: int | None = Field(default=None, ge=1, le=8192, strict=True)
    heads: int | None = Field(default=None, ge=1, le=128, strict=True)
    attention_hidden: int | None = Field(default=None, ge=1, le=8192, strict=True)
    blocks: int | None = Field(default=None, ge=1, le=8192, strict=True)
    ffn_hidden: int | None = Field(default=None, ge=1, le=32768, strict=True)
    loops: int | None = Field(default=None, ge=1, le=16, strict=True)
    experts: int | None = Field(default=None, ge=1, le=16, strict=True)

    def apply(self, architecture: dict) -> dict:
        base = ModelConfig(**architecture)
        changes = self.model_dump(exclude_none=True)
        if base.kind == "mlp" and changes.keys() & {"heads", "attention_hidden", "experts"}:
            raise ValueError("注意力頭數、注意力寬度和 FFN 專家數需要 Transformer")
        if base.kind != "looped" and changes.get("loops", 1) != 1:
            raise ValueError("只有 Looped Transformer 可以使用多次循環")
        hidden = changes.get("hidden", base.hidden)
        if base.kind == "mlp" and hidden % base.heads:
            changes["heads"] = 1
        for name, default in (("ffn_hidden", 4 * hidden), ("attention_hidden", hidden)):
            if getattr(base, name) is None and changes.get(name) == default:
                del changes[name]
        attention = changes.get("attention_hidden", base.attention_hidden) or hidden
        if attention % changes.get("heads", base.heads):
            raise ValueError("注意力寬度必須能被注意力頭數整除")
        loops = changes.get("loops", base.loops)
        changes["loop_gate_indices"] = tuple(index for index in base.loop_gate_indices if index < loops)
        return replace(base, **changes).as_dict()


class AdaptiveStudyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="自適應研究", min_length=1, max_length=80)
    devices: list[str] = Field(default_factory=lambda: ["cpu"], min_length=1, max_length=16)
    mode: Literal["fixed-random", "fixed-curriculum", "adaptive", "evolving", "comparison", "shape-comparison"] = "evolving"
    precision: str = "q4"
    rounds: int | None = Field(default=4, ge=1, le=10000)
    max_steps: int | None = Field(default=None, ge=1, le=10**12)
    steps_per_round: int = Field(default=40, ge=1, le=10**7)
    learning_rate: float = Field(default=0.0003, gt=0, allow_inf_nan=False)
    validation_every: int = Field(default=20, ge=1, le=10**7)
    accumulation_steps: int = Field(default=1, ge=1, le=32)
    batch_size: int = Field(default=16, ge=1, le=4096)
    population: int = Field(default=4, ge=2, le=7)
    growth_patience: int = Field(default=1, ge=0, le=10000)
    allow_growth: bool = True
    allow_pruning: bool = False
    shape_strategies: list[str] | None = Field(default=None, min_length=1, max_length=17)
    preserve_source_weights: bool = False
    manual_model_shape: AdaptiveModelShape | None = None
    tune_throughput: bool = False
    throughput_parameter_limit: int = Field(default=5_000_000, ge=1, le=100_000_000)
    advanced_shape_search: bool = False
    calibration_samples: int = Field(default=24, ge=1, le=256)
    distill_weight: float = Field(default=0.5, ge=0, le=10)
    distill_temperature: float = Field(default=2.0, ge=0.25, le=16)
    resource_penalty: float = Field(default=0.01, ge=0, le=1)
    max_ffn_hidden: int | None = Field(default=None, ge=1, le=32768)
    operator_steps: int = Field(default=0, ge=0, le=32)
    operator_mode: Literal["ffn", "ligo"] = "ffn"
    max_experts: int = Field(default=1, ge=1, le=16)
    lossless_expansion: bool = False
    staged_ffn_hidden: int = Field(default=96, ge=4, le=16384, multiple_of=4)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    data_seed: int = Field(default=42, ge=0, le=2**32 - 1)
    model_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    checkpoint_run_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
    research_checkpoint_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
    target_validation_dataset: str | None = Field(default=None, min_length=1, max_length=1024)
    final_test_dataset: str | None = Field(default=None, min_length=1, max_length=1024)
    target_validation_note: str | None = Field(default=None, max_length=500)
    final_test_note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def one_source(self):
        sources = sum(source is not None for source in (self.model_id, self.checkpoint_run_id, self.research_checkpoint_id))
        if sources > 1:
            raise ValueError("請選擇一個訓練來源")
        if self.preserve_source_weights and not sources:
            raise ValueError("請先選擇要保留權重的來源版本")
        if self.precision not in PRECISIONS:
            raise ValueError(f"訓練精度必須是 {', '.join(PRECISIONS).upper()} 其中之一")
        if self.mode in ADAPTIVE_COMPARISONS and (self.rounds is None or self.max_steps is not None):
            raise ValueError("A／B／C／D 比較須指定輪數，並以每輪步數計算各組的相同預算")
        if self.mode == "shape-comparison" and (sources or self.rounds < 5):
            raise ValueError("FFN 階段比較須建立新模型，並至少執行五輪")
        if self.manual_model_shape is not None and (self.preserve_source_weights or self.mode == "shape-comparison"):
            raise ValueError("手動修改模型形狀與保留來源權重、FFN 階段比較無法同時使用")
        if self.shape_strategies is not None and self.mode not in {"evolving", "comparison"}:
            raise ValueError("指定擴大與剪枝策略須選擇自適應課程與模型調整，或 A／B／C／D 比較")
        if self.tune_throughput and self.mode in ADAPTIVE_COMPARISONS:
            raise ValueError("A／B／C／D 比較使用固定預算，請取消小模型加速")
        if self.preserve_source_weights:
            self.allow_growth = self.allow_pruning = self.advanced_shape_search = False
        return self

    def experiment(self, source: Path | None = None, architecture: dict | None = None, *,
                   factor_bits: int | None = None, evaluation: dict | None = None):
        from .adaptive import AdaptiveConfig, BucketSpec
        from .adaptive_v1 import Experiment

        bits = factor_bits or WIDTHS[2]
        if self.preserve_source_weights and (architecture is None or bits <= architecture["modulus_bits"]):
            raise ValueError("保留來源權重需要較大的評測容量，才能訓練新增的嵌入列")
        if bits != WIDTHS[2] and architecture is not None and architecture["kind"] == "mlp":
            raise ValueError(f"RSA-{bits} 評測需要 Transformer。請改選 Transformer 版本或建立新模型。")
        architecture = {**(architecture or ADAPTIVE_DEFAULT_ARCHITECTURE), "modulus_bits": bits}
        if self.manual_model_shape is not None:
            architecture = self.manual_model_shape.apply(architecture)
        staged = self.mode == "shape-comparison"
        if staged:
            architecture = {**architecture, "ffn_hidden": self.staged_ffn_hidden}
        task_settings = {"initial_mix": (0.8, 0.15, 0.05)}
        if factor_bits is not None:
            if not evaluation or set(evaluation) != {"dev", "held_out"}:
                raise ValueError("分解研究須同時指定目標驗證集和最終測試集")
            task_settings = {"task": "factor", "initial_mix": (1.0,),
                             "buckets": (BucketSpec(f"RSA-{bits}", bits - 1, bits),),
                             "min_eval_examples_per_bucket": len(evaluation["dev"]),
                             "min_held_out_per_bucket": len(evaluation["held_out"])}
        learning = AdaptiveConfig(seed=self.seed, data_seed=self.data_seed, precision=self.precision,
                                  learning_rate=self.learning_rate, batch_size=self.batch_size,
                                  evaluate_every=self.validation_every,
                                  probe_steps=10, probe_batch=8, model=architecture, **task_settings)
        initial = learning.model_config
        max_ffn = self.max_ffn_hidden or min(32768, max(768, 2 * initial.intermediate_size))
        if staged and max_ffn < 2 * initial.intermediate_size:
            raise ValueError("FFN 階段比較的 FFN 通道上限須至少為最終尺寸的兩倍")
        return Experiment(learning, policy="evolving" if self.mode in ADAPTIVE_COMPARISONS else self.mode,
                          rounds=self.rounds, steps_per_round=self.steps_per_round, population=self.population,
                          max_steps=self.max_steps, accumulation_steps=self.accumulation_steps,
                          growth_patience=self.growth_patience, initial_weights=str(source) if source else None,
                          preserve_source_weights=self.preserve_source_weights,
                          reshape_initial_weights=source is not None and self.manual_model_shape is not None,
                          tune_throughput=self.tune_throughput, throughput_parameter_limit=self.throughput_parameter_limit,
                          allow_growth=self.allow_growth, allow_pruning=self.allow_pruning,
                          shape_strategies=tuple(self.shape_strategies) if self.shape_strategies is not None else None,
                          advanced_shape_search=self.advanced_shape_search or staged, calibration_samples=self.calibration_samples,
                          distill_weight=self.distill_weight, distill_temperature=self.distill_temperature,
                          resource_penalty=self.resource_penalty,
                          max_ffn_hidden=max_ffn, operator_steps=self.operator_steps, operator_mode=self.operator_mode,
                          max_experts=self.max_experts,
                          lossless_expansion=self.lossless_expansion,
                          max_hidden=min(8192, max(96, 2 * max(initial.hidden, initial.attention_size))),
                          max_blocks=max(4, min(8192, initial.blocks + 1)),
                          max_loops=max(4, min(16, initial.loops + 1)))


class MaintenanceAction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    kind: Literal["model", "training-checkpoint", "research-checkpoint", "study", "run"]
    id: str = Field(min_length=1, max_length=80)
    checkpoint: str | None = Field(default=None, max_length=160)
    name: str | None = Field(default=None, min_length=1, max_length=80)


class MaintenanceModels(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ids: list[Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] = Field(min_length=1)
    preview_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class MaintenanceArchive(BaseModel):
    """封存：整包目錄搬進 runs/.studio-archive（左側清單立刻消失，可原路還原）。"""

    run_ids: list[Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")]] = Field(default_factory=list)


class MaintenanceUnarchive(BaseModel):
    ids: list[Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,120}$")]] = Field(default_factory=list)


class MaintenanceFamily(BaseModel):
    """刪除範圍的三個入口：模型、實驗紀錄、研究紀錄。至少要選一個，先預覽再刪。"""

    model_config = ConfigDict(extra="forbid")
    ids: list[Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] = Field(default_factory=list)
    run_ids: list[Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")]] = Field(default_factory=list)
    study_ids: list[Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")]] = Field(default_factory=list)
    preview_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


def read_json(path: Path) -> dict:
    try:
        return json.loads(retry_shared_file(path.read_bytes))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_json(path: Path, data: dict) -> None:
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def research_checkpoint(directory: Path, lane: Path, name: str | None) -> Path | None:
    if not isinstance(name, str) or not re.fullmatch(r"(?:seed|round-\d+-[a-z0-9-]+)\.pt", name):
        return None
    path = lane / "checkpoints" / name
    if (path.is_file() and lane.resolve().is_relative_to(directory.resolve())
            and path.resolve().parent == lane.resolve() / "checkpoints"):
        return path
    return None


@lru_cache(maxsize=64)
def research_checkpoint_shape(path: Path, _fingerprint: tuple[int, int, int]) -> dict | None:
    from .model_growth import ResearchModel

    try:
        checkpoint = retry_shared_file(lambda: torch.load(path, map_location="meta", weights_only=True, mmap=True))
        config = ModelConfig(**checkpoint["architecture"])
        with torch.device("meta"):
            model = ResearchModel(config, weight_bits=checkpoint["weight_bits"],
                                  gated_loops=tuple(checkpoint["gated_loops"]))
        return {"architecture": model.config.as_dict(), "parameters": parameter_count(model)}
    except (EOFError, UnpicklingError, OSError, ValueError, RuntimeError, KeyError, TypeError):
        return None


def checkpoint_model_shape(path: Path | None) -> dict | None:
    if path is None:
        return None
    try:
        stat = path.stat()
    except OSError:
        return None
    return research_checkpoint_shape(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


def with_round_parent_shape(attempt: dict | None, directory: Path, lane: Path) -> dict | None:
    if not attempt or attempt.get("parent_architecture"):
        return attempt
    branches = attempt.get("branches", [])
    if not any(branch.get("growth") or branch.get("prune") for branch in branches):
        return attempt
    control = next((branch.get("architecture") for branch in branches if branch["branch"] == "control"), None)
    parent_name = attempt.get("parent") or (branches[0].get("parent") if branches else None)
    parent = control or (checkpoint_model_shape(research_checkpoint(directory, lane, parent_name)) or {}).get("architecture")
    return {**attempt, "parent_architecture": parent}


def research_round_progress(lane: Path, expected_round: int, launched_ns: int) -> dict | None:
    from .adaptive_v1 import LIVE_ROUND_FILE

    activity = read_json(lane / LIVE_ROUND_FILE)
    if activity.get("round") != expected_round or activity.get("started_ns", 0) < launched_ns:
        return None
    work_directory = activity.get("work_directory", "")
    if not re.fullmatch(r"shaping-[a-z0-9_]+", work_directory):
        return None
    work = lane / work_directory
    if not work.is_dir() or work.resolve().parent != lane.resolve():
        return None
    branches = []
    for job in activity.get("branches", []):
        if not re.fullmatch(r"[a-z0-9-]+", job["branch"]):
            continue
        progress = read_json(work / f"{job['branch']}.progress.json")
        branches.append({**job, "status": progress.get("status", "queued"), "steps": progress.get("steps", 0),
                         **{key: progress[key] for key in ("device", "memory_recovery", "completed", "total")
                            if key in progress}})
    if not branches:
        return None
    result = {"round": expected_round, "branches": branches}
    if "phase" in activity:
        result["phase"] = activity["phase"]
    if "throughput" in activity:
        result["throughput"] = activity["throughput"]
    return result


def adaptive_id_start_ms(run_id: str) -> int | None:
    stamp = re.fullmatch(r"anls-(\d{8}-\d{6})-[a-f0-9]+", run_id)
    if stamp is None:
        return None
    try:
        started = datetime.strptime(stamp[1], "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return int(started.timestamp()) * 1000


def artifact_time_ms(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns // 1_000_000
    except OSError:
        return None


def selected_research_rounds(history: list[dict]):
    for round_ in history:
        if round_.get("action") != "select":
            continue
        selected = next((branch for branch in round_["branches"] if branch["status"] == "selected"), None)
        if selected:
            yield round_, selected


def adaptive_decisions(history: list[dict]) -> list[dict]:
    items = []
    for round_, selected in selected_research_rounds(history):
        entry = {"round": round_["round"], "checkpoint": round_["adopted"], "branch": selected["branch"],
                 "learning_action": (selected.get("learning") or {}).get("action"),
                 "knobs": selected.get("knobs"), "growth": selected.get("growth"),
                 "architecture": selected.get("architecture")}
        if selected.get("prune"):
            entry["prune"] = selected["prune"]
        items.append(entry)
    return items


@lru_cache(maxsize=512)
def research_registry_summary(path: Path, _fingerprint: tuple[int, int, int]) -> tuple[str | None, int, dict[str, int | None]]:
    registry = read_json(path)
    selected = list(selected_research_rounds(registry.get("rounds", [])))
    return registry.get("incumbent"), len(selected), {row["adopted"]: branch.get("parameters") for row, branch in selected}


def research_lane_summary(lane: Path) -> tuple[str | None, int, dict[str, int | None]]:
    path = lane / "registry.json"
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None, 0, {}
    return research_registry_summary(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


def adaptive_decision_history(history: list[dict], page: int | None) -> dict:
    items = adaptive_decisions(history)
    total = len(items)
    if page is None:
        return {"page": 1, "pages": 1, "total": total, "items": items}
    size = ADAPTIVE_DECISIONS_PER_PAGE
    pages = max(1, (total + size - 1) // size)
    page = min(page, pages)
    start = (page - 1) * size
    items.reverse()
    return {"page": page, "pages": pages, "total": total, "items": items[start:start + size]}


def samples(points: list[dict], limit: int = 200) -> list[dict]:
    if len(points) <= limit:
        return points
    return [points[index * (len(points) - 1) // (limit - 1)] for index in range(limit)]


def chart_samples(points: list[dict]) -> list[dict]:
    if len(points) <= CHART_POINTS:
        return points
    result = [points[0]]
    buckets = (CHART_POINTS - 2) // 4
    interior = len(points) - 2
    for index in range(buckets):
        start = 1 + interior * index // buckets
        end = 1 + interior * (index + 1) // buckets
        bucket = points[start:end]
        extrema = set()
        for name in ("classification_loss", "numeric_loss"):
            valid = [(point[name], row) for row, point in enumerate(bucket)
                     if isinstance(point.get(name), (int, float)) and isfinite(point[name])]
            if valid:
                extrema.update((min(valid)[1], max(valid)[1]))
        result.extend(bucket[row] for row in sorted(extrema))
    result.append(points[-1])
    return result


def read_progress(log: Path, offset: int = 0,
                  tail_limit: int | None = 1024**2) -> tuple[list[dict], str | None]:
    """Parse progress records. tail_limit=None reads the whole file (full history curves)."""
    points = []
    last_message = None
    if not log.is_file():
        return points, last_message
    with log.open("rb") as lines:
        tail = max(offset, lines.seek(0, 2) - tail_limit) if tail_limit else offset
        lines.seek(tail)
        if tail > offset:
            lines.readline()
        for raw in lines:
            line = raw.decode("utf-8", errors="replace")
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                if line.strip():
                    last_message = line.strip()[:600]
            else:
                if isinstance(value, dict):
                    if value.get("event") == "memory_recovery" and type(value.get("step")) is int:
                        points = [point for point in points if point["step"] <= value["step"]]
                    elif {"step", "numeric_loss", "classification_loss"} <= value.keys():
                        points.append(value)
    return points, last_message


def recent_log(path: Path, offset: int = 0) -> str:
    try:
        if path.resolve().parent != path.parent.resolve():
            return ""
        with path.open("rb") as stream:
            end = stream.seek(0, 2)
            start = max(offset, end - 16 * 1024)
            stream.seek(start)
            raw = stream.read(max(0, end - start))
    except OSError:
        return ""
    if start > offset and b"\n" in raw.rstrip(b"\r\n"):
        raw = raw.partition(b"\n")[2]
    return "\n".join(raw.decode("utf-8", errors="replace").splitlines()[-40:]).strip()


def process_error(tail: str, metadata: dict, reason: str | None = None) -> str:
    lines = [line.strip() for line in tail.splitlines()]
    cli_error = next((line.removeprefix("neurorsa: ") for line in reversed(lines)
                      if line.startswith("neurorsa: ")), None)
    last_text = next((line for line in reversed(lines) if line and line[0] not in '{}[]"'), None)
    return (reason or metadata.get("launch_error") or cli_error or last_text
            or f"訓練程序已結束（結束碼 {metadata['exit_code']}），日誌沒有記錄原因。")


class AutoloopConfigUpdate(BaseModel):
    """「調整」面板寫 configs/autoloop-v1.json 的表單（值域由 autoloop_spec.SPEC 把關）。"""
    model_config = ConfigDict(extra="forbid")
    tuning: dict | None = None
    evolve: dict | None = None
    resources: dict | None = None


class EvolveConfigUpdate(BaseModel):
    """進化迴路的研究設定（寫 configs/anls-evolve-v1.json 的白名單鍵）。

    `rounds` 允許 null＝無限輪，所以「有送到這欄位」要用 model_fields_set 判斷，不能看 None。
    """
    model_config = ConfigDict(extra="forbid")
    rounds: int | None = Field(default=None, ge=1, le=10000)
    steps_per_round: int | None = Field(default=None, ge=1, le=10**7)
    population: int | None = Field(default=None, ge=2, le=7)
    growth_patience: int | None = Field(default=None, ge=0, le=10000)
    max_hidden: int | None = Field(default=None, ge=1, le=8192)
    max_blocks: int | None = Field(default=None, ge=1, le=8192)
    max_loops: int | None = Field(default=None, ge=1, le=16)
    gate_tolerance: float | None = Field(default=None, ge=0, lt=1)
    learning_rate: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    batch_size: int | None = Field(default=None, ge=1, le=4096)
    precision: str | None = None
    promote_exact_match: float | None = Field(default=None, ge=0, le=1)
    regression_delta: float | None = Field(default=None, ge=0, le=1)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    data_seed: int | None = Field(default=None, ge=0, le=2**32 - 1)

EVOLVE_LEARNING_KEYS = {"learning_rate", "batch_size", "precision", "promote_exact_match",
                        "regression_delta", "seed", "data_seed"}


class Studio:
    def __init__(self, runs: Path, device: torch.device, *, cluster_status: Callable[[], dict] | None = None,
                 dataset_root: Path = Path("dataset"), model_root: Path = Path("models")):
        self.runs = runs.resolve()
        self.runs.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.dataset_root = dataset_root.resolve()
        self.model_root = model_root.resolve()
        self.devices = [{"id": "cpu", "label": "CPU"}]
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                uuid = getattr(properties, "uuid", None)
                self.devices.append({"id": f"cuda:{index}", "label": properties.name,
                                     "gpu_id": str(uuid) if uuid else None,
                                     "vram_total_mib": properties.total_memory // (1024**2)})
        self._task_manager_order = task_manager_gpu_order() if len(self.devices) > 1 else {}
        self._lock = Lock()
        self._history_cache: dict[str, tuple[tuple[int, int], tuple[list[dict], str | None]]] = {}
        self._count_cache: dict[str, tuple[tuple[int, int], int]] = {}
        self._source_format_cache: dict[str, tuple[tuple[int, int], bool]] = {}
        self._shape_tag_cache: dict[str, tuple[tuple[int, int], dict | None]] = {}
        self._tsv_cache: dict[str, tuple[tuple[int, int], list[dict]]] = {}
        self._size_cache: dict[str, tuple[tuple[int, int], float]] = {}
        self._autoloop_cache: tuple[float, dict] | None = None
        self._active: dict[Path, subprocess.Popen] = {}
        self._study_exports: dict[str, int] = {}
        self._loaded: tuple[Path, tuple[int, int, int], Runtime] | None = None
        self._model_metadata: dict[Path, tuple[tuple[int, int, int], dict | None]] = {}
        self._telemetry: tuple[float, list[dict]] = (float("-inf"), [])
        self._cluster_status = cluster_status
        self._cluster: dict | None = None

    def _directory(self, run_id: str) -> Path:
        directory = self.runs / run_id
        if not RUN_ID.fullmatch(run_id) or not directory.is_dir() or directory.resolve() != directory:
            trial = self._trials_root() / run_id / "course"
            if TRIAL_ID.fullmatch(run_id) and trial.is_dir() and trial.resolve() == trial:
                return trial
            raise HTTPException(404, "找不到實驗")
        return directory

    def _trials_root(self) -> Path:
        return self._autoresearch_root() / "trials"

    def _adaptive_root(self) -> Path:
        return self.runs / "adaptive-v1"

    def _adaptive_directory(self, run_id: str) -> Path:
        root = self._adaptive_root()
        directory = root / run_id
        if (not RUN_ID.fullmatch(run_id) or directory.resolve().parent != root
                or not (directory / "adaptive.json").is_file()):
            raise HTTPException(404, "找不到自適應研究")
        return directory

    def _adaptive_package(self, directory: Path, settings: dict) -> Path | None:
        lane = directory / "research"
        if settings.get("mode") in ADAPTIVE_COMPARISONS:
            if not (lane / "comparison.json").is_file() or type(settings.get("seed")) is not int:
                return None
            lane = lane / str(settings["seed"]) / "D"
        path = lane / PACKAGE
        if (path.is_file() and path.resolve() == path and
                read_json(lane / "report.json").get("package") == path.name):
            return path
        return None

    def adaptive_package(self, run_id: str) -> Path:
        directory = self._adaptive_directory(run_id)
        settings = read_json(directory / "adaptive.json")["settings"]
        path = self._adaptive_package(directory, settings)
        if path is None:
            raise HTTPException(404, "這個研究尚未匯出模型")
        return path

    def export_adaptive(self, run_id: str) -> dict:
        from .adaptive_v1 import restore_model

        with self._lock:
            self._reap()
            directory = self._adaptive_directory(run_id)
            detail = self._adaptive_detail(directory)
            state = detail["checkpoint_state"]
            if not state:
                raise HTTPException(409, "這個研究尚無可匯出的 Checkpoint")
            if run_id in self._study_exports:
                raise HTTPException(409, "這個研究正在匯出")
            source = directory / state["path"]
            self._study_exports[run_id] = 0
        try:
            arm = f"{detail['arm']}-" if detail.get("arm") else ""
            path = self.model_root / "research" / run_id / f"{arm}{source.stem}.nrsa"
            if not path.resolve().is_relative_to(self.model_root):
                raise HTTPException(422, "模型匯出路徑超出模型目錄")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                checkpoint = retry_shared_file(lambda: torch.load(source, map_location="cpu", weights_only=True, mmap=True))
                step = checkpoint["state"]["step"]
                model = restore_model(checkpoint, torch.device("cpu"))
                held_out = (detail.get("report") or {}).get("held_out")
                benchmark = {"scope": "adaptive_research", "dev": checkpoint.get("dev", [])}
                if held_out is not None:
                    benchmark["held_out"] = held_out
                metadata = {"run_id": run_id, "name": detail["name"], "step": step,
                            "checkpoint": state["path"], "scope": "adaptive_research",
                            "training": {"precision": detail["settings"].get("precision", "fp32")}}
                del checkpoint
                def progress(stage: str, fraction: float) -> None:
                    start, end = {"quantize": (0, 40), "weights": (40, 60), "package": (60, 99), "complete": (100, 100)}[stage]
                    with self._lock:
                        self._study_exports[run_id] = round(start + (end - start) * fraction)

                export_model(path, model, metadata, benchmark, progress=progress)
            with self._lock:
                model_id = self._library_model_id(path)
                names = read_json(self._model_names_path())
                if model_id not in names:
                    names[model_id] = f"{detail['name']}（研究匯出）"
                    write_json(self._model_names_path(), names)
                _, model = self._catalog_model(model_id)
                return model
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, UnpicklingError, EOFError) as exc:
            raise HTTPException(422, f"模型匯出失敗：{exc}") from exc
        finally:
            with self._lock:
                self._study_exports.pop(run_id, None)

    def _model_names_path(self) -> Path:
        return self.model_root / ".studio-model-names.json"

    def _library_model_id(self, path: Path) -> str:
        return sha256(f"library:{path.relative_to(self.model_root).as_posix()}".encode()).hexdigest()

    def _study_lanes(self, directory: Path, settings: dict) -> tuple[Path, ...]:
        lane = directory / "research"
        return tuple(lane / str(settings["seed"]) / arm for arm in "ABCD") if settings["mode"] in ADAPTIVE_COMPARISONS else (lane,)

    def _study_locks(self, directory: Path, settings: dict) -> tuple[Path, ...]:
        lanes = self._study_lanes(directory, settings)
        locks = tuple(lane / ".adaptive-v1.lock" for lane in lanes if lane.is_dir())
        return (directory / "research" / ".comparison.lock", *locks) if settings["mode"] in ADAPTIVE_COMPARISONS else locks

    def _study_directories(self) -> list[Path]:
        root = self._adaptive_root()
        if not root.is_dir():
            return []
        return [path for path in sorted(root.iterdir(), reverse=True)
                if RUN_ID.fullmatch(path.name) and path.resolve() == path and (path / "adaptive.json").is_file()]

    def _research_checkpoints(self, directory: Path, settings: dict) -> list[dict]:
        checkpoints = []
        for lane in self._study_lanes(directory, settings):
            if not lane.resolve().is_relative_to(directory.resolve()):
                continue
            selected, _, parameters = research_lane_summary(lane)
            for entry in sorted((lane / "checkpoints").glob("*.pt"), reverse=True):
                path = research_checkpoint(directory, lane, entry.name)
                if path is not None:
                    checkpoints.append({"kind": "research-checkpoint", "id": directory.name,
                                        "checkpoint": path.relative_to(directory).as_posix(),
                                        "selected": path.name == selected, "name": settings["name"],
                                        "parameters": parameters.get(path.name) or
                                        (checkpoint_model_shape(path) or {}).get("parameters")})
        return checkpoints

    def _run_record(self, directory: Path, entry: dict, *, loop_running: bool = False) -> dict:
        """維護清單的實驗紀錄列：執行中的 run 不得刪除，探測輪有條件解禁（見底下三條）。

        1. 執行中（在 `self._active` 裡，或狀態是 active run 狀態）一律排除：Windows 不讓
           搬移里面有開啟檔案的目錄。
        2. autoresearch 探測 trial 只在「已結束」且「迴路沒在跑」時可整包清掉：控制權在迴路的
           run.control，迴路跑一半把 trial 目錄搬走會讓 results.tsv 帳本對不上。
        3. 路徑在 trials 下卻沒標成 `external`（缺 studio.json）是畸形產物，不進清單，
           免得以「一般實驗」的身分被刪。
        """
        trial = self._is_trial(directory)
        if trial and not entry.get("external"):
            return {}
        if directory in self._active or entry.get("status") in ACTIVE_RUN_STATES:
            return {}
        if trial and loop_running:
            return {}
        try:
            created_ms = round(directory.stat().st_ctime * 1000)
        except OSError:
            created_ms = None
        return {"kind": "run", "id": entry["id"], "name": entry["name"], "status": entry["status"],
                "parameters": (entry.get("shape_tag") or {}).get("params"),
                "started_at_ms": created_ms,
                "has_checkpoint": (directory / "checkpoint.pt").is_file(),
                "model_count": sum(1 for path in directory.glob("*.nrsa") if path.is_file()),
                "trial": trial}

    def _run_records(self, directories: list[Path], summaries: list[dict],
                     *, loop_running: bool = False) -> list[dict]:
        records = []
        for directory, entry in zip(directories, summaries, strict=True):
            record = self._run_record(directory, entry, loop_running=loop_running)
            if record:
                records.append(record)
        return records

    def _seed_directories(self) -> dict[str, Path]:
        """維護頁「實驗紀錄」的種子對照表：頂層 run 目錄 ＋ 探測 trial。

        trial 的 id 用 trial 目錄名（與 `/session` 的清單一致），對應的目錄是 `<trial>/course`；
        搬進回收區要搬整包 `<trial>`，否則留下一個空殼目錄。
        """
        seeds = {path.name: path for path in self._run_directories()}
        for course in self._trial_directories():
            seeds.setdefault(course.parent.name, course)
        return seeds

    def _seed_root(self, directory: Path) -> Path:
        """種子要進回收區的那一包：trial 是它的上層目錄（course 只是裡面那層）。"""
        return directory.parent if self._is_trial(directory) else directory

    def _visibility_flags(self, directory: Path, summary: dict, *, loop_running: bool) -> dict:
        """左側清單每筆自帶「可不可删／可不可封存」＋原因：前端不必再打維護 API 比對。

        判讀口徑與 `_run_record()` 完全一致（同一組閘門），否則卡片上的按鈕會按了才被拒。
        """
        trial = self._is_trial(directory)
        if directory in self._active or summary.get("status") in ACTIVE_RUN_STATES:
            reason = "正在執行中"
        elif trial and not summary.get("external"):
            reason = "探測輪缺少 studio.json，判讀不了來源"
        elif trial and loop_running:
            reason = "研究迴路正在跑，探測輪的控制權在迴路"
        else:
            reason = ""
        return {**summary, "trial": self._is_trial(directory), "deletable": not reason,
                "deletable_reason": reason, "archivable": not reason}

    def _archived_root(self) -> Path:
        return self.runs / ".studio-archive"

    def archived_entries(self) -> list[dict]:
        """封存區清單：點目錄開頭＝不被 run 掃描收掉，所以只能靠這裡的 metadata 判讀。"""
        root = self._archived_root()
        if not root.is_dir():
            return []
        rows = []
        for target in sorted(root.iterdir(), reverse=True):
            if not target.is_dir() or target.resolve() != target:
                continue
            record = read_json(target / ARCHIVE_METADATA)
            if not isinstance(record, dict) or not isinstance(record.get("original"), str) or not record["original"]:
                continue
            original = Path(record["original"])
            rows.append({"id": target.name, "name": record.get("name") or original.name,
                         "kind": record.get("kind", "run"), "original": record["original"],
                         "original_exists": original.exists() or original.is_symlink(),
                         "archived_at_ms": record.get("archived_at_ms")})
        return rows

    def archive_runs(self, run_ids: list[str]) -> dict:
        """封存＝整包目錄搬進 runs/.studio-archive（左側清單立刻消失，可還原）。"""
        with self._lock:
            self._reap()
            if self._active or self._study_exports:
                raise HTTPException(409, "請等目前的訓練或匯出完成後再封存")
            seeds = self._seed_directories()
            unknown = next((name for name in run_ids if name not in seeds), None)
            if unknown:
                raise HTTPException(404, f"找不到所選實驗紀錄：{unknown}")
            loop_running = self.autoresearch_status()["running"]
            sources = []
            for name in run_ids:
                directory = seeds[name]
                if not self._run_record(directory, self._summary(directory), loop_running=loop_running):
                    raise HTTPException(422, f"{name} 正在執行，或研究迴路正在跑，無法封存")
                source = self._seed_root(directory)
                if (source / ARCHIVE_METADATA).exists():
                    raise HTTPException(409, f"{name} 已有封存紀錄，請先檢查")
                if source not in [item[0] for item in sources]:
                    sources.append((source, self._trials_root() in source.parents, self._summary(directory)))
            archive = self._archived_root()
            archive.mkdir(parents=True, exist_ok=True)
            if archive.resolve() != archive:
                raise HTTPException(422, "封存區路徑無效")
            locks = {seeds[name] / lock for name in run_ids for lock in (".train.lock", ".course.lock")}
            targets = {}
            moved = []
            try:
                with ExitStack() as stack:
                    # Windows 不讓搬里面有開啟檔案的目錄 → 鎖先取得再放開（與刪除走同一條路）。
                    for lock in sorted(locks):
                        if lock.resolve() != lock:
                            raise HTTPException(422, "維護鎖定路徑無效")
                        stack.enter_context(FileLock(lock, timeout=0))
                    for source, trial, summary in sources:
                        target = archive / f"{uuid4().hex[:8]}-{source.name}"
                        if target.exists():
                            raise HTTPException(409, f"{source.name} 已在封存區")
                        targets[source] = (target, trial, summary)
                    stack.close()
                    for source, (target, trial, summary) in targets.items():
                        # 剛建好的目錄在 Windows 上会被索引員／杀软短暂占住 → 重試搬移。
                        retry_shared_file(lambda source=source, target=target: source.rename(target))
                        write_json(target / ARCHIVE_METADATA,
                                   {"original": source.as_posix(), "name": summary.get("name") or source.name,
                                    "kind": "trial" if trial else "run",
                                    "archived_at_ms": round(time() * 1000)})
                        moved.append(target.name)
            except (Timeout, OSError) as exc:
                for source, (target, _trial, _summary) in reversed(list(targets.items())):
                    if target.is_dir() and not source.exists():
                        try:
                            retry_shared_file(lambda source=source, target=target: target.rename(source))
                            (source / ARCHIVE_METADATA).unlink(missing_ok=True)
                        except OSError:
                            continue
                raise HTTPException(409, "資料正在使用中或無法封存") from exc
            return {"archived": moved, "items": len(moved)}

    def unarchive_runs(self, ids: list[str]) -> dict:
        """還原＝把封存包搬回原本位置；原地已被占用時拒收（不蓋掉新實驗）。"""
        with self._lock:
            self._reap()
            root = self._archived_root()
            # 整批先檢查，避免第二筆衝突時第一筆已被搬走。
            plan = {}
            for entry_id in dict.fromkeys(ids):
                target = root / entry_id
                if target.parent != root or target.resolve() != target:
                    raise HTTPException(422, "封存區路徑無效")
                if not target.is_dir():
                    raise HTTPException(404, f"找不到封存項目：{entry_id}")
                record = read_json(target / ARCHIVE_METADATA)
                if not isinstance(record, dict):
                    raise HTTPException(422, f"{entry_id} 的封存紀錄無效")
                trial = record.get("kind") == "trial"
                parent = self._trials_root() if trial else self.runs
                pattern = TRIAL_ID if trial else RUN_ID
                raw = record.get("original")
                original = Path(raw) if isinstance(raw, str) else None
                if (not original or original.parent != parent or not pattern.fullmatch(original.name)
                        or not entry_id.endswith("-" + original.name) or parent.resolve() != parent):
                    raise HTTPException(422, f"{entry_id} 的封存來源路徑無效")
                if original in plan or original.exists() or original.is_symlink():
                    raise HTTPException(409, f"{original.name} 已存在，請先處理再還原")
                plan[original] = target
            moved = []
            try:
                for original, target in plan.items():
                    original.parent.mkdir(parents=True, exist_ok=True)
                    retry_shared_file(lambda target=target, original=original: target.rename(original))
                    moved.append(original)
            except (Timeout, OSError) as exc:
                unrestored = []
                for original in reversed(moved):
                    try:
                        retry_shared_file(lambda original=original: original.rename(plan[original]))
                    except OSError:
                        unrestored.append(original.name)
                if unrestored:
                    raise HTTPException(409, f"部分還原，請檢查 {'、'.join(unrestored)}") from exc
                raise HTTPException(409, "資料正在使用中或無法還原") from exc
            for original in moved:
                retry_shared_file(lambda original=original: (original / ARCHIVE_METADATA).unlink(missing_ok=True))
            return {"restored": [path.name for path in moved]}

    def maintenance(self) -> dict:
        with self._lock:
            self._reap()
            directories = self._run_directories()
            summaries = [self._summary(path) for path in directories]
            models = self._model_catalog(directories, summaries)
            checkpoints = [{"kind": "training-checkpoint", "id": path.name, "checkpoint": "checkpoint.pt",
                            "name": entry["name"], "selected": True, "parameters": (entry["shape_tag"] or {}).get("params")}
                           for path, entry in zip(directories, summaries, strict=True)
                           if read_json(path / "studio.json").get("launched_by") != "cli-course"
                           and (path / "checkpoint.pt").is_file() and (path / "checkpoint.pt").resolve().parent == path]
            studies = []
            for path in self._study_directories():
                summary = self._adaptive_summary(path)
                studies.append({name: summary[name] for name in ("id", "name", "status", "started_at_ms", "parameters")})
                checkpoints.extend(self._research_checkpoints(path, summary["settings"]))
            loop_running = self.autoresearch_status()["running"]
            trials = self._trial_directories()
            rows = self._run_records(directories, summaries, loop_running=loop_running)
            rows += self._run_records(trials, [self._summary(path) for path in trials], loop_running=loop_running)
            # 與左側清單用同一個排序基準（目錄時間由新到舊），兩邊才不會看著像差一筆。
            rows.sort(key=lambda row: -(row["started_at_ms"] or 0))
            return {"models": [model for _, model in models.values()], "checkpoints": checkpoints,
                    "studies": studies, "runs": rows}

    def _model_deletion_family(self, selected: set[str], catalog: dict, runs: list[Path], studies: dict[Path, dict],
                               *, seed_runs: set[str] = frozenset(), seed_studies: set[str] = frozenset()):
        study_paths = {path.name: path for path in studies}
        owners = {}
        for model_id, (path, model) in catalog.items():
            study_id = model.get("study_id")
            if path.is_relative_to(self._adaptive_root()):
                study_id = path.relative_to(self._adaptive_root()).parts[0]
            elif not study_id or path.parent != self.model_root / "research" / study_id:
                continue
            if study_id in study_paths:
                owners[model_id] = study_id

        training_sources = {run: read_json(run / "studio.json") for run in runs}
        study_sources = {path: read_json(path / "config.json").get("initial_weights") for path in studies}
        model_ids, run_ids, study_ids = set(selected), set(seed_runs), set(seed_studies)
        while True:
            before = (len(model_ids), len(run_ids), len(study_ids))
            run_ids.update(catalog[key][1]["run_id"] for key in model_ids if catalog[key][1]["run_id"])
            study_ids.update(owners[key] for key in model_ids if key in owners)
            packages = {catalog[key][0] for key in model_ids}
            checkpoints = {run / "checkpoint.pt" for run in runs if run.name in run_ids}
            for run, source in training_sources.items():
                if (source.get("initial_model_id") in model_ids
                        or Path(source.get("initial_package") or ".") in packages
                        or Path(source.get("initial_checkpoint") or ".") in checkpoints):
                    run_ids.add(run.name)
            for path, settings in studies.items():
                initial = study_sources[path]
                weights = Path(initial) if isinstance(initial, str) else None
                if (settings.get("model_id") in model_ids or settings.get("checkpoint_run_id") in run_ids
                        or settings.get("research_checkpoint_id") in study_ids
                        or weights in packages or weights in checkpoints
                        or (weights is not None and any(weights.is_relative_to(study_paths[key]) for key in study_ids))):
                    study_ids.add(path.name)
            model_ids.update(key for key, (_, entry) in catalog.items()
                             if entry["run_id"] in run_ids or owners.get(key) in study_ids)
            if before == (len(model_ids), len(run_ids), len(study_ids)):
                return model_ids, run_ids, study_ids

    def maintain_models(self, ids: list[str], *, delete: bool, preview_id: str | None = None) -> dict:
        return self._maintain_family(set(ids), set(), set(), delete=delete, preview_id=preview_id)

    def maintain_family(self, *, ids: list[str], run_ids: list[str], study_ids: list[str],
                        delete: bool, preview_id: str | None = None) -> dict:
        return self._maintain_family(set(ids), set(run_ids), set(study_ids), delete=delete, preview_id=preview_id)

    def _maintain_family(self, selected: set[str], seed_runs: set[str], seed_studies: set[str], *,
                         delete: bool, preview_id: str | None = None) -> dict:
        if not (selected or seed_runs or seed_studies):
            raise HTTPException(422, "請至少選擇一個要維護的項目")
        with self._lock:
            self._reap()
            if delete and (self._active or self._study_exports):
                raise HTTPException(409, "請等目前的訓練或匯出完成後再刪除")
            runs = self._run_directories()
            summaries = [self._summary(path) for path in runs]
            catalog = self._model_catalog(runs, summaries)
            if not selected <= catalog.keys():
                raise HTTPException(404, "找不到所選模型，請重新整理維護清單")
            run_dirs = {path.name: path for path in runs}
            seed_dirs = self._seed_directories()
            if not seed_runs <= seed_dirs.keys():
                raise HTTPException(404, "找不到所選實驗紀錄，請重新整理維護清單")
            studies = {path: read_json(path / "adaptive.json")["settings"] for path in self._study_directories()}
            if not seed_studies <= {path.name for path in studies}:
                raise HTTPException(404, "找不到所選研究紀錄，請重新整理維護清單")
            # 執行中的 run 一律排除；探測 trial 只有在迴路沒在跑時才解禁（控制權在迴路）
            loop_running = self.autoresearch_status()["running"]
            for name in seed_runs:
                record = self._run_record(seed_dirs[name], self._summary(seed_dirs[name]), loop_running=loop_running)
                if not record:
                    raise HTTPException(422, f"{name} 正在執行，或研究迴路正在跑（探測輪只能在迴路停止時整包清除），"
                                             "無法從維護頁面刪除")
            model_ids, run_ids, study_ids = self._model_deletion_family(
                selected, catalog, runs, studies, seed_runs=seed_runs, seed_studies=seed_studies)

            paths = {}
            rows = []
            study_dirs = {path for path in studies if path.name in study_ids}
            whole_dirs = study_dirs | {self._seed_root(seed_dirs[name]) for name in seed_runs}
            for key in catalog:
                if key in model_ids:
                    path, entry = catalog[key]
                    rows.append({**entry, "kind": "model"})
                    if not any(path.is_relative_to(directory) for directory in whole_dirs):
                        paths[path] = self.model_root if path.is_relative_to(self.model_root) else self.runs
            training_locks = []
            directory_locks = []
            for directory, entry in zip(runs, summaries, strict=True):
                if directory.name not in run_ids:
                    continue
                lock = directory / ".train.lock"
                if directory.name in seed_runs:
                    # 整包實驗紀錄要連目錄搬進回收區：鎖定先取得（擋掉正在用的 run）再放開，
                    # 否則 Windows 不讓搬移里面有開啟檔案的目錄。
                    directory_locks.append(lock)
                    directory_locks.append(directory / ".course.lock")
                    paths[directory] = self.runs
                    rows.append({"kind": "run", "id": entry["id"], "name": entry["name"], "status": entry["status"],
                                 "parameters": (entry["shape_tag"] or {}).get("params"),
                                 "checkpoint": (directory / "checkpoint.pt").name
                                 if (directory / "checkpoint.pt").is_file() else None,
                                 "model_count": sum(1 for path in directory.glob("*.nrsa") if path.is_file())})
                    continue
                training_locks.append(lock)
                checkpoint = directory / "checkpoint.pt"
                if checkpoint.is_file() and entry.get("launched_by") != "cli-course":
                    paths[checkpoint] = self.runs
                    rows.append({"kind": "training-checkpoint", "id": entry["id"], "name": entry["name"],
                                 "checkpoint": checkpoint.name, "parameters": (entry["shape_tag"] or {}).get("params")})
            for name in seed_runs:
                directory = seed_dirs[name]
                if not self._is_trial(directory):
                    continue
                # 探測輪整包進回收區：搬 trial 根目錄（course 在裡面），鎖定先取得再放開，
                # 否則 Windows 不讓搬里面有開啟檔案的目錄。
                entry = self._summary(directory)
                paths[self._seed_root(directory)] = self.runs
                directory_locks.extend([directory / ".train.lock", directory / ".course.lock"])
                rows.append({"kind": "run", "id": entry["id"], "name": entry["name"], "status": entry["status"],
                             "parameters": (entry.get("shape_tag") or {}).get("params"),
                             "checkpoint": "checkpoint.pt" if (directory / "checkpoint.pt").is_file() else None,
                             "model_count": sum(1 for path in directory.glob("*.nrsa") if path.is_file()),
                             "trial": True})
            for directory, settings in studies.items():
                if directory not in study_dirs:
                    continue
                paths[directory] = self.runs
                directory_locks.extend(self._study_locks(directory, settings))
                rows.append({"kind": "study", "id": directory.name, "name": settings["name"],
                             "parameters": self._adaptive_summary(directory)["parameters"],
                             "checkpoint_count": len(self._research_checkpoints(directory, settings))})

            stamps = []
            try:
                for path, root in sorted(paths.items()):
                    if path.resolve() != path or not path.is_relative_to(root):
                        raise HTTPException(422, "檔案超出維護範圍")
                    stat = path.stat()
                    stamps.append((str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size))
            except OSError as exc:
                raise HTTPException(409, "維護清單已變更，請重新整理") from exc
            signature = sha256(json.dumps([rows, stamps], sort_keys=True).encode()).hexdigest()
            if not delete:
                return {"preview_id": signature, "items": rows}
            if preview_id is not None and signature != preview_id:
                raise HTTPException(409, "關聯項目已變更，請重新確認刪除範圍")

            targets = self._trash_model_family(paths, training_locks, directory_locks)
            trash = {}
            for key in selected:
                path = catalog[key][0]
                owner = next((directory for directory in whole_dirs if path.is_relative_to(directory)), path)
                trash[key] = targets[owner].name
            for name in seed_runs:
                trash[name] = targets[self._seed_root(seed_dirs[name])].name
            for name in seed_studies:
                trash[name] = targets[next(path for path in studies if path.name == name)].name
            return {"items": rows, "trash": trash}

    def _trash_model_family(self, paths: dict[Path, Path], training_locks: list[Path],
                            directory_locks: list[Path]) -> dict[Path, Path]:
        targets = {}
        moved = []
        try:
            with ExitStack() as locks, ExitStack() as directory_stack:
                for stack, entries in ((locks, training_locks), (directory_stack, directory_locks)):
                    for lock in sorted(set(entries)):
                        if lock.resolve() != lock:
                            raise HTTPException(422, "維護鎖定路徑無效")
                        if lock.parent.is_dir():
                            stack.enter_context(FileLock(lock, timeout=0))
                for path, root in paths.items():
                    trash = root / ".studio-trash"
                    trash.mkdir(exist_ok=True)
                    if trash.resolve() != trash:
                        raise HTTPException(422, "維護回收區路徑無效")
                    targets[path] = trash / f"{uuid4().hex}-{path.name}"
                if self._loaded and any(self._loaded[0].is_relative_to(path) for path in paths):
                    self._loaded = None
                # Windows cannot move a directory while its lock files are open.
                directory_stack.close()
                try:
                    for path, target in targets.items():
                        retry_shared_file(lambda: path.rename(target))
                        moved.append(path)
                except OSError as move_error:
                    unrestored = []
                    for path in reversed(moved):
                        try:
                            retry_shared_file(lambda: targets[path].rename(path))
                        except OSError:
                            unrestored.append(targets[path].name)
                    if unrestored:
                        raise HTTPException(409, f"刪除未完成，請在維護回收區檢查 {'、'.join(unrestored)}") from move_error
                    raise
        except (Timeout, OSError) as exc:
            raise HTTPException(409, "資料正在使用中或無法移到維護回收區") from exc
        return targets

    def maintain(self, action: MaintenanceAction, *, delete: bool) -> dict:
        if delete and action.kind == "model":
            result = self.maintain_models([action.id], delete=True)
            return {"id": action.id, "kind": action.kind, "trash": result["trash"][action.id]}
        if delete and action.kind == "run":
            # 單筆刪除也走關聯閉包：衍生研究與模型要一起進回收區，不留孤兒權重
            result = self.maintain_family(ids=[], run_ids=[action.id], study_ids=[], delete=True)
            return {"id": action.id, "kind": action.kind, "trash": result["trash"][action.id]}
        with self._lock:
            self._reap()
            if not delete:
                if action.kind != "model" or not action.name:
                    raise HTTPException(422, "請選擇模型並輸入名稱")
                self._catalog_model(action.id)
                self.model_root.mkdir(parents=True, exist_ok=True)
                names = read_json(self._model_names_path())
                names[action.id] = action.name
                write_json(self._model_names_path(), names)
                return {"id": action.id, "name": action.name}
            if self._active or self._study_exports:
                raise HTTPException(409, "請等目前的訓練或匯出完成後再刪除")
            if action.kind == "training-checkpoint":
                directory = self._directory(action.id)
                path = directory / "checkpoint.pt"
                root = self.runs
                if (directory.parent != root or not path.is_file() or path.resolve().parent != directory
                        or read_json(directory / "studio.json").get("launched_by") == "cli-course"):
                    raise HTTPException(404, "找不到可維護的訓練 Checkpoint")
                lock_paths = (directory / ".train.lock",)
            else:
                directory = self._adaptive_directory(action.id)
                root = self.runs
                settings = self._adaptive_summary(directory)["settings"]
                lock_paths = self._study_locks(directory, settings)
                if action.kind == "study":
                    path = directory
                else:
                    if not any(entry["checkpoint"] == action.checkpoint for entry in self._research_checkpoints(directory, settings)):
                        raise HTTPException(404, "找不到可維護的研究 Checkpoint")
                    path = directory / action.checkpoint
            if path.resolve() != path or not path.is_relative_to(root):
                raise HTTPException(422, "檔案超出維護範圍")
            try:
                with ExitStack() as locks:
                    for lock in lock_paths:
                        if lock.parent.is_dir():
                            locks.enter_context(FileLock(lock, timeout=0))
                    trash = root / ".studio-trash"
                    trash.mkdir(exist_ok=True)
                    if trash.resolve() != trash:
                        raise HTTPException(422, "維護回收區路徑無效")
                    target = trash / f"{uuid4().hex}-{path.name}"
                    if self._loaded and (self._loaded[0] == path or self._loaded[0].is_relative_to(path)):
                        self._loaded = None
                    if action.kind == "study":
                        # Windows cannot move a directory with an open lock file inside it.
                        locks.close()
                    retry_shared_file(lambda: path.rename(target))
            except (Timeout, OSError) as exc:
                raise HTTPException(409, "資料正在使用中或無法移到維護回收區") from exc
            return {"id": action.id, "kind": action.kind, "trash": target.name}

    def _adaptive_summary(self, directory: Path) -> dict:
        metadata = read_json(directory / "adaptive.json")
        settings = metadata["settings"]
        output = directory / "research"
        compare = settings["mode"] in ADAPTIVE_COMPARISONS
        report_name = "comparison.json" if compare else "report.json"
        active = directory in self._active
        if active:
            status = {"pause": "pausing", "finish": "stopping"}.get(metadata.get("control"), "running")
        elif (output / report_name).is_file():
            status = "completed"
        else:
            exit_code = metadata.get("exit_code")
            status = "disconnected" if exit_code is None else "paused" if exit_code == 0 else "failed"
        lanes = self._study_lanes(directory, settings)
        accepted_count = 0
        checkpoint = None
        parameters = None
        for lane in lanes:
            incumbent, count, adopted = research_lane_summary(lane)
            accepted_count += count
            checkpoint = research_checkpoint(directory, lane, incumbent)
            if checkpoint is not None:
                parameters = adopted.get(incumbent) or (checkpoint_model_shape(checkpoint) or {}).get("parameters")
        return {"id": directory.name, "name": settings["name"], "status": status, "settings": settings,
                "serial": metadata.get("serial"),
                "has_checkpoint": checkpoint is not None, "parameters": parameters,
                "started_at_ms": metadata.get("started_at_ms") or adaptive_id_start_ms(directory.name),
                "accepted_decision_count": accepted_count}

    def adaptive_studies(self) -> dict:
        with self._lock:
            self._reap()
            studies = [self._adaptive_summary(path) for path in self._study_directories()]
            return {"studies": studies}

    def _adaptive_detail(self, directory: Path, window: int = 0, decisions_page: int | None = 1) -> dict:
        summary = self._adaptive_summary(directory)
        metadata = read_json(directory / "adaptive.json")
        settings = summary["settings"]
        output = directory / "research"
        arms = {}
        lane = output
        if settings["mode"] in ADAPTIVE_COMPARISONS:
            seed_root = output / str(settings["seed"])
            letter = "A"
            for letter in "ABCD":
                lane = seed_root / letter
                report = read_json(lane / "report.json")
                if not report:
                    break
                arms[letter] = report
            summary.update(arm=letter, arms=arms)
        registry = read_json(lane / "registry.json")
        history = registry.get("rounds", [])
        decisions = adaptive_decision_history(history, decisions_page)
        if decisions_page is None and settings["mode"] in ADAPTIVE_COMPARISONS:
            items = []
            for arm in "ABCD":
                arm_history = history if arm == letter else read_json(seed_root / arm / "registry.json").get("rounds", [])
                items.extend({**decision, "arm": arm} for decision in adaptive_decisions(arm_history))
                if arm == letter:
                    break
            decisions.update(total=len(items), items=items)
        path = research_checkpoint(directory, lane, registry.get("incumbent"))
        checkpoint_state = None
        if path:
            checkpoint_state = {"path": path.relative_to(directory).as_posix(),
                                "round": 0 if path.name == "seed.pt" else int(path.name.split("-")[1])}
        current_model = checkpoint_model_shape(path)
        if summary["status"] in {"running", "stopping"} and registry.get("status") == "finalizing":
            summary["status"] = "finalizing"
        live_round = (research_round_progress(lane, len(history) + 1, metadata.get("launched_ns", 0))
                      if summary["status"] in {"running", "pausing", "stopping"} else None)
        throughput = registry.get("throughput")
        if (throughput and throughput["status"] == "benchmarking"
                and throughput.get("started_ns", 0) < metadata.get("launched_ns", 0)):
            throughput = None
        active_round = history[window - 1] if 0 < window <= len(history) else (history[-1] if history else None)
        active_round = with_round_parent_shape(active_round, directory, lane)
        chosen = None if active_round is None else next((branch for branch in active_round["branches"]
                                                        if branch["status"] == "selected"), None)
        ended_at_ms = None
        if summary["status"] == "completed":
            report_file = "comparison.json" if settings["mode"] in ADAPTIVE_COMPARISONS else "report.json"
            ended_at_ms = artifact_time_ms(output / report_file)
        elif summary["status"] in {"paused", "failed"}:
            if registry.get("status") == summary["status"]:
                ended_at_ms = artifact_time_ms(lane / "registry.json")
            elif metadata.get("launch_error"):
                ended_at_ms = artifact_time_ms(directory / "adaptive.json")
            else:
                ended_at_ms = artifact_time_ms(directory / "progress.log")
        summary.update(rounds=len(history), checkpoint=path.name if path else None,
                       optimizer_steps=sum(branch.get("steps", 0) for entry in history for branch in entry["branches"]),
                       checkpoint_state=checkpoint_state, checkpoint_missing=bool(registry.get("incumbent") and not path),
                       current_model=current_model, live_round=live_round, round=active_round,
                       can_export=path is not None, manual_export_percent=self._study_exports.get(directory.name),
                       throughput=throughput,
                       ended_at_ms=ended_at_ms,
                       accepted_decisions=decisions,
                       initialization=registry.get("initialization"),
                       best_dev=registry.get("best_dev"), chosen=chosen,
                       report=read_json(lane / "report.json") if summary["status"] == "completed" else None,
                       export_progress=read_json(lane / "export.json") if summary["status"] == "finalizing" else None,
                       package_ready=summary["status"] == "completed" and self._adaptive_package(directory, settings) is not None,
                       failed_attempt=with_round_parent_shape(registry.get("failed_attempt"), directory, lane)
                       if summary["status"] == "failed" else None)
        tail = recent_log(directory / "progress.log", metadata.get("progress_offset", 0))
        summary["log_tail"] = tail
        if summary["status"] == "failed":
            reasons = dict.fromkeys(reason for branch in (summary["failed_attempt"] or {}).get("branches", [])
                                    for reason in (branch.get("reason"), *branch.get("gate_failures", [])) if reason)
            summary["error"] = process_error(tail, metadata, "\n".join(reasons))
        return summary

    def adaptive_detail(self, run_id: str, window: int, decisions_page: int | None = 1) -> dict:
        with self._lock:
            self._reap()
            return self._adaptive_detail(self._adaptive_directory(run_id), window, decisions_page)

    def _adaptive_initial_weights(self, request: AdaptiveStudyRequest) -> tuple[Path | None, dict | None]:
        if request.model_id:
            path, metadata = self._catalog_model(request.model_id)
            architecture = metadata["architecture"]
        elif request.checkpoint_run_id:
            directory = self._directory(request.checkpoint_run_id)
            if not self._summary(directory)["can_resume"]:
                raise HTTPException(422, "這個實驗目前沒有可讀取的 Checkpoint")
            path = directory / "checkpoint.pt"
            architecture = self._checkpoint(directory)["architecture"]
        elif request.research_checkpoint_id:
            directory = self._adaptive_directory(request.research_checkpoint_id)
            settings = self._adaptive_summary(directory)["settings"]
            lane = directory / "research"
            if settings["mode"] in ADAPTIVE_COMPARISONS:
                lane = lane / str(settings["seed"]) / "D"
            name = read_json(lane / "registry.json").get("incumbent")
            path = research_checkpoint(directory, lane, name)
            if path is None:
                raise HTTPException(404, "這個研究目前沒有可讀取的 Checkpoint")
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                config = ModelConfig(**checkpoint["architecture"])
                architecture = replace(config, loop_gate_indices=tuple(checkpoint["gated_loops"])).as_dict()
            except (EOFError, UnpicklingError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                raise HTTPException(422, "研究 Checkpoint 損毀或規格不相容") from exc
        else:
            return None, None
        return path, architecture

    def _spawn(self, record: Path, metadata: dict, args: list[str], *, resume: bool) -> None:
        try:
            with (record.parent / "progress.log").open("ab" if resume else "wb") as log:
                process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            message = f"無法啟動訓練程序（{exc}）"
            write_json(record, {**metadata, "exit_code": -1, "launch_error": message})
            raise HTTPException(500, message) from exc
        self._active[record.parent] = process

    def _next_job_serial(self, kind: str) -> int:
        path = self.runs / ".studio-job-sequences.json"
        sequences = read_json(path)
        serial = sequences.get(kind, 0) + 1
        write_json(path, {**sequences, kind: serial})
        return serial

    def _launch_adaptive(self, directory: Path, settings: dict, *, resume: bool) -> None:
        output = directory / "research"
        comparison = ADAPTIVE_COMPARISONS.get(settings["mode"])
        saved = output / ("comparison-plan.json" if comparison else "registry.json")
        control = directory / ADAPTIVE_CONTROL_FILE
        retry_shared_file(lambda: control.unlink(missing_ok=True))
        record = directory / "adaptive.json"
        launched = time_ns()
        started_at_ms = launched // 1_000_000
        previous = read_json(record) if resume else {}
        if resume:
            started_at_ms = previous.get("started_at_ms") or adaptive_id_start_ms(directory.name) or started_at_ms
        metadata = {"settings": settings, "launched_ns": launched, "started_at_ms": started_at_ms,
                    "serial": previous.get("serial") or self._next_job_serial("adaptive")}
        log = directory / "progress.log"
        if resume and log.is_file():
            metadata["progress_offset"] = log.stat().st_size
        write_json(record, metadata)
        args = [sys.executable, "-u", "-X", "utf8", "-m", "neurorsa.cli", "adaptive-v1",
                "--config", str(directory / "config.json"), "--output", str(output),
                "--devices", ",".join(settings["devices"]), "--control", str(control)]
        if comparison:
            args.append(comparison)
        if resume and saved.is_file():
            args.append("--resume")
        self._spawn(record, metadata, args, resume=resume)

    def start_adaptive(self, request: AdaptiveStudyRequest) -> dict:
        from .adaptive import plan_data

        with self._lock:
            self._reap()
            devices = set(request.devices)
            if (len(devices) != len(request.devices) or devices - {option["id"] for option in self.devices}
                    or (len(devices) > 1 and "cpu" in devices) or (request.precision == "bf16" and "cpu" in devices)):
                raise HTTPException(422, "請選擇 CPU 或不同的 CUDA 裝置。BF16 需要 CUDA")
            if request.mode == "comparison" and request.rounds * request.population > 10000:
                raise HTTPException(422, "A/B/C/D 比較的輪數乘以分支數最多為 10,000")
            evaluation = {}
            sources = (("dev", "target_validation_dataset", "目標驗證集"),
                       ("held_out", "final_test_dataset", "最終測試集"))
            names = {getattr(request, field) for _, field, _ in sources} - {None}
            factor_names = names & FACTOR_DATASET_IDS.keys()
            factor_bits = None
            if factor_names:
                if len(names) != 1:
                    raise HTTPException(422, "請配對同位元的分解驗證集與最終測試集")
                selected = next(iter(factor_names))
                factor_bits = FACTOR_DATASET_IDS[selected]
                request = request.model_copy(update={field: selected for _, field, _ in sources})
                try:
                    evaluation = load_factor_evaluation(FACTOR_EVALUATION_ROOT, factor_bits)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise HTTPException(422, f"RSA-{factor_bits} 分解題庫無法讀取：{exc}") from exc
            else:
                for split, field, label in sources:
                    name = getattr(request, field)
                    if name is not None:
                        try:
                            evaluation[split] = load_relations(self._dataset_source(name), WIDTHS)
                        except (OSError, ValueError, BadZipFile) as exc:
                            raise HTTPException(422, f"{label}「{name}」無法讀取：{exc}") from exc
            try:
                experiment = request.experiment(*self._adaptive_initial_weights(request), factor_bits=factor_bits,
                                                evaluation=evaluation)
                if evaluation:
                    plan_data(experiment.learning, evaluation=evaluation)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            run_id = f"anls-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
            directory = self._adaptive_root() / run_id
            directory.mkdir(parents=True)
            snapshots = {}
            for split, field, _ in sources:
                if split in evaluation:
                    path = directory / f"{field}.jsonl"
                    with atomic_output(path) as temporary:
                        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                            for a, b, c in sorted(evaluation[split]):
                                stream.write(json.dumps({"a": a, "b": b, "c": c}) + "\n")
                    snapshots[field] = str(path)
            if snapshots:
                experiment = replace(experiment, **snapshots)
            write_json(directory / "config.json", experiment.specification())
            settings = {**request.model_dump(), "task": experiment.learning.task,
                        "modulus_bits": experiment.learning.model_config.modulus_bits}
            self._launch_adaptive(directory, settings, resume=False)
            return self._adaptive_detail(directory)

    def control_adaptive(self, run_id: str, action: Literal["pause", "resume", "finish"]) -> dict:
        with self._lock:
            self._reap()
            directory = self._adaptive_directory(run_id)
            summary = self._adaptive_summary(directory)
            if action == "finish" and summary["settings"]["mode"] in ADAPTIVE_COMPARISONS:
                raise HTTPException(422, "比較研究須完成各組的固定預算")
            if action in {"pause", "finish"} and summary["status"] == "running":
                with atomic_output(directory / ADAPTIVE_CONTROL_FILE) as command:
                    command.write_text(action, encoding="utf-8")
                record = directory / "adaptive.json"
                write_json(record, {**read_json(record), "control": action})
            elif action == "resume" and directory not in self._active and summary["status"] in {"paused", "failed", "disconnected"}:
                if self._adaptive_detail(directory)["checkpoint_missing"]:
                    raise HTTPException(409, "研究續跑所需的 Checkpoint 已移除")
                self._launch_adaptive(directory, summary["settings"], resume=True)
            else:
                raise HTTPException(409, "目前無法變更這個研究的狀態")
            return self._adaptive_detail(directory)

    def _is_trial(self, directory: Path) -> bool:
        return directory.name == "course" and directory.parent.parent == self._trials_root()

    def _trial_directories(self) -> list[Path]:
        """autoresearch 探測 trial（runs/autoresearch/trials/<id>/course）：
        巢狀兩層，不在頂層掃描範圍，補進 UI 可見面；execution 由迴路推進（external），
        七級控制檔仍可用（暫停／存檔停止／放棄），但不得手動保存。"""
        root = self._trials_root()
        if not root.is_dir():
            return []
        # trial 目錄名含小數點（learning-rate_0.0001），比頂層 RUN_ID 多放 '.' 與 '-'
        out = []
        for child in root.iterdir():
            course = child / "course"
            if (child.is_dir() and TRIAL_ID.fullmatch(child.name) and course.is_dir() and course.resolve() == course
                    and any((course / name).is_file()
                            for name in (PACKAGE, "metrics.json", "checkpoint.pt", "studio.json"))):
                out.append(course)
        return out

    def _autoresearch_root(self) -> Path:
        return self.runs / AUTORESEARCH_LEDGER

    def autoresearch_status(self) -> dict:
        """迴路狀態給 UI 用：run.control 內容、帳本 trial 數、迴路有無在跑（拿迴路自己的鎖偵測）。"""
        root = self._autoresearch_root()
        if not root.is_dir():
            return {"available": False, "running": False, "control": None, "trial_count": 0}
        try:
            control = (root / RUN_CONTROL_NAME).read_text(encoding="utf-8").strip()
        except (FileNotFoundError, OSError):
            control = None
        running = False
        lock = root / AUTORESEARCH_LOCK
        if lock.is_file():
            try:
                with FileLock(lock, timeout=0):
                    pass
            except Timeout:
                running = True
            except OSError:
                running = False
        ledger = root / "results.tsv"
        trials = self.line_count(ledger) - 1 if ledger.is_file() else 0
        return {"available": True, "running": running, "control": control, "trial_count": max(trials, 0)}

    def autoresearch_control(self, action: Literal["stop", "clear"]) -> dict:
        """停止整個 autoresearch 迴路（下一輪邊界生效）；clear 解除停止要求讓迴路能再啟動。"""
        root = self._autoresearch_root()
        if not root.is_dir():
            raise HTTPException(404, "找不到 autoresearch 帳本（runs/autoresearch）")
        control = root / RUN_CONTROL_NAME
        if action == "clear":
            try:
                control.unlink()
            except FileNotFoundError:
                pass
        else:
            with atomic_output(control) as command:
                command.write_text("stop", encoding="utf-8")
        return self.autoresearch_status()

    # ============ 自適應迴路（autoloop：cron 驅動的兩條自轉）============
    def _autoloop_root(self) -> Path:
        return self.runs / AUTOLOOP_DIRNAME

    def _autoloop_config_file(self) -> Path:
        return self.runs.parent / "configs" / AUTOLOOP_CONFIG_BASENAME

    def _autoloop_state_file(self) -> Path:
        return self.runs / AUTORESEARCH_LEDGER / AUTOLOOP_STATE_NAME

    def _autoloop_config(self) -> dict:
        return load_autoloop_config(self._autoloop_config_file())

    def _evolve_paths(self, cfg: dict | None = None) -> dict:
        return spec_evolve_paths(cfg or self._autoloop_config(), self.runs.parent)

    @staticmethod
    def _control_token(path: Path) -> str | None:
        try:
            token = path.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            return None
        return token or None

    @staticmethod
    def _pid_alive(pid) -> bool:
        """外部行程（cron 起的 runner）的存活判定。Windows 用 OpenProcess＋ExitCodeProcess；
        不準用 MSYS `kill -0`（對 Windows PID 是假負例）。"""
        if type(pid) is not int or pid <= 0:
            return False
        if sys.platform == "win32":
            import ctypes
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == 259          # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    def _lock_held(self, lock: Path) -> bool:
        if not lock.is_file():
            return False
        try:
            with FileLock(lock, timeout=0):
                pass
        except Timeout:
            return True
        except OSError:
            return False
        return False

    def _tsv_tail(self, path: Path, limit: int = 8) -> list[dict]:
        """TSV 帳本轉 dict（按 mtime/size 快取；/session 每 2 秒都在輪詢）。"""
        try:
            stat = path.stat()
        except OSError:
            return []
        key = str(path)
        cached = self._tsv_cache.get(key)
        if cached is not None and cached[0] == (stat.st_mtime_ns, stat.st_size):
            return cached[1][-limit:]
        try:
            lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                     if line.strip()]
        except OSError:
            lines = []
        rows = ([dict(zip(lines[0].split("\t"), line.split("\t"))) for line in lines[1:]]
                if len(lines) > 1 else [])
        if len(self._tsv_cache) > 16:
            self._tsv_cache.clear()
        self._tsv_cache[key] = ((stat.st_mtime_ns, stat.st_size), rows)
        return rows[-limit:]

    def _dir_size_gb(self, path: Path) -> float:
        try:
            stamp = (path.stat().st_mtime_ns, 0)
        except OSError:
            return 0.0
        key = str(path)
        cached = self._size_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        total = 0
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    pass
        size = round(total / 2**30, 3)
        if len(self._size_cache) > 16:
            self._size_cache.clear()
        self._size_cache[key] = (stamp, size)
        return size

    @staticmethod
    def _bucket_exact(dev) -> float | None:
        """registry 的 dev／best_dev 是**逐難度 list**（不是 dict）。各難度等權平均 exact_match，
        分母不足（insufficient_denominator）或缺題（missing）的桶不計入。"""
        if not isinstance(dev, list):
            return None
        values = [float(item["exact_match"]) for item in dev
                  if isinstance(item, dict) and isinstance(item.get("exact_match"), (int, float))
                  and not item.get("insufficient_denominator") and not item.get("missing")]
        return round(sum(values) / len(values), 4) if values else None

    def _lease_view(self, cfg: dict, now: float) -> dict:
        lease = read_json(self._autoloop_root() / LEASE_NAME)
        view = {"held": False, "loop": None, "pid": None, "device": None, "owner_alive": False,
                "age_minutes": None, "max_age_minutes": cfg["resources"]["lease_max_age_minutes"]}
        if not isinstance(lease, dict) or not isinstance(lease.get("pid"), int):
            return view
        epoch = lease.get("acquired_epoch")
        age = round((now - float(epoch)) / 60.0, 1) if isinstance(epoch, (int, float)) else None
        alive = self._pid_alive(lease["pid"])
        max_age = view["max_age_minutes"]
        view.update({"held": alive and (age is None or age < max_age), "loop": lease.get("loop"),
                     "pid": lease["pid"], "device": lease.get("device"), "owner_alive": alive,
                     "acquired_utc": lease.get("acquired_utc"), "age_minutes": age})
        return view

    def _tuning_view(self, cfg: dict, state: dict, lease: dict, now: float) -> dict:
        root = self._autoresearch_root()
        base = self.autoresearch_status()
        rows = self._tsv_tail(root / "results.tsv", limit=10)
        full = self._tsv_tail(root / "results.tsv", limit=100000)
        best = read_json(root / "best_trial.json")
        best = best if isinstance(best, dict) else {}
        pending = read_json(root / "pending_promotions.json")
        seed_metrics = best.get("seed_metrics")
        scores = sorted((float(value.get("primary", 0)) for value in seed_metrics.values()
                         if isinstance(value, dict)), reverse=True) if isinstance(seed_metrics, dict) else []
        ledger = root / "results.tsv"
        try:
            age_minutes = round((now - ledger.stat().st_mtime) / 60.0, 1)
        except OSError:
            age_minutes = None
        promoted = [row for row in full
                    if str(row.get("decision", "")).strip().lower() == "promoted"]
        runner_pid = state.get("runner_pid")
        return {**base,
                "enabled": cfg["tuning"]["enabled"],
                "runner_pid": runner_pid,
                "runner_alive": self._pid_alive(runner_pid),
                "device": lease.get("device") if lease.get("loop") == "ar" else state.get("device"),
                "promoted_count": len(promoted),
                "best_primary": round(max([score for row in full
                                           if (score := _float_or_none(row.get("primary")))], default=0.0), 4)
                if full else None,
                "best": {"baseline_id": best.get("baseline_id"), "status": best.get("status"),
                         "changed_key": best.get("changed_key"), "after_value": best.get("after_value"),
                         "gate_block": best.get("gate_block"), "seed_count": len(seed_metrics or {}),
                         "seed_primaries": [round(score, 4) for score in scores]},
                "pending_count": len(pending) if isinstance(pending, list) else 0,
                "ledger_age_minutes": age_minutes,
                "latest_trials": [{key: row.get(key) for key in
                                   ("trial_id", "role", "changed_key", "after_value", "seed",
                                    "primary", "delta_primary", "decision", "device")} for row in rows],
                "contract": {"cycles": cfg["tuning"]["cycles"], "budget_seconds": cfg["tuning"]["budget_seconds"],
                             "max_minutes": cfg["tuning"]["max_minutes"], "proposer": cfg["tuning"]["proposer"],
                             "gate_block": best.get("gate_block") or "A"}}

    def _evolve_view(self, cfg: dict, state: dict, lease: dict, now: float) -> dict:
        paths = self._evolve_paths(cfg)
        registry = read_json(paths["registry"])
        registry = registry if isinstance(registry, dict) else {}
        rounds = [record for record in (registry.get("rounds") or []) if isinstance(record, dict)]
        last = rounds[-1] if rounds else {}
        branches = [{"branch": branch.get("branch"), "status": branch.get("status"),
                     "score": branch.get("score"), "parameters": branch.get("parameters"),
                     "knobs": branch.get("knobs"), "growth": branch.get("growth"),
                     "dev_exact_match": self._bucket_exact(branch.get("dev")),
                     "steps": branch.get("steps"), "seconds": branch.get("seconds")}
                    for branch in (last.get("branches") or []) if isinstance(branch, dict)]
        live = read_json(paths["live"])
        live_view = None
        if isinstance(live, dict):
            started = live.get("started_ns")
            live_view = {"round": live.get("round"), "phase": live.get("phase"),
                         "branches": [branch.get("branch") for branch in (live.get("branches") or [])
                                      if isinstance(branch, dict)],
                         "planned_steps": [branch.get("planned_steps") for branch in (live.get("branches") or [])
                                           if isinstance(branch, dict)],
                         "age_minutes": (round((now - started / 1e9) / 60.0, 1)
                                         if isinstance(started, (int, float)) else None)}
        report = read_json(paths["report"])
        report_view = ({key: report.get(key) for key in
                        ("status", "stop_reason", "rounds", "total_optimizer_steps", "gpu_hours",
                         "parameters", "selected", "policy", "rollbacks", "seconds")}
                       if isinstance(report, dict) and report else None)
        parameters = None
        for branch in (last.get("branches") or []):
            if isinstance(branch, dict) and branch.get("status") == "selected":
                parameters = branch.get("parameters")
                break
        return {"available": paths["registry"].is_file(),
                "enabled": cfg["evolve"]["enabled"],
                "control": self._control_token(paths["control"]),
                "running": lease.get("held") and lease.get("loop") == "evolve",
                "device": lease.get("device") if lease.get("loop") == "evolve" else state.get("evolve_device"),
                "rounds": len(rounds), "incumbent": registry.get("incumbent"),
                "peak_score": registry.get("peak_score"), "plateau": registry.get("plateau"),
                "rollbacks": sum(1 for record in rounds if record.get("action") == "rollback"),
                "status": registry.get("status"),
                "dev_exact_match": self._bucket_exact(registry.get("best_dev")),
                "parameters": parameters,
                "last_round": {"round": last.get("round"), "action": last.get("action"),
                               "parent": last.get("parent"), "adopted": last.get("adopted")},
                "branches": branches, "live_round": live_view, "report": report_view,
                "disk_gb": self._dir_size_gb(paths["out"]), "max_disk_gb": cfg["evolve"]["max_disk_gb"],
                "stall_minutes": cfg["evolve"]["stall_minutes"],
                "output": str(paths["out"]), "config_file": str(paths["config"]),
                "control_file": str(paths["control"])}

    def autoloop_status(self) -> dict:
        """兩條自轉的監控快照（/session 每 2 秒輪詢 → 帶 TTL 快取，避免 USB 碟重讀帳本）。"""
        cached = self._autoloop_cache
        if cached is not None and monotonic() - cached[0] < AUTOLOOP_TTL_SECONDS:
            return cached[1]
        cfg = self._autoloop_config()
        now = time()
        state = read_json(self._autoloop_state_file())
        state = state if isinstance(state, dict) else {}
        lease = self._lease_view(cfg, now)
        payload = {"available": (self._autoresearch_root().is_dir()
                                 or self._evolve_paths(cfg)["registry"].is_file()),
                   "config": cfg, "lease": lease,
                   "tuning": self._tuning_view(cfg, state, lease, now),
                   "evolve": self._evolve_view(cfg, state, lease, now),
                   "state_updated_utc": state.get("updated_utc")}
        self._autoloop_cache = (monotonic(), payload)
        return payload

    def autoloop_control(self, loop: AutoloopLoop, action: AutoloopAction) -> dict:
        cfg = self._autoloop_config()
        paths = self._evolve_paths(cfg)
        control = (self._autoresearch_root() / RUN_CONTROL_NAME if loop == "tuning"
                   else paths["control"])
        if action in ("pause", "stop"):
            control.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(control) as command:
                command.write_text(action, encoding="utf-8")
            self._autoloop_cache = None
            return self.autoloop_status()
        if action == "clear":
            try:
                control.unlink()
            except FileNotFoundError:
                pass
            self._autoloop_cache = None
            return self.autoloop_status()
        return self.autoloop_launch(loop, cfg, control, paths)

    def _spawn_detached_loop(self, args: list[str], log_path: Path) -> int | None:
        """脱離程序啟動 runner（Studio 關掉也不跟著死；與 cron 發車器同一語意）。
        PYTHONPATH 一律消毒：它會蓋掉 venv 的 site-packages（實測 numpy 炸）。"""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        flags = (getattr(subprocess, "DETACHED_PROCESS", 0)
                 | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONPATH"}
        env.update({"PYTHONHASHSEED": "0", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                    "PYTHONUNBUFFERED": "1"})
        with log_path.open("ab") as log:
            proc = subprocess.Popen(args, cwd=str(self.runs.parent), env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    creationflags=flags, close_fds=True)
        return proc.pid

    def _pick_loop_device(self, cfg: dict) -> tuple[int | None, str]:
        """挑卡：torch 序（不寫死），且 free VRAM 要過閘門，不跟 :8080/:8081 的 LLM 服務搶卡。"""
        resources = cfg["resources"]
        if monotonic() - self._telemetry[0] >= 5:
            self._telemetry = (monotonic(), gpu_telemetry())
        readings = {}
        for gpu in self._telemetry[1]:
            key = str(gpu.get("gpu_id") or "").lower().removeprefix("gpu-")
            if key:
                readings[key] = gpu
        candidates = []
        for device in self.devices:
            gpu_id = str(device.get("gpu_id") or "").lower().removeprefix("gpu-")
            if not gpu_id or not str(device["id"]).startswith("cuda:"):
                continue
            reading = readings.get(gpu_id, {})
            total = reading.get("vram_total_mib") or device.get("vram_total_mib") or 0
            free_mib = total - (reading.get("vram_used_mib") or 0)
            name = str(reading.get("name") or device.get("label") or "")
            if free_mib / 1024.0 >= resources["min_free_vram_gb"]:
                prefer = 0 if str(resources["prefer_model"]) in name else 1
                candidates.append((prefer, -free_mib, int(str(device["id"]).split(":", 1)[1]), name))
        if not candidates:
            return None, f"沒有 free VRAM ≥ {resources['min_free_vram_gb']} GB 的空卡（不與 LLM 服務搶卡）"
        candidates.sort()
        return candidates[0][2], candidates[0][3]

    def autoloop_launch(self, loop: AutoloopLoop, cfg: dict, control: Path, paths: dict) -> dict:
        """手動發車一條 chunk。閘門與 cron 發車器同一組（租約、控制旗標、磁碟、空卡），
        發車後寫租約＋狀態，讓另一條自轉下次自己閃開。"""
        section = cfg["tuning"] if loop == "tuning" else cfg["evolve"]
        if not section["enabled"]:
            raise HTTPException(422, "這條自轉在設定檔裡是關的（enabled=false）→ 先打開再發車")
        token = self._control_token(control)
        if token:
            raise HTTPException(422, f"控制檔是 `{token}` → 先按「解除旗標」清掉，才能手動發車")
        lease = self._lease_view(cfg, time())
        if lease["held"]:
            raise HTTPException(409, f"GPU 租約被 {lease['loop']}（pid {lease['pid']}）佔用，等它跑完再發車")
        if loop == "tuning" and self._lock_held(self._autoresearch_root() / AUTORESEARCH_LOCK):
            raise HTTPException(409, "已有調參 runner 持鎖在跑，不重複發車")
        free_gb = round(shutil.disk_usage(self.runs.parent).free / 2**30, 1)
        if free_gb < cfg["resources"]["min_disk_gb"]:
            raise HTTPException(409, f"磁碟只剩 {free_gb} GB，低於下限 {cfg['resources']['min_disk_gb']} GB")
        device, label = self._pick_loop_device(cfg)
        if device is None:
            raise HTTPException(409, label)
        repo = self.runs.parent
        if loop == "tuning":
            tuning = cfg["tuning"]
            args = [sys.executable, "-u", "-X", "utf8", str(repo / "tools" / "autoresearch.py"),
                    "--repo-root", str(repo), "--budget", str(tuning["budget_seconds"]),
                    "--proposal-seed", str(tuning["proposal_seed"]),
                    "--epsilon-primary", str(tuning["epsilon_primary"]),
                    "--epsilon-gate", str(tuning["epsilon_gate"]),
                    "--dataset-manifest", str(tuning["dataset_manifest"]),
                    "--gate-pool", str(tuning["gate_pool"]), "--device", f"cuda:{device}",
                    "run", "--cycles", str(tuning["cycles"]), "--max-minutes", str(tuning["max_minutes"]),
                    "--proposer", str(tuning["proposer"])]
            log_path = self._autoloop_root() / "studio-tuning.log"
        else:
            if not paths["config"].is_file():
                raise HTTPException(409, f"找不到研究設定檔 {paths['config']}")
            args = [sys.executable, "-u", "-X", "utf8", "-m", "neurorsa.cli", "adaptive-v1",
                    "--config", str(paths["config"]), "--output", str(paths["out"]),
                    "--devices", f"cuda:{device}", "--control", str(paths["control"])]
            if paths["registry"].is_file():
                args.append("--resume")
            log_path = self._autoloop_root() / "studio-evolve.log"
        pid = self._spawn_detached_loop(args, log_path)
        if pid is None:
            raise HTTPException(500, "啟動失敗：起不來 runner")
        self._autoloop_root().mkdir(parents=True, exist_ok=True)
        write_json(self._autoloop_root() / LEASE_NAME,
                   {"loop": "evolve" if loop == "evolve" else "ar", "pid": pid, "device": device,
                    "acquired_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "acquired_epoch": time(), "launched_by": "studio"})
        state = read_json(self._autoloop_state_file())
        state = state if isinstance(state, dict) else {}
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if loop == "evolve":
            state.update({"evolve_pid": pid, "evolve_device": device, "evolve_launched_utc": stamp,
                          "evolve_stop_reported": False, "evolve_running": True})
        else:
            state.update({"runner_pid": pid, "device": device, "launched_utc": stamp,
                          "gate": "launched", "runner_running": True, "blocked_reported": False})
        state["updated_utc"] = stamp
        write_json(self._autoloop_state_file(), state)
        self._autoloop_cache = None
        status = self.autoloop_status()
        status["launched"] = {"loop": loop, "pid": pid, "device": f"cuda:{device}",
                              "gpu": label, "log": str(log_path),
                              "resumed": loop == "evolve" and paths["registry"].is_file()}
        return status

    def autoloop_config_update(self, payload: AutoloopConfigUpdate) -> dict:
        path = self._autoloop_config_file()
        raw = read_json(path)
        raw = raw if isinstance(raw, dict) else {}
        merged: dict = {}
        rejected: list[str] = []
        for section in AUTOLOOP_SECTIONS:
            block = dict(raw.get(section) or {})
            for key, value in (getattr(payload, section) or {}).items():
                rules = AUTOLOOP_SPEC[section].get(key)
                if rules is None:
                    rejected.append(f"{section}.{key}：不在可調鍵清單")
                    continue
                if autoloop_clean(*rules, value=value) is None:
                    low, high = rules[1], rules[2]
                    detail = ("／".join(str(option) for option in low)
                              if rules[0] == "choice" else f"允許 {low}～{high}")
                    rejected.append(f"{section}.{key}：值 {value!r} 不合格（{detail}）")
                    continue
                block[key] = value
            merged[section] = block
        cfg = tune_autoloop_config(merged)
        root = self.runs.resolve()
        out = (self.runs.parent / cfg["evolve"]["output"]).resolve()
        if out != root and root not in out.parents:
            raise HTTPException(422, f"evolve 輸出目錄必須在 {root} 底下（目前：{cfg['evolve']['output']}）")
        config_file = (self.runs.parent / cfg["evolve"]["config"]).resolve()
        if not config_file.is_file():
            raise HTTPException(422, f"找不到研究設定檔 {cfg['evolve']['config']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(path) as handle:
            handle.write_text(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        self._autoloop_cache = None
        return {"config": cfg, "rejected": rejected, "path": str(path)}

    def evolve_config(self) -> dict:
        paths = self._evolve_paths()
        raw = read_json(paths["config"])
        return {"available": isinstance(raw, dict), "path": str(paths["config"]),
                "config": raw if isinstance(raw, dict) else {},
                "limits": {"rounds": [1, 10000], "steps_per_round": [1, 10**7], "population": [2, 7],
                           "growth_patience": [0, 10000], "max_hidden": [1, 8192],
                           "max_blocks": [1, 8192], "max_loops": [1, 16], "gate_tolerance": [0, 1],
                           "batch_size": [1, 4096], "precisions": list(PRECISIONS)}}

    def evolve_config_update(self, payload: EvolveConfigUpdate) -> dict:
        paths = self._evolve_paths()
        current = read_json(paths["config"])
        if not isinstance(current, dict):
            raise HTTPException(409, f"研究設定檔讀不到或不是物件：{paths['config']}")
        updated = json.loads(json.dumps(current))
        for key in payload.model_fields_set:
            value = getattr(payload, key)
            if key in EVOLVE_LEARNING_KEYS:
                learning = updated.setdefault("learning", {})
                if not isinstance(learning, dict):
                    raise HTTPException(422, "learning 不是物件，無法寫入訓練參數")
                learning[key] = value
            else:
                updated[key] = value
        if payload.precision is not None and payload.precision not in PRECISIONS:
            raise HTTPException(422, f"訓練精度必須是 {', '.join(PRECISIONS).upper()} 其中之一")
        # 唯一真相：寫入前先用 runner 自己的載入器驗收 → 寫得下去就保證跑得起來
        probe = paths["config"].parent / f".{paths['config'].name}.validate"
        try:
            probe.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
            Experiment.from_json(probe)
        except (OSError, ValueError) as error:
            raise HTTPException(422, f"設定檔被 adaptive-v1 拒絕：{error}") from error
        finally:
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass
        with atomic_output(paths["config"]) as handle:
            handle.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"config": updated, "path": str(paths["config"])}

    def _package(self, directory: Path) -> Path:
        try:
            path = run_package(directory)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, "這個實驗的模型紀錄無法讀取") from exc
        if not path.is_file() or path.resolve().parent != directory.resolve():
            raise HTTPException(404, "這個實驗尚無可載入的模型")
        return path

    def _reap(self) -> None:
        for directory, process in tuple(self._active.items()):
            code = process.poll()
            if code is None:
                continue
            record = directory / ("adaptive.json" if directory.parent == self._adaptive_root() else "studio.json")
            metadata = read_json(record)
            command = metadata.pop("control", None)
            if code == 0 and command == "stop":
                metadata["stopped"] = True
            write_json(record, {**metadata, "exit_code": code})
            del self._active[directory]

    def _summary(self, directory: Path) -> dict:
        metadata = read_json(directory / "studio.json")
        try:
            package_ready = run_package(directory).is_file()
        except (ValueError, OSError):
            package_ready = False
        if metadata.get("launched_by") == "cli-course":
            summary = self._course_summary(directory, metadata)
            if self._is_trial(directory):
                # autoresearch trial：探測輪，UI 只讀（控制權在迴路的 run.control）
                summary["external"] = True
                summary["name"] = directory.parent.name
                summary["id"] = directory.parent.name  # 目錄名都叫 course，id 要用 trial 名才点得動
            return summary
        active = directory in self._active
        if active:
            state = {"pause": "pausing", "cancel": "cancelling", "stop": "stopping", "halt": "stopping", "save_stop": "stopping"}.get(metadata.get("control"), "running")
        elif metadata.get("exit_code") == 75:
            state = "paused"
        elif metadata.get("exit_code") == 76:
            state = "cancelled"
        elif metadata.get("exit_code") == 77:
            state = "halted"
        elif metadata.get("exit_code") == 78:
            state = "save_stopped"
        elif metadata.get("exit_code", 0) != 0:
            state = "failed"
        elif (directory / "metrics.json").is_file() and (
                package_ready or read_json(directory / "metrics.json").get("run", {}).get("finished") is True):
            if "exit_code" not in metadata and read_json(directory / "metrics.json").get("run", {}).get("finished") is False:
                state = "disconnected" if metadata else "saved"
            else:
                state = "stopped" if metadata.get("stopped") else "completed"
        elif metadata:
            state = "disconnected"
        else:
            state = "saved"
        training_meta = metadata.get("training") or read_json(directory / "metrics.json").get("run", {}).get("architecture", {})
        shape_tag = None
        if training_meta.get("hidden"):
            info = shape_info(training_meta)
            if info:
                shape_tag = {"tag": info["tag"], "params": info["total_params"]}
        return {
            "id": directory.name,
            "name": metadata.get("name") or directory.name,
            "status": state,
            "serial": metadata.get("serial"),
            "shape_tag": shape_tag,
            "modulus_bits": training_meta.get("modulus_bits"),
            "package_ready": package_ready,
            "save_pending": active and save_request_path(directory / CONTROL_FILE).is_file(),
            "activity": (read_json(directory / SAVE_PROGRESS_FILE) or None) if active else None,
            "can_resume": state in {"paused", "disconnected", "failed", "completed", "stopped", "saved", "save_stopped"}
            and (directory / "checkpoint.pt").is_file(),
        }

    @staticmethod
    def jsonl_tail(log: Path, limit: int = 12, chunk: int = 65536) -> list[dict]:
        """Last `limit` JSON records of an append-only log, read from the file tail."""
        try:
            with log.open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - chunk))
                tail = stream.read().decode("utf-8", "ignore")
        except OSError:
            return []
        records: list[dict] = []
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
            if len(records) >= limit:
                break
        records.reverse()
        return records

    def line_count(self, log: Path) -> int:
        """Line count of an append-only log, cached by (mtime, size) so polling stays cheap."""
        try:
            stat = log.stat()
        except OSError:
            return 0
        key = str(log)
        cached = self._count_cache.get(key)
        if cached is not None and cached[0] == (stat.st_mtime_ns, stat.st_size):
            return cached[1]
        count = 0
        try:
            with log.open("rb") as stream:
                for block in iter(lambda: stream.read(8 << 20), b""):
                    count += block.count(b"\n")
        except OSError:
            count = 0
        if len(self._count_cache) > 16:
            self._count_cache.clear()
        self._count_cache[key] = ((stat.st_mtime_ns, stat.st_size), count)
        return count

    def gate_stats(self, directory: Path) -> tuple[int, dict | None]:
        """Live gate attempts and the last gate report: gate.jsonl is written every gate boundary."""
        tail = self.jsonl_tail(directory / "gate.jsonl", 2)
        tail = [record for record in tail if record.get("step") is not None]
        return self.line_count(directory / "gate.jsonl"), (tail[-1] if tail else None)

    @staticmethod
    def progress_tail(log: Path) -> dict:
        """Last structured progress.jsonl line: the live step of a run that is still writing."""
        try:
            with log.open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 8192))
                tail = stream.read().decode("utf-8", "ignore")
        except OSError:
            return {}
        for line in reversed(tail.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("step") is not None:
                return record
        return {}

    def _course_shape_tag(self, directory: Path) -> dict | None:
        """run 卡片的緊湊形狀標籤：組態讀 course_plan.json，依檔案指纹快取。"""
        plan_path = directory / "course_plan.json"
        try:
            stat = plan_path.stat()
            fingerprint = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return None
        key = str(plan_path)
        cached = self._shape_tag_cache.get(key)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        plan = read_json(plan_path)
        course = plan.get("configuration") or {}
        stages = course.get("stages") or []
        info = shape_info({**course, "modulus_bits": max(stages) if stages else None,
                           "device": (plan.get("environment") or {}).get("device"), "stages": stages})
        tag = {"tag": info["tag"], "params": info["total_params"]} if info else None
        if len(self._shape_tag_cache) > 64:
            self._shape_tag_cache.clear()
        self._shape_tag_cache[key] = (fingerprint, tag)
        return tag

    def _course_summary(self, directory: Path, metadata: dict) -> dict:
        """CLI-launched seven-level course runs have no studio.json control channel; report from metrics."""
        run = read_json(directory / "metrics.json").get("run", {})
        progress = directory / "progress.jsonl"
        live = self.progress_tail(progress)
        fresh = progress.is_file() and time() - progress.stat().st_mtime < COURSE_LIVE_SECONDS
        terminal = {"stopped_without_weights": "stopped", "paused": "paused", "cancelled": "cancelled",
                    "failed": "failed", "committed": "completed"}
        if run.get("finished") is True or run.get("weights_persisted") is True:
            state = "completed"
        elif run.get("status") in terminal:
            state = terminal[run["status"]]
        elif (fresh and (live.get("step") is not None or run.get("step") is not None)
              or self._lock_held(directory / ".course.lock")):
            # A failed final review continues training. An in-memory pause keeps
            # the process lock but stops writing progress for an unlimited time.
            pending = self._control_token(directory / "course.control")
            state = {"pause": "pausing", "stop": "stopping", "cancel": "cancelling"}.get(pending, "running")
        else:
            state = "disconnected"
        return {"id": directory.name, "name": metadata.get("name") or directory.name, "status": state,
                "shape_tag": self._course_shape_tag(directory),
                "package_ready": run.get("model_package") is not None, "save_pending": False,
                "can_resume": False, "launched_by": "cli-course",
                "step": live.get("step", run.get("step")),
                "stage": live.get("stage", run.get("stage")),
                "stages_completed": run.get("stages_completed", []),
                "gate_block": run.get("gate_block"), "optimizer_updates": run.get("optimizer_updates"),
                "gate_attempts": self.line_count(directory / "gate.jsonl") or run.get("gate_attempts"),
                "gate_passed": (self.gate_stats(directory)[1] or {}).get("passed", run.get("gate_passed")),
                "weights_persisted": bool(run.get("weights_persisted"))}

    def _history(self, log: Path) -> tuple[list[dict], str | None]:
        """Full step-by-step loss history plus the last free-text line, cached by file fingerprint."""
        key = str(log)
        try:
            fingerprint = (log.stat().st_mtime_ns, log.stat().st_size)
        except OSError:
            return [], None
        cached = self._history_cache.get(key)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        result = read_progress(log, 0, None)
        if len(self._history_cache) > 8:
            self._history_cache.clear()
        self._history_cache[key] = (fingerprint, result)
        return result

    def _run_directories(self) -> list[Path]:
        directories = [path for path in self.runs.iterdir() if RUN_ID.fullmatch(path.name)
                       and path.is_dir() and path.resolve() == path
                       and any((path / name).is_file() for name in (PACKAGE, "metrics.json", "checkpoint.pt", "studio.json"))]
        return sorted(directories, key=lambda path: path.stat().st_mtime, reverse=True)

    def _model_catalog(self, directories: list[Path], summaries: list[dict]) -> dict[str, tuple[Path, dict]]:
        catalog = {}
        cached = {}
        names = read_json(self._model_names_path())

        def add(path: Path, identity: str, name: str, run_id: str | None, latest: bool) -> None:
            try:
                stat = path.stat()
                fingerprint = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            except OSError:
                return
            previous = self._model_metadata.get(path)
            if previous is not None and previous[0] == fingerprint:
                metadata = previous[1]
            else:
                try:
                    metadata = package_summary(path)
                except (BadZipFile, OSError, TypeError, ValueError, KeyError, RuntimeError):
                    metadata = None
            cached[path] = (fingerprint, metadata)
            if metadata is not None:
                model_id = sha256(identity.encode()).hexdigest()
                catalog[model_id] = (path, {**metadata, "id": model_id, "name": names.get(model_id, name), "run_id": run_id,
                                             "latest": latest, "file": path.name})

        for directory, summary in zip(directories, summaries):
            try:
                latest = run_package(directory)
            except (ValueError, OSError):
                latest = None
            for path in sorted(directory.glob("*.nrsa"), key=lambda path: (path != latest, path.name)):
                if PACKAGE_NAME.fullmatch(path.name) and path.is_file() and path.resolve().parent == directory.resolve():
                    add(path, path.relative_to(self.runs).as_posix(), summary["name"], directory.name, path == latest)
        root = self._adaptive_root()
        if root.is_dir():
            for directory in sorted(root.iterdir(), reverse=True):
                if not RUN_ID.fullmatch(directory.name) or directory.resolve().parent != root:
                    continue
                settings = read_json(directory / "adaptive.json").get("settings", {})
                path = self._adaptive_package(directory, settings)
                if path is not None:
                    name = settings.get("name") or directory.name
                    add(path, path.relative_to(self.runs).as_posix(), f"{name}（研究）", None, True)
        for path in sorted(self.model_root.rglob("*")):
            if (path.relative_to(self.model_root).parts[0] != ".studio-trash" and path.suffix.lower() == ".nrsa"
                    and path.is_file() and path.resolve().is_relative_to(self.model_root)):
                relative = path.relative_to(self.model_root).as_posix()
                add(path, f"library:{relative}", relative, None, False)
        self._model_metadata = cached
        return catalog

    def session(self) -> dict:
        from .adaptive_v1 import SHAPE_METHOD_GROUPS, SHAPE_STRATEGIES

        with self._lock:
            self._reap()
            if monotonic() - self._telemetry[0] >= 5:
                self._telemetry = (monotonic(), gpu_telemetry())
                if self._cluster_status is not None:
                    try:
                        self._cluster = self._cluster_status()
                    except (OSError, ValueError):
                        self._cluster = {"workers": [], "runs": [], "offline": True}
            directories = self._run_directories()
            summaries = [self._summary(path) for path in directories]
            models = self._model_catalog(directories, summaries)
            trial_entries = [(path, self._summary(path)) for path in self._trial_directories()]
            merged = [(path, summary) for path, summary in zip(directories, summaries)] + trial_entries
            merged.sort(key=lambda entry: entry[0].stat().st_mtime, reverse=True)
            active_runs = [path.name for path in self._active if path.parent != self._adaptive_root()]
            active_adaptives = [path.name for path in self._active if path.parent == self._adaptive_root()]
            readings = {gpu["gpu_id"].lower().removeprefix("gpu-"): gpu for gpu in self._telemetry[1]}
            devices = []
            for device in self.devices:
                gpu_id = device.get("gpu_id")
                if not gpu_id:
                    devices.append(device)
                    continue
                reading = readings.get(gpu_id.lower().removeprefix("gpu-"), {})
                address = pci_location(reading.get("pci_bus_id", ""))
                windows_index = self._task_manager_order.get(address) if address is not None else None
                if windows_index is not None:
                    device["task_manager_index"] = windows_index
                devices.append({**device, "vram_used_mib": reading.get("vram_used_mib"),
                                "vram_total_mib": reading.get("vram_total_mib") or device["vram_total_mib"],
                                "task_manager_index": device.get("task_manager_index")})
            devices.sort(key=lambda card: (card["id"] != "cpu", card.get("task_manager_index") is None,
                                           card.get("task_manager_index") or 0))
            autoresearch = self.autoresearch_status()
            return {
                "runs": [self._visibility_flags(path, summary, loop_running=autoresearch["running"])
                         for path, summary in merged],
                "archived": self.archived_entries(),
                "models": [entry for _, entry in models.values()],
                "precisions": PRECISIONS,
                "defaults": self._training_defaults(StudioTrainingRequest()).model_dump(),
                "devices": devices,
                "inference_device": str(self.device),
                "active_run": next(iter(active_runs), None),
                "active_adaptive": next(iter(active_adaptives), None),
                "active_runs": active_runs,
                "active_adaptives": active_adaptives,
                "active_exports": sorted(self._study_exports),
                "widths": WIDTHS,
                "modulus_profiles": MODULUS_PROFILES,
                "adaptive_factor_datasets": factor_catalog(FACTOR_EVALUATION_ROOT),
                "adaptive_default_architecture": {**ADAPTIVE_DEFAULT_ARCHITECTURE, "modulus_bits": WIDTHS[2]},
                "adaptive_shape_strategies": [{"id": name, "method": method, "group": SHAPE_METHOD_GROUPS.get(name, name)}
                                              for name, method in SHAPE_STRATEGIES.items()],
                "dataset_files": self._dataset_files(),
                "prime_count": len(PRIMES),
                "capabilities": ["training_control", "checkpoint_resume", "snapshot", "external_dataset",
                                 "manual_save_stop", "trial_training_control", "course_continue", "autoresearch_control",
                                 "adaptive_v1", "adaptive_weight_sources",
                                 "adaptive_capacity_transfer", "adaptive_preserve_source_weights",
                                 "adaptive_throughput_tuning", "adaptive_manual_shape", "adaptive_export", "maintenance",
                                 "maintenance_model_family", "maintenance_family", "maintenance_trial_delete",
                                 "maintenance_archive",
                                 "training_manual_shape", "hybrid_training",
                                 "adaptive_evaluation_sources", "adaptive_evaluation_notes", "adaptive_shape_search",
                                 "adaptive_advanced_shapes", "adaptive_sparse_experts", "adaptive_lossless_expansion", "adaptive_ligo",
                                 "capacity_transfer",
                                 "chart_ranges", "save_progress", "run_activity", "adaptive_training_parameters",
                                 "parallel_studio_jobs", "autoloop_control"],
                "gpus": self._telemetry[1],
                "cluster": self._cluster,
                "autoresearch": autoresearch,
                "autoloop": self.autoloop_status(),
            }

    def _dataset_files(self) -> list[str]:
        """資料集選單的來源清單：只過濾掉「明確認出是別種資料」的檔案（算術題、標註樣本）。

        嗅探結果按 (mtime_ns, size) 快取：/session 每秒都在輪詢，逐檔重讀第一行在
        USB 硬碟上是實質 I/O 成本。
        """
        rows = []
        paths = sorted((path for path in self.dataset_root.rglob("*")
                        if path.suffix.lower() in SOURCE_SUFFIXES and path.is_file()),
                       key=lambda path: path.relative_to(self.dataset_root).as_posix())
        for path in paths:
            resolved = path.resolve()
            if not resolved.is_relative_to(self.dataset_root):
                continue
            try:
                marker = (resolved.stat().st_mtime_ns, resolved.stat().st_size)
            except OSError:
                continue
            cached = self._source_format_cache.get(str(resolved))
            if cached is None or cached[0] != marker:
                cached = (marker, source_format_supported(resolved))
                self._source_format_cache[str(resolved)] = cached
            if cached[1]:
                rows.append(path.relative_to(self.dataset_root).as_posix())
        return rows

    def _dataset_source(self, name: str) -> Path:
        relative = Path(name)
        source = (self.dataset_root / relative).resolve()
        if (relative.is_absolute() or relative.drive or not source.is_relative_to(self.dataset_root)
                or source.suffix.lower() not in SOURCE_SUFFIXES or not source.is_file()):
            raise HTTPException(422, "請選擇資料集目錄內的 CSV、JSONL 或 ZIP 檔")
        if not source_format_supported(source):
            raise HTTPException(422, f"{name} 不是 RSA 因數資料：JSONL 每行需要頂層小寫 a、b、c，"
                                     "CSV 需要 a,b,c 或 CRoCS 的 n,p,q 欄位")
        return source

    def _training_devices(self, device: str, blocks: int, partition: str | None, precision: str,
                          offload_activations: bool | None = None) -> str:
        try:
            names = training_device_names(device)
            if not (len(names) > 1 and "cpu" in names and partition is None):
                block_partition(blocks, len(names), partition)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not set(names) <= {option["id"] for option in self.devices}:
            raise HTTPException(422, "這個執行環境無法使用所選裝置")
        if precision == "bf16" and names == ("cpu",):
            raise HTTPException(422, "BF16 訓練需要 CUDA 裝置")
        if offload_activations and names == ("cpu",):
            raise HTTPException(422, "反向傳播暫存轉移需要至少一個 CUDA 裝置")
        return ",".join(names)

    def _training_defaults(self, request: StudioTrainingRequest) -> StudioTrainingRequest:
        """Resolve omitted fields against this Studio, preserving explicit device and precision choices."""
        device = request.device if "device" in request.model_fields_set else str(self.device)
        if device == "cuda":
            device = "cuda:0"
        precision = request.precision
        if "precision" not in request.model_fields_set and device == "cpu":
            precision = "fp32"
        return request.model_copy(update={"device": device, "precision": precision})

    def start(self, request: StudioTrainingRequest) -> dict:
        with self._lock:
            self._reap()
            request = self._training_defaults(request)
            training = request.model_dump(exclude={"name", "model_id", "checkpoint_run_id",
                                                   "target_modulus_bits", "manual_model_shape"})
            initial = {}
            architecture = None
            if request.model_id:
                path, model = self._catalog_model(request.model_id)
                architecture = model["architecture"]
                initial = {"initial_package": str(path), "initial_model_id": request.model_id}
            elif request.checkpoint_run_id:
                source = self._directory(request.checkpoint_run_id)
                if not self._summary(source)["can_resume"]:
                    raise HTTPException(409, "這個實驗目前沒有可接續的 Checkpoint")
                architecture = self._checkpoint(source)["architecture"]
                initial = {"initial_checkpoint": str(source / "checkpoint.pt")}
            if architecture is not None:
                training.update(architecture)
                if request.target_modulus_bits is not None:
                    training["modulus_bits"] = request.target_modulus_bits
                if training["modulus_bits"] != 16 and training["kind"] == "mlp":
                    raise HTTPException(422, "調整到 16 位元以上需要 Transformer 來源")
                if training["modulus_bits"] != 16 and not request.dataset:
                    raise HTTPException(422, "較大的 RSA 規格需要選擇外部資料集")
                if request.manual_model_shape is not None:
                    try:
                        changed = request.manual_model_shape.apply({**architecture, "modulus_bits": training["modulus_bits"]})
                    except ValueError as exc:
                        raise HTTPException(422, str(exc)) from exc
                    training.update(changed)
                    for name in ("attention_hidden", "ffn_hidden", "loop_gate_indices", "embedding_gain", "experts"):
                        if name not in changed:
                            training.pop(name, None)
                    initial["reshape_initial_weights"] = True
            training["device"] = self._training_devices(request.device, training["blocks"], request.blocks_per_device,
                                                       request.precision, request.offload_activations)
            if request.dataset:
                training["dataset"] = str(self._dataset_source(request.dataset))
            else:
                training["dataset"] = None
            run_id = f"run-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
            directory = self.runs / run_id
            directory.mkdir()
            self._launch(directory, {"name": request.name, "training": training, **initial}, resume=False)
            return self._summary(directory)

    def _launch(self, directory: Path, metadata: dict, *, resume: bool) -> None:
        control = directory / CONTROL_FILE
        control.unlink(missing_ok=True)
        save_request_path(control).unlink(missing_ok=True)
        for filename in (SAVE_PROGRESS_FILE, FINAL_EVALUATION_FILE):
            retry_shared_file(lambda: (directory / filename).unlink(missing_ok=True))
        metadata = {k: v for k, v in metadata.items() if k not in {"control", "exit_code", "stopped", "launch_error"}}
        if not metadata.get("serial"):
            metadata["serial"] = self._next_job_serial("training")
        record = directory / "studio.json"
        write_json(record, metadata)
        training = metadata["training"]
        steps = training["steps"]
        interval = 25 if steps is None else min(25, max(1, steps // 100))
        args = [sys.executable, "-u", "-X", "utf8", "-m", "neurorsa.cli", "train", "--output", str(directory),
                "--report-every", str(interval), "--control", str(control)]
        if steps is None:
            args.append("--unlimited")
        if resume:
            args.append("--resume")
        elif metadata.get("initial_package"):
            args.extend(("--initial-package", metadata["initial_package"]))
        elif metadata.get("initial_checkpoint"):
            args.extend(("--initial-checkpoint", metadata["initial_checkpoint"]))
        if not resume and metadata.get("reshape_initial_weights"):
            args.append("--reshape-initial-weights")
        args.extend(training_cli_arguments(training))
        self._spawn(record, metadata, args, resume=resume)

    def _checkpoint(self, directory: Path) -> dict:
        path = directory / "checkpoint.pt"
        if not path.is_file() or path.resolve().parent != directory.resolve():
            raise HTTPException(404, "這個實驗沒有可讀取的 Checkpoint")

        def load_metadata():
            # Reading the configuration for the selectors does not require materializing the model and optimizer.
            try:
                return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except RuntimeError as exc:
                if not str(exc).startswith("mmap can only be used"):
                    raise
                return torch.load(path, map_location="cpu", weights_only=True)

        try:
            checkpoint = retry_shared_file(load_metadata)
            configuration = checkpoint_configuration(checkpoint)
            step = checkpoint["step"]
            if type(step) is not int or step < 0:
                raise ValueError("invalid checkpoint step")
        except (EOFError, UnpicklingError, OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            raise HTTPException(422, "Checkpoint 損毀或規格不相容") from exc
        metadata = read_json(directory / "studio.json").get("training", {})
        run = read_json(directory / "metrics.json").get("run", {})
        environment = checkpoint.get("environment", {})
        device = metadata.get("device") or environment.get("requested_device") or environment.get("device") or run.get("device") or "cpu"
        names = device.split(",")
        placement = environment.get("blocks_per_device", {})
        saved_partition = None
        if len(names) > 1 and not environment.get("automatic_memory_placement") and placement.keys() == set(names):
            saved_partition = ",".join(str(placement[name]) for name in names)
        return {**configuration, "step": step, "previous_target": metadata.get("steps"),
                "device": device, "blocks_per_device": metadata.get("blocks_per_device", saved_partition),
                "offload_activations": metadata.get("offload_activations", environment.get("offload_activations"))}

    def checkpoint(self, run_id: str) -> dict:
        return self._checkpoint(self._directory(run_id))

    def resume(self, run_id: str, request: ResumeRequest) -> dict:
        with self._lock:
            self._reap()
            directory = self._directory(run_id)
            summary = self._summary(directory)
            if directory in self._active or not summary["can_resume"]:
                raise HTTPException(409, "這個實驗目前無法續訓")
            try:
                with FileLock(directory / ".train.lock", timeout=0):
                    checkpoint = self._checkpoint(directory)
            except Timeout as exc:
                raise HTTPException(409, "這個實驗仍有訓練程序在使用") from exc
            explicit_target = "steps" in request.model_fields_set
            steps = request.steps if explicit_target else checkpoint["previous_target"]
            start = checkpoint["step"]
            if steps is not None and (steps < start or (steps == start and explicit_target)):
                raise HTTPException(422, f"目標總步數須大於 Checkpoint 的 {start} 步")
            device = request.device or checkpoint["device"]
            if "blocks_per_device" in request.model_fields_set:
                partition = request.blocks_per_device
            else:
                partition = checkpoint["blocks_per_device"] if device == checkpoint["device"] else None
            offload = request.offload_activations
            if offload is None and device != "cpu":
                offload = checkpoint.get("offload_activations")
            device = self._training_devices(device, checkpoint["architecture"]["blocks"], partition,
                                            checkpoint["training"]["precision"], offload)
            log = directory / "progress.log"
            training = {**checkpoint["architecture"], **checkpoint["training"], "steps": steps, "device": device}
            if partition is not None:
                training["blocks_per_device"] = partition
            if offload is not None:
                training["offload_activations"] = offload
            metadata = read_json(directory / "studio.json")
            metadata.update(training=training, resume_step=start,
                            progress_offset=log.stat().st_size if log.is_file() else 0)
            self._launch(directory, metadata, resume=True)
            return self._summary(directory)

    def control(self, run_id: str, action: ControlAction) -> dict:
        with self._lock:
            self._reap()
            directory = self._directory(run_id)
            path = directory / "studio.json"
            metadata = read_json(path)
            if metadata.get("launched_by") == "cli-course":
                # 七級課程（含 autoresearch 探測 trial）：控制檔是 <run>/course.control，
                # 提交前不落盤，暫停和繼續都沿用同一個記憶體內的程序。
                trial = self._is_trial(directory)
                if action == "save":
                    raise HTTPException(422, "七級課程在七個關卡與最終覆核全部通過前不得落盤，無法手動保存")
                if action in {"halt", "save_stop"}:
                    raise HTTPException(422, "七級課程提交前不落盤權重：「停止這輪」即為不保存的單純停止；停止＋存檔與停止＋評測不適用七級課程")
                control = directory / "course.control"
                configured = metadata.get("control_file")
                if configured and Path(configured).resolve() != control:
                    raise HTTPException(409, "此課程使用自訂控制檔，請從啟動課程的位置操作")
                status = self._summary(directory)["status"]
                if action == "continue":
                    if status != "pausing":
                        raise HTTPException(409, "只有暫停中的課程可以繼續")
                    retry_shared_file(lambda: control.unlink(missing_ok=True))
                    return self._summary(directory)
                if status not in ACTIVE_RUN_STATES:
                    raise HTTPException(409, "這個課程訓練目前不在執行中")
                with atomic_output(control) as command:
                    command.write_text(action, encoding="utf-8")
                if trial:
                    # 探測輪被中斷時，autoresearch 迴路會把這輪記為失敗並繼續下一輪。
                    return {**self._summary(directory), "trial_stopped": action}
                return self._summary(directory)
            if action == "continue":
                raise HTTPException(422, "一般訓練請從 Checkpoint 續訓")
            summary = self._summary(directory)
            if action == "cancel" and summary["status"] == "paused":
                write_json(path, {**metadata, "exit_code": 76})
            else:
                allowed = summary["status"] == "running" or (action == "cancel" and summary["status"] == "pausing")
                if not allowed:
                    raise HTTPException(409, "這個實驗目前無法變更執行狀態")
                control = directory / CONTROL_FILE
                if action == "save":
                    if summary["save_pending"]:
                        raise HTTPException(409, "已收到保存要求")
                    with atomic_output(save_request_path(control)):
                        pass
                    return self._summary(directory)
                with atomic_output(control) as command:
                    command.write_text(action, encoding="utf-8")
                write_json(path, {**metadata, "control": action})
            return self._summary(directory)

    @staticmethod
    def chart_data(points: list[dict], window: ChartWindow, recent_steps: int,
                   start_step: int | None, end_step: int | None) -> dict:
        recent_steps = recent_steps if window == "custom" else RECENT_STEPS
        if window in {"recent", "custom"}:
            end_step = points[-1]["step"] if points else None
            start_step = max(0, end_step - recent_steps + 1) if end_step is not None else None
        shown = points
        if window != "history" and start_step is not None and end_step is not None:
            shown = [point for point in points if start_step <= point["step"] <= end_step]
        chart = {"window": window, "recent_steps": recent_steps, "max_points": CHART_POINTS,
                 "first_step": shown[0]["step"] if shown else None,
                 "last_step": shown[-1]["step"] if shown else None,
                 "shown_points": len(shown), "total_points": len(points)}
        if window in {"custom", "range"}:
            chart.update(range_start=start_step, range_end=end_step)
        return {"chart": chart, "loss": chart_samples(shown), "latest_loss": points[-1] if points else None}

    def detail(self, run_id: str, window: ChartWindow = "history", *, recent_steps: int = RECENT_STEPS,
               start_step: int | None = None, end_step: int | None = None) -> dict:
        if window == "range" and (start_step is None or end_step is None or start_step > end_step):
            raise HTTPException(422, "區間須指定起始與結束步數，結束步數須大於或等於起始步數")
        chart_args = (window, recent_steps, start_step, end_step)
        with self._lock:
            self._reap()
            directory = self._directory(run_id)
            summary = self._summary(directory)
            metadata = read_json(directory / "studio.json")
        metrics = read_json(directory / "metrics.json")
        config = metrics.get("run", {})
        if metadata.get("launched_by") == "cli-course":
            plan = read_json(directory / "course_plan.json")
            course = plan.get("configuration", {})
            stages = course.get("stages", [])
            training = {**course, "steps": None, "device": (plan.get("environment") or {}).get("device"),
                        "modulus_bits": max(stages) if stages else None,
                        "batch_size": (course.get("batch_sizes") or {}).get(str(max(stages))) if stages else None}
            history, _ = self._history(directory / "progress.jsonl")
            if not history:
                history = metrics.get("loss", [])
            validations = [{"step": record.get("step"),
                            "evaluation_scope": record.get("evaluation_scope") or {
                                "relations": record.get("numeric_examples"),
                                "available_relations": record.get("numeric_examples")},
                            "tasks": {"reverse": {"classification_accuracy": None,
                                                  "bit_accuracy": record.get("bit_accuracy"),
                                                  "exact_match": record.get("exact_match"),
                                                  "numeric_examples": record.get("numeric_examples")}}}
                           for record in (self.jsonl_tail(directory / "validation.jsonl", 40)
                                          or metrics.get("validation_history", []))]
            gate_log = [record for record in self.jsonl_tail(directory / "gate.jsonl", 12)
                        if record.get("step") is not None]
            gate_tail = ([{key: record.get(key) for key in
                           ("stage", "step", "correct", "required", "passed")} for record in gate_log]
                         or config.get("gate_history_tail") or metrics.get("gate_history_tail")
                         or [{key: gate.get(key) for key in
                              ("stage", "step", "correct", "required", "passed")}
                             for gate in metrics.get("gate_history", [])][-12:])
            live = self.progress_tail(directory / "progress.jsonl")
            return {**summary, "launched_by": "cli-course", "training": training,
                    "shape": shape_info({**training, "stages": stages}),
                    **self.chart_data(history, *chart_args),
                    "step": summary.get("step") or (history[-1]["step"] if history else 0),
                    "classification_loss": live.get("classification_loss", config.get("classification_loss")),
                    "numeric_loss": live.get("numeric_loss", config.get("numeric_loss")),
                    "samples_per_second": live.get("samples_per_second", config.get("samples_per_second")),
                    "memory_peak_mib": live.get("memory_peak_mib", config.get("memory_peak_mib")),
                    "benchmark": None, "benchmark_step": None, "saved_step": None,
                    "dataset": {"course": True, "stages": stages, "manifest": plan.get("dataset_manifest")},
                    "dataset_sha256": plan.get("gate_sha256"),
                    "validation_history": samples(validations, 40),
                    "course": {"stages": stages, "stages_completed": summary.get("stages_completed"),
                               "gate_block": summary.get("gate_block"),
                               "gate_total_questions": plan.get("gate_total_questions"),
                               "gate_attempts": self.line_count(directory / "gate.jsonl"),
                               "gate_tail": gate_tail,
                               "final_review": metrics.get("run", {}).get("final_review"),
                               "model_package": metrics.get("run", {}).get("model_package")},
                     "error": config.get("failure"), "log_tail": recent_log(directory / "progress.jsonl")}
        training = metadata.get("training", {
            **config.get("training", {}), **config.get("architecture", {}),
            "device": config.get("device"), "steps": config.get("step"),
        })
        log = directory / "progress.log"
        start = metadata.get("resume_step", 0)
        offset = metadata.get("progress_offset", 0)
        tail = recent_log(log, offset)
        if "loss" in metrics and summary["status"] in {"completed", "stopped"}:
            points = metrics["loss"]
        else:
            live, _ = (self._history(log) if not offset else read_progress(log, offset))
            points = [point for point in metrics.get("loss", []) if point["step"] <= start] + live
        validation_history = read_json(directory / "validation.json").get(
            "history", metrics.get("validation_history", []))
        adaptation = next(({"step": row["step"], **row["adaptive_sampling"]} for row in reversed(validation_history)
                           if "adaptive_sampling" in row), None)
        save_progress = None
        if summary["status"] == "stopped":
            save_progress = {"operation": "final", "stage": "complete", "percent": 100}
        elif summary["status"] == "save_stopped":
            save_progress = {"operation": "save_stop", "stage": "complete", "percent": 100}
        elif summary["status"] in {"running", "stopping", "pausing", "cancelling"}:
            activity = summary["activity"] or {}
            if activity.get("operation") in {"final", "pause"} or (
                    activity.get("operation") == "manual" and summary["save_pending"] and activity.get("stage") != "complete"):
                save_progress = activity
            if not save_progress and summary["status"] in {"pausing", "stopping"} and activity.get("stage") in {
                    "validation", "validation_publish", "checkpoint_write", "checkpoint_verify"}:
                save_progress = {**activity, "operation": "pause" if summary["status"] == "pausing" else "final",
                                 "percent": 0}
            if not save_progress and summary["status"] == "pausing":
                save_progress = {"operation": "pause", "stage": "waiting", "percent": 0}
            if not save_progress and (summary["save_pending"] or summary["status"] == "stopping"):
                save_progress = {"operation": "final" if summary["status"] == "stopping" else "manual",
                                 "stage": "waiting", "percent": 0}
        elif summary["status"] == "completed":
            activity = read_json(directory / SAVE_PROGRESS_FILE)
            if activity.get("operation") == "final" and activity.get("stage") == "complete":
                save_progress = activity
        elif summary["status"] == "paused":
            activity = read_json(directory / SAVE_PROGRESS_FILE)
            if activity.get("operation") == "pause" and activity.get("stage") == "complete":
                save_progress = activity
        return {
            **summary,
            "training": training,
            "shape": shape_info(training),
            **self.chart_data(points, *chart_args),
            "step": points[-1]["step"] if points else start,
            "benchmark": metrics.get("benchmark"),
            "benchmark_step": config.get("step") if metrics.get("benchmark") else None,
            "saved_step": config.get("step"),
            "save_progress": save_progress,
            "final_evaluation": read_json(directory / FINAL_EVALUATION_FILE) or None,
            "memory_placement": summary["activity"] or config.get("environment"),
            "dataset": read_json(directory / "dataset" / "manifest.json"),
            "dataset_sha256": config.get("dataset_sha256"),
            "validation_history": samples(validation_history, 40),
            "adaptive_sampling": adaptation,
            "initialization": config.get("initialization"),
            "error": process_error(tail, metadata) if summary["status"] == "failed" else None,
            "log_tail": tail,
        }

    def load(self, run_id: str) -> Runtime:
        with self._lock:
            path = self._package(self._directory(run_id))
            return self._load_package(path)

    def _catalog_model(self, model_id: str) -> tuple[Path, dict]:
        directories = self._run_directories()
        models = self._model_catalog(directories, [self._summary(path) for path in directories])
        if model_id not in models:
            raise HTTPException(404, "找不到已儲存的模型")
        return models[model_id]

    def load_model(self, model_id: str) -> Runtime:
        with self._lock:
            path, _ = self._catalog_model(model_id)
            return self._load_package(path)

    def _load_package(self, path: Path) -> Runtime:
        try:
            stat = path.stat()
            fingerprint = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            if self._loaded is None or self._loaded[:2] != (path, fingerprint):
                self._loaded = (path, fingerprint, Runtime.from_package(path, self.device))
        except (BadZipFile, OSError, TypeError, ValueError, RuntimeError, KeyError) as exc:
            raise HTTPException(422, "無法讀取這個模型檔") from exc
        return self._loaded[2]


def local_json(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.headers['host']}":
        raise HTTPException(403, "只接受本機工作台的要求")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "請使用 application/json")


class NoCacheStaticFiles(StaticFiles):
    """靜態資產每張都要回貼驗證：改版後瀏覽器才不會吃舊 JS（維護頁實驗紀錄清單空白的成因之一）。"""

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def mount_studio(app: FastAPI, studio: Studio) -> None:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    # 工作台是純靜態前端＋即時 API：舊快取會讓使用者吃到上一版 JS（維護頁清單空白就是這樣）。
    app.mount("/studio/assets", NoCacheStaticFiles(directory=STATIC), name="studio_assets")
    api = APIRouter(prefix="/studio/api")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @api.get("/session")
    def session() -> dict:
        return studio.session()

    @api.get("/adaptive")
    def adaptive_studies() -> dict:
        return studio.adaptive_studies()

    @api.post("/adaptive", status_code=201, dependencies=[Depends(local_json)])
    def start_adaptive(request: AdaptiveStudyRequest) -> dict:
        return studio.start_adaptive(request)

    @api.get("/adaptive/{run_id}")
    def adaptive_detail(run_id: str, window: int = 0, decisions_page: Annotated[int, Query(ge=1)] = 1,
                        all_decisions: bool = False) -> dict:
        return studio.adaptive_detail(run_id, window, None if all_decisions else decisions_page)

    @api.get("/adaptive/{run_id}/package")
    def adaptive_package(run_id: str) -> FileResponse:
        path = studio.adaptive_package(run_id)
        return FileResponse(path, filename=f"{run_id}.nrsa", media_type="application/octet-stream")

    @api.post("/adaptive/{run_id}/export", status_code=201, dependencies=[Depends(local_json)])
    def export_adaptive(run_id: str) -> dict:
        return studio.export_adaptive(run_id)

    @api.get("/maintenance")
    def maintenance() -> dict:
        return studio.maintenance()

    @api.post("/maintenance/archive", dependencies=[Depends(local_json)])
    def maintenance_archive(selection: MaintenanceArchive) -> dict:
        if not selection.run_ids:
            raise HTTPException(422, "請至少選擇一筆要封存的實驗紀錄")
        return studio.archive_runs(selection.run_ids)

    @api.post("/maintenance/unarchive", dependencies=[Depends(local_json)])
    def maintenance_unarchive(selection: MaintenanceUnarchive) -> dict:
        if not selection.ids:
            raise HTTPException(422, "請至少選擇一筆要還原的封存項目")
        return studio.unarchive_runs(selection.ids)

    @api.post("/maintenance/{action}", dependencies=[Depends(local_json)])
    def maintain(action: Literal["rename", "delete"], selection: MaintenanceAction) -> dict:
        return studio.maintain(selection, delete=action == "delete")

    @api.post("/maintenance/models/{action}", dependencies=[Depends(local_json)])
    def maintain_models(action: Literal["preview", "delete"], selection: MaintenanceModels) -> dict:
        if action == "delete" and selection.preview_id is None:
            raise HTTPException(422, "請先確認關聯項目")
        return studio.maintain_models(selection.ids, delete=action == "delete", preview_id=selection.preview_id)

    @api.post("/maintenance/family/{action}", dependencies=[Depends(local_json)])
    def maintain_family(action: Literal["preview", "delete"], selection: MaintenanceFamily) -> dict:
        if not (selection.ids or selection.run_ids or selection.study_ids):
            raise HTTPException(422, "請至少選擇一個要維護的項目")
        if action == "delete" and selection.preview_id is None:
            raise HTTPException(422, "請先確認關聯項目")
        return studio.maintain_family(ids=selection.ids, run_ids=selection.run_ids, study_ids=selection.study_ids,
                                      delete=action == "delete", preview_id=selection.preview_id)

    @api.post("/adaptive/{run_id}/{action}", dependencies=[Depends(local_json)])
    def control_adaptive(run_id: str, action: Literal["pause", "resume", "finish"]) -> dict:
        return studio.control_adaptive(run_id, action)

    @api.post("/runs", status_code=201, dependencies=[Depends(local_json)])
    def start(request: StudioTrainingRequest) -> dict:
        return studio.start(request)

    @api.get("/runs/{run_id}")
    def detail(run_id: str, window: ChartWindow = "history",
               recent_steps: Annotated[int, Query(ge=1, le=MAX_CHART_STEP)] = RECENT_STEPS,
               start_step: Annotated[int | None, Query(ge=0, le=MAX_CHART_STEP)] = None,
               end_step: Annotated[int | None, Query(ge=0, le=MAX_CHART_STEP)] = None) -> dict:
        return studio.detail(run_id, window, recent_steps=recent_steps, start_step=start_step, end_step=end_step)

    @api.get("/runs/{run_id}/checkpoint")
    def checkpoint(run_id: str) -> dict:
        return studio.checkpoint(run_id)

    @api.post("/runs/{run_id}/resume", dependencies=[Depends(local_json)])
    def resume(run_id: str, request: ResumeRequest) -> dict:
        return studio.resume(run_id, request)

    @api.post("/runs/{run_id}/solve", dependencies=[Depends(local_json)])
    def solve(run_id: str, request: SolveRequest) -> Result:
        return studio.load(run_id).solve(request.values())

    @api.post("/runs/{run_id}/inspect", dependencies=[Depends(local_json)])
    def inspect(run_id: str, request: InspectRequest) -> dict:
        return inspect_model(studio.load(run_id), request)

    def inspect_model(runtime: Runtime, request: InspectRequest) -> dict:
        try:
            return runtime.inspect(request.values(), request.token_index,
                                   snapshot_loop=request.snapshot_loop, restore=request.restore)
        except InspectionInputError as exc:
            raise HTTPException(422, str(exc)) from exc

    @api.post("/models/{model_id}/solve", dependencies=[Depends(local_json)])
    def solve_saved(model_id: str, request: SolveRequest) -> Result:
        return studio.load_model(model_id).solve(request.values())

    @api.post("/models/{model_id}/inspect", dependencies=[Depends(local_json)])
    def inspect_saved(model_id: str, request: InspectRequest) -> dict:
        return inspect_model(studio.load_model(model_id), request)

    @api.post("/runs/{run_id}/{action}", dependencies=[Depends(local_json)])
    def control(run_id: str, action: ControlAction) -> dict:
        return studio.control(run_id, action)

    @api.get("/autoresearch")
    def autoresearch_status() -> dict:
        return studio.autoresearch_status()

    @api.post("/autoresearch/{action}", dependencies=[Depends(local_json)])
    def autoresearch_control(action: Literal["stop", "clear"]) -> dict:
        return studio.autoresearch_control(action)

    @api.get("/autoloop")
    def autoloop_status() -> dict:
        return studio.autoloop_status()

    @api.post("/autoloop/{loop}/{action}", dependencies=[Depends(local_json)])
    def autoloop_control(loop: AutoloopLoop, action: AutoloopAction) -> dict:
        return studio.autoloop_control(loop, action)

    @api.put("/autoloop/config", dependencies=[Depends(local_json)])
    def autoloop_config_update(payload: AutoloopConfigUpdate) -> dict:
        return studio.autoloop_config_update(payload)

    @api.get("/autoloop/evolve-config")
    def evolve_config() -> dict:
        return studio.evolve_config()

    @api.put("/autoloop/evolve-config", dependencies=[Depends(local_json)])
    def evolve_config_update(payload: EvolveConfigUpdate) -> dict:
        return studio.evolve_config_update(payload)

    app.include_router(api)
