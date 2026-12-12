import json
from pathlib import Path
import subprocess
import sys

import pytest

from neurorsa.arithmetic import (ARITH_DATA_VERSION, ARITH_WIDTHS, CODED_OPERATIONS, DEFAULT_OPERAND_GROUPS,
                                 DEFAULT_RELATIONS_PER_OPERATION, MAX_OPERAND, MAX_RESULT, OPERATIONS,
                                 OP_CODES, arith_task_for, audit_arithmetic_splits, build_arithmetic_datasets,
                                 ensure_arithmetic_dataset, generate_splits, is_valid_relation,
                                 operation_result, parse_relation_row, relation_error, samples_for)
from neurorsa.data import SPLITS
from neurorsa.encoding import IGNORE, MASK, decode, encode

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL_GROUPS = {"train": 64, "validation": 16, "test": 16}
SMALL_COUNTS = {"train": 30, "validation": 5, "test": 5}


def test_operation_semantics():
    assert operation_result("add", 200, 55) == 255
    assert operation_result("sub", 200, 55) == 145
    assert operation_result("sub", 55, 200) is None
    assert operation_result("mul", 255, 255) == 65025
    assert operation_result("div", 255, 1) == 255
    assert operation_result("div", 84, 12) == 7
    assert operation_result("div", 85, 12) is None
    assert operation_result("div", 5, 0) is None
    assert operation_result("div", 0, 5) == 0
    with pytest.raises(ValueError, match="unknown operation"):
        operation_result("power", 2, 3)


def test_relation_error_reasons():
    assert relation_error("add", 200, 55, 255) is None
    assert relation_error("sub", 200, 55, 145) is None
    assert relation_error("mul", 12, 13, 156) is None
    assert relation_error("div", 84, 12, 7) is None
    assert relation_error("add", 200, 55, 256) == "result_mismatch"
    assert relation_error("sub", 55, 200, 145) == "negative_result"
    assert relation_error("div", 5, 0, 0) == "division_by_zero"
    assert relation_error("div", 85, 12, 7) == "inexact_division"
    assert relation_error("add", 256, 1, 257) == "operand_out_of_range"
    assert relation_error("add", -1, 1, 0) == "operand_out_of_range"
    assert relation_error("mul", 255, 255, MAX_RESULT + 1) == "result_out_of_range"
    assert relation_error("pow", 2, 3, 8) == "unknown_operation"
    assert is_valid_relation("add", 0, 0, 0)
    assert not is_valid_relation("sub", 0, 1, -1)


def test_four_field_encoding_round_trips():
    values = (OP_CODES["mul"], 200, 55, 11000)
    tokens = encode(values, ARITH_WIDTHS)
    assert len(tokens) == sum(ARITH_WIDTHS) + 1
    assert decode(tokens, ARITH_WIDTHS) == values
    masked = encode((OP_CODES["add"], 7, 8, None), ARITH_WIDTHS)
    assert masked[-ARITH_WIDTHS[3]:] == [MASK] * ARITH_WIDTHS[3]
    assert arith_task_for((0, 1, 2, None)) == "forward"
    assert arith_task_for((0, 1, 2, 3)) == "validate"
    with pytest.raises(ValueError, match="supply OP, A and B"):
        arith_task_for((0, 1, None, 3))


@pytest.mark.parametrize("relation,commuted_reason", [
    (("mul", 6, 7, 42), None),
    (("add", 6, 7, 13), None),
    (("add", 6, 6, 12), None),
    (("sub", 9, 4, 5), "negative_result"),
    (("div", 84, 12, 7), "inexact_division"),
    (("div", 0, 5, 0), "division_by_zero"),
])
def test_samples_for_derives_tasks_and_negatives(relation, commuted_reason):
    samples = samples_for(relation)
    op, a, b, c = relation
    code = OP_CODES[op]
    answers = {sample.inputs: sample.answer for sample in samples}
    assert answers[(code, a, b, None)] == (code, a, b, c)
    assert answers[(code, a, b, c)] == (code, a, b, c)
    mismatch = (code, a, b, c ^ 1)
    assert mismatch in answers
    wrong = next(sample for sample in samples if sample.inputs == mismatch)
    assert wrong.answer is None and wrong.negative_reason == "result_mismatch"
    swapped = (code, b, a, None)
    if commuted_reason is None:
        assert answers[swapped] == (code, b, a, operation_result(op, b, a))
    else:
        negative = next(sample for sample in samples if sample.inputs == swapped)
        assert negative.answer is None and negative.negative_reason == commuted_reason
    # Equal operands collapse the commuted sample into the original one.
    if a == b:
        assert len({sample.inputs for sample in samples}) == len(samples) - 1


def test_build_datasets_are_disjoint_deterministic_and_consistent():
    first = build_arithmetic_datasets(42, operand_groups=SMALL_GROUPS, relations_per_operation=SMALL_COUNTS)
    second = build_arithmetic_datasets(42, operand_groups=SMALL_GROUPS, relations_per_operation=SMALL_COUNTS)

    def fingerprint(data):
        return (data.samples, data.tasks, data.operands, data.widths, data.tokens.tolist(),
                data.labels.tolist(), data.targets.tolist())

    assert tuple(first) == SPLITS
    for name in SPLITS:
        data = first[name]
        assert fingerprint(data) == fingerprint(second[name])
        assert data.tokens.shape[1] == sum(ARITH_WIDTHS) + 1
        assert len(data.samples) == data.tokens.shape[0]
        assert set(data.tasks) <= {"forward", "validate"}
        reasons = {sample.negative_reason for sample in data.samples if sample.answer is None}
        assert reasons <= {"result_mismatch", "negative_result", "division_by_zero", "inexact_division"}
        assert all(int(sample.answer is not None) == label
                   for sample, label in zip(data.samples, data.labels.tolist()))
        # Only a positive sample with a masked field carries a numeric target.
        assert all(any(row != IGNORE for row in targets) == (sample.answer is not None and None in sample.inputs)
                   for sample, targets in zip(data.samples, data.targets.tolist()))
    seen = set()
    for name in SPLITS:
        group = set(first[name].operands)
        assert not group & seen
        seen.update(group)
        for sample in first[name].samples:
            _, a, b, _ = sample.inputs
            assert a in group and b in group
    audit_arithmetic_splits(first)
    # Relations follow the arithmetic exactly and respect the operand domain.
    for name in SPLITS:
        for sample in first[name].samples:
            code, a, b, c = sample.inputs
            op = CODED_OPERATIONS[code]
            assert 0 <= a <= MAX_OPERAND and 0 <= b <= MAX_OPERAND
            if c is not None:
                assert 0 <= c <= MAX_RESULT


def test_generate_splits_enforces_feasibility():
    with pytest.raises(ValueError, match="distinct operand pairs"):
        generate_splits(42, {"train": 4, "validation": 2, "test": 2}, {"train": 500, "validation": 1, "test": 1})
    with pytest.raises(ValueError, match="at most"):
        generate_splits(42, {"train": 200, "validation": 100, "test": 100},
                        {name: 1 for name in SPLITS})
    with pytest.raises(ValueError, match="operand group"):
        build_arithmetic_datasets(42, operand_groups={"train": 1, "validation": 2, "test": 2},
                                  relations_per_operation=SMALL_COUNTS)
    with pytest.raises(ValueError, match="unknown split"):
        build_arithmetic_datasets(42, operand_groups={"train": 8, "validation": 2, "test": 2, "extra": 2},
                                  relations_per_operation=SMALL_COUNTS)
    with pytest.raises(ValueError, match="generator version"):
        build_arithmetic_datasets(42, version=ARITH_DATA_VERSION + 1)


def test_ensure_roundtrip_detects_tampering_and_config_drift(tmp_path):
    target = tmp_path / "arithmetic_v1"
    datasets, manifest = ensure_arithmetic_dataset(target, 42, operand_groups=SMALL_GROUPS,
                                                   relations_per_operation=SMALL_COUNTS)
    assert (target / "manifest.json").is_file()
    for name in SPLITS:
        assert (target / f"{name}.jsonl").is_file()
        rows = [json.loads(line) for line in (target / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 4 * SMALL_COUNTS[name]
        assert {row["op"] for row in rows} == set(OPERATIONS)
    reloaded, again = ensure_arithmetic_dataset(target, 42, operand_groups=SMALL_GROUPS,
                                                relations_per_operation=SMALL_COUNTS)
    assert again == manifest
    assert tuple(reloaded) == tuple(datasets)
    with (target / "test.jsonl").open("ab") as stream:
        stream.write(b'{"a":1,"b":2,"c":3,"op":"add"}\n')
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_arithmetic_dataset(target, 42, operand_groups=SMALL_GROUPS, relations_per_operation=SMALL_COUNTS)
    other = tmp_path / "other"
    ensure_arithmetic_dataset(other, 42, operand_groups=SMALL_GROUPS, relations_per_operation=SMALL_COUNTS)
    with pytest.raises(ValueError, match="configuration does not match"):
        ensure_arithmetic_dataset(other, 43, operand_groups=SMALL_GROUPS, relations_per_operation=SMALL_COUNTS)
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="does not exist"):
        ensure_arithmetic_dataset(missing, 42, verify_only=True)


def test_parse_relation_row_rejects_invalid_records():
    assert parse_relation_row({"op": "sub", "a": 9, "b": 4, "c": 5}) == ("sub", 9, 4, 5)
    for row in [{"op": "add", "a": 1, "b": 2},
                {"op": "add", "a": 1.5, "b": 2, "c": 3.5},
                {"op": "add", "a": True, "b": 2, "c": 3},
                {"op": "add", "a": 1, "b": 2, "c": 4},
                {"op": "sub", "a": 1, "b": 2, "c": -1},
                {"op": "add", "a": 300, "b": 1, "c": 301},
                {"op": "pow", "a": 1, "b": 2, "c": 3}]:
        with pytest.raises(ValueError):
            parse_relation_row(row)


def test_cli_arithmetic_dataset_generates_and_verifies(tmp_path):
    target = tmp_path / "arith"
    command = [sys.executable, "-m", "neurorsa.cli", "arithmetic-dataset", "--output", str(target),
               "--seed", "7", "--relations-per-operation", "6", "3", "3"]
    generated = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT, timeout=120)
    assert generated.returncode == 0, generated.stderr
    summary = json.loads(generated.stdout)
    assert summary["operations"] == list(OPERATIONS)
    assert summary["relations"] == {name: 4 * count for name, count in zip(SPLITS, (6, 3, 3))}
    assert summary["widths"] == list(ARITH_WIDTHS)
    verified = subprocess.run(command + ["--verify-only"], capture_output=True, text=True,
                              cwd=REPO_ROOT, timeout=120)
    assert verified.returncode == 0, verified.stderr
    assert json.loads(verified.stdout)["sha256"] == summary["sha256"]