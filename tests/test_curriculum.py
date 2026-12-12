import json
import shutil
from hashlib import file_digest
from random import Random

import pytest
import torch

from neurorsa.curriculum import (CourseConfig, CourseRefusal, CourseTrainer, GatePool, load_stage, run_course,
                                 token_length, widths_for)
from neurorsa.domain import is_prime
from neurorsa.encoding import ONE, encode, token_metadata
from neurorsa.model import ModelConfig, NeuroRSA
from neurorsa.runtime import configure_device

STAGE_BITS = (128, 512)
RELATIONS = 700


def make_relations(bits: int, count: int, seed: int) -> list[tuple[int, int, int]]:
    random = Random(seed)
    half = bits // 2
    primes: list[int] = []
    while len(primes) < count * 2:
        candidate = random.getrandbits(half) | 3
        if is_prime(candidate):
            primes.append(candidate)
    pairs = [(min(a, b), max(a, b), a * b) for a, b in zip(primes[0::2], primes[1::2]) if a != b]
    return pairs[:count]


def write_v3(root, relations_by_bits: dict[int, list]) -> dict:
    profiles = {}
    for bits, relations in relations_by_bits.items():
        name = f"source_{bits}.jsonl"
        path = root / name
        with path.open("w", encoding="utf-8") as stream:
            for a, b, c in relations:
                stream.write(json.dumps({"a": str(a), "b": str(b), "c": str(c)}) + "\n")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        count = len(relations)
        profiles[str(bits)] = {"source_type": "external", "file": name, "sha256": digest,
                               "splits": {"train": count - 2 * (count // 10), "validation": count // 10,
                                          "test": count // 10}}
    manifest = {"schema_version": 3, "split_seed": 42, "minimum_train_unique_relations": 540,
                "profiles": profiles}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def write_gate(root, block: str, bits_to_relations: dict[int, list]) -> dict:
    profiles = {}
    for bits, relations in bits_to_relations.items():
        level = root / f"rsa_{bits}"
        (level / "questions").mkdir(parents=True, exist_ok=True)
        (level / "answer_keys").mkdir(parents=True, exist_ok=True)
        rows, keys = [], []
        for index, (a, b, c) in enumerate(relations[:3], start=1):
            identifier = f"gate-{bits}-{block}-{index}"
            rows.append({"id": identifier, "modulus_bits": bits, "task": "factor",
                         "input": {"a": None, "b": None, "c": str(c)}})
            keys.append({"id": identifier, "label": "RSA",
                         "target": {"a": str(a), "b": str(b), "c": str(c)}, "negative_reason": None})
        question_path = level / "questions" / f"{block}.ndjson"
        answer_path = level / "answer_keys" / f"{block}.ndjson"
        for path, records in ((question_path, rows), (answer_path, keys)):
            path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        with question_path.open("rb") as stream:
            questions_sha = file_digest(stream, "sha256").hexdigest()
        with answer_path.open("rb") as stream:
            answers_sha = file_digest(stream, "sha256").hexdigest()
        profiles[str(bits)] = {block: {"questions": f"rsa_{bits}/questions/{block}.ndjson",
                                       "answers": f"rsa_{bits}/answer_keys/{block}.ndjson", "rows": 3,
                                       "questions_sha256": questions_sha, "answers_sha256": answers_sha}}
    manifest = {"schema_version": 1, "task": "factor", "policy": "cumulative 100 percent",
                "per_block_per_level": 3, "profiles": profiles}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.fixture(scope="module")
def course_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("course_data")
    train_by_bits = {bits: make_relations(bits, RELATIONS, 1000 + bits) for bits in STAGE_BITS}
    gate_by_bits = {bits: make_relations(bits, 8, 7000 + bits) for bits in STAGE_BITS}
    write_v3(root, train_by_bits)
    write_gate(root / "gate", "A", gate_by_bits)
    return {"root": root, "train": train_by_bits, "gate": gate_by_bits}


def config_for(root, **changes) -> CourseConfig:
    values = {"hidden": 8, "heads": 1, "blocks": 1, "loops": 1, "kind": "standard",
              "gate_every": 1, "validation_every": 1000, "report_every": 1000, "eval_relations": 2,
              "stages": STAGE_BITS, "batch_sizes": {bits: 2 for bits in STAGE_BITS},
              "dataset_manifest": root / "manifest.json", "gate_pool": root / "gate"}
    values.update(changes)
    return CourseConfig(**values)


def always_passing_gate(self, bits: int) -> dict:
    return {"stage": bits, "block": self.config.gate_block, "step": self.step, "correct": 3, "required": 3,
            "passed": True, "questions": []}


def failing_final_review(self) -> dict:
    return {"step": self.step, "block": self.config.gate_block,
            "correct": 3 + 2, "required": 6, "passed": False,
            "levels": [{"bits": bits, "correct": 3 if index == 0 else 2, "required": 3,
                        "passed": index == 0} for index, bits in enumerate(self.config.stages)]}


# --- gate pool contract ---------------------------------------------------------------


def test_gate_pool_locks_three_questions_per_capacity(course_data):
    root = course_data["root"]
    moduli = {bits: {relation[2] for relation in course_data["train"][bits]} for bits in STAGE_BITS}
    pool = GatePool.load(root / "gate", "A", STAGE_BITS, moduli)
    assert pool.total == 3 * len(STAGE_BITS)
    assert all(len(pool.for_stage(bits)) == 3 for bits in STAGE_BITS)
    assert len({question.question_id for question in pool.questions}) == pool.total
    lock = pool.lock_record()
    assert lock["per_level_required"] == 3 and lock["total_questions"] == 6
    assert lock["levels"]["128"]["questions_sha256"] and lock["levels"]["512"]["answers_sha256"]
    for question in pool.questions:
        a, b = pool.answers[question.question_id]
        assert a * b == question.modulus and a < b


def test_gate_pool_rejects_tampered_hashes_and_training_overlap(course_data, tmp_path):
    root = course_data["root"]
    tampered = tmp_path / "gate"
    shutil.copytree(root / "gate", tampered)
    (tampered / "rsa_128" / "questions" / "A.ndjson").open("a", encoding="utf-8").write(
        json.dumps({"id": "gate-128-A-9", "modulus_bits": 128, "task": "factor",
                    "input": {"a": None, "b": None, "c": "15"}}) + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        GatePool.load(tampered, "A", STAGE_BITS, {})

    overlapping = tmp_path / "overlap"
    write_gate(overlapping, "A", {bits: course_data["train"][bits][:3] for bits in STAGE_BITS})
    moduli = {bits: {relation[2] for relation in course_data["train"][bits]} for bits in STAGE_BITS}
    with pytest.raises(ValueError, match="overlaps the training split"):
        GatePool.load(overlapping, "A", STAGE_BITS, moduli)


def test_gate_pool_rejects_relations_that_are_not_a_clean_factorisation(course_data, tmp_path):
    forged = tmp_path / "forged"
    forged.mkdir()
    write_gate(forged, "A", {128: [(4, 8, 32), (4, 11, 44), (4, 13, 52)]})
    with pytest.raises(ValueError, match="independent integer check"):
        GatePool.load(forged, "A", (128,), {})


# --- data and model contract ----------------------------------------------------------


def test_stage_sources_use_the_frozen_v3_split_and_hash(course_data, tmp_path):
    root = course_data["root"]
    source = load_stage(root / "manifest.json", 128, 42, 2)
    assert source.bits == 128 and source.widths == (64, 64, 128)
    assert len(source.train.relations) >= 540
    assert source.fingerprint["sha256"] and len(source.validation) == 2 * 10
    assert len(source.moduli) == len(source.train.relations)

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["profiles"]["128"]["sha256"] = "0" * 64
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copy(root / manifest["profiles"]["128"]["file"], tmp_path / "copy")
    with pytest.raises(ValueError, match="SHA-256"):
        load_stage(tmp_path / "copy" / "manifest.json", 128, 42, 2)


def test_one_model_covers_every_capacity_with_one_parameter_set():
    model = NeuroRSA(ModelConfig(hidden=8, heads=1, blocks=1, loops=1, kind="standard", modulus_bits=4096))
    parameters = {id(parameter) for parameter in model.parameters()}
    reference = token_metadata(widths_for(4096))
    for bits in (128, 256, 512, 4096):
        widths = widths_for(bits)
        tokens = torch.tensor([encode((None, None, (1 << bits) - 1), widths)])
        assert tokens.shape == (1, token_length(bits))
        classes, bit_logits = model(tokens, widths=widths)
        assert classes.shape == (1, 2) and bit_logits.shape == (1, token_length(bits), 2)
        assert {id(parameter) for parameter in model.parameters()} == parameters
        metadata = token_metadata(widths)
        assert metadata["field_ids"].count(3) == bits
        assert metadata["position_ids"][-1] == 0 == reference["position_ids"][-1]
    with pytest.raises(ValueError, match="does not fit the model capacity"):
        model.stage_metadata((4096, 4096, 8192), torch.device("cpu"))


def test_bit_position_alignment_is_capacity_independent():
    for bits in (128, 256, 2048, 4096):
        widths = widths_for(bits)
        tokens = encode((None, None, 15), widths)
        metadata = token_metadata(widths)
        assert [metadata["position_ids"][index] for index, token in enumerate(tokens) if token == ONE] == [3, 2, 1, 0]


def test_config_rejects_fixed_length_models_and_unordered_stages(course_data):
    root = course_data["root"]
    with pytest.raises(ValueError, match="variable-length Transformer"):
        config_for(root, kind="mlp")
    with pytest.raises(ValueError, match="increasing subset"):
        config_for(root, stages=(256, 128))
    with pytest.raises(ValueError, match="increasing subset"):
        config_for(root, stages=(16, 128))
    with pytest.raises(ValueError, match="increasing subset"):
        config_for(root, stages=())
    assert config_for(root, replay_ratio=0.25).replay_ratio == 0.25


# --- persistence contract -------------------------------------------------------------


def test_seven_stage_pass_produces_exactly_one_checkpoint(tmp_path, monkeypatch, course_data):
    root = course_data["root"]
    import neurorsa.curriculum as curriculum

    writes, exports = [], []
    real_save, real_export = curriculum.save_checkpoint, curriculum.export_model

    def counting_save(path, payload):
        writes.append(path)
        real_save(path, payload)

    def counting_export(path, model, metadata, benchmark):
        exports.append(path)
        real_export(path, model, metadata, benchmark)

    monkeypatch.setattr(curriculum, "save_checkpoint", counting_save)
    monkeypatch.setattr(curriculum, "export_model", counting_export)
    monkeypatch.setattr(CourseTrainer, "_score", always_passing_gate)

    output = tmp_path / "course"
    report = run_course(config_for(root), configure_device("cpu"), output)
    assert report["status"] == "committed" and report["weights_persisted"] is True
    assert report["stages_completed"] == list(STAGE_BITS)
    assert writes == [output / "checkpoint.pt"] and len(exports) == 1
    assert sorted(path.name for path in output.glob("*.nrsa")) == ["NeuroRSA-Base.nrsa"]
    checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert checkpoint["stages_completed"] == list(STAGE_BITS) and checkpoint["final_review"]["passed"] is True
    assert checkpoint["configuration"]["course"]["stages"] == list(STAGE_BITS)
    plan = json.loads((output / "course_plan.json").read_text(encoding="utf-8"))
    assert plan["steps_limit"] is None
    assert [stage["token_length"] for stage in plan["stages"]] == [token_length(bits) for bits in STAGE_BITS]
    events = [json.loads(line) for line in (output / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    promoted = [event for event in events if event.get("event") == "promoted"]
    assert [event["stage"] for event in promoted] == list(STAGE_BITS)
    assert len({event["identity"]["model_id"] for event in promoted}) == 1
    assert len({event["identity"]["optimizer_id"] for event in promoted}) == 1
    assert [event for event in events if event.get("event") == "committed"]


def test_gate_lock_is_frozen_and_a_committed_round_is_not_reused(tmp_path, monkeypatch, course_data):
    root = course_data["root"]
    monkeypatch.setattr(CourseTrainer, "_score", always_passing_gate)
    output = tmp_path / "course"
    run_course(config_for(root), configure_device("cpu"), output)
    lock = json.loads((output / "gate_lock.json").read_text(encoding="utf-8"))
    assert lock["levels"]["128"]["ids"] == ["gate-128-A-1", "gate-128-A-2", "gate-128-A-3"]
    with pytest.raises(ValueError, match="committed round lives here"):
        run_course(config_for(root), configure_device("cpu"), output)

    retried = tmp_path / "retry"
    shutil.copytree(root / "gate", retried / "gate")
    write_gate(retried / "gate", "A", {bits: course_data["gate"][bits][3:] for bits in STAGE_BITS})
    (retried / "gate_lock.json").write_text((output / "gate_lock.json").read_text(encoding="utf-8"),
                                            encoding="utf-8")
    with pytest.raises(ValueError, match="locked gate list differs"):
        run_course(config_for(root, gate_pool=retried / "gate"), configure_device("cpu"), retried)


def test_final_review_failure_keeps_weights_in_memory(tmp_path, monkeypatch, course_data):
    root = course_data["root"]
    monkeypatch.setattr(CourseTrainer, "_score", always_passing_gate)
    monkeypatch.setattr(CourseTrainer, "_final_review", failing_final_review)
    monkeypatch.setattr(CourseTrainer, "_control_command", lambda self: "stop" if self.step >= 2 else None)
    output = tmp_path / "course"
    report = run_course(config_for(root), configure_device("cpu"), output)
    assert report["status"] == "stopped_without_weights" and report["weights_persisted"] is False
    assert report["final_review"] is not None and report["final_review"]["passed"] is False
    assert not (output / "checkpoint.pt").exists() and list(output.glob("*.nrsa")) == []
    tail = (output / "gate.jsonl").read_text(encoding="utf-8")
    final = [json.loads(line) for line in tail.splitlines() if '"final_review"' in line][-1]
    assert final["passed"] is False and final["correct"] == 5
    assert [level["bits"] for level in final["levels"]] == list(STAGE_BITS)
    assert [level["passed"] for level in final["levels"]] == [True, False]


def test_stop_pause_and_cancel_write_no_weights(tmp_path, monkeypatch, course_data):
    root = course_data["root"]
    for command, status in (("stop", "stopped_without_weights"), ("cancel", "cancelled")):
        output = tmp_path / f"course-{command}"
        output.mkdir()
        (output / "course.control").write_text(command, encoding="utf-8")
        monkeypatch.setattr(CourseTrainer, "_score", always_passing_gate)
        report = run_course(config_for(root), configure_device("cpu"), output)
        assert report["status"] == status and report["weights_persisted"] is False
        assert not (output / "checkpoint.pt").exists() and list(output.glob("*.nrsa")) == []

    output = tmp_path / "course-pause"
    pauses = []
    monkeypatch.setattr(CourseTrainer, "_pause", lambda self: pauses.append(self.step))
    monkeypatch.setattr(CourseTrainer, "_score", always_passing_gate)
    monkeypatch.setattr(CourseTrainer, "_control_command",
                        lambda self: self._pause() if not pauses else "stop")
    report = run_course(config_for(root, gate_every=1000, validation_every=1000),
                        configure_device("cpu"), output)
    assert pauses == [1] and report["status"] == "stopped_without_weights"
    assert report["stages_completed"] == [] and report["optimizer_updates"] == 2
    assert not (output / "checkpoint.pt").exists() and list(output.glob("*.nrsa")) == []


def test_non_finite_loss_reports_failure_without_persisting(tmp_path, monkeypatch, course_data):
    root = course_data["root"]
    monkeypatch.setattr(CourseTrainer, "train_step",
                        lambda self: (_ for _ in ()).throw(RuntimeError("non-finite gradient norm")))
    output = tmp_path / "course"
    report = run_course(config_for(root), configure_device("cpu"), output)
    assert report["status"] == "failed" and "non-finite" in report["failure"]
    assert report["weights_persisted"] is False
    assert not (output / "checkpoint.pt").exists() and list(output.glob("*.nrsa")) == []


def test_commit_gate_refuses_incomplete_stage_reports(tmp_path, course_data):
    root = course_data["root"]
    output = tmp_path / "course"
    trainer = CourseTrainer(config_for(root, stages=(512,)), configure_device("cpu"), output)
    trainer.prepare()
    trainer.step = 5
    review = {"passed": True, "required": 3, "correct": 3,
              "levels": [{"bits": 512, "correct": 3, "required": 3, "passed": True}]}
    assert any("promotions" in failure for failure in trainer.commit_conditions(review))
    trainer.stage_report = [{"bits": 512, "step": 1, "gate": {"correct": 3, "required": 3, "passed": True}}]
    assert trainer.commit_conditions(review) == []
    with pytest.raises(CourseRefusal):
        trainer.final_commit({"passed": False, "required": 3, "correct": 2,
                              "levels": [{"bits": 512, "correct": 2, "required": 3, "passed": False}]})
    assert not (output / "checkpoint.pt").exists() and list(output.glob("*.nrsa")) == []


def test_run_is_visible_in_studio_before_any_weight(tmp_path, monkeypatch, course_data):
    root = course_data["root"]
    seen = {}

    def scoring_gate(self, bits: int) -> dict:
        seen["files"] = sorted(path.name for path in self.output.iterdir())
        return always_passing_gate(self, bits)

    monkeypatch.setattr(CourseTrainer, "_score", scoring_gate)
    monkeypatch.setattr(CourseTrainer, "_control_command", lambda self: "stop" if self.step >= 1 else None)
    output = tmp_path / "course"
    report = run_course(config_for(root), configure_device("cpu"), output)
    assert "studio.json" in seen["files"] and "course_plan.json" in seen["files"]
    studio = json.loads((output / "studio.json").read_text(encoding="utf-8"))
    assert studio["launched_by"] == "cli-course" and studio["steps_limit"] is None
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["run"]["step"] >= 1 and metrics["run"]["weights_persisted"] is False
    assert len(metrics["loss"]) <= 500 and metrics["run"]["finished"] is False
    assert report["status"] == "stopped_without_weights"
    assert not (output / "checkpoint.pt").exists() and list(output.glob("*.nrsa")) == []


def test_duplicate_commit_notifications_publish_once(tmp_path, monkeypatch, course_data):
    root = course_data["root"]
    monkeypatch.setattr(CourseTrainer, "_score", always_passing_gate)
    output = tmp_path / "commit"
    trainer = CourseTrainer(config_for(root), configure_device("cpu"), output)
    trainer.prepare()
    trainer.step = 7
    trainer.stage_report = [{"bits": bits, "step": 1, "gate": {"correct": 3, "required": 3, "passed": True}}
                            for bits in STAGE_BITS]
    review = trainer._final_review()
    first, second = trainer.final_commit(review), trainer.final_commit(review)
    assert first["model_package"] == second["model_package"] == "NeuroRSA-Base.nrsa"
    assert sorted(path.name for path in output.glob("*.nrsa")) == ["NeuroRSA-Base.nrsa"]
    events = [json.loads(line) for line in (output / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event for event in events if event.get("event") == "committed"] == [
        {"event": "committed", "step": 7, "package": "NeuroRSA-Base.nrsa"}]
