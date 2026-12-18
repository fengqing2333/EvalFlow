"""Compatibility of the frozen historical studies with the live registry.

Three regressions pinned here (all CPU-only, no weights, no GPU):

1. The full-matrix entry point must run the frozen v2 contract — three
   families with three stages each on three tasks — and stay unaffected
   by later registrations such as the single-stage Qwen3 models.
2. The GeoBench generator and auditor must share one explicit study
   contract instead of "every registered model".
3. Re-summarizing the archived matrix must accept whole-block reorderings
   (the v2 archive starts with 410m, the sorted registry starts with 2.8b)
   while rejecting damaged run lists and plan drift.

The synthetic world below mirrors the real artifact layout (plans, signed
shards, model probes, report.json) at a reduced scale so that the real
audit_v3.verify and export_v3.payload code paths run end to end. The
openbookqa size stays at the registered 500 because the precision audit
pins that study to the full OpenBookQA set.
"""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_v3
import export_v3
import run_v3
import v2_matrix

from evalflow import jobs as q
from evalflow import results
from evalflow.core import checksum, digest, save
from evalflow.engine import recompute
from evalflow import experiments as exp

# The v2 archive stored its 27 conditions in this order (family blocks:
# 410m, 2.8b, smol; within a block: arc, hella, obqa; stages ascending).
FROZEN_FAMILIES = ("410m", "2.8b", "smol")
FROZEN_TASKS = ("arc_easy", "hellaswag", "openbookqa")
FROZEN_STEPS = {
    "410m": ("step10000", "step50000", "step143000"),
    "2.8b": ("step10000", "step50000", "step143000"),
    "smol": ("step-125000", "step-2500000", "step-5125000"),
}
CATEGORIES = ("地理基础", "空间关系", "GIS 基础", "遥感基础")
# Reduced scale for the synthetic matrix; openbookqa stays at 500.
SMALL = {"arc_easy": 6, "hellaswag": 5, "openbookqa": 500}


def archive_runs():
    """The 27 frozen conditions in the order the v2 archive stored them."""
    return [
        [model, step, task]
        for model in FROZEN_FAMILIES
        for task in FROZEN_TASKS
        for step in FROZEN_STEPS[model]
    ]


# ---------------------------------------------------------------------------
# 1. Full-matrix contract: spec, summarizer and the CLI entry point
# ---------------------------------------------------------------------------


def test_formal_spec_pins_the_frozen_family_order():
    runs = q.spec(None, None, None, None, True)
    assert len(runs) == 27
    assert [runs[i][0] for i in range(0, 27, 9)] == list(FROZEN_FAMILIES)
    assert {r[0] for r in runs}.isdisjoint({"qwen3-1.7b", "qwen3-4b"})
    from evalflow.registry import tasks

    assert sum(tasks[r[2]] for r in runs) == 34794
    for start in range(0, 27, 9):
        block = runs[start : start + 9]
        model = block[0][0]
        assert [r[2] for r in block] == [t for t in FROZEN_TASKS for _ in range(3)]
        assert [r[1] for r in block[:3]] == list(q.models[model])
        assert runs[start : start + 9] == archive_runs()[start : start + 9]


def row(i):
    return dict(
        correct=i,
        norm_correct=i,
        prediction=i,
        norm_prediction=i,
        raw=[[-1], [-2]],
        prompt="q",
        choices=["a", "b"],
    )


def stub_pair(monkeypatch):
    monkeypatch.setattr(
        results,
        "pair",
        lambda j, l, r: ([row(1)] * 40, [row(int(l != 0 or r != 2))] * 40),
    )


def test_summarize_accepts_archive_and_reordered_blocks(monkeypatch):
    """Whole three-stage blocks may change order; positions stay truthful."""
    stub_pair(monkeypatch)
    canonical = q.spec(None, None, None, None, True)
    swapped = canonical[9:18] + canonical[0:9] + canonical[18:]
    permuted = canonical[3:6] + canonical[0:3] + canonical[6:]
    for runs in (archive_runs(), canonical, swapped, permuted):
        reports = results.summarize(dict(runs=runs, mode="formal"))
        assert len(reports) == 27
        assert sum("holm" in d for d in reports) == 9
        assert sum(d["label"] == "探索对照" for d in reports) == 18
        for k in range(0, 27, 3):
            main = reports[k]
            assert (main["l"], main["r"]) == (k, k + 2)
            assert (main["model"], main["task"]) == (runs[k][0], runs[k][2])


@pytest.mark.parametrize(
    "case",
    [
        "short",
        "missing-block",
        "duplicated-block",
        "interleaved",
        "reversed-stages",
        "wrong-task",
        "foreign-model",
        "malformed-run",
    ],
)
def test_summarize_rejects_damaged_matrices(case, monkeypatch):
    runs = [list(run) for run in archive_runs()]
    if case == "short":
        runs = runs[:-1]
    elif case == "missing-block":
        runs = runs[:12] + runs[15:]
    elif case == "duplicated-block":
        runs[12:15] = [list(r) for r in runs[0:3]]
    elif case == "interleaved":
        runs[2], runs[3] = runs[3], runs[2]
    elif case == "reversed-stages":
        runs[0:3] = [runs[2], runs[1], runs[0]]
    elif case == "wrong-task":
        runs[4][2] = "openbookqa"
    elif case == "foreign-model":
        runs[0:3] = [["qwen3-1.7b", "step0", "arc_easy"] for _ in range(3)]
    else:
        runs[0] = runs[0][:2]
    monkeypatch.setattr(
        results,
        "pair",
        lambda *a: pytest.fail("validation must fail before any pairing"),
    )
    with pytest.raises(ValueError):
        results.summarize(dict(runs=runs, mode="formal"))


def stub_v2_matrix(monkeypatch, tmp_path, fail=None):
    """Real registry and spec; fake resources, queue and waiting."""
    calls = {"freeze": [], "submit": []}

    def dataset(task, pilot):
        rows = [
            dict(id=f"{task}-{pilot}-{i}", content=f"{task}-{pilot}-{i}")
            for i in range(3)
        ]
        return None, rows

    def freeze(model, step, task, pilot, indices=None):
        if fail == (model, step, task):
            raise ValueError("Bad weights")
        calls["freeze"].append((model, step, task))
        return dict(manifest=digest([model, step, task]), protocol=dict(shard=50)), None

    def submit(key, runs, mode="pilot", parent=None, indices=None, config=None):
        calls["submit"].append((key, runs, mode))
        return dict(id=digest(["job", key])[:32], status="queued")

    monkeypatch.setattr(v2_matrix, "dataset", dataset)
    monkeypatch.setattr(v2_matrix, "freeze", freeze)
    monkeypatch.setattr(v2_matrix, "submit", submit)
    monkeypatch.setattr(v2_matrix, "wait", lambda j: j)
    monkeypatch.setattr(v2_matrix, "out", tmp_path)
    return calls


def test_v2_matrix_main_flow_runs_only_the_frozen_contract(monkeypatch, tmp_path):
    calls = stub_v2_matrix(monkeypatch, tmp_path)
    v2_matrix.main()

    # Precheck froze the first stage of every contract family on every task.
    assert calls["freeze"] == [
        (model, list(q.models[model])[0], task)
        for task in FROZEN_TASKS
        for model in FROZEN_FAMILIES
    ]
    pilots = [c for c in calls["submit"] if c[2] == "pilot"]
    formal = [c for c in calls["submit"] if c[2] == "formal"]
    assert len(pilots) == 12 and len(formal) == 1
    assert pilots[0][1] == [
        ["410m", "step10000", "arc_easy"],
        ["410m", "step143000", "arc_easy"],
    ]
    assert pilots[3][1] == [
        ["410m", "step10000", "arc_easy"],
        ["410m", "step50000", "arc_easy"],
    ]
    # No registration outside the contract reached any submission.
    assert all(r[0] in FROZEN_FAMILIES for c in calls["submit"] for r in c[1])

    runs = formal[0][1]
    assert runs == archive_runs()
    from evalflow.registry import tasks

    assert sum(tasks[r[2]] for r in runs) == 34794

    # The protocol record pins the contract families, not the whole registry.
    (path,) = list(tmp_path.glob("*.json"))
    protocol = json.loads(path.read_bytes())
    assert set(protocol["models"]) == set(FROZEN_FAMILIES)
    assert protocol["models"]["410m"] == dict(q.models["410m"])
    assert len(protocol["inputs"]) == 9
    assert all(entry[0] in FROZEN_FAMILIES for entry in protocol["inputs"])
    assert formal[0][0] == digest(protocol)
    assert pilots[0][0] == digest(protocol) + "410marc_easy"

    # The formal plan sums to 9 primary and 18 exploratory comparisons.
    stub_pair(monkeypatch)
    reports = results.summarize(dict(runs=runs, mode="formal"))
    assert sum("holm" in d for d in reports) == 9
    assert sum(d["label"] == "探索对照" for d in reports) == 18


def test_v2_matrix_fails_before_submitting_a_missing_condition(
    monkeypatch, tmp_path
):
    calls = stub_v2_matrix(
        monkeypatch, tmp_path, fail=("2.8b", "step10000", "hellaswag")
    )
    with pytest.raises(ValueError, match="Bad weights"):
        v2_matrix.main()
    assert calls["submit"] == []
    assert not list(tmp_path.glob("*.json"))


def test_v2_matrix_rejects_registry_drift_before_any_work(monkeypatch, tmp_path):
    from evalflow import contracts

    calls = stub_v2_matrix(monkeypatch, tmp_path)
    monkeypatch.setattr(
        contracts, "models", {m: s for m, s in contracts.models.items() if m != "smol"}
    )
    with pytest.raises(ValueError, match="smol"):
        v2_matrix.main()
    assert calls["freeze"] == [] and calls["submit"] == []
    assert not list(tmp_path.glob("*.json"))


def test_contract_ignores_unrelated_registrations(monkeypatch):
    from evalflow import contracts

    before = contracts.matrix_runs()
    extended = dict(contracts.models)
    extended["final-only"] = {"step0": "f" * 40}
    extended["other-three-stage"] = {f"step{i}0000": "e" * 40 for i in range(3)}
    monkeypatch.setattr(contracts, "models", extended)
    assert contracts.matrix_runs() == before == archive_runs()
    assert contracts.matrix_total() == 34794


@pytest.mark.parametrize(
    "drift",
    ["missing-family", "renamed-stage", "reordered-stages", "extra-stage", "missing-task"],
)
def test_contract_rejects_registry_drift(drift, monkeypatch):
    from evalflow import contracts

    models = {m: dict(stages) for m, stages in contracts.models.items()}
    tasks = dict(contracts.tasks)
    if drift == "missing-family":
        del models["smol"]
    elif drift == "renamed-stage":
        models["410m"]["step99000"] = models["410m"].pop("step50000")
    elif drift == "reordered-stages":
        models["2.8b"] = dict(reversed(list(models["2.8b"].items())))
    elif drift == "extra-stage":
        models["smol"]["step9999000"] = "a" * 40
    else:
        del tasks["openbookqa"]
    monkeypatch.setattr(contracts, "models", models)
    monkeypatch.setattr(contracts, "tasks", tasks)
    with pytest.raises(ValueError):
        contracts.validate()


# ---------------------------------------------------------------------------
# 2. GeoBench: generation and audit share one explicit study contract
# ---------------------------------------------------------------------------


def geo_text(count):
    return "\n".join(
        json.dumps(
            dict(
                id=f"geo-{i:02d}",
                question=f"Which direction does map frame {i} point to?",
                category=CATEGORIES[i % 4],
                explanation="Synthetic explanation.",
                source="synthetic",
                license="original",
                review_status="approved",
                options=["North", "South", "East", "West"],
                answer=i % 4,
            ),
            ensure_ascii=False,
        )
        for i in range(count)
    )


def test_geo_generation_covers_only_contract_families(monkeypatch, tmp_path):
    monkeypatch.setattr(q, "out", tmp_path)
    plans = []

    def fake_run(plan, mode="experiment", parent=None):
        plans.append(plan)
        return {"id": digest(["run", len(plans)])[:32]}

    monkeypatch.setattr(run_v3, "run", fake_run)
    path = tmp_path / "geobench.jsonl"
    path.write_text(geo_text(24), encoding="utf8")
    run_v3.geo(str(path))

    assert len(plans) == 4  # one 410m pilot plus the three formal families
    pilot, first, *rest = plans
    assert pilot["runs"] == [
        ["410m", step, pilot["runs"][0][2]] for step in q.models["410m"]
    ]
    assert pilot["total"] == 8 * 3
    assert [p["runs"][0][0] for p in (first, *rest)] == list(FROZEN_FAMILIES)
    for plan in (first, *rest):
        model = plan["runs"][0][0]
        assert plan["runs"] == [
            [model, step, plan["runs"][0][2]] for step in q.models[model]
        ]
        assert plan["total"] == 24 * 3
        assert plan["config"]["size"] == 24 and plan["config"]["shard"] == 8
    # The pilot set is the head of the formal set; versions differ by size.
    pilot_rows = exp.dataset(pilot["runs"][0][2])["rows"]
    formal_rows = exp.dataset(first["runs"][0][2])["rows"]
    assert pilot_rows == formal_rows[:8]
    assert len({p["runs"][0][2] for p in plans}) == 2
    assert len(json.loads((tmp_path / "geo-pilot.json").read_bytes())) == 1
    assert len(json.loads((tmp_path / "geo.json").read_bytes())) == 3


# ---------------------------------------------------------------------------
# 3. Synthetic historical world: real verify and real (non-fixture) payload
# ---------------------------------------------------------------------------


def make_samples(tag, count, categories=False):
    samples = []
    for i in range(count):
        prompt = f"Synthetic question {i} about {tag}?"
        choices = ["A", "BB", "CCCC"]
        sample = dict(
            id=f"{tag}-{i:04d}",
            index=i,
            prompt=prompt,
            choices=choices,
            gold=i % 3,
            content=digest([prompt, choices, tag]),
        )
        if categories:
            sample["category"] = CATEGORIES[i % len(CATEGORIES)]
        samples.append(sample)
    return samples


def make_row(sample, step, dtype):
    seed = int(hashlib.sha256(f"{sample['id']}:{step}:{dtype}".encode()).hexdigest()[:10], 16)
    scores = [float(-((seed >> (4 * j)) % 89 + 1) - 10 * j) for j in range(len(sample["choices"]))]
    row = dict(sample)
    row.update(recompute(scores, sample["choices"], sample["gold"]))
    row["acc"] = row["correct"]
    row["acc_norm"] = row["norm_correct"]
    row["raw"] = [[score] for score in scores]
    return row


def make_plan(model, step, task, samples, dtype="float16", shard=50):
    return dict(
        version=2,
        model=model,
        step=step,
        task=task,
        pilot=False,
        revision=digest([model, step])[:40],
        weights={"model.safetensors": digest([model, step, "weights"])[:64]},
        files={"config.json": digest([model, step, "config"])[:64]},
        template="T",
        samples=samples,
        manifest=digest(samples),
        protocol=dict(
            batch=1,
            shard=shard,
            dtype=dtype,
            shots=0,
            ties="first",
            lock="0" * 64,
            engine="1" * 64,
            core="2" * 64,
            infer="3" * 64,
        ),
    )


def write_run(folder, plan):
    save(folder / "plan.json", plan)
    size = plan["protocol"]["shard"]
    rows = [make_row(sample, plan["step"], plan["protocol"]["dtype"]) for sample in plan["samples"]]
    for i in range(0, len(rows), size):
        path = folder / f"{i}.json"
        save(path, rows[i : i + size])
        save(folder / f"{i}.ok", [digest(plan), checksum(path)])
    save(
        folder / "model.json",
        dict(
            tokenizer="tok-" + plan["model"],
            device="cpu",
            tensor=digest([plan["model"], plan["step"], "tensor"]),
            plan=digest(plan),
            seconds=1.0,
            peak=10,
            load=0.0,
        ),
    )


def add_job(job_id, runs, mode, total, indices=None, parent=None):
    job = dict(
        id=job_id,
        request="request-" + job_id,
        status="complete",
        created=0.0,
        attempt=1,
        history=[],
        done=total,
        total=total,
        runs=runs,
        mode=mode,
        indices=indices,
        parent=parent,
    )
    with q.db() as c:
        q.put(c, job)
    return job


@pytest.fixture
def world(tmp_path, monkeypatch):
    from evalflow import contracts

    monkeypatch.setattr(q, "root", tmp_path / "runs")
    monkeypatch.setattr(q, "out", tmp_path / "artifacts")
    monkeypatch.setattr(q, "gpu", tmp_path / "runs/gpu.lock")
    monkeypatch.setattr(contracts, "tasks", dict(SMALL))
    q.root.mkdir(parents=True)
    q.out.mkdir(parents=True)

    def finish(job_id, runs, mode, total, indices=None, parent=None):
        job = add_job(job_id, runs, mode, total, indices, parent)
        save(q.root / job_id / "report.json", results.summarize(job))
        return job

    # Historical matrix, archive order, reduced task sizes.
    runs = archive_runs()
    matrix_id = digest(["matrix"])[:32]
    for k, (model, step, task) in enumerate(runs):
        samples = make_samples(task, SMALL[task])
        write_run(q.root / matrix_id / str(k), make_plan(model, step, task, samples))
    finish(matrix_id, runs, "formal", contracts.matrix_total())

    # Precision pair on the full 410m OpenBookQA set.
    steps = list(q.models["410m"])
    pruns = [["410m", step, "openbookqa"] for step in steps]
    samples = make_samples("openbookqa", SMALL["openbookqa"])
    base_id, variant_id = digest(["precision-base"])[:32], digest(["precision-variant"])[:32]
    for k, (_, step, task) in enumerate(pruns):
        write_run(q.root / base_id / str(k), make_plan("410m", step, task, samples))
        write_run(
            q.root / variant_id / str(k),
            make_plan("410m", step, task, samples, dtype="float32"),
        )
    indices = list(range(len(samples)))
    finish(base_id, pruns, "experiment", len(pruns) * len(samples), indices)
    finish(variant_id, pruns, "precision", len(pruns) * len(samples), indices, base_id)

    # GeoBench: 8-item 410m pilot plus three families of 24 items on one set.
    text = geo_text(24)
    lines = text.splitlines()
    pilot_text = "\n".join(lines[:8])
    pilot_result = exp.validate(pilot_text)
    pilot_ds = exp.freeze_dataset("GeoBench • 8", pilot_text, pilot_result["version"])
    formal_result = exp.validate(text)
    formal_ds = exp.freeze_dataset("GeoBench • 24", text, formal_result["version"])
    geo_ids = []
    for model in FROZEN_FAMILIES:
        gruns = [[model, step, formal_ds["version"]] for step in contracts.stages(model)]
        gid = digest(["geo", model])[:32]
        gsamples = make_samples("geo", 24, categories=True)
        for k, (_, step, _) in enumerate(gruns):
            write_run(
                q.root / gid / str(k),
                make_plan(model, step, formal_ds["version"], gsamples, shard=8),
            )
        finish(gid, gruns, "experiment", 24 * 3, list(range(24)))
        geo_ids.append(gid)
    pilot_id = digest(["geo-pilot"])[:32]
    pruns = [["410m", step, pilot_ds["version"]] for step in contracts.stages("410m")]
    psamples = make_samples("geo", 8, categories=True)
    for k, (_, step, _) in enumerate(pruns):
        write_run(
            q.root / pilot_id / str(k),
            make_plan("410m", step, pilot_ds["version"], psamples, shard=8),
        )
    finish(pilot_id, pruns, "experiment", 8 * 3, list(range(8)))

    save(q.out / "precision.json", [base_id, variant_id])
    save(q.out / "geo.json", geo_ids)
    save(q.out / "geo-pilot.json", [pilot_id])
    return SimpleNamespace(
        root=q.root,
        out=q.out,
        matrix=matrix_id,
        geo=geo_ids,
        pilot=pilot_id,
        base=base_id,
        variant=variant_id,
        formal_version=formal_ds["version"],
        pilot_version=pilot_ds["version"],
    )


def rewrite_geo(world, ids):
    save(world.out / "geo.json", ids)


def test_synthetic_history_passes_real_verify(world, capsys):
    audit_v3.verify(world.matrix)
    assert "verified" in capsys.readouterr().out
    historical = json.loads((world.out / "historical.json").read_bytes())
    assert len(historical) == 9


def test_synthetic_history_passes_real_payload(world):
    data = export_v3.payload(world.matrix)
    assert len(data["report"]) == 27
    assert len(data["research"]) == 9 + 3
    assert sum("GeoBench" in entry["title"] for entry in data["research"]) == 3
    assert [row["step"] for row in data["precision"]] == list(q.models["410m"])
    assert data["demo"]


def test_summarize_rejects_plan_summary_drift(world):
    """Consistent receipts, but the stored plan describes another stage."""
    folder = world.root / world.matrix / "1"
    plan = json.loads((folder / "plan.json").read_bytes())
    plan["step"] = "step143000"
    save(folder / "plan.json", plan)
    for i in range(0, len(plan["samples"]), plan["protocol"]["shard"]):
        path = folder / f"{i}.json"
        save(folder / f"{i}.ok", [digest(plan), checksum(path)])
    state = json.loads((folder / "model.json").read_bytes())
    state["plan"] = digest(plan)
    save(folder / "model.json", state)
    with pytest.raises(ValueError, match="Run identity"):
        results.summarize(q.lookup(world.matrix))


def test_verify_rejects_duplicate_matrix_block_at_same_total(world):
    """Replace the 2.8B ARC block with an internally valid 410M ARC block."""
    from shutil import copytree

    job = q.lookup(world.matrix)
    folder = world.root / world.matrix
    report = json.loads((folder / "report.json").read_bytes())
    for i in range(3):
        job["runs"][i + 9] = job["runs"][i]
        copytree(folder / str(i), folder / str(i + 9), dirs_exist_ok=True)
        report[i + 9] = dict(report[i], l=report[i]["l"] + 9, r=report[i]["r"] + 9)
    save(folder / "report.json", report)
    with q.db() as conn:
        q.put(conn, job)

    with pytest.raises(ValueError, match="duplicated"):
        audit_v3.verify(world.matrix)
    assert not (world.out / "historical.json").exists()


def test_verify_rejects_duplicate_geo_family(world):
    rewrite_geo(world, [world.geo[0], world.geo[0], world.geo[2]])
    with pytest.raises(ValueError, match="Duplicate"):
        audit_v3.verify(world.matrix)


def test_verify_rejects_missing_geo_family(world):
    rewrite_geo(world, world.geo[:2])
    with pytest.raises(ValueError, match="coverage"):
        audit_v3.verify(world.matrix)


def test_verify_rejects_foreign_geo_model(world):
    foreign = digest(["foreign-geo"])[:32]
    add_job(foreign, [["qwen3-1.7b", "step0", world.formal_version]], "experiment", 24)
    rewrite_geo(world, [foreign, world.geo[1], world.geo[2]])
    with pytest.raises(ValueError, match="not part of the GeoBench study"):
        audit_v3.verify(world.matrix)


def test_verify_rejects_reversed_geo_stages(world):
    bad = digest(["reversed-geo"])[:32]
    model = "2.8b"
    runs = [[model, step, world.formal_version] for step in reversed(list(q.models[model]))]
    add_job(bad, runs, "experiment", 72)
    rewrite_geo(world, [world.geo[0], bad, world.geo[2]])
    with pytest.raises(ValueError, match="stage order"):
        audit_v3.verify(world.matrix)


def test_verify_rejects_mixed_geo_item_sets(world):
    bad = digest(["mixed-geo"])[:32]
    model = "2.8b"
    runs = [[model, step, world.pilot_version] for step in q.models[model]]
    add_job(bad, runs, "experiment", 72)
    rewrite_geo(world, [world.geo[0], bad, world.geo[2]])
    with pytest.raises(ValueError, match="Dataset version"):
        audit_v3.verify(world.matrix)


def test_verify_rejects_wrong_geo_pilot_model(world):
    bad = digest(["bad-pilot"])[:32]
    add_job(bad, [["qwen3-1.7b", "step0", world.pilot_version]], "experiment", 8)
    save(world.out / "geo-pilot.json", [bad])
    with pytest.raises(ValueError, match="not part of the GeoBench study"):
        audit_v3.verify(world.matrix)