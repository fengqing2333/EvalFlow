"""Frozen conditions of the two historical studies.

The v2 full matrix and the v3 GeoBench study are versioned historical
research. Their families, stages, tasks and item-set sizes are declared
once here and shared by every entry point: the CLI acceptance run
(scripts/v2_matrix.py), the API formal plan (jobs.spec), the re-summarizer
(results.summarize), the generators and auditors (scripts/run_v3.py,
scripts/audit_v3.py, scripts/export_v3.py).

The registry stays extensible: registering additional models — the
single-stage Qwen3 releases included — never changes these contracts.
A contract family whose registration drifts (removed, renamed, reordered
or extended) is an error raised here, not a silent rewrite of history.
"""

from collections import Counter

from .core import check
from .registry import models, tasks

# v2 full matrix, frozen at v2.0.0 (task c1fc112cc4fb4f7ba84f02addec86085).
# Declaration order is the canonical report order and matches the archived
# run list: 410m block first, then 2.8b, then smol; within a family the
# tasks follow MATRIX_TASKS and the stages the declared training order.
MATRIX_STAGES = {
    "410m": ("step10000", "step50000", "step143000"),
    "2.8b": ("step10000", "step50000", "step143000"),
    "smol": ("step-125000", "step-2500000", "step-5125000"),
}
MATRIX_TASKS = ("arc_easy", "hellaswag", "openbookqa")

# GeoBench study, frozen at v3.0.0: the same three families and stages on
# one private item set of 24 questions (four categories of six), shard
# size eight. The 8-item pilot ran on 410m only and is never counted into
# the 216 formal predictions.
GEO_MODELS = tuple(MATRIX_STAGES)
GEO_PILOT = "410m"
GEO_PILOT_SIZE = 8
GEO_FORMAL_SIZE = 24
GEO_SHARD = 8
GEO_CATEGORY_NAMES = ("地理基础", "空间关系", "GIS 基础", "遥感基础")
GEO_PER_CATEGORY = 6


def stages(model):
    """Declared training order of one contract family."""
    check(
        model in MATRIX_STAGES,
        f"Family {model} is not part of the frozen studies",
    )
    return MATRIX_STAGES[model]


def validate():
    """The registry still declares every contract condition unchanged."""
    for model, frozen in MATRIX_STAGES.items():
        check(model in models, f"contract model {model} is not registered")
        check(
            tuple(models[model]) == frozen,
            f"{model}: registered stages drifted from the frozen contract",
        )
    for task in MATRIX_TASKS:
        check(task in tasks, f"contract task {task} is not registered")


def matrix_runs():
    """The 27 canonical (model, stage, task) conditions, in report order."""
    validate()
    return [
        [model, stage, task]
        for model in MATRIX_STAGES
        for task in MATRIX_TASKS
        for stage in MATRIX_STAGES[model]
    ]


def matrix_total():
    """Predictions of the full matrix under the registered task sizes."""
    return sum(tasks[task] for _, _, task in matrix_runs())


def check_matrix_runs(runs):
    """Validate a formal job's run list against the frozen contract.

    Whole three-stage blocks may appear in any order — the archived list
    and the canonical spec agree on conditions, not necessarily on the
    order of family blocks — but every block must be one family on one
    task with its stages in declared training order, and the nine blocks
    must cover each family/task pair exactly once. Stored positions are
    never rewritten: comparison directions, primary attribution, the Holm
    scope and the report order all follow the job's own run list.
    """
    check(isinstance(runs, list) and runs and len(runs) % 3 == 0, "Incomplete matrix")
    check(all(len(run) == 3 for run in runs), "Malformed run")
    expected = Counter(
        (model, task) for model in MATRIX_STAGES for task in MATRIX_TASKS
    )
    seen = Counter()
    for start in range(0, len(runs), 3):
        block = runs[start : start + 3]
        model, task = block[0][0], block[0][2]
        check(
            model in MATRIX_STAGES,
            f"Family {model} is not part of the frozen matrix",
        )
        check(
            all(run[0] == model and run[2] == task for run in block),
            "Mixed family or task inside a block",
        )
        check(
            [run[1] for run in block] == list(MATRIX_STAGES[model]),
            f"Wrong stage order for {model}",
        )
        seen[(model, task)] += 1
    check(seen == expected, "Missing or duplicated family blocks")


def check_geo_job(job):
    """A GeoBench job is one contract family on the shared item set.

    Returns (model, dataset_version). Rejects foreign families, wrong
    stage order, mixed item sets inside one job and malformed entries;
    the caller compares versions and family coverage across the jobs.
    """
    runs = job.get("runs") or []
    check(runs and all(len(run) == 3 for run in runs), "Malformed Geo job")
    model, version = runs[0][0], runs[0][2]
    check(
        model in MATRIX_STAGES,
        f"Family {model} is not part of the GeoBench study",
    )
    check(
        runs == [[model, stage, version] for stage in MATRIX_STAGES[model]],
        "GeoBench stage order",
    )
    return model, version