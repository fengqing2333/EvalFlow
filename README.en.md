<div align="center">

# EvalFlow

**Single-GPU evaluation for LLM training checkpoints, with item-level comparisons and sampling risk analysis**

[简体中文](README.md) | **English**

[![Version](https://img.shields.io/badge/version-v4.5.2-2563eb.svg)](https://github.com/fengqing2333/EvalFlow/tree/v4.5.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![CPU checks](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml)

</div>

---

EvalFlow runs multiple-choice evaluations under fixed items, fixed choice order and fixed scoring rules, and records the log-likelihood of every candidate answer. Researchers can compare predictions of different training checkpoints item by item, and compute how often a random subset of items would reverse the ranking observed on the full item set.

[Recompute sampling risk on CPU](#recompute-the-published-results-on-cpu) · [Launch the workbench](#launch-the-local-workbench) · [Architecture](docs/architecture.md) · [Scoring protocol](docs/workbench.md#完整文本实验)

## What can equal accuracy hide?

On OpenBookQA, Pythia-410M answered **90 of 500 items correctly (18%)** at both step 10,000 and step 143,000. Only 65 of those correct answers were shared.

| Step 10,000 → step 143,000 | Correct at 143k | Wrong at 143k |
|---|---:|---:|
| Correct at 10k | 65 | 25 |
| Wrong at 10k | 25 | 385 |

Correctness changed on **50 items (10%)**. The 25 gains and 25 regressions canceled out. These are observed changes under zero-shot, FP16, batch-size-one scoring by total continuation log-likelihood. They do not establish why an answer changed.

## How an evaluation runs

1. **Freeze the inputs.** Pin model revisions and verify the weights, then fix the item IDs, choices, labels and prompt template.
2. **Score every choice.** EvalFlow builds requests against [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) task definitions; its HF backend scores each continuation, and EvalFlow checks the resulting predictions independently from the scores. Raw accuracy uses the highest total log-likelihood. For `acc_norm`, each score is divided by the choice's character count, excluding the added separator. Ties go to the first choice.
3. **Run and recover.** A local worker serializes jobs on one GPU. On resume, the worker verifies the experiment plan and the checksum and contents of each saved shard before reuse.
4. **Inspect results.** One checkpoint yields a score summary. Two support paired comparisons. Three also support correctness trajectories such as `101` (correct, wrong, correct). The bilingual workbench lets you inspect candidate scores and filter items.

![EvalFlow overview. In the OpenBookQA comparison on the first row, both checkpoints score 18%, with 25 right-to-wrong and 25 wrong-to-right flips.](docs/images/workbench.png)

---

## Quick Start

After cloning the repository, you can [launch the local workbench](#launch-the-local-workbench) to run models, or [recompute the published results on CPU](#recompute-the-published-results-on-cpu).

```bash
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
```

### Recompute the Published Results on CPU

Only Python 3.11 is required — no third-party packages, no model downloads, no item sets. The command below recomputes two comparisons from published paired counts.

```bash
python scripts/analyze_sampling.py
```

Using the historical predictions of Pythia-410M on ARC-Easy, **200 items** are drawn uniformly without replacement from 2,366, and both checkpoints are compared on the same items.

| Training steps | Wrong→right | Right→wrong | Full-set accuracy change | Chance the sample ties | Chance the direction flips |
|:---|---:|---:|---:|---:|---:|
| 10k → 143k | 302 | 169 | +5.62 pp | 1.14% | **2.44%** |
| 50k → 143k | 167 | 127 | +1.69 pp | 6.54% | **20.72%** |

From 50k to 143k steps the model gains 40 net correct answers on the full item set. If you look at only 200 items, roughly one in five subsets would show accuracy going down. These probabilities describe sampling variation over fixed historical predictions only.

[Algorithm](src/evalflow/sampling.py) · [Exhaustive tests](tests/test_sampling.py) · [Full results CSV](docs/sampling-results.csv) · [Method and limitations](docs/sampling-risk.md)

---

### Launch the Local Workbench

The full workbench currently **supports Windows x64 only**: `pyproject.toml` restricts the uv environment to `win32 / AMD64`; Linux and macOS are not supported yet, while the [CPU recompute path](#recompute-the-published-results-on-cpu) has no platform restriction. You will also need Python 3.11, [uv](https://docs.astral.sh/uv/), [Node.js 24](https://nodejs.org/) and a CUDA-capable NVIDIA GPU. The first run downloads dependencies, Pythia-410M weights and the ARC-Easy items over the network.

Open PowerShell in the repository root and run:

```powershell
uv sync --locked --python 3.11 --extra web
npm ci --prefix web
npm run build --prefix web
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow serve
```

Open the [local workbench](http://127.0.0.1:8787/), go to **New Run → Two-stage pilot**, and pick Pythia-410M with ARC-Easy. Evaluate 10 items at `step10000` and `step143000`; when finished, inspect the 20 predictions under **Comparison**.

For custom item sets, full experiment configuration and export instructions, see the [workbench guide](docs/workbench.md). Local evidence files contain items and per-item scores; share only the public summaries.

---

## Evaluation Coverage

| Model | Training steps |
|:---|:---|
| Pythia-410M, Pythia-2.8B | 10,000 · 50,000 · 143,000 |
| SmolLM2-1.7B | 125,000 · 2,500,000 · 5,125,000 |

Each model is evaluated on ARC-Easy (2,366 items), HellaSwag (fixed subset of 1,000 items) and OpenBookQA (500 items): **34,794 predictions and 27 checkpoint comparisons** in total. Models are compared only within their own training sequence.

All 126 published rows — sampling sizes 50, 100, 200, 500 and the full set — are generated from the [published counts](examples/sampling_counts.json). Repeated sampling sizes are computed once.

```bash
python scripts/analyze_sampling.py --all --format csv
```

---

## Scope and Extensions

The table above describes the historical three-model experiment. Its 27 evaluation conditions are frozen as a versioned list in the code, shared by the command-line entry point, the workbench API, the re-summarizer and the auditors; models registered later never join it. The registry also includes single-stage Qwen3-1.7B and Qwen3-4B. Those runs are separate and are not counted into the 34,794 predictions. [Cross-family](scripts/families.py) and [within-family scale](scripts/scale.py) analyses require local run records.

The public counts reproduce sampling probabilities only. Reconstructing individual predictions requires the original runs or fresh inference. To evaluate a compatible model, prepare its local files and declare its revision, weight hashes, architecture, precision and tokenizer in [the registry](configs/models). The workbench also accepts [custom multiple-choice JSONL](docs/workbench.md#自定义题集与实验).

---

## Development and Validation

After installing the workbench dependencies, run the tests from the repository root.

```powershell
.venv/Scripts/python -m pytest -q
```

| Module | Source | Notes |
|:---|:---|:---|
| Scheduling and recovery | [jobs.py](src/evalflow/jobs.py) · [supervisor.py](src/evalflow/supervisor.py) | [Architecture](docs/architecture.md) |
| Checkpoint comparison | [results.py](src/evalflow/results.py) · [diagnosis.py](src/evalflow/diagnosis.py) | [Trajectory and precision studies](docs/validation-v3.md) |
| Sampling risk | [sampling.py](src/evalflow/sampling.py) · [analyze_sampling.py](scripts/analyze_sampling.py) | [Reproduction record](docs/validation-v4.md) · [Data and CLI tests](tests/test_sampling_data.py) |

EvalFlow uses [EleutherAI's lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) to build evaluation requests and compute the underlying candidate scores. Item-set and protocol freezing, shard recovery, independent per-item re-checking, paired and trajectory statistics, and the sampling-risk computation are implemented in this repository.

---

## Repository Structure

```text
EvalFlow/
├── .github/workflows/           # CPU-only automated checks (tests.yml)
├── configs/                     # Model registry (models/) and experiment/item-set configs (experiments/)
├── docs/                        # Workbench guide, architecture notes, validation records and UI screenshots
├── examples/                    # Published sampling paired counts (sampling_counts.json)
├── scripts/                     # Evaluation, recompute, audit and environment-check scripts
├── src/evalflow/                # Core library (registry / jobs / results / diagnosis / sampling / server, ...)
├── tests/                       # pytest regression suite (including exhaustive sampling tests)
├── web/                         # Workbench frontend (Vite + TypeScript)
├── CONTRIBUTING.md              # Contribution and reproduction guide
├── LICENSE                      # MIT License
├── pyproject.toml               # Project metadata and dependency pins
└── uv.lock                      # uv lock file
```

Model and item-set caches (`.cache/`), run artifacts (`runs/`, `artifacts/`) and locally imported data (`data/raw/`) are not tracked by Git; scripts download or generate them on first run.

---

## Contributing and License

- **Contributing guide**: Issues, suggestions and code contributions are welcome. Please read the [contributing guide](CONTRIBUTING.md) first; it covers environment setup, the pull request workflow, commit message conventions, testing requirements, and data and privacy rules. The guide is written in Chinese with an English summary at the end.
- **License**: EvalFlow is released under the [MIT License](LICENSE).