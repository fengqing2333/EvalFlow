<div align="center">

# EvalFlow

**A Local LLM Evaluation Workbench for Comparing One Model Across Its Training Stages**

[简体中文](README.md) | **English**

[![Version](https://img.shields.io/badge/version-v4.3.0-2563eb.svg)](https://github.com/fengqing2333/EvalFlow/tree/v4.3.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![CPU checks](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml)

</div>

---

## Overview

**EvalFlow is a local LLM evaluation workbench for comparing one model across its training stages.** Run multiple checkpoints on a single GPU, track per-task accuracy, then drill into each item to see the model's answer and per-choice scores.

Take the 500 OpenBookQA items as an example: Pythia-410M answered 90 of them correctly at both step 10k and step 143k — 18% accuracy in both cases. The item-level comparison shows that **only 65 items were answered correctly in both runs**. The later model newly answers 25 items, and also gets 25 items wrong that it could answer earlier.

![EvalFlow overview. In the OpenBookQA comparison on the first row, both checkpoints score 18%, with 25 right-to-wrong and 25 wrong-to-right flips.](docs/images/workbench.png)

---

## Key Features

- **Organize evaluations**　Pick two or three training checkpoints of the same model; items, choice order and scoring rules stay frozen. ARC-Easy, HellaSwag and OpenBookQA are built in, and you can import your own JSONL multiple-choice set.
- **Manage runs**　Queue evaluations on a single GPU, watch progress, stop or resume tasks. On resume, existing results are validated shard by shard, skipping shards that already passed validation.
- **Track answer changes**　Go from a task total into single items and filter by correctness trajectories. For example, `101` means correct early, wrong mid, right again late. Bookmarked items can be re-run under the original conditions.
- **Analyze sampling risk**　A standalone Python script computes the probability that, when only a subset of items is drawn, the ranking of two checkpoints on the subset disagrees with the full item set.
- **Register new models**　The model registry loads from `configs/models/*.yaml`: each file declares checkpoint commit, weight SHA-256, architecture and precision support, validated at load time together with tokenizer references. Adding a model means adding one registration file — no source changes.
- **Bilingual workbench UI**　The workbench defaults to Chinese; switch to English with the 🌐 button in the top-right corner. Your choice is stored in the browser.

---

## Quick Start

After cloning the repository, you can [launch the local workbench](#launch-the-local-workbench) to run models, or [recompute the published results on CPU](#recompute-the-published-results-on-cpu).

```bash
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
```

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

EvalFlow uses [EleutherAI's lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) to build evaluation requests and compute metrics. Item-set freezing, shard recovery, paired validation, change trajectories and the sampling-risk computation are implemented in this repository.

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
