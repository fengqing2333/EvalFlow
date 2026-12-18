<div align="center">

# EvalFlow

**LLM Checkpoint Evaluation & Reliability Analysis**

[简体中文](README.md) | **English**

[![Version](https://img.shields.io/badge/version-v4.5.2-2563eb.svg)](https://github.com/fengqing2333/EvalFlow/tree/v4.5.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-16a34a.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab.svg)](pyproject.toml)
[![CPU checks](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/fengqing2333/EvalFlow/actions/workflows/tests.yml)

</div>

[Recompute risk](#recompute-sampling-risk) · [Study design](#study-design) · [Methods](#scoring-and-statistics) · [Workbench](#single-gpu-workbench) · [Limitations](#reproducibility-and-limitations)

A training team screens checkpoints on 200 questions. **Should it roll back if the new checkpoint scores lower?** EvalFlow compares predictions on matched items and quantifies how often sampling alone would reverse the full-set ranking.

## How often do 200 questions pick the wrong checkpoint?

Pythia-410M at step 143k outscored both earlier checkpoints on all 2,366 ARC-Easy items combined. Hold those predictions fixed and draw a uniform sample of 200 items without replacement, using the same items for both checkpoints. The exact probabilities differ sharply.

| Steps | Gains / regressions | Full-set accuracy change | Sample tie | Ranking reversal |
|---|---:|---:|---:|---:|
| 10k → 143k | 302 / 169 | +5.62 pp | 1.14% | **2.44%** |
| 50k → 143k | 167 / 127 | +1.69 pp | 6.54% | **20.72%** |

![ARC-Easy ranking reversal probabilities for two Pythia-410M comparisons. At 500 items the risks are 0.05% and 9.99%. Both reach zero on the full set.](docs/images/sampling-risk.png)

The second comparison has a **smaller mean absolute error** in the estimated accuracy change (1.90 vs. 2.39 percentage points). Yet its full-set lead is just 40 items. About one in five 200-item subsets puts the better checkpoint behind. When the decision depends on the sign of a change, measure the risk of getting that sign wrong.

### Recompute sampling risk

Run these commands from the repository root with the Python 3.11 standard library. No GPU, model weights or dataset downloads are required.

```bash
python scripts/analyze_sampling.py
python -I -S scripts/analyze_sampling.py --all --format csv
```

The first command reproduces the table above. The second converts [27 published sets of paired counts](examples/sampling_counts.json) into [126 rows](docs/sampling-results.csv) for 50, 100, 200, 500 and all items, counting each distinct sample size once. [Derivation and exhaustive checks](docs/sampling-risk.md)

## When accuracy stays flat, which answers change?

Pythia-410M answered **90 of 500 OpenBookQA items correctly (18%)** at both 10k and 143k steps. Only 65 items were correct at both checkpoints.

![Of 500 items, 65 stayed correct, 25 regressed, 25 improved, 63 switched between wrong answers and 322 kept the same wrong answer.](docs/images/answer-changes.png)

- **10% changed correctness.** The 25 gains and 25 regressions canceled out.
- **22.6% changed predictions.** Of the 385 items answered incorrectly twice, 63 switched to a different wrong choice. In total, 113 answers changed.
- **Precision matters.** The example uses FP16. Repeating all 500 items at three stages in FP32 changed 4 of 1,500 predictions. The final checkpoint went from 90 to 91 correct. [Precision study](docs/validation-v3.md)

## Study design

One RTX 4070 (12 GB), zero-shot prompts, FP16 and batch size 1. Each three-checkpoint comparison holds items, choice order, labels, templates and scoring rules fixed. Each model–task combination yields one primary early-to-late comparison and two exploratory adjacent comparisons.

| Model | Early step | Middle step | Late step |
|---|---:|---:|---:|
| Pythia-410M, Pythia-2.8B | 10,000 | 50,000 | 143,000 |
| SmolLM2-1.7B | 125,000 | 2,500,000 | 5,125,000 |

The study uses 2,366 [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) test items after holding out 10 for pilots, a fixed sample of 1,000 [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) validation items and all 500 [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) main test items. Nine checkpoints across three tasks yield **27 run conditions, 34,794 predictions and 27 paired comparisons**.

![Raw accuracy across three observed stages for each model and task. Labels on the right give final accuracy in percent.](docs/images/checkpoint-accuracy.png)

The horizontal axis spaces observations equally. Step counts do not imply equal training budgets across models. On ARC-Easy, 49 Pythia-410M items followed `101` (correct, wrong, correct) and 54 followed `010` (wrong, correct, wrong). Comparing endpoints alone misses those 103 intermediate changes. [Trajectory checks](docs/validation-v3.md)

## Scoring and statistics

**Continuation scoring.** Given prompt $x$, prepend a separating space to each choice to form continuation $y$. Sum conditional log-probabilities over its $T$ tokens, scoring only continuation positions.

$$
S(y\mid x)=\sum_{t=1}^{T}\log P(y_t\mid x,y_{<t})
$$

`acc` selects the highest total. For `acc_norm`, divide each total by the character count of the original choice, excluding the added space. Both rules select the first choice in a tie. [Score verification](src/evalflow/engine.py)

**Paired comparisons.** Among $N$ items, $B$ regress and $C$ improve. Switching between two wrong answers contributes only to the prediction change rate.

$$
\Delta\mathrm{Acc}=\frac{C-B}{N},\qquad \mathrm{FlipRate}=\frac{B+C}{N}
$$

EvalFlow uses 10,000 paired bootstrap draws with replacement for 95% intervals and a two-sided exact McNemar test. Seven of the nine primary comparisons showed significant gains at the 0.05 level after Holm correction. The 18 adjacent comparisons are exploratory. [Paired statistics](src/evalflow/analysis.py) · [Comparisons and alerts](src/evalflow/results.py)

**Exact sampling risk.** With predictions fixed, a simple random sample of $n$ items without replacement contains $b$ regressions and $c$ gains with multivariate hypergeometric probability

$$
P(b,c)=\frac{\binom{B}{b}\binom{C}{c}\binom{N-B-C}{n-b-c}}{\binom{N}{n}}
$$

The [implementation](src/evalflow/sampling.py) sums integer weights for $(C-B)(c-b)<0$ before dividing by the total number of subsets. Sample ties are reported separately. Reversal is undefined when the full set is tied. [Exhaustive tests](tests/test_sampling.py)

## Single-GPU workbench

```mermaid
flowchart LR
    A[Web / CLI] --> B[SQLite queue]
    B --> C[GPU worker]
    C --> D[Verify shards]
    D --> E[Paired analysis]
    E --> F[Item review]
    E --> G[Offline report]
```

| Component | Implementation |
|---|---|
| Model inference | [Transformers](https://github.com/huggingface/transformers) loads the model and tokenizer. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) provides built-in tasks, continuation scoring and metrics. |
| Experiment inputs | EvalFlow [pins revisions, checks weights and validates requests](src/evalflow/registry.py), then independently checks predictions from scores. |
| Execution and recovery | The [queue](src/evalflow/jobs.py) and [worker supervisor](src/evalflow/supervisor.py) manage leases and exclusive GPU access. Resume checks the plan digest, shard SHA-256, item order and scores. |
| Analysis | Inspect one checkpoint, compare two or filter [three-stage trajectories](src/evalflow/diagnosis.py). The bilingual UI supports bookmarking and controlled reruns. |

![EvalFlow workbench showing checkpoint comparisons and item transitions](docs/images/workbench.png)

### Run locally

The full workbench requires Windows x64, Python 3.11, uv, Node.js 24 and an NVIDIA GPU with CUDA support. Initial setup requires network access.

```powershell
git clone https://github.com/fengqing2333/EvalFlow.git
cd EvalFlow
uv sync --locked --python 3.11 --extra web
npm ci --prefix web
npm run build --prefix web
.venv/Scripts/python scripts/fetch.py
.venv/Scripts/evalflow serve
```

Open the [local workbench](http://127.0.0.1:8787/), select Pythia-410M and ARC-Easy and run a 10-item pilot at 10k and 143k steps. The full study requires additional models and datasets. [Full matrix setup](docs/workbench.md#完整文本实验) · [Custom JSONL](docs/workbench.md#自定义题集与实验) · [Architecture](docs/architecture.md)

## Reproducibility and limitations

- **Public evidence.** Published counts reproduce sampling risks. Verifying per-item changes, trajectories and precision effects requires original runs or fresh inference. Offline demo items are separate from real aggregates. Run `.venv/Scripts/python -m pytest -q` for code checks and synthetic failure cases. [Validation](docs/validation-v4.md) · [CI](.github/workflows/tests.yml)
- **Interpretation.** Risks are conditional on the item pool and fixed predictions. They cannot guarantee future rankings. Paired intervals exclude training randomness. Correctness changes alone cannot establish knowledge acquisition or forgetting. Multiple-choice scores cover only part of generative ability.
- **Separate experiments.** The [registry](configs/models) includes single-stage Qwen3-1.7B and Qwen3-4B runs outside the historical matrix. [Cross-family comparisons](scripts/families.py) and [within-family scale analysis](scripts/scale.py) require local records. Training data, scale and tokenizer differences confound cross-family comparisons.

[Core](src/evalflow) · [Scripts](scripts) · [Tests](tests) · [Frontend](web) · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE)

Upstream licenses apply to models and datasets.
