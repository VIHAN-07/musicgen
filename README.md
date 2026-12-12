# MusicGen — Hybrid LSTM–Transformer for Symbolic Music

An experimental machine-learning project for next-pitch prediction and symbolic music generation, built with Python, TensorFlow and Keras. It combines recurrent sequence modeling and causal attention, then evaluates the hybrid against simpler neural and statistical baselines.

**Status:** Reproducible research prototype · 12 automated tests passed · CPU benchmark completed on synthetic data.

[Technical report](docs/research_documentation.md) · [Reproducibility report](audit/REPORT.md) · [Experimental results](audit/results/) · [Legacy application guide](QUICKSTART.md)

## Overview

Given a sequence of MIDI pitches, the research model predicts a probability distribution over the next pitch. The project investigates whether a parallel LSTM–Transformer architecture with cross-attention and learned fusion improves predictive performance.

The repository contains two separate components:

- **Audited research pipeline:** reproducible next-pitch training, baseline comparisons, ablation studies, evaluation and logging.
- **Legacy music application:** an LSTM-based MIDI generation demo, with command-line tools and a Flask/Socket.IO interface. Its supplied weights and GUI are not evidence of the research hybrid's performance.

## Architecture

```mermaid
flowchart TD
    A["Input: MIDI pitch IDs 0–127"] --> B["Shared embeddings + positional encoding"]
    B --> C["LSTM branch"]
    B --> D["Causal Transformer branch"]
    C --> E["Causal cross-attention (LSTM queries)"]
    D --> E
    C --> F["Gated fusion"]
    E --> F
    F --> G["Output projection: next-pitch logits"]
    G --> H["Cross-entropy training"]
    G --> I["Top-k / nucleus sampling"]
```

The research architecture supports:

- Parallel LSTM and causal Transformer branches.
- One-way cross-attention and adaptive fusion.
- Optional four-position phase encoding (token position, **not** validated musical meter).
- Seeded sampling with bounded context and top-k/top-p filtering.
- Group-aware train/validation/test splitting before extracting windows.
- Per-run configuration, training curves, held-out loss and reproducible raw results.

Style IDs are optional in the model interface; style conditioning is disabled in the verified experiment. The research representation is pitch-only, not full polyphonic or rhythmic music.

## Quick start — reproducible benchmark

The verified environment is **Python 3.12 on Linux with TensorFlow CPU 2.20.0**. A GPU is not required for the small experiment. Windows users can use WSL2 or adapt the virtual-environment activation command for PowerShell.

```bash
git clone https://github.com/VIHAN-07/musicgen.git
cd musicgen

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit.txt

TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 python -m pytest -q tests/test_research_audit.py

python -m audit.run_experiment --synthetic --out audit/local-run --epochs 3 --seeds 17 29 43
```

For PowerShell, activate with `.venv\Scripts\Activate.ps1` and set environment variables separately. The experiment requires a new output directory; choose another name when rerunning. See [audit/REPORT.md](audit/REPORT.md) for the repeatability check, exact dependency versions, GPU setup and local RTX 3050 continuation protocol.

## Experimental results

The completed benchmark uses **60 artificial pitch sequences**, divided into 42 training, 9 validation and 9 test source groups. All six neural variants use the same split and three initialization seeds. Four deterministic baselines are included.

| Model / baseline | Test mean NLL ↓ | Perplexity ↓ | Parameters |
|---|---:|---:|---:|
| Uniform | 4.8520 | 128.00 | — |
| Unigram | 3.5632 | 35.28 | — |
| Bigram | 4.5535 | 94.96 | — |
| Period-4 copy | 1.7150 | 5.56 | — |
| LSTM | 3.8156 | 45.41 | 18,528 |
| Transformer | 3.7965 | 44.54 | 21,856 |
| **Hybrid** | **3.7988** | **44.65** | **36,705** |
| Hybrid without cross-attention | 3.7948 | 44.47 | 32,481 |
| Hybrid without phase encoding | 3.8055 | 44.95 | 36,705 |
| Hybrid with fixed fusion | 3.8252 | 45.84 | 35,520 |

NLL is mean next-token negative log-likelihood; perplexity is exp(mean NLL). Lower is better. See the [full technical report](docs/research_documentation.md) for seed variability, experimental settings and caveats.

**Interpretation:** The hybrid did not establish a consistent advantage over the Transformer, the no-cross-attention ablation, or the tuned unigram. The motif-copy baseline is particularly strong because it exploits the deliberately artificial motif structure. These results show that the evaluation pipeline works, not that the hybrid produces better real-world music. Parameter counts differ, so this is not a compute-matched superiority test.

The repeat run produced identical per-window numerical results in the audited environment. Cross-platform floating-point identity is not guaranteed.

## Repository structure

```text
musicgen/
├── src/
│   ├── models/                 # Hybrid, LSTM, Transformer and generation
│   ├── preprocessing/          # MIDI processing and data loading
│   ├── utils/                  # Evaluation and music/audio utilities
│   ├── web/app.py              # Legacy Flask interface
│   ├── train.py                # Legacy trainer
│   └── generate.py             # Legacy CLI
├── audit/
│   ├── run_experiment.py       # Verified experiment entry point
│   ├── REPORT.md               # Protocol, limitations and environment
│   └── results/                # Manifest, per-window data and training logs
├── tests/test_research_audit.py
├── docs/research_documentation.md
├── data/processed/             # Tiny historical fixture, not a corpus
├── models/saved_models/        # Historical LSTM checkpoints
├── requirements-audit.txt      # Pinned audit dependencies
└── requirements.txt           # Legacy/application dependencies
```

## Legacy MIDI generation demo

For the historical application, use a separate virtual environment and install `requirements.txt`. From the repository root:

```bash
python -m pip install -r requirements.txt
python src/generate.py --list-models
python src/generate.py --genre classical --tempo 120 --key C --duration 30
python src/web/app.py
```

Open the local web address printed by the server. The legacy LSTM generation smoke test succeeded in the audit; the full GUI was not browser-validated. No trained Transformer or research-hybrid checkpoint is included. Genre and other interface controls should not be confused with empirically verified style conditioning. See [QUICKSTART.md](QUICKSTART.md) for the historical demo instructions.

## Limitations and next steps

- The repository's original training fixture has only three four-token sequences. It is not a usable real-music training corpus.
- The audit establishes pitch-token software behavior, not rhythm, harmony, polyphony, musical quality, human preference, genre control or long-range coherence.
- The exact architecture's scientific novelty and superiority have not been established.
- Future experiments need a licensed and versioned real symbolic corpus, independent source groups, compute-matched baselines, a stronger musical representation and evaluation on a sufficiently large held-out set.

## Documentation and evidence

| File | Purpose |
|---|---|
| [Technical report](docs/research_documentation.md) | Architecture, hypothesis, methodology, results and literature |
| [Audit report](audit/REPORT.md) | Setup, commands, corrections and hardware notes |
| [Result summary](audit/results/summary.json) | Test metrics and per-seed training history |
| [Per-window CSV](audit/results/per_window.csv) | Raw held-out prediction losses |
| [Manifest](audit/results/manifest.json) | Experiment settings, data hash and split provenance |
| [Test log](audit/tests.log) | Recorded automated test execution |

This is an exploratory ML engineering and computational research project, not a published paper.
