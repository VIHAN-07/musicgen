# Independent reproducibility verification: MusicGen

## Provenance

- Branch: reproducibility-audit; starting SHA 53677d379de2f266a237ecbd0a97054fab143a96.
- The research manuscript available in the repository is docs/research_documentation.md; no separately submitted paper was present.
- Environment: Python 3.12, Linux, TensorFlow CPU 2.20.0, Keras 3.16.0, NumPy 2.3.5. No GPU provided. Core/optional application dependencies were installed; see dependency logs, pinned direct requirements and full environment snapshot (the latter is not a portable lock).
- Source inspection and compilation covered tracked Python modules; scientific verification concentrated on the research hybrid, data protocol, evaluation and reproducible experiments. Legacy LSTM generation smoke succeeded from the shipped HDF5 weights; no Transformer checkpoint existed. No browser UI, listening study, musical quality verification or full legacy trainer runtime audit was completed.
- No real training corpus was present. The tiny three-by-four-token fixture cannot reproduce the original study. Do not confuse the synthetic experiment with that study.

## Findings and remediation

| Problem | Correction |
|---|---|
| Real pitch 0 mistaken for padding | Fixed unpadded sequence semantics; explicit causal masks; prefix-invariance test across variants. |
| Attention mask permutation in nucleus sampling | Correct inverse permutation; test nontrivial token ranking. Clip top-k; validate temperatures and bounded context; stateless seed. |
| Model config omitted options and style state | Persist architecture/hyperparameters; register layer/model types; build state and save/reload test. |
| Argmax loss has no useful gradient and token IDs not pitches | Verified token cross-entropy, retire unsupported coherence penalty. |
| Legacy research script broken imports and window-level split | Explicitly retire misleading CLI; new runner splits sources before constructing windows; reject tiny/duplicate fixture. Legacy data loader also splits sources first. |
| MIDI quantization fails on start/end events | Correct max-time and grid logic, test pretty_midi-style data. |
| Historical Transformer training script had syntax errors | Compatibility entry point delegates to the clean legacy trainer; not used for scientific comparison. |
| Max including chromatic scale, incomplete interval categories, rhythm/harmony inferred without evidence, KS p-value on dependent notes | Remove composite quality score, describe pitch metrics accurately. Timing/chords are not measured on pitch-only input. |
| Demo implied trained results and publication readiness | Clearly label random-weight demonstration and correct manuscript. |
| No baseline/ablation data or seeds | Four simple baselines, six neural variants × three seeds, fixed synthetic source split, complete raw logs. |

## Reproduce on CPU

Use a fresh checkout and Python 3.12:
```sh
git clone --branch reproducibility-audit https://github.com/VIHAN-07/musicgen.git
cd musicgen
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-audit.txt
TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 python -m pytest -q tests/test_research_audit.py
python -m audit.run_experiment --synthetic --out audit/local-run --epochs 3 --seeds 17 29 43
python -m audit.run_experiment --synthetic --out audit/local-repeat --epochs 3 --seeds 17 29 43
cmp audit/local-run/per_window.csv audit/local-repeat/per_window.csv
```
The runner refuses existing output directories and invalid group splits. Exact floating-point reproduction is established on this environment, not promised across platform or TensorFlow/CUDA versions. Elapsed time will vary. The official result files record the full split and data hash; each synthetic test window maps to one source group in manifest order.

Raw files:
- results/manifest.json: configuration, dataset SHA-256, split group IDs, scope and device.
- results/training.jsonl and summary.json: per-seed epoch train/val NLL, best epoch, test NLL, perplexity, parameter count and elapsed seconds.
- results/per_window.csv: per-test-window NLL for 18 neural fits and 4 deterministic baselines (198 observations).
- experiment.log, repeat.log, tests.log, legacy-dual.log, legacy-generation.log and exit markers: actual run outputs, not manually created model results.

## RTX 3050 6GB local continuation (proposed; not run here)

Use a Linux/WSL2 Python 3.12 environment if GPU support is configured. Install the pinned audit dependencies replacing the CPU TensorFlow line with tensorflow[and-cuda]==2.20.0; ensure TensorFlow detects the card:
```sh
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
python -m audit.run_experiment --synthetic --gpu --out audit/gpu-smoke --epochs 1 --width 32 --batch 4 --seeds 17 --variants hybrid
```
The runner uses GPU memory growth and deterministic operations. Start with width 32, context 24, batch 4; use batch 8 and context 64 / width 64 only after observing actual memory headroom. If out of memory, reduce batch/context/width. No GPU utilization or memory benchmark from this audit; no assumption that every GPU configuration fits.

For actual research prepare a licensed JSONL pitch-only corpus, each line e.g. `{"group":"piece-identifier","notes":[60,62,...]}` (real integer pitch lists, not ellipses). Group variants of the same piece/composer/source according to the intended generalization test. The runner checks exact cross-group duplicates but does not verify near duplicates or licenses. At least ten usable groups are required for smoke runs, much more for publication. Example proposed command:
```sh
python -m audit.run_experiment --pieces /path/to/verified-pieces.jsonl --gpu --out audit/pitch-study --context 64 --width 64 --batch 4 --epochs 20 --seeds 17 29 43
```
This is a starting protocol, not established optimal hyperparameters. A real symbolic-event task with rhythmic/chord information requires a new representation. See corrected research document for actual results and claim assessment.

## Assessment

Synthetic software verification was completed and neural variants reproducibly trained. Hybrid mean NLL 3.7988 vs Transformer 3.7965, no-cross 3.7948, unigram 3.5632 and period-4 copy 1.7150. No reliable hybrid advantage, no real-data evaluation and no proven publication novelty. Stronger genuine data, equal-budget comparisons and external literature/human review are required. Resume as an experimental ML engineering project only.
