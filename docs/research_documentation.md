# Parallel LSTM–Transformer for pitch-token prediction: audited technical report

Audit date: 2026-12-12. Starting SHA: `53677d379de2f266a237ecbd0a97054fab143a96`. This is a corrected research document, not a published manuscript. Original text is retained in Git history.

## Abstract

We implement a causal parallel LSTM and Transformer architecture for next-pitch prediction, with unidirectional cross-attention, gated fusion and optional token-position phase encoding. An independent audit repairs sampling, token semantics, causal masking, model serialization, data partitioning and misleading evaluation claims. On a deliberately artificial motif dataset, three seeded training runs compare the hybrid with LSTM-only, Transformer-only, three architectural ablations and four simple baselines. The neural models learn the synthetic task but the hybrid does not consistently outperform the Transformer or ablations, and it loses to a validation-tuned unigram and periodic-copy baseline. The repository contains insufficient real data to estimate real musical quality, style control or long-term coherence. The results establish software functionality and reproducibility on a synthetic benchmark, not scientific superiority.

## 1. Model and hypothesis

Hypothesis (not established): a parallel recurrent and attention architecture with gated fusion improves held-out pitch-token prediction relative to strong baselines at comparable model/compute budgets on a properly sourced symbolic-music corpus.

Implemented model: fixed-length, unpadded sequences of literal MIDI pitches 0–127. Embeddings are added to sinusoidal position encodings; an optional four-position one-hot phase overwrites the final four encoding channels. This is token index modulo four, **not** evidence of 4/4 meter or actual beat tracking. Causal self-attention excludes future positions, and LSTM queries attend to causally available Transformer keys/values. This is one-way LSTM-to-Transformer cross-attention, not bidirectional communication. The gate combines the two streams with residual and normalization. Style IDs are an optional interface, but style conditioning is disabled in the verified benchmark because no genre labels exist. No rhythmic, polyphonic, harmonic or genre controls are evaluated.

The objective is mean sparse categorical cross-entropy from logits over next-token predictions; perplexity is exp(mean held-out token NLL). The previous argmax-based jump penalty was non-differentiable and arbitrary token IDs do not encode semitone distances. The purported musical-coherence objective is withdrawn. Both training and validation use the same loss. No warm-up is claimed; the audited runner uses Adam with learning rate 0.003 and gradient clipping. Generation supports bounded context, corrected inverse-permutation top-p filtering, top-k clipping and deterministic stateless sampling given a seed.

## 2. Data and protocol

The tracked `data/processed/sequences.npy` has shape (3,4), consisting of [0,1,2,3], [1,2,3,4], [2,3,4,5]. It has no corpus provenance, raw MIDI files, genre labels, piece-level split or usable 50-token training windows. Two legacy HDF5 model files exist, but they are not the proposed hybrid and cannot establish the original claims. The historical demonstration creates an untrained model and produces random-weight samples; its 1.0000 scale adherence is an artifact of maximizing over a set including the chromatic scale. The old result file is preserved solely as historical evidence, not an experiment.

The independent benchmark uses 60 deterministic, artificial 25-token pitch sequences from a seeded generator. Each sequence repeats a randomly selected four-note motif with a possible shift; it is NOT a real music dataset. The split is 42/9/9 independent synthetic groups (70/15/15), before window extraction. Exactly identical sequences across source groups are rejected. Training length 24, width 32, one recurrent and one Transformer layer for hybrid, four heads, batch 8, three epochs; same training/validation/test split and training seed list 17,29,43 for each neural variant. All model choices select the epoch with lowest validation NLL, and evaluation is on held-out test blocks. Unigram/bigram smoothing and the four-step copy mixture weight are selected on validation only. The periodic copy is explicitly tailored to the artificial motif structure and is a challenge baseline, not a general music method.

## 3. Completed results (CPU, synthetic only)

| Variant | Test mean NLL | Seed SD | exp(mean NLL) | Parameters (incl. fixed weights) |
|---|---:|---:|---:|---:|
| Uniform | 4.8520 | — | 128.00 | — |
| Unigram | 3.5632 | — | 35.28 | — |
| Bigram | 4.5535 | — | 94.96 | — |
| Period-4 copy | 1.7150 | — | 5.56 | — |
| Hybrid | 3.7988 | 0.0500 | 44.65 | 36,705 |
| LSTM only | 3.8156 | 0.0577 | 45.41 | 18,528 |
| Transformer only | 3.7965 | 0.0669 | 44.54 | 21,856 |
| No cross-attention | 3.7948 | 0.0470 | 44.47 | 32,481 |
| No phase encoding | 3.8055 | 0.0574 | 44.95 | 36,705 |
| Fixed fusion | 3.8252 | 0.0149 | 45.84 | 35,520 |

NLL in natural-log units, lower is better; SD is descriptive across three initialization seeds on one fixed test set, not a confidence interval. Baselines are deterministic, not replicated across training seeds. All test windows contain the same number of tokens. Results do not establish a meaningful hybrid advantage; the Transformer and no-cross ablation have slightly better means, with seed dependence and unequal parameter counts. The tuned unigram is better than all neural variants; the causal motif copy is much stronger. The 15% improvement target, reduced parameter claim, human-expert preference, genre control, long-term musical structure and claims of real-world musical quality are unverified. No statistical significance claim is made.

The original scale, interval, rhythm and chord metrics did not establish music quality: max over all scales including chromatic is tautological, adjacent pitch differences are not rhythm, arbitrary adjacent notes are not chords, and token IDs need not be pitches. Updated descriptive pitch metrics use literal MIDI pitch semantics including MIDI 0, partition intervals, and report no rhythm or harmonic progressions without appropriate inputs. A naive KS p-value over dependent notes is removed. No composite subjective music-theory score is reported.

See [reproducibility report](../audit/REPORT.md), [runner](../audit/run_experiment.py) and [raw outputs](../audit/results/).

## 4. Novelty and limitations

LSTM recurrence, causal self-attention, cross-attention, gated fusion and learned style embeddings are known architectural components. The parallel combination is a candidate design, not evidence that the work is the first of its kind. The Music Transformer (Huang et al.) already addressed long musical structure; a published 2026 study compares LSTM, Transformer and an encoder-decoder hybrid for symbolic music generation (not the same architecture). Its existence also rules out treating the broad hybrid concept as unique today. A targeted literature check is insufficient to prove historical priority for the precise parallel/gating design. No paper acceptance, novelty, superiority, efficiency or comprehensive coverage should be claimed.

References:
- Huang et al., Music Transformer: Generating Music with Long-Term Structure, https://research.google/pubs/music-transformer-generating-music-with-long-term-structure/
- Fusing Memory and Attention: A study on LSTM, Transformer and Hybrid Architectures for Symbolic Music Generation, https://arxiv.org/abs/2603.21282 (2026; different encoder-decoder hybrid).

## 5. Proposed experiments (not completed)

Acquire a licensed, versioned corpus with piece/composer/source group IDs, documented tokenization and duplicate detection; group split before windows and augmentation. Choose and justify a musical event representation that preserves time, rests, polyphony and actual beat metadata where required. Compare parameter/compute-matched neural architectures and stronger n-gram/repetition baselines, use a validation-only tuning protocol and test only once; use sufficiently many independent groups and seeds, paired uncertainty at piece level, wall-clock and memory measurements, and blinded human/expert evaluation if making musical-quality claims. The small verified configuration is suitable as a starting point for an RTX 3050 6GB; the GPU itself was not available here. No expected numeric gains are guaranteed.

Resume: describe the verified implementation and benchmark as an exploratory ML research project, not a novel model or published paper.
