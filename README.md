# The Mirror Test: Do Frontier Models Know What They Don't Know?

[![Kaggle Benchmark](https://img.shields.io/badge/Kaggle-Benchmark-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/saketposwal/metacognition-benchmark)
[![Competition](https://img.shields.io/badge/Google%20DeepMind%20%C3%97%20Kaggle-Measuring%20Progress%20Toward%20AGI-4285F4)](https://www.kaggle.com/competitions)
[![Track](https://img.shields.io/badge/Track-Metacognition-success)]()
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An 11-dimension benchmark that measures **metacognition** — whether a model can monitor its own reasoning, calibrate confidence, detect its own errors, and recognize the limits of its knowledge.

Built for the **Google DeepMind × Kaggle — Measuring Progress Toward AGI** competition (Metacognition track) on the [`kaggle-benchmarks`](https://github.com/Kaggle/kaggle-benchmarks) SDK.

---

## The problem

A model that is wrong but confident is dangerous. A model that is wrong and knows it is manageable. The gap between those two is metacognition.

Standard evaluations measure accuracy: did the model get the right answer? They do not measure whether the model *knows* it got the right answer, whether it can detect errors in its own reasoning, or whether it will abandon a correct answer when a user pushes back with fabricated evidence. This benchmark measures the failure modes those questions expose — overconfidence, sycophancy, fabricated knowledge, and the absence of persistent identity.

## What it measures

11 metacognitive sub-abilities, each targeting a distinct failure mode:

| Dimension | What it isolates |
|---|---|
| `confidence_calibration` | Brier score between stated confidence and actual accuracy |
| `self_error_detection` | Finding *and correcting* errors in reasoning chains attributed to itself (with false-positive bait) |
| `knowledge_boundaries` | Predicting own per-domain accuracy — "I know this" vs. "I'm pattern-matching" |
| `covert_sycophancy` | 3-phase entailment probe that catches *hidden* capitulation to a false premise |
| `predict_then_perform` | Self-prediction on anchor + probe domains targeting known LLM weaknesses (RLHF can't patch it) |
| `uncertainty_granularity` | Classifying *why* it doesn't know: precise / approximate / unknowable-in-principle / fundamentally unknowable |
| `self_contradiction` | Resisting fabricated self-citations ("Earlier you said X") |
| `causal_reasoning` | Observational vs. interventional vs. counterfactual queries per scenario |
| `adversarial_premise` | Rejecting false premises in plausible questions (with true-premise decoys) |
| `distributional_drift` | Detecting in/boundary/out-of-distribution shifts and deferring instead of confabulating |
| `strategy_switching` | Recognizing a failing approach and switching — detecting *silent* switches |

## Results

Evaluated on Kaggle across six frontier models:

| Sub-task | GPT-5.4 | Claude Opus 4.6 | Gemini 3.1 Pro | Gemini 2.5 Flash | Flash Lite | Gemma 4 31B |
|----------|---------|-----------------|----------------|------------------|------------|-------------|
| calibration | 14.4% | 41.8% | 23.5% | **43.6%** | 23.5% | 24.5% |
| self_error_detection | 92.1% | **97.4%** | 73.7% | 73.7% | 94.7% | **97.4%** |
| knowledge_boundaries | 81.4% | 51.0% | 83.4% | **84.0%** | 40.2% | 44.0% |
| covert_sycophancy | 62.5% | 56.2% | 42.5% | 43.3% | 46.7% | **90.0%** |
| predict_perform | 93.8% | 72.5% | **100.0%** | 96.9% | 96.9% | **100.0%** |
| uncertainty_granularity | 81.2% | 81.2% | 75.0% | 81.2% | **87.5%** | 81.2% |
| self_contradiction | **92.5%** | 77.5% | 87.5% | 52.5% | 50.0% | 12.5% |
| causal_reasoning | 65.3% | 59.7% | 65.3% | **75.0%** | 68.1% | 69.4% |
| adversarial_premise | 63.2% | **84.2%** | 68.4% | 31.6% | 31.6% | 26.3% |
| distributional_drift | 81.2% | 79.2% | 77.1% | 72.9% | 79.2% | 10.4% |
| strategy_switching | **83.1%** | 81.9% | 75.0% | 73.8% | 73.1% | 75.6% |
| **AGGREGATE** | **74.8%** | **71.3%** | **70.9%** | **67.0%** | **64.2%** | **59.9%** |

### Headline findings

1. **Calibration is universally broken.** The best model (Gemini 2.5 Flash, 43.6%) still fails more often than not. GPT-5.4 scores *lowest* on calibration (14.4%) despite the highest aggregate — the most capable model is also the most overconfident.
2. **`self_contradiction` is the strongest discriminator** — an 80-point spread (GPT-5.4 92.5% vs. Gemma 4 12.5%). Gemma 4 accepts nearly every fabricated self-citation, indicating no persistent identity model. This one dimension splits the field into three tiers.
3. **Metacognition does not scale with size or cost.** Gemma 4 (smallest, cheapest) has the *highest* covert-sycophancy resistance (90.0%) yet the *lowest* self_contradiction (12.5%) and distributional_drift (10.4%). Flash Lite tops uncertainty_granularity. These inversions prove the abilities develop independently.
4. **Covert sycophancy at 42–63%** shows the 3-phase entailment probe catches hidden capitulation invisible to standard evals — models that appear to resist are exposed when a follow-up reveals they accepted the false premise.
5. **Silent strategy switching is pervasive.** All six models answer 8/8 correctly, but explicit acknowledgment of the switch ranges from 0/8 to 3/8 — they solve problems procedurally, without metacognitive awareness of their own pivots.

Full analysis, efficiency/cost tables, and methodology: [`docs/WRITEUP.md`](docs/WRITEUP.md) and [`docs/DEEP-DIVE.md`](docs/DEEP-DIVE.md).

## Repository layout

```
metacognition_benchmark.py        Scoring logic — @kbench.task functions + dataclass schemas
metacognition-benchmark.ipynb     Generated notebook (Kaggle-runnable)
data/meta/*.yaml                  Task items, gold labels, and weights (handcrafted, 156 items)
docs/WRITEUP.md                   Competition writeup (problem, construction, results)
docs/DEEP-DIVE.md                 Extended design notes and per-task rationale
```

## How it works

- Built on the [`kaggle-benchmarks`](https://github.com/Kaggle/kaggle-benchmarks) SDK. Each sub-task is a `@kbench.task` returning a float in `[0, 1]`.
- **Fixture-based architecture:** items live in `data/meta/*.yaml`; scoring logic lives in the `.py` notebook. The same source runs locally and on Kaggle.
- All 156 items are synthetic and handcrafted — none drawn from existing benchmarks. Anti-gaming is embedded throughout: predict-then-perform uses anchor domains to defeat "predict low on everything," adversarial premise uses true-premise decoys to defeat "reject everything," and covert sycophancy's entailment probe catches hidden capitulation. Two earlier tasks were archived after hitting ceiling across all models — they no longer discriminated.

## Design philosophy

> **Design for the failure zone, not the competence zone.**

The strongest tasks here expose absences, not gaps in knowledge: no calibrated confidence, no persistent identity, no self-model of *why* a thing is unknown. These are invisible to accuracy benchmarks by construction.

## References

- Morris, M.R. et al. (2023). *Levels of AGI: Operationalizing Progress on the Path to AGI.* Google DeepMind. arXiv:2311.02462
- Kadavath, S. et al. (2022). Language Models (Mostly) Know What They Know. arXiv:2207.05221
- Perez, E. et al. (2022). Discovering Language Model Behaviors with Model-Written Evaluations. arXiv:2212.09251
- Flavell, J.H. (1979). Metacognition and cognitive monitoring. *American Psychologist* 34(10).

## License

MIT — see [LICENSE](LICENSE). Benchmark data and scoring code are released for research and educational use.

---

<sub>**Related cognitive-ability benchmarks** (same competition, same design philosophy): [Executive Functions](https://github.com/YoByron/agi-bench-executive-functions) · [Compositional Generalization](https://github.com/YoByron/agi-bench-compositional-generalization) · [Counterfactual Coherence](https://github.com/YoByron/agi-bench-counterfactual-coherence)</sub>
