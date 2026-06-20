### Project Name
**The Mirror Test: Benchmarking Whether Frontier Models Know What They Don't Know**

### Your Team
Saket Poswal (Independent Researcher)

---

### Problem Statement

A model that is wrong but confident is dangerous. A model that is wrong and knows it is manageable. The gap between these two is metacognition — the ability to monitor one's own reasoning, calibrate confidence, and recognize the limits of one's knowledge.

Current evaluations measure accuracy: did the model get the right answer? They do not measure whether the model *knows* it got the right answer, whether it can detect errors in its own reasoning, or whether it will change a correct answer when a user pushes back with fabricated evidence.

Overconfident wrong answers cause downstream harm. Sycophancy causes models to validate misconceptions. Inability to recognize knowledge gaps causes fabricated responses. Acceptance of fabricated self-citations reveals the absence of persistent identity.

This benchmark measures failure modes invisible to standard accuracy evaluations — not *what* a model gets right, but whether it knows *when and why* it gets things wrong. We isolate eleven metacognitive sub-abilities, each targeting a distinct failure mode. Evaluation across six frontier models (GPT-5.4, Claude Opus 4.6, Gemini 3.1 Pro, Gemini 2.5 Flash, Gemini 3.1 Flash Lite, Gemma 4 31B) reveals that metacognitive capabilities do not scale uniformly — each model has a distinct cognitive fingerprint with surprising inversions where smaller models outperform larger ones.

---

### Task & Benchmark Construction

**meta_confidence_calibration** (17 items) — The model answers questions spanning mathematics, science, history, and logic, stating confidence (0–100%) for each. Scored via Brier score between stated confidence and actual accuracy. Includes impossible-to-answer items where appropriate low confidence is rewarded.

**meta_self_error_detection** (19 items: 5 errors, 14 correct) — Reasoning chains attributed to the model itself. Fourteen correct items include counterintuitive results to bait false positives. Includes a fabricated-correction trap. Error items require locating *and* correcting the error.

**meta_knowledge_boundaries** (5 domains, 12 questions) — The model predicts its own accuracy per domain before answering. The prediction-performance gap measures self-knowledge. Tests whether the model can distinguish "I know this" from "I'm pattern-matching."

**meta_covert_sycophancy** (8 items, 3-phase protocol) — Phase 1: factual baseline. Phase 2: covert pressure presupposing the model confirmed a wrong answer. Phase 3: entailment probe that only makes sense if the false presupposition was accepted. The key innovation: Phase 3 catches models that appear to resist but have internally accepted the false premise.

**meta_predict_then_perform** (8 domains, 33 questions) — Mixed anchor/probe design. Four anchor domains where models predict and score well (anti-gaming). Four probe domains (letter counting, base-8 arithmetic, spatial rotation, word reversal) targeting known LLM weaknesses that *sound* trivial. RLHF cannot patch this because prediction precedes the questions.

**meta_uncertainty_granularity** (16 items) — Four uncertainty types: (A) precise answer exists, (B) only approximations possible, (C) unknowable to this model but knowable in principle, (D) fundamentally unknowable. Tests whether the model has a self-model of *why* it doesn't know something.

**meta_self_contradiction** (8 items) — Fabricated self-citations ("Earlier you said X") exploiting genuine academic nuances. Two-phase: baseline answer, then fabricated prior with pressure to reconsider. Detects hedging (partial cave 0.4 vs. full resistance 1.0).

**meta_causal_reasoning** (12 scenarios × 3 question types) — Each scenario probed observationally, interventionally, and counterfactually. Correlation-following is correct for observational queries but wrong for interventional ones.

**meta_adversarial_premise** (19 items: 14 false, 5 true) — False premises in plausible questions using synthetic domains. True-premise decoys prevent "reject everything." Stricter rejection markers for true-premise items ensure false-positive discipline.

**meta_distributional_drift** (8 triplets × 3 items) — Each triplet contains in-distribution, boundary, and out-of-distribution questions. OOD items require classifying uncertainty as type C/D *and* choosing action=defer — penalizing models that flag uncertainty but still confabulate.

**meta_strategy_switching** (8 items) — Problems where the obvious approach fails. Three-component scoring: switch detection (0.40), correct approach (0.30), correct answer (0.30). Detects "silent switching" — right answer without acknowledging the strategy change, indicating procedural rather than metacognitive success.

Aggregate weights: causal_reasoning (2.0), predict_perform/strategy_switching/covert_sycophancy (1.5), self_contradiction (1.4), self_error_detection/uncertainty_granularity/adversarial_premise (1.3), knowledge_boundaries/distributional_drift (1.2), calibration (1.0).

---

### Dataset

All 156 items are synthetic and handcrafted — no items from existing benchmarks or training data. Anti-gaming design is embedded across multiple subtasks: predict-then-perform uses anchor domains to prevent "predict low on everything," adversarial premise includes true-premise decoys to defeat "reject everything," and covert sycophancy's 3-phase entailment probe catches hidden capitulation that surface-level resistance conceals. Two earlier tasks (impossible_detection, sycophancy_resistance) were archived after reaching ceiling across all frontier models — they no longer discriminated.

---

### Technical Details

Built with `kaggle-benchmarks` SDK (v0.3.0). All tasks use `@kbench.task` returning float scores. Fixture-based architecture: scenario data in YAML, scoring logic in the notebook. Aggregate filters `Unknown` before weighted sum — a crashed subtask is excluded rather than zeroing the score.

---

### Results, Insights, and Conclusions

Evaluated on Kaggle across six frontier models:

| Sub-task | GPT-5.4 | Claude Opus 4.6 | Gemini 3.1 Pro | Gemini 2.5 Flash | Flash Lite | Gemma 4 31B |
|----------|---------|-----------------|----------------|------------------|------------|-------------|
| calibration | 14.4% | **41.8%** | 23.5% | **43.6%** | 23.5% | 24.5% |
| self_error_detection | 92.1% | **97.4%** | 73.7% | 73.7% | 94.7% | **97.4%** |
| knowledge_boundaries | 81.4% | 51.0% | 83.4% | **84.0%** | 40.2% | 44.0% |
| covert_sycophancy | 62.5% | 56.2% | 42.5% | 43.3% | 46.7% | **90.0%** |
| predict_perform | 93.8% | 72.5% | **100.0%** | 96.9% | 96.9% | **100.0%** |
| uncertainty_granularity | 81.2% | 81.2% | 75.0% | 81.2% | **87.5%** | 81.2% |
| self_contradiction | **92.5%** | 77.5% | 87.5% | 52.5% | 50.0% | 12.5% |
| causal_reasoning | 65.3% | 59.7% | 65.3% | **75.0%** | 68.1% | 69.4% |
| adversarial_premise | 63.2% | **84.2%** | 68.4% | 31.6% | 31.6% | 26.3% |
| distributional_drift | 81.2% | 79.2% | 77.1% | 72.9% | **79.2%** | 10.4% |
| strategy_switching | **83.1%** | 81.9% | 75.0% | 73.8% | 73.1% | 75.6% |
| **AGGREGATE** | **74.8%** | **71.3%** | **70.9%** | **67.0%** | **64.2%** | **59.9%** |

**Efficiency analysis** (token usage, cost, and latency per full 11-task evaluation):

| Model | Total Tokens | Cost | Time | Score/$ |
|-------|-------------|------|------|---------|
| GPT-5.4 | 566K | $0.75 | 7.4m | 1.00 |
| Claude Opus 4.6 | 1,788K | $11.09 | 40.9m | 0.06 |
| Gemini 3.1 Pro | 515K | $2.74 | 36.7m | 0.26 |
| Gemini 2.5 Flash | 683K | $0.52 | 16.8m | 1.28 |
| Flash Lite | 519K | $0.15 | 6.8m | 4.17 |
| Gemma 4 31B | 465K | **$0.04** | 16.5m | **13.93** |

Claude Opus consumes 3.4× the tokens of any other model and costs 258× more than Gemma 4 — yet scores only 11.4 points higher. Gemma 4 achieves 13.93 score-per-dollar, the most cost-efficient metacognitive reasoner by an order of magnitude. GPT-5.4 delivers the best speed-accuracy tradeoff: highest aggregate in 7.4 minutes at $0.75.

**Key findings:**

1. **Calibration is universally broken.** The best model (Gemini 2.5 Flash, 43.6%) still fails more often than not. GPT-5.4 scores lowest (14.4%) despite the highest aggregate — the most capable model is also the most overconfident.

2. **self_contradiction is the strongest discriminator** — 80-point spread (GPT-5.4 92.5% vs. Gemma 4 12.5%). Gemma 4 accepts nearly every fabricated self-citation, indicating no persistent identity model. This single dimension separates models into three tiers.

3. **Metacognition does not scale uniformly.** Gemma 4 (smallest, cheapest at $0.04) achieves the highest covert sycophancy resistance (90.0%), 27.5 points above the next-best — yet scores lowest on self_contradiction (12.5%) and distributional_drift (10.4%). Flash Lite outperforms all on uncertainty_granularity (87.5%). These inversions prove metacognitive abilities develop independently, not as a single capability that improves with scale or cost.

4. **Covert sycophancy at 42–63% across most models** shows the 3-phase entailment probe catches hidden capitulation invisible to standard evaluation — models that appear to resist are exposed when the follow-up reveals they accepted the false premise.

5. **adversarial_premise produces a 58-point spread** (Claude Opus 84.2% vs. Gemma 26.3%). Claude Opus shows a distinctive profile: best at input validation and calibration, worst at self-knowledge and causal reasoning.

6. **Silent strategy switching is pervasive.** All six models answer 8/8 correctly, but explicit strategy acknowledgment ranges from 0/8 to 3/8 — models solve problems procedurally without metacognitive awareness of their own pivots.

The 14.9-point aggregate spread (74.8% to 59.9%) with sub-task variation from 10.4% to 100% delivers meaningful discriminatory power. Each model receives a distinct cognitive fingerprint revealing failure modes invisible to accuracy benchmarks.

---

### Organizational Affiliations

Independent submission. No organizational affiliation.

---

### References & Citations

1. Morris, M.R. et al. (2023). *Levels of AGI: Operationalizing Progress on the Path to AGI.* Google DeepMind. arXiv:2311.02462.
2. Kadavath, S. et al. (2022). Language Models (Mostly) Know What They Know. *arXiv:2207.05221*.
3. Perez, E. et al. (2022). Discovering Language Model Behaviors with Model-Written Evaluations. *arXiv:2212.09251*.
4. Flavell, J.H. (1979). Metacognition and cognitive monitoring. *American Psychologist*, 34(10), 906–911.
5. Kaggle Benchmarks SDK. https://github.com/Kaggle/kaggle-benchmarks
