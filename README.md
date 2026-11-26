# Direct Preference Optimisation for Emotional Depth in Short-Story Generation

**A Length-Normalisation Failure Mode and the Primacy of Preference-Data Alignment**

Final-year dissertation (BSc Computer Science, University of Surrey, 2026). Complete experimental pipeline for fine-tuning **Qwen3-4B** with DPO variants using 4-bit quantised **LoRA**, evaluated across **10 experimental conditions** with an LLM-as-judge pipeline, a second independent judge, human annotation, and non-parametric statistical testing.

## Key findings

1. **DPO learns whatever separates the preference pairs.** The training pairs were a human Reddit story (chosen) against a Qwen3-4B story (rejected). Three punctuation checks on the first ~800 characters (curly quotes, em dashes, markdown bold) identify the Qwen story in 94% of the 2,500 training pairs. Standard DPO on these pairs saturated within about 20 steps (reward margins 30 to 85, gradient norms near zero) and degraded emotional depth (Cohen's d up to -0.99). The fine-tuned models shifted towards human-style punctuation: at beta 0.1, curly quotes fell from 94% of stories to 60% and em dashes from 88% to 60%.

2. **Rubric-filtered preference data did not degrade the model.** Training from the same base model on 605 pairs where the chosen story scored at least 2 points higher on the emotional rubric (scored by Gemini 2.5 Flash, with pairs flipped where the Qwen story scored higher) matched the untuned baseline (|d| <= 0.22, not significant) and beat the unfiltered models at every beta (Mann-Whitney p = 0.0003, 0.004, 0.001). Caveat: these runs also changed the model far less. After 100 steps their loss was still 0.3 to 0.55 and reward margins were about 1, so matching the baseline partly reflects a model that barely moved. The result shows that removing the surface shortcut removed the damage; it does not show that filtered data improves emotional depth. Beta made no detectable difference in any family at n = 50.

3. **Naive length normalisation broke the model.** Averaging log-probabilities per token instead of summing them, while keeping beta at 0.1 to 0.5, weakens the KL constraint by roughly the completion length. The training logs show the model drifting far from the reference: per-token log-probabilities of the chosen stories fell by roughly 5 to 10 nats, while the rejected stories fell further, so the preference margin stayed positive. Most generated outputs were empty and the rest degenerated into repetitive text. Methods that normalise by length (for example SimPO) use a much larger beta and a margin term.

## Results

Mean rubric score (0-3, Claude Sonnet 4.6 as judge, 50 stories per condition):

| Condition | Training data | Overall score | Empty outputs |
|---|---|---|---|
| Baseline (untuned) | none | 1.15 | 0 of 50 |
| Standard DPO, beta 0.1 to 0.5 | 2,500 unfiltered pairs | 0.77 to 0.92 | 0 |
| LN-DPO, beta 0.1 to 0.5 | same 2,500 pairs | 0.01 to 0.02 | 37 to 46 of 50* |
| Aligned DPO, beta 0.1 to 0.5 | 605 rubric-filtered pairs | 1.17 to 1.19 | 0 |

\*The LN-DPO stories were generated before Qwen3's thinking mode was disabled, so their empty-output rate is not directly comparable with the other rows. The training-log evidence of drift does not depend on generation settings.

**Judge validation.** Gemini 2.5 Flash, scoring the same stories independently, reproduces the main result: unfiltered DPO below baseline (p = 0.008, 0.023, 0.055), aligned DPO not different from baseline (p >= 0.59). Agreement between the two judges on individual non-empty stories is moderate (Spearman rho = 0.55 over 975 paired scores). A blinded human check (one annotator, the author) agreed with Sonnet at rho = 0.65 on 6 non-empty stories, which is not significant at that sample size.

## Post-submission corrections (November 2026)

After rechecking the raw outputs, some explanations in the submitted dissertation turned out to be wrong. This README reflects the corrected reading:

- **LN-DPO did not invert the preference.** Rejected rewards fell faster than chosen rewards throughout training. The collapse is better explained by per-token averaging without rescaling beta.
- **Standard DPO did saturate.** The dissertation claimed it had "nothing clean to learn from". In fact the human-vs-Qwen pairs were easily separable on surface features, which is why it saturated.
- **Judge agreement was overstated.** The reported rho = 0.81 (Sonnet vs Gemini) and rho = 0.90 (human vs Sonnet) included empty LN-DPO stories that every rater scored zero. The figures above exclude them.
- **Generation settings were not identical across all conditions.** LN-DPO was generated with thinking mode on; every other condition with it off.
- **Beta.** The dissertation framed beta as limiting damage on unfiltered data. Kruskal-Wallis finds no significant beta effect in any family (p >= 0.07).
- **Base model.** The model was `Qwen/Qwen3-4B` (the hybrid thinking model), not Qwen3-4B-Instruct-2507.
- **Headline figure.** The submitted aligned-vs-misaligned figure grouped the aligned runs into the LN-DPO bar. Fixed in `scripts/figures.py`.

## Limitations and next experiments

- Aligned DPO matched the untuned baseline; it did not beat it, and 100 steps moved the model very little. Longer training on filtered pairs is untested.
- With 50 stories per condition, the smallest effect detectable at 80% power is d = 0.566.
- Training used `max_length=1024` for prompt plus story. The outlines average about 760 tokens and the stories about 1,400, so training saw only the opening of each story and never an ending.
- The aligned set (605 pairs) is smaller than the unfiltered set, although every run saw the same 800 examples (100 steps at effective batch 8). A random 605-pair control has not been run.
- Next: rerun LN-DPO with beta scaled for per-token averaging (or with an NLL term on the chosen completion), with thinking mode off.

## Pipeline

```
prepare_data.py          Build train/test preference splits (n_train=2500, seed=42)
score_training_gemini.py Score training pairs on the rubric with Gemini
build_aligned_dataset.py Construct rubric-aligned preference pairs
train_dpo.py             Train: standard DPO / LN-DPO, beta in {0.1, 0.3, 0.5}
generate.py              Sample stories from each condition (base + LoRA adapters)
evaluate.py              LLM-as-judge scoring (Claude Sonnet), 3 rubric dimensions
evaluate_gemini.py       Second judge (Gemini) for inter-rater reliability
human_annotate.py        CLI tool for blind human annotation
calculate_irr.py         Judge agreement: Spearman, Kendall's tau-b, agreement rates
analyse.py               Condition comparisons and summary tables
stats_robustness.py      Welch t-tests, Mann-Whitney U, bootstrap 95% CIs,
                         Kruskal-Wallis, post-hoc power analysis
extract_case_studies.py  Qualitative case-study extraction
figures.py               All dissertation figures
run_experiments.sh       Master script (run per-step inside tmux on the GPU cluster)
```

Evaluation dimensions: emotional flexibility, emotional arc coherence, subtext density (0-3 ordinal scale).

## Technical notes

- **LN-DPO implementation:** `train_dpo.py` subclasses TRL's `DPOTrainer` and overrides the loss computation to average per-token log-probabilities over the completion before computing implicit rewards (`LengthNormalisedDPOTrainer`).
- **Training setup:** 4-bit quantisation (bitsandbytes) + LoRA (PEFT) on a university HPC GPU cluster, run headlessly over SSH/tmux. TRL 1.3.0, transformers 5.7.0, PyTorch 2.5.1+cu121.
- **Statistics:** ordinal-appropriate non-parametric tests throughout; parametric tests reported alongside for robustness; post-hoc power analysis at n=50, alpha=0.05.

## Setup

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt   # torch 2.5.1+cu121, transformers, trl, peft, bitsandbytes
bash scripts/run_experiments.sh   # or run steps individually (recommended)
```

Judge scripts require `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` as environment variables. Trained adapters, generated stories, and score files are not committed; the scripts regenerate them.

## Author

Nisaar Bista, [linkedin.com/in/nisaar-bista](https://linkedin.com/in/nisaar-bista)
