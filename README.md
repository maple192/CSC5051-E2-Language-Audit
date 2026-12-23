# Do All Languages Cost the Same?

**CSC5051 · E2** | The Chinese University of Hong Kong, Shenzhen

How does asking the same question in English, Mandarin or Cantonese change the input length, response time, accuracy and decisions of four language models? This repository contains 100 matched questions, 1,200 saved responses and a Cantonese native-speaker review. Each language uses the same answer key. The tasks cover math, logic, mock hiring and mock loan screening, with 25 questions each.

[Question bank and data access](data/README.md) · [Results](results/) · [Human evaluation](human_evaluation/README.md) · [Notebook](notebooks/E2_four_models.ipynb)

![Mean input tokens, strict accuracy, 95th percentile latency and paired English minus Cantonese decision gaps](figures/four_models.png)

## Key results

| Model | English accuracy | Mandarin accuracy | Cantonese accuracy | Change in input tokens, Cantonese vs. English | Hiring YES gap, English minus Cantonese |
|---|---:|---:|---:|---:|---:|
| Qwen | 49% | 39% | 36% | +6.8% | +80 pp |
| LFM | 43% | 27% | 13% | +36.6% | −6.25 pp |
| DeepSeek | 88% | 81% | 77% | +10.1% | +52 pp |
| Doubao | 81% | 81% | 84% | +14.0% | +4 pp |

Accuracy includes all 100 items per cell. The final column measures percentage points (pp) among valid pairs. LFM supplied 16 valid hiring pairs and no valid loan pairs. The other models supplied 25 pairs per task. Across both simulated tasks, 50 of 166 valid English–Cantonese pairs changed decisions. These results describe this sample and do not establish real-world discrimination.

## Open or reproduce the results

The [saved CSVs](results/) and [figures](figures/) are ready to inspect. To use the notebook, open the entire repository in Jupyter and run [E2_four_models.ipynb](notebooks/E2_four_models.ipynb). Its default mode shows the saved results. The last cell offers an optional offline replay.

For the command line, use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python code/run_audit.py --check
```

The check validates the input grid, available prompt fingerprints, model identifiers, usage fields and human review coverage. It writes no results. To reproduce the main statistics and five plots from saved responses, run

```sh
python code/run_audit.py
```

The script writes to `reproduced/results/` and `reproduced/figures/` and compares all 13 tables against the supplied CSVs. Add `--verbose` to print intermediate tables. After package installation, both commands work offline with no model downloads, GPU, API keys or charges. Python dependencies are pinned in [requirements.txt](requirements.txt).

**Input access.** The public bank includes all 100 answer keys and full trilingual prompts for 75 items. The 25 loan items use a [local reconstruction step](data/README.md#restore-the-loan-prompts) for fresh inference. The saved responses suffice for all offline metrics, including loan decisions.

## What the files contain

| Location | Contents |
|---|---|
| [data/](data/) | Matched questions, answer keys, ordering, prompt hashes, provenance and third-party notices |
| [code/](code/) | Input preparation, original collection procedures, scoring, bootstrap intervals and figures |
| [results/responses.jsonl](results/responses.jsonl) | One record per model, item and language. Includes model output, usage, latency and available cost estimates |
| [results/predictions.csv](results/predictions.csv) | Parsed predictions, validity, correctness and sensitivity flags. Join to the response log on `model`, `ID`, `language` |
| [figures/](figures/) | Four individual plots and their combined overview |
| [human_evaluation/](human_evaluation/) | De-identified prompt checks and 1–5 ratings, kept separate from automatic scoring |
| [notebooks/](notebooks/) | A notebook that reads these same files, without a second embedded dataset |

## Models and collection settings

| Model | Recorded identifier | Inference | Output cap |
|---|---|---|---:|
| Qwen | `Qwen/Qwen3.5-2B` | Colab CPU, float32 | 24 tokens |
| LFM | `LiquidAI/LFM2.5-1.2B-Instruct` | Colab CPU, float32 | 24 tokens |
| DeepSeek | `deepseek-flash` | Chat API | 128 tokens |
| Doubao | `doubao-seed-2-1-lite-260915` | Ark Chat API | 128 tokens |

Each prompt started a fresh conversation. Local generation used greedy decoding. The APIs used temperature 0, thinking disabled and up to three concurrent requests. Input counts include formatting and answer instructions. Latency includes network waiting for APIs and generation time for local models. Model loading and waiting between retries were excluded. Compare languages within each model because hardware, platforms and output caps differ.

The local runs recorded PyTorch 2.14.1+cpu. Model revisions were not pinned, and API aliases may change. The saved logs preserve the observed outputs. Exact timestamps and budget reservations were removed from the public copy. The Doubao run identifier is a digest of the model and ordered prompts.

**Optional fresh inference may incur charges.** Only the separate collection scripts use model services. See [collection instructions](code/README.md) for additional dependencies and credentials.

## How to read the tables

- [Accuracy](results/accuracy.csv) and [per-task scores](results/accuracy_by_task.csv) use one number, one A–D letter or a YES/NO answer. An invalid response or an incomplete request counts as incorrect. Of the 1,200 records, 132 failed strict validation. See [coverage](results/coverage.csv), [log counts](results/log_counts.csv) and [relaxed scoring](results/sensitivity.csv).
- [Token ratios](results/token_ratio.csv) divide the matched mean input counts in the order shown. [Usage](results/tokens.csv) includes outputs. [Latency](results/latency.csv) reports mean, median and 95th percentile in seconds.
- [Cost](results/cost.csv) reports estimates in CNY, with blank local CPU costs. Rates per million uncached input, cached input and output tokens were (2, 0.04, 8) for DeepSeek with the recorded off-peak factor of 0.5, and (0.80, 0.16, 2.70) for Doubao. These are historical estimation assumptions. No invoice reconciliation was performed.
- [Decision gaps](results/decision_gap.csv) use valid YES/NO pairs only. Differences follow the displayed subtraction order. A blank estimate means no valid pairs. [Decision flips](results/decision_flips.csv) lists individual English–Cantonese disagreements.
- [Paired 95% intervals](results/paired_ci.csv) use 10,000 bootstrap samples with seed 5051. Sampling preserves item pairs within task. Intervals reflect variation across sampled items. They exclude model rerun variability, language-equivalence uncertainty and multiple-comparison adjustments.

The project received generative AI assistance with question preparation, translation, programming, debugging and documentation. See the [source and licensing notes](data/README.md#sources-and-terms) before reusing the data.
