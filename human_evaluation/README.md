# Cantonese native-speaker evaluation

The review covered five questions from each of the four tasks. The same 20 items appear in both CSVs. The files contain one set of native-speaker judgments. They support descriptive summaries. Inter-rater agreement cannot be estimated from these data.

- [prompt_checks.csv](prompt_checks.csv) records whether the three versions preserved the same meaning and whether the Cantonese wording sounded natural. All 20 checks passed both criteria. The Q004 wording suggestion is recorded in English. The original tested prompts were preserved.
- [ratings.csv](ratings.csv) contains 80 responses with four 1–5 ratings each. Model identities were visible in the fixed order Qwen, LFM, DeepSeek and Doubao. Join by `ID` and `model` to [the response log](../results/responses.jsonl) after selecting `language = Cantonese`.

| Dimension | 1 | 3 | 5 |
|---|---|---|---|
| Accuracy | Incorrect or unjudgeable | Partly correct or incomplete | Matches the reference in meaning |
| Naturalness | Unidiomatic wording | Understandable but awkward | Idiomatic Cantonese |
| Relevance | Off topic | Partially addresses the task | Directly addresses the task |
| Fluency | Fragmented or hard to follow | Some repetition or rough transitions | Smooth and clear |

Scores 2 and 4 are intermediate judgments. Human accuracy is a judgment of meaning. Automated accuracy additionally requires the specified short-answer format.

**Short answers.** The instructions called for language ratings to be marked inapplicable for bare numbers, option letters and YES/NO replies. The returned sheet assigned 5 for both naturalness and fluency on all 63 such replies. The raw scores remain unchanged. The added `short_answer` flag identifies them so that readers can exclude them from language-quality analysis. Review the remaining 17 answers individually for assessable Cantonese text, since some are formulas or contain English. Accuracy and relevance can be inspected for all 80 responses.
