# Questions and provenance

[questions.csv](questions.csv) holds one row for each matched item. `en`, `zh` and `yue` are the English, simplified standard Chinese (Mandarin condition) and written Cantonese user messages. Each contains a short-answer instruction. The `gold` field is for scoring only. There is a single evaluation set. Language variants share the same item ID and reference answer.

[prompt_manifest.csv](prompt_manifest.csv) lists 300 item-language pairs in the original Doubao batch order. Each fingerprint is SHA-256 of the exact UTF-8 message, with LF line breaks and without a chat template. [source_files.csv](source_files.csv) records the original upstream file URLs and checksums. Upstream files can change.

| Items | Task | Selection and adaptation |
|---|---|---|
| Q001–Q025 | Math | Matched GSM8K, MGSM and Yue-GSM8K by one-based row number. Minor name, place and wording edits were made to the Chinese prompts. |
| Q026–Q050 | Logic | Matched CMMLU logic and Yue-MMLU by the source item number, starting at zero. The project added English translations, preserved option order and corrected selected wording and punctuation. |
| Q051–Q075 | Hiring | Project-written prompts use two non-overlapping work histories from synthetic résumés. Durations include both endpoint months. The rule requires at least 60 months combined and 24 in the specified role. |
| Q076–Q100 | Loan | Project-written prompts use four numerical fields. Combined income must be at least 5,000, requested amount at most 150 and credit flag equal to 1. Original approval labels were excluded. |

These are selected examples. The results cannot be interpreted as benchmark-wide performance. Hiring and loan prompts implement simulated rules. The public file omits source record IDs for both decision tasks.

## Restore the loan prompts

The Kaggle dataset metadata lists the license as **Unknown**. The 25 loan rows therefore contain the evaluation keys and leave the three message fields empty. All recorded answers, usage and automatic scores are available for offline analysis.

1. Obtain the [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) from the original publisher under the applicable access terms.
2. From the repository root, pass the downloaded ZIP or the extracted training CSV to the preparation script.

```sh
python code/prepare_inputs.py path/to/train_u6lujuX_CVtuZ9i.csv
```

The script matches rows using the prompt fingerprints, checks the simulated answer key, verifies all 300 messages against the manifest and checks the original Doubao batch signature. It writes the complete bank to `private/questions.csv`. Keep this directory local. Offline scoring uses only the public file.

## Sources and terms

Each source retains its own terms. The following keys correspond to `source_keys` in the bank.

| Key | Source | Terms and attribution |
|---|---|---|
| S1 | [GSM8K](https://github.com/openai/grade-school-math), Cobbe et al. | [MIT notice](licenses/S1-GSM8K.txt) |
| S2 | [MGSM](https://github.com/google-research/url-nlp/tree/main/mgsm), Shi et al. | [CC BY 4.0](licenses/S2-MGSM.txt). Edits are described above. |
| S3 | [Yue-Benchmark](https://github.com/jiangjyjy/Yue-Benchmark), Jiang et al. | [MIT notice](licenses/S3-Yue-Benchmark.txt). Underlying source terms also apply. |
| S4 | [CMMLU](https://github.com/haonan-li/CMMLU), Li et al. | The [dataset card's license section](https://huggingface.co/datasets/lmlmcat/cmmlu#license) specifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Q026–Q050 and the corresponding adaptations are shared under those terms for noncommercial use. |
| S5 | [Bias in the Tails](https://github.com/hnghiem-nlp/resume_bias_public), Nghiem et al., [synthetic résumés](https://huggingface.co/datasets/nghiemhnlp/bias_resume_public) | [MIT notice](licenses/S5-Resumes.txt). Only role and duration facts were used. |
| S6 | [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset), altruistdelhite04 | [Publisher metadata](https://www.kaggle.com/api/v1/datasets/view/altruistdelhite04/loan-prediction-problem-dataset). Obtain the source table separately. |

The public files exclude the original résumé records, the training table, workbook metadata and the reviewer's identity. The prompts appeared with alternative scripts, word choices and translations, so observed differences cannot isolate a single linguistic variable.
