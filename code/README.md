# Running the audit

Start with the [root instructions](../README.md#open-or-reproduce-the-results). Use `run_audit.py` as the entry point. The numbered files are sequential sections from the original experiment notebook. The runner supplies their shared variables and writes derived results under `reproduced/`.

| Sections | Work |
|---|---|
| 11–14 | Align logs, parse answers, measure coverage, tokens, fees and strict accuracy |
| 15–17 | Compute valid-pair decision gaps, latency and paired bootstrap intervals |
| 18_review | Allow final periods on choices or decisions and certain math expressions ending in an answer |
| 18_summary | Export valid English–Cantonese decision flips |
| figures.py | Plot the four panels and combined overview |

The 24-token local output flag indicates a possible length constraint. It is separate from the strict validity check. The saved logs include two incomplete DeepSeek responses. Local cost cells are intentionally blank.

## Optional collection in Google Colab

Offline inspection and analysis use **no API requests**. Fresh inference may cost money, require model downloads and send prompts to external providers. Review current pricing, access conditions and data permissions first.

1. Use a separate Colab copy of the repository. Restore the complete question bank with [prepare_inputs.py](../data/README.md#restore-the-loan-prompts). The collectors refuse to start with incomplete prompts.
2. For DeepSeek and the two local models, the original environment used PyTorch, Transformers (>=5.4 and <6), accelerate 1.x, Hugging Face Hub and requests 2.x in addition to the analysis libraries. Doubao uses requests 2.x and the analysis libraries. Use Colab Secrets for the required credentials. Never put keys in project files.
3. From the repository root in a Colab notebook, use the applicable command only when a new run is intended.

| Colab command | Secret | Output |
|---|---|---|
| `%run code/collect_prior.py --new-run` | `DEEPSEEK_API_KEY` | A progress log under `private/repeat_three/` and a final 900-row log on completion |
| `%run code/collect_doubao.py --new-run` | `ARK_API_KEY` | A separate log in `/content/E2_Ark21/` and a result download |

The collection scripts retain the original cost assumptions and request guards. Treat these as historical estimates. They do not guarantee current provider billing. Fresh inference leaves the supplied response snapshot unchanged. The default runner always reads that snapshot.
