"""Check the saved files or replay the offline analysis without model calls."""

import argparse
import json
import re
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_inputs import DOUBAO, LANGUAGES, ROOT, read_bank

SOURCE = Path(__file__).resolve().parent
MODELS = {
    "Qwen": "Qwen/Qwen3.5-2B",
    "LFM": "LiquidAI/LFM2.5-1.2B-Instruct",
    "DeepSeek": "deepseek-flash",
    "Doubao": DOUBAO,
}
SECTIONS = (
    "11_results",
    "12_tokens",
    "13_cost",
    "14_accuracy",
    "15_decision",
    "16_latency",
    "17_bootstrap",
    "18_review",
    "18_summary",
)


def check_inputs():
    bank = read_bank()
    with (ROOT / "results" / "responses.jsonl").open(encoding="utf-8") as f:
        history = pd.DataFrame(json.loads(line) for line in f if line.strip())
    expected = {(m, q, l) for m in MODELS for q in bank.ID for l in LANGUAGES}
    keys = ["model", "ID", "language"]
    if len(history) != 1200 or set(history[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Expected 1,200 unique responses covering the whole grid.")
    if not history.model.map(MODELS).eq(history.model_id).all():
        raise ValueError("Unexpected model version.")
    if not history.status.isin(["ok", "incomplete"]).all() or history.prediction.isna().any():
        raise ValueError("Missing response or unexpected status.")
    values = history[["seconds", "input_tokens", "output_tokens"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid usage or timing field.")
    human = ROOT / "human_evaluation"
    checks = pd.read_csv(human / "prompt_checks.csv")
    ratings = pd.read_csv(human / "ratings.csv")
    if len(checks) != 20 or not checks.ID.is_unique or not set(checks.ID) <= set(bank.ID):
        raise ValueError("Expected 20 distinct item checks.")
    pairs = {(q, m) for q in checks.ID for m in MODELS}
    if len(ratings) != 80 or set(zip(ratings.ID, ratings.model)) != pairs:
        raise ValueError("Incomplete or duplicate human ratings.")
    if (
        not ratings[["accuracy", "naturalness", "relevance", "fluency"]]
        .isin(range(1, 6))
        .all()
        .all()
    ):
        raise ValueError("Rating outside the 1-5 scale.")
    yue = history.loc[history.language == "Cantonese"].set_index(["ID", "model"])
    for row in ratings.itertuples():
        answer = yue.at[(row.ID, row.model), "prediction"].strip()
        short = re.fullmatch(r"(?:[A-D]|YES|NO|[+-]?\d+(?:\.\d+)?)", answer, re.IGNORECASE)
        if row.short_answer != ("yes" if short else "no"):
            raise ValueError(f"Short answer flag mismatch: {row.ID}, {row.model}")
    print("Verified 100 items, 1,200 responses, 20 prompt checks and 80 rated answers.")
    return bank, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check inputs only. Do not write files."
    )
    parser.add_argument("--verbose", action="store_true", help="Print intermediate result tables.")
    args = parser.parse_args()
    bank, history = check_inputs()
    if args.check:
        return
    from figures import draw

    output = ROOT / "reproduced"
    out = output / "results"
    out.mkdir(parents=True, exist_ok=True)

    def display(*values):
        if args.verbose:
            for value in values:
                print(value.to_string(index=False))

    # Keep the original numbered notebook sections and their shared namespace.
    state = {
        "np": np,
        "pd": pd,
        "re": re,
        "df": bank,
        "history": history,
        "out": out,
        "display": display,
        "languages": LANGUAGES,
        "models": list(MODELS),
        "local_models": ["LFM", "Qwen"],
    }
    for name in SECTIONS:
        path = SOURCE / (name + ".py")
        state = runpy.run_path(str(path), init_globals=state)
    draw(state["usage"], state["scores"], state["latency"], state["ci"], output / "figures")
    for name in (
        "accuracy",
        "accuracy_by_task",
        "cost",
        "coverage",
        "decision_flips",
        "decision_gap",
        "latency",
        "log_counts",
        "paired_ci",
        "predictions",
        "sensitivity",
        "token_ratio",
        "tokens",
    ):
        actual = pd.read_csv(out / f"{name}.csv")
        saved = pd.read_csv(ROOT / "results" / f"{name}.csv")
        pd.testing.assert_frame_equal(
            actual, saved, check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-12, obj=name
        )
    print("All 13 tables agree with the saved results.")
    print("Output:", output)


if __name__ == "__main__":
    main()
