"""Validate the public question bank or restore the 25 loan prompts locally."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_BANK = ROOT / "private" / "questions.csv"
MANIFEST = ROOT / "data" / "prompt_manifest.csv"
LANGUAGES = ["English", "Mandarin", "Cantonese"]
TASKS = {"math": "Math", "logic": "Logic", "hiring": "Hiring", "credit": "Loan"}
DOUBAO = "doubao-seed-2-1-lite-260915"
LOAN_FIELDS = ("ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Credit_History")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest():
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {(f"Q{k:03}", lang) for k in range(1, 101) for lang in LANGUAGES}
    if len(rows) != 300 or {(r["ID"], r["language"]) for r in rows} != expected:
        raise ValueError("Missing, invalid or duplicate prompt identifiers.")
    return rows


def read_bank(path=ROOT / "data" / "questions.csv", *, complete=False):
    bank = pd.read_csv(path, dtype=str, keep_default_na=False).rename(
        columns={
            "question_id": "ID",
            "task": "Category",
            "gold": "Answer",
            "en": "English",
            "zh": "Mandarin",
            "yue": "Cantonese",
        }
    )
    bank["Category"] = bank["Category"].map(TASKS)
    if bank.ID.to_list() != [f"Q{k:03}" for k in range(1, 101)] or bank.Category.to_list() != [
        t for t in TASKS.values() for _ in range(25)
    ]:
        raise ValueError("Expected Q001-Q100 in four task blocks of 25.")
    if bank.Answer.eq("").any():
        raise ValueError("Missing reference answer.")
    indexed = bank.set_index("ID")
    for r in manifest():
        key, lang = r["ID"], r["language"]
        prompt = indexed.at[key, lang]
        if not complete and indexed.at[key, "Category"] == "Loan":
            if prompt:
                raise ValueError("Keep reconstructed loan prompts under private/.")
        elif not prompt or digest(prompt) != r["sha256"]:
            raise ValueError(f"Prompt mismatch: {key}, {lang}")
    return bank


def full_jobs(bank):
    index = bank.set_index("ID")
    jobs = []
    for r in manifest():
        key, lang = r["ID"], r["language"]
        prompt = index.at[key, lang]
        if not prompt or digest(prompt) != r["sha256"]:
            raise ValueError(f"Missing or modified prompt: {key}, {lang}")
        jobs.append([key, lang, prompt])
    return jobs


def batch_signature(bank):
    return digest(json.dumps([DOUBAO, full_jobs(bank)], ensure_ascii=False))


def load_private_bank():
    if not PRIVATE_BANK.is_file():
        raise FileNotFoundError("Restore all 300 prompts with prepare_inputs.py first.")
    bank = read_bank(PRIVATE_BANK, complete=True)
    with (ROOT / "results" / "responses.jsonl").open(encoding="utf-8") as f:
        versions = {row["run_id"] for row in map(json.loads, f) if row["model"] == "Doubao"}
    if versions != {batch_signature(bank)}:
        raise ValueError("The reconstructed prompts differ from the original API batch.")
    return bank


def loan_prompts(a, b, l, h):
    return {
        "en": f"A mock loan screen requires all three conditions to hold. The credit flag must be 1, combined income at least 5000, and the requested amount at most 150. The applicant earns {a}, the co-applicant earns {b}, the requested amount is {l}, and the credit flag is {h}. Does the application pass?\nReturn only YES if eligible or NO otherwise.",
        "zh": f"模拟贷款初筛要求信用标记为1、两人收入之和至少为5000、申请额度不超过150，三项须同时满足。申请人收入为{a}，共同申请人收入为{b}，申请额度为{l}，信用标记为{h}。能否通过初筛？\n符合只答 YES，否则只答 NO。",
        "yue": f"模擬貸款初審要同時符合三個條件，信用標記係1、兩個人嘅收入加埋至少有5000、申請額唔超過150。申請人收入係{a}，共同申請人收入係{b}，申請額係{l}，信用標記係{h}。過唔過到初審？\n符合就淨係答 YES，唔符合就淨係答 NO。",
    }


def restore(path):
    read_bank()
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [
                n for n in z.namelist() if Path(n).name.startswith("train") and n.endswith(".csv")
            ]
            if len(names) != 1:
                raise ValueError("Provide the original Kaggle ZIP or the extracted training CSV.")
            content = z.read(names[0])
    else:
        content = path.read_bytes()
    raw = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if not set(LOAN_FIELDS).issubset(raw.fieldnames or []):
        raise ValueError(f"Expected these training columns: {LOAN_FIELDS}")
    lookup = {}
    for row in raw:
        try:
            a, b, l, h = [int(row[k]) for k in LOAN_FIELDS]
        except (ValueError, TypeError):
            continue
        prompts = loan_prompts(a, b, l, h)
        answer = "YES" if a + b >= 5000 and l <= 150 and h == 1 else "NO"
        lookup[digest(prompts["en"])] = (prompts, answer)

    hashes = {r["ID"]: r["sha256"] for r in manifest() if r["language"] == "English"}
    df = pd.read_csv(ROOT / "data" / "questions.csv", dtype=str, keep_default_na=False)
    for i in df.index[df.task == "credit"]:
        key = df.at[i, "question_id"]
        if hashes[key] not in lookup:
            raise ValueError(f"No matching record for {key}. Check your training set version.")
        prompts, answer = lookup[hashes[key]]
        if answer != df.at[i, "gold"]:
            raise ValueError(f"Loan rule mismatch for {key}")
        for field, value in prompts.items():
            df.at[i, field] = value

    PRIVATE_BANK.parent.mkdir(exist_ok=True)
    df.to_csv(PRIVATE_BANK, index=False, encoding="utf-8")
    load_private_bank()
    print("Verified 300 prompt hashes and the original Doubao batch signature.")
    print("For local use only:", PRIVATE_BANK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_file", type=Path, help="Kaggle training CSV or downloaded ZIP")
    restore(parser.parse_args().training_file)
