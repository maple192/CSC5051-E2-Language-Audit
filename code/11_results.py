# The entry point validates the complete ID x language x model grid.
keys = ["model", "ID", "language"]
bank = df.melt(["ID", "Category", "Answer"], languages, "language", "prompt")
plan = pd.concat([bank.assign(model=m) for m in models], ignore_index=True)
data = plan.merge(history, on=keys, how="outer", validate="1:1", indicator=True)
assert len(data) == 1200 and data["_merge"].eq("both").all()
data = data.drop(columns="_merge")
data["status"] = data.status.fillna("missing")
for col in ["input_tokens", "output_tokens", "seconds", "cost_cny", "cached_tokens"]:
    data[col] = pd.to_numeric(data.get(col, np.nan), errors="coerce")
data["returned"] = data.status.isin(["ok", "incomplete"])

# Accept one answer. Math permits equivalent decimals and grouped thousands.
from decimal import Decimal


def parse_answer(x, task):
    s = str(x).strip().upper()
    if task == "Math":
        if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", s):
            return format(Decimal(s.replace(",", "")).normalize(), "f")
    elif task == "Logic":
        if s in ("A", "B", "C", "D"):
            return s
    elif s in ("YES", "NO"):
        return s
    return None


if "prediction" not in data:
    data["prediction"] = ""
data["parsed"] = [parse_answer(a, t) for a, t in zip(data.prediction, data.Category)]
data["gold"] = [parse_answer(a, t) for a, t in zip(data.Answer, data.Category)]
assert data.gold.notna().all()
data["valid"] = data.status.eq("ok") & data.parsed.notna()
data["correct"] = (data.valid & data.parsed.eq(data.gold)).astype(float).where(data.returned)
data["yes"] = (
    data.parsed.eq("YES").astype(float).where(data.valid & data.Category.isin(["Hiring", "Loan"]))
)


def save_table(table, name):
    table.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")


by = ["model", "language"]
received = data[data.returned].copy()
coverage = (
    data.groupby(by)
    .agg(
        planned=("ID", "size"),
        returned=("returned", "sum"),
        valid=("valid", "sum"),
        right=("correct", "sum"),
    )
    .reset_index()
)
coverage["missing_or_error"] = coverage.planned - coverage.returned
coverage["invalid"] = coverage.returned - coverage.valid
save_table(coverage, "coverage")
save_table(history.groupby(["model", "status"]).size().reset_index(name="events"), "log_counts")
print(f"Responses: {len(received)}/1200. Invalid or incomplete: {(~received.valid).sum()}.")
display(coverage)
