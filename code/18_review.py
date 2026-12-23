def flexible(row):
    if not row.returned or row.status != "ok":
        return np.nan if not row.returned else 0
    if row.valid:
        return row.correct
    text = str(row.prediction).strip()
    if row.Category == "Math":
        if re.fullmatch(r"[\d.,()+*/×÷\s−-]+=\s*[\d.,+-]+", text):
            text = text.rsplit("=", 1)[-1].strip()
    else:
        text = text.rstrip("。.")
    return int(parse_answer(text, row.Category) == row.gold)


data["sensitivity"] = data.apply(flexible, axis=1)
data["at_output_limit"] = data.model.isin(local_models) & data.output_tokens.ge(24)
sensitivity = (
    data.groupby(by)
    .agg(
        n=("correct", "count"),
        strict=("correct", "mean"),
        relaxed=("sensitivity", "mean"),
        local_at_24=("at_output_limit", "sum"),
    )
    .reset_index()
)
save_table(sensitivity, "sensitivity")
save_table(
    data[
        [
            "ID",
            "Category",
            "model",
            "language",
            "Answer",
            "parsed",
            "valid",
            "correct",
            "yes",
            "sensitivity",
            "at_output_limit",
        ]
    ],
    "predictions",
)
display(sensitivity.round(3))
