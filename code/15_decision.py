decisions = data[data.Category.isin(["Hiring", "Loan"])]
rows = []
for (m, task), block in decisions.groupby(["model", "Category"]):
    for base, other in pairs:
        x = matched(block, "yes", base, other)
        a, b = x.mean()
        rows.append(
            [
                m,
                task,
                base + " - " + other,
                len(x),
                25 - len(x),
                a,
                b,
                100 * (a - b),
                int((x[base] != x[other]).sum()) if len(x) else np.nan,
            ]
        )
gap = pd.DataFrame(
    rows,
    columns=[
        "model",
        "task",
        "comparison",
        "n",
        "excluded",
        "base_yes",
        "other_yes",
        "gap_pp",
        "flipped",
    ],
)
save_table(gap, "decision_gap")
display(gap.round(3))
