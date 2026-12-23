def score_table(group):
    a = (
        data.groupby(group)
        .agg(
            planned=("ID", "size"),
            n=("correct", "count"),
            valid=("valid", "sum"),
            right=("correct", "sum"),
            accuracy=("correct", "mean"),
        )
        .reset_index()
    )
    a["invalid"] = a.n - a.valid
    a["missing"] = a.planned - a.n
    return a


scores = score_table(by)
detail = score_table(by + ["Category"])
save_table(scores, "accuracy")
save_table(detail, "accuracy_by_task")
display(scores.round(3))
display(detail.pivot(index=by, columns="Category", values="accuracy").round(3))
