pairs = [("English", "Cantonese"), ("English", "Mandarin"), ("Mandarin", "Cantonese")]


def matched(block, metric, base, other):
    matrix = block.pivot(index=["Category", "ID"], columns="language", values=metric)
    return matrix.reindex(columns=[base, other]).dropna().sort_index()


def token_table(frame):
    rows = []
    for m, block in frame.groupby("model"):
        for base, other in pairs:
            x = matched(block, "input_tokens", base, other)
            if x.empty:
                continue
            a, b = x.mean()
            rows.append([m, other + "/" + base, len(x), a, b, b / a, (b / a - 1) * 100])
    return pd.DataFrame(
        rows,
        columns=["model", "ratio", "n", "base_mean", "other_mean", "token_ratio", "change_pct"],
    )


tokens = token_table(received)
usage = (
    received.groupby(by)
    .agg(
        n=("ID", "size"),
        input_mean=("input_tokens", "mean"),
        output_mean=("output_tokens", "mean"),
        input_sum=("input_tokens", "sum"),
        output_sum=("output_tokens", "sum"),
    )
    .reset_index()
)
save_table(usage, "tokens")
save_table(tokens, "token_ratio")
display(usage.round(2), tokens.round(3))
