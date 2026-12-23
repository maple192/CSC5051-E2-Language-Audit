rng = np.random.default_rng(5051)
B = 10000


def paired_ci(x, ratio=False, scale=1):
    a = x.to_numpy(float)
    groups = x.groupby(level="Category").indices.values()
    idx = np.hstack([rng.choice(g, (B, len(g)), replace=True) for g in groups])

    def stat(z):
        return z[..., 1] / z[..., 0] if ratio else (z[..., 0] - z[..., 1]) * scale

    estimate = stat(a.mean(axis=0))
    boot = stat(a[idx].mean(axis=1))
    lo, hi = np.quantile(boot, [0.025, 0.975]) if len(x) > 1 else (np.nan, np.nan)
    return estimate, lo, hi


def comparisons(frame):
    rows = []
    for m in ["DeepSeek", "LFM", "Qwen", "Doubao"]:
        g = frame[frame.model.eq(m)]
        if g.empty:
            continue
        blocks = [("All", g), *g.groupby("Category")]
        for task, block in blocks:
            metrics = ["correct"]
            if task == "All":
                metrics += ["input_tokens", "seconds", "cost_cny"]
            if task in ("Hiring", "Loan"):
                metrics += ["yes"]
            for base, other in pairs:
                for field in metrics:
                    x = matched(block, field, base, other)
                    if x.empty:
                        continue
                    ratio = field == "input_tokens"
                    label = other + "/" + base if ratio else base + " - " + other
                    unit = {"input_tokens": "ratio", "seconds": "s", "cost_cny": "CNY"}.get(
                        field, "pp"
                    )
                    vals = paired_ci(x, ratio, 100 if unit == "pp" else 1)
                    rows.append([m, task, field, label, unit, len(x), *vals])
    return pd.DataFrame(
        rows,
        columns=["model", "task", "metric", "contrast", "unit", "n", "estimate", "lo95", "hi95"],
    )


ci = comparisons(received)
save_table(ci, "paired_ci")
main = ci[ci.contrast.isin(["English - Cantonese", "Cantonese/English"])]
display(main[main.task.eq("All") | main.metric.eq("yes")].round(6))
