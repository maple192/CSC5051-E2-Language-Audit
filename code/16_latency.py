latency = (
    received.groupby(by)
    .seconds.agg(n="count", mean_s="mean", median_s="median", p95_s=lambda x: x.quantile(0.95))
    .reset_index()
)
save_table(latency, "latency")
display(latency.round(3))
