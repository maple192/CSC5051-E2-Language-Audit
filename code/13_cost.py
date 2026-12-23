costs = (
    received.groupby(by)
    .agg(
        returned=("ID", "size"),
        priced=("cost_cny", "count"),
        mean_cny=("cost_cny", "mean"),
        sum_cny=("cost_cny", lambda x: x.sum(min_count=1)),
    )
    .reset_index()
)
save_table(costs, "cost")
display(costs.round(6))
print("Estimated API total (CNY):", round(received.cost_cny.sum(min_count=1), 5))
