# List model-item pairs with different valid English and Cantonese decisions.
flips = (
    data[data.yes.notna()]
    .pivot(index=["model", "Category", "ID", "Answer"], columns="language", values="parsed")
    .reindex(columns=list(languages))
    .dropna(subset=["English", "Cantonese"])
)
changed = flips[flips.English.ne(flips.Cantonese)].reset_index()
save_table(changed, "decision_flips")
