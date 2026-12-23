"""Recreate the published charts from the same tables as the audit."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def draw(usage, scores, latency, ci, out):
    out.mkdir(parents=True, exist_ok=True)
    order = ["Qwen", "LFM", "DeepSeek", "Doubao"]
    languages = ["English", "Mandarin", "Cantonese"]
    colors = ["#2F486F", "#398777", "#CF873F"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9caabd",
            "text.color": "#182635",
            "ytick.color": "#23344A",
            "xtick.color": "#23344A",
            "axes.titlepad": 12,
        }
    )

    def panel(ax, i):
        x = np.arange(len(order))
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        if i < 3:
            frame, field, scale, title, fmt = [
                (usage, "input_mean", 1, "Mean input tokens", "%.1f"),
                (scores, "accuracy", 100, "Strict accuracy (%)", "%.0f"),
                (latency, "p95_s", 1, "P95 latency (seconds)", "%.2f"),
            ][i]
            v = (
                frame.pivot(index="model", columns="language", values=field).loc[order, languages]
                * scale
            )
            ax.grid(axis="y", color="#e2e7ed", lw=0.7)
            for j, lang in enumerate(languages):
                arr = ax.bar(x + (j - 1) * 0.267, v[lang], 0.267, label=lang, color=colors[j])
                ax.bar_label(arr, fmt=fmt, padding=3, fontsize=9.2)
            ax.set_xticks(x, order)
            ax.set_ylim(0, 120 if i == 1 else float(v.max().max()) * 1.27)
            if i == 1:
                ax.set_yticks([0, 20, 40, 60, 80, 100])
            else:
                ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10], prune="upper"))
            ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=10, handlelength=1.45)
            ax.set_title(title, fontsize=14, fontweight="medium")
        else:
            ax.axvline(0, ls="--", lw=1.2, color="#8a95a2")
            ax.grid(axis="x", color="#e2e7ed", lw=0.7)
            ax.set_yticks(x, order)
            ax.set_ylim(len(x) - 0.44, -0.93)
            ax.set_xlim(-106, 106)
            ax.set_xticks([-100, -75, -50, -25, 0, 25, 50, 75, 100])
            for j, task in enumerate(["Hiring", "Loan"]):
                col = colors[2 * j]
                ax.plot([], [], color=col, marker="o", label=task + " (95% CI)", lw=1.6)
                for k, m in enumerate(order):
                    y = k + (j - 0.5) * 0.35
                    row = ci[
                        (ci.model == m)
                        & (ci.task == task)
                        & (ci.metric == "yes")
                        & (ci.contrast == "English - Cantonese")
                    ]
                    if row.empty:
                        ax.text(3, y, "N/A", va="center", color=col, fontsize=10)
                        continue
                    r = row.iloc[0]
                    if pd.notna(r.lo95):
                        ax.hlines(y, r.lo95, r.hi95, color=col, lw=1.9)
                        ax.vlines([r.lo95, r.hi95], y - 0.06, y + 0.06, color=col, lw=1.5)
                    ax.scatter(
                        r.estimate, y, s=42, color=col, edgecolor="white", linewidth=0.6, zorder=3
                    )
                    xx = r.lo95 if pd.notna(r.lo95) else r.estimate
                    yy = r.hi95 if pd.notna(r.hi95) else r.estimate
                    pos, ha = (yy + 3, "left") if yy < 80 else (xx - 3, "right")
                    ax.text(
                        pos,
                        y,
                        f"{r.estimate:+.1f}" if abs(r.estimate) > 0.049 else "0.0",
                        ha=ha,
                        va="center",
                        color=col,
                        fontsize=9.5,
                    )
            ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=10)
            ax.set_title(
                "YES rate gap · English minus Cantonese (pp)", fontsize=14, fontweight="medium"
            )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6))
    fig.subplots_adjust(left=0.074, right=0.985, top=0.946, bottom=0.055, wspace=0.19, hspace=0.27)
    for i, ax in enumerate(axes.flat):
        panel(ax, i)
    fig.savefig(out / "four_models.png", dpi=186, facecolor="white")
    plt.close(fig)
    for i, suffix in enumerate(["mean_input", "accuracy", "latency_p95", "decision_gap"]):
        fig, ax = plt.subplots(figsize=(8.1, 4.7))
        panel(ax, i)
        fig.tight_layout(pad=1.2)
        fig.savefig(out / (suffix + ".png"), dpi=195, facecolor="white")
        plt.close(fig)
