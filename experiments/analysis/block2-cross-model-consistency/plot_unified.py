from matplotlib.patches import Patch
CROSS_COLORS = dict(zip(CROSS_FAMILIES, ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]))
plot_profile = cross_profile.loc[cross_profile.ranking_eligible].sort_values("predictive_difficulty_rank")
coverage = ", ".join(f"{r.model_family}: {r.n_datasets}/{len(cross_eligible)}"
                     for r in cross_rank_correlations_df.itertuples())
def save_cross_figure(fig, filename):
    fig.savefig(CROSS_DIR / f"{filename}.png", dpi=300, bbox_inches="tight")
    fig.savefig(CROSS_DIR / f"{filename}.pdf", bbox_inches="tight")
    pass
    plt.close(fig)



#Fig 6

with plt.rc_context({"font.size": 11, "axes.titlesize": 12, "pdf.fonttype": 42}):
    heat = cross_family_df.pivot(
        index="dataset",
        columns="model_family",
        values="f1_macro_mean"
    ).reindex(
        index=plot_profile.dataset,
        columns=list(CROSS_FAMILIES)
    )

    fig, ax = plt.subplots(figsize=(8.5, max(5, 0.36 * len(heat))))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e6e6e6")

    im = ax.imshow(
        np.ma.masked_invalid(heat.to_numpy()),
        vmin=0,
        vmax=1,
        cmap=cmap,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(4),
        list(CROSS_FAMILIES),
        rotation=15,
        ha="right"
    )

    ax.set_yticks(
        np.arange(len(heat)),
        [f"{r.dataset} [{r.predictive_difficulty_label.title()}]"
         for r in plot_profile.itertuples()]
    )

    labels = plot_profile.predictive_difficulty_label.to_numpy()
    for j in range(1, len(labels)):
        if labels[j] != labels[j - 1]:
            ax.axhline(j - 0.5, color="white", linewidth=3)

    for i in range(len(heat)):
        for j in range(4):
            v = heat.iloc[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}" if pd.notna(v) else "NA",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if pd.notna(v) and v < 0.5 else "black"
            )

    cbar = fig.colorbar(im, ax=ax, label="Mean macro-F1")
    cbar.ax.tick_params(labelsize=10)
    cbar.set_label("Mean macro-F1", fontsize=11)

    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=10)

    fig.tight_layout()
    save_cross_figure(fig, "cross_model_macro_f1_heatmap")

    # Fig4
    fig, ax = plt.subplots(figsize=(8, 6))

    for (family, color), marker in zip(CROSS_COLORS.items(), ["o", "s", "^", "D"]):
        part = complete_cross.loc[complete_cross.model_family.eq(family)]
        corr = cross_rank_correlations_df.set_index("model_family").loc[family]
        ax.scatter(
            part.original_difficulty_rank,
            part.family_difficulty_rank,
            color=color,
            marker=marker,
            alpha=0.8,
            s=55,
            label=f"{family}: rho={corr.spearman_rho:.3f}, p={corr.p_value:.3g}, n={corr.n_datasets}"
        )

    end = max(1, len(cross_eligible))
    ax.plot([1, end], [1, end], "k--", linewidth=1, label="Perfect rank agreement")

    ax.set(
        xlabel="Canonical U difficulty rank (1 = easiest)",
        ylabel="Model-family difficulty rank (1 = easiest)",
        xlim=(0.5, end + 0.5),
        ylim=(0.5, end + 0.5)
    )

    ax.tick_params(axis="both", labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)

    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    save_cross_figure(fig, "cross_model_difficulty_ranking_consistency")

    # Fig5



    fig, ax = plt.subplots(figsize=(10, 5.5))
    rng = np.random.default_rng(42)

    for j, (family, color) in enumerate(CROSS_COLORS.items()):
        for i, label in enumerate(CROSS_LABELS):
            values = complete_cross.loc[
                complete_cross.model_family.eq(family)
                & complete_cross.original_difficulty_label.eq(label),
                "f1_macro_mean"
            ].to_numpy()

            position = i + (j - 1.5) * 0.19

            if len(values):
                box = ax.boxplot(
                    [values],
                    positions=[position],
                    widths=0.16,
                    patch_artist=True,
                    manage_ticks=False,
                    showfliers=False
                )

                box["boxes"][0].set(
                    facecolor=color,
                    alpha=0.45
                )

                ax.scatter(
                    position + rng.uniform(-0.045, 0.045, len(values)),
                    values,
                    s=22,
                    color=color,
                    alpha=0.8
                )

            ax.text(
                position,
                0.015,
                f"n={len(values)}",
                ha="center",
                va="bottom",
                fontsize=9,
                rotation=90
            )

    ax.set_xticks(
        range(3),
        [x.title() for x in CROSS_LABELS]
    )

    ax.set(
        xlabel="Canonical U difficulty group",
        ylabel="Mean macro-F1",
        ylim=(0, 1),
        xlim=(-0.6, 2.6)
    )

    ax.tick_params(axis="both", labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)

    ax.legend(
        handles=[
            Patch(facecolor=color, label=family)
            for family, color in CROSS_COLORS.items()
        ],
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=4,
        frameon=False
    )

    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    save_cross_figure(fig, "predictive_performance_difficulty_groups")
