import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set(style="whitegrid")

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def _num_cat_split(df, target):
    num = df.select_dtypes(include=["number"]).columns.tolist()
    num = [c for c in num if c != target]
    # treat low-card int columns as categorical (e.g., sex, cp, exang)
    low_card_ints = [
        c for c in num
        if pd.api.types.is_integer_dtype(df[c]) and df[c].nunique() <= 12
    ]
    cat = df.select_dtypes(include=["object", "category"]).columns.tolist()
    cat = list(dict.fromkeys(cat + low_card_ints))  # keep order
    num = [c for c in num if c not in low_card_ints]
    return num, cat

def quick_summary(df, target_col):
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False))
    if target_col in df.columns:
        print("\nTarget distribution:\n", df[target_col].value_counts(dropna=False, normalize=True))
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "missing": df.isna().sum().to_dict(),
        "target_balance": df[target_col].value_counts(normalize=True).to_dict() if target_col in df else {}
    }

def classic_plots(df, target_col, out_path):
    # kept for compatibility with main.py; not counted toward the 15 below
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    if target_col in df:
        sns.countplot(x=target_col, data=df)
        plt.title("Class Distribution")
    else:
        plt.text(0.5, 0.5, "Target column missing", ha="center")

    plt.subplot(1, 2, 2)
    num = df.select_dtypes(include="number")
    if num.shape[1] >= 2:
        corr = num.corr(numeric_only=True)
        sns.heatmap(corr, cmap="coolwarm", cbar=False)
        plt.title("Correlation Heatmap")
    else:
        plt.text(0.5, 0.5, "Not enough numeric columns", ha="center")

    _ensure_dir(os.path.dirname(out_path))
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved EDA overview → {out_path}")

def run_all_eda(df, target, save_dir="figures/eda"):
    _ensure_dir(save_dir)
    num_cols, cat_cols = _num_cat_split(df, target)

    # 1) Class distribution
    if target in df:
        plt.figure(figsize=(5, 4))
        sns.countplot(x=target, data=df)
        plt.title("1. Class Distribution")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_01_class_distribution.png")
        plt.close()

    # 2) Correlation heatmap (numeric)
    if len(num_cols) >= 2:
        plt.figure(figsize=(9, 7))
        sns.heatmap(df[num_cols].corr(numeric_only=True), cmap="coolwarm", annot=False)
        plt.title("2. Correlation Heatmap (Numeric)")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_02_corr_heatmap.png")
        plt.close()

    # 3) Numeric histograms grid
    if num_cols:
        k = min(len(num_cols), 8)
        sel = num_cols[:k]
        ncol = 4
        nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(16, 4 * nrow))
        axes = axes.flatten()
        for i, c in enumerate(sel):
            sns.histplot(df[c].dropna(), kde=True, ax=axes[i])
            axes[i].set_title(c)
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")
        fig.suptitle("3. Numeric Distributions", y=0.98, fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_03_numeric_histgrid.png")
        plt.close()

    # 4) Boxplots vs target (numeric)
    if target in df and num_cols:
        k = min(len(num_cols), 6)
        sel = num_cols[:k]
        ncol = 3
        nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4 * nrow))
        axes = axes.flatten()
        for i, c in enumerate(sel):
            sns.boxplot(x=target, y=c, data=df, ax=axes[i])
            axes[i].set_title(f"{c} by {target}")
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")
        fig.suptitle("4. Boxplots by Target", y=0.98, fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_04_box_by_target.png")
        plt.close()

    # 5) Violin plots vs target (a few key numerics)
    key_like = ["age", "chol", "thalach", "oldpeak", "trestbps"]
    present = [c for c in num_cols if any(k in c.lower() for k in key_like)]
    sel = present[:4] if present else num_cols[:4]
    if target in df and len(sel) >= 2:
        ncol = 2
        nrow = int(np.ceil(len(sel) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(12, 4 * nrow))
        axes = axes.flatten()
        for i, c in enumerate(sel):
            sns.violinplot(x=target, y=c, data=df, ax=axes[i], cut=0)
            axes[i].set_title(f"{c} by {target}")
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")
        fig.suptitle("5. Violin Plots by Target", y=0.98, fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_05_violin_by_target.png")
        plt.close()

    # 6) Pairplot (small subset)
    if len(num_cols) >= 4:
        subset = num_cols[:4]
        pp = sns.pairplot(df[subset + ([target] if target in df else [])], hue=target if target in df else None, diag_kind="hist")
        pp.fig.suptitle("6. Pairplot (subset)", y=1.02)
        pp.savefig(f"{save_dir}/plot_06_pairplot.png")
        plt.close()

    # 7) Age vs Chol (or closest available) by target
    def _find_col(options):
        for name in options:
            for c in df.columns:
                if name in c.lower():
                    return c
        return None

    col_age = _find_col(["age"])
    col_chol = _find_col(["chol"])
    if col_age and col_chol:
        plt.figure(figsize=(6, 5))
        if target in df:
            sns.scatterplot(data=df, x=col_age, y=col_chol, hue=target, alpha=0.7)
        else:
            sns.scatterplot(data=df, x=col_age, y=col_chol, alpha=0.7)
        plt.title("7. Age vs Cholesterol")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_07_age_vs_chol.png")
        plt.close()

    # 8) Age vs Thalach
    col_thalach = _find_col(["thalach", "maxhr"])
    if col_age and col_thalach:
        plt.figure(figsize=(6, 5))
        if target in df:
            sns.scatterplot(data=df, x=col_age, y=col_thalach, hue=target, alpha=0.7)
        else:
            sns.scatterplot(data=df, x=col_age, y=col_thalach, alpha=0.7)
        plt.title("8. Age vs Max Heart Rate")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_08_age_vs_thalach.png")
        plt.close()

    # 9) Oldpeak vs Thalach
    col_oldpeak = _find_col(["oldpeak"])
    if col_oldpeak and col_thalach:
        plt.figure(figsize=(6, 5))
        if target in df:
            sns.scatterplot(data=df, x=col_oldpeak, y=col_thalach, hue=target, alpha=0.7)
        else:
            sns.scatterplot(data=df, x=col_oldpeak, y=col_thalach, alpha=0.7)
        plt.title("9. ST Depression vs Max Heart Rate")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_09_oldpeak_vs_thalach.png")
        plt.close()

    # 10) Trestbps vs Chol
    col_trestbps = _find_col(["trestbps", "restbp", "bp"])
    if col_trestbps and col_chol:
        plt.figure(figsize=(6, 5))
        if target in df:
            sns.scatterplot(data=df, x=col_trestbps, y=col_chol, hue=target, alpha=0.7)
        else:
            sns.scatterplot(data=df, x=col_trestbps, y=col_chol, alpha=0.7)
        plt.title("10. Resting BP vs Cholesterol")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_10_trestbps_vs_chol.png")
        plt.close()

    # 11) Categorical count plots by target (grid)
    if cat_cols:
        k = min(len(cat_cols), 6)
        sel = cat_cols[:k]
        ncol = 3
        nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4 * nrow))
        axes = axes.flatten()
        for i, c in enumerate(sel):
            if target in df:
                sns.countplot(x=c, hue=target, data=df, ax=axes[i])
            else:
                sns.countplot(x=c, data=df, ax=axes[i])
            axes[i].set_title(str(c))
            axes[i].tick_params(axis='x', rotation=30)
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")
        fig.suptitle("11. Categorical Distributions by Target", y=0.98, fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_11_cats_count_hue.png")
        plt.close()

    # 12) Missingness heatmap
    plt.figure(figsize=(8, 4))
    sns.heatmap(df.isna(), cbar=False)
    plt.title("12. Missing Values Map")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/plot_12_missingness.png")
    plt.close()

    # 13) KDE by target (a few numerics)
    sel_kde = sel if 'sel' in locals() and sel else (num_cols[:3] if len(num_cols) >= 3 else num_cols)
    if target in df and sel_kde:
        ncol = 3
        nrow = int(np.ceil(len(sel_kde) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4 * nrow))
        axes = axes.flatten()
        for i, c in enumerate(sel_kde[:nrow * ncol]):
            try:
                sns.kdeplot(data=df, x=c, hue=target, common_norm=False, fill=True, ax=axes[i], alpha=0.4)
                axes[i].set_title(c)
            except Exception:
                axes[i].axis("off")
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")
        fig.suptitle("13. KDE by Target", y=0.98, fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_13_kde_by_target.png")
        plt.close()

    # 14) Target rate by Age bins
    if target in df and col_age:
        bins = pd.qcut(df[col_age], q=5, duplicates="drop")
        rate = df.groupby(bins)[target].mean().reset_index()
        plt.figure(figsize=(7, 4))
        sns.barplot(x=bins.astype(str), y=rate[target], palette="viridis")
        plt.xticks(rotation=30)
        plt.ylabel("Positive Rate")
        plt.title("14. Target Rate by Age Quantiles")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_14_age_bins_rate.png")
        plt.close()

    # 15) Target rate by Cholesterol bins
    if target in df and col_chol:
        bins = pd.qcut(df[col_chol], q=5, duplicates="drop")
        rate = df.groupby(bins)[target].mean().reset_index()
        plt.figure(figsize=(7, 4))
        sns.barplot(x=bins.astype(str), y=rate[target], palette="magma")
        plt.xticks(rotation=30)
        plt.ylabel("Positive Rate")
        plt.title("15. Target Rate by Cholesterol Quantiles")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/plot_15_chol_bins_rate.png")
        plt.close()

    print(f"Saved detailed EDA to {save_dir}")
