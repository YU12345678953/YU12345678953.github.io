import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

import shap
import xgboost as xgb

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 160


# =========================
# 1) Load X/y (saved files)
# =========================
def load_Xy(X_path, y_path):
    X = pd.read_csv(X_path)
    y_df = pd.read_csv(y_path)

    # y could be a 1-col df
    y = y_df.iloc[:, 0] if y_df.shape[1] >= 1 else y_df

    # safety: numeric + clean
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean(numeric_only=True)).fillna(0.0).astype(float)

    y = pd.to_numeric(y, errors="coerce").astype(float)

    mask = y.notna()
    X = X.loc[mask].reset_index(drop=True)
    y = y.loc[mask].reset_index(drop=True)
    return X, y


# =========================
# 2) Train XGBoost
# =========================
def train_xgb_regressor(X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = xgb.XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_state
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))

    return model, X_train, X_test, y_train, y_test, r2, rmse


# =========================
# 3) SHAP Explainer helper
# =========================
def get_shap_values(model, X_background, X_eval):
    """
    Use SHAP's unified explainer (works well for tree models).
    """
    explainer = shap.Explainer(model, X_background)
    shap_values = explainer(X_eval)
    return shap_values


# =========================
# 4) Plot: SHAP bar (Spectral)
# =========================
def plot_shap_bar(shap_values, X_eval, title="Target", top_k=15, figsize=(7, 5)):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    idx = np.argsort(mean_abs)[::-1][:top_k]
    feats = X_eval.columns[idx]

    colors = plt.cm.Spectral(np.linspace(0, 1, len(feats)))

    plt.figure(figsize=figsize)
    plt.barh(
        range(len(feats)),
        mean_abs[idx][::-1],
        color=colors[::-1],
        alpha=0.85
    )
    plt.yticks(range(len(feats)), feats[::-1], fontsize=10)
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"SHAP importance ({title})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =========================
# 5) Plot: SHAP beeswarm (coolwarm)
# =========================
def plot_shap_beeswarm(shap_values, X_eval, title="Target", top_k=15, figsize=(7, 6)):
    plt.figure(figsize=figsize)
    shap.summary_plot(
        shap_values,
        X_eval,
        max_display=top_k,
        show=False,
        cmap="coolwarm",
        color_bar=True,
        plot_size=None
    )
    plt.title(f"SHAP distribution ({title})", fontsize=14, fontweight="bold")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()


# =========================
# 6) Plot: SHAP donut (Spectral)
# =========================
def plot_shap_top_feature_share(shap_values, X_eval, title="Target", top_k=10, figsize=(6.5, 6)):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    s = pd.Series(mean_abs, index=X_eval.columns).sort_values(ascending=False)
    top = s.head(top_k)

    colors = plt.cm.Spectral(np.linspace(0, 1, len(top)))

    plt.figure(figsize=figsize)
    wedges, *_ = plt.pie(
        top.values,
        labels=None,
        autopct="%1.1f%%",
        startangle=45,
        pctdistance=0.82,
        colors=colors,
        wedgeprops=dict(width=0.38, edgecolor="w")
    )
    plt.text(0, 0, "Impact\nshare", ha="center", va="center",
             fontsize=12, fontweight="bold")
    plt.title(f"Top feature share ({title})", fontsize=14, fontweight="bold")

    plt.legend(
        wedges, top.index.tolist(),
        title="Features",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False
    )
    plt.tight_layout()
    plt.show()


# =========================
# 7) Plot: SHAP waterfall (default)
# =========================
def plot_shap_waterfall(shap_values, title="Target", max_display=12, figsize=(8, 6)):
    idx = int(np.argmax(np.abs(shap_values.values).sum(axis=1)))

    plt.figure(figsize=figsize)
    shap.plots.waterfall(
        shap_values[idx],
        max_display=max_display,
        show=False
    )
    plt.title(f"Waterfall ({title})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =========================
# 8) Plot: SHAP dependence (default SHAP logic)
# =========================
def plot_shap_dependence(shap_values, X_eval, feature=None, title="Target", figsize=(6, 5)):
    if feature is None:
        mean_abs = np.abs(shap_values.values).mean(axis=0)
        feature = X_eval.columns[int(np.argmax(mean_abs))]

    plt.figure(figsize=figsize)
    shap.plots.scatter(
        shap_values[:, feature],
        color=shap_values,   # match your reference code
        show=False
    )
    plt.title(f"Dependence: {feature} ({title})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =========================
# 9) Optional: pick best pro/partner feature for dependence
# =========================
def pick_best_prefix_feature(shap_values, X_eval, prefix):
    cols = [c for c in X_eval.columns if c.startswith(prefix)]
    if not cols:
        return None
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    s = pd.Series(mean_abs, index=X_eval.columns)
    return s[cols].sort_values(ascending=False).index[0]


# =========================
# 10) Main
# =========================
def main():
    FAN_X_PATH   = "fan_X_shap_ready.csv"
    FAN_Y_PATH   = "fan_y_shap_ready.csv"
    JUDGE_X_PATH = "judge_X_shap_ready.csv"
    JUDGE_Y_PATH = "judge_y_shap_ready.csv"

    # ---------- Load ----------
    X_fan, y_fan = load_Xy(FAN_X_PATH, FAN_Y_PATH)
    X_jud, y_jud = load_Xy(JUDGE_X_PATH, JUDGE_Y_PATH)

    # ---------- Train ----------
    model_f, Xf_train, Xf_test, yf_train, yf_test, r2_f, rmse_f = train_xgb_regressor(X_fan, y_fan)
    model_j, Xj_train, Xj_test, yj_train, yj_test, r2_j, rmse_j = train_xgb_regressor(X_jud, y_jud)

    print(f"[Fan]   R2={r2_f:.4f}, RMSE={rmse_f:.4f}, X_test={Xf_test.shape}")
    print(f"[Judge] R2={r2_j:.4f}, RMSE={rmse_j:.4f}, X_test={Xj_test.shape}")

    # ---------- SHAP ----------
    shap_f = get_shap_values(model_f, Xf_train, Xf_test)
    shap_j = get_shap_values(model_j, Xj_train, Xj_test)

    # =========================
    # FAN plots
    # =========================
    plot_shap_top_feature_share(shap_f, Xf_test, title="Fan Vote Share", top_k=10, figsize=(6.5, 6))
    plot_shap_bar(shap_f, Xf_test, title="Fan Vote Share", top_k=15, figsize=(7, 5))
    plot_shap_beeswarm(shap_f, Xf_test, title="Fan Vote Share", top_k=15, figsize=(7, 6))
    plot_shap_waterfall(shap_f, title="Fan Vote Share", max_display=12, figsize=(8, 6))
    plot_shap_dependence(shap_f, Xf_test, feature=None, title="Fan Vote Share", figsize=(6, 5))

    best_partner = pick_best_prefix_feature(shap_f, Xf_test, "ballroom_partner_")
    if best_partner is not None:
        plot_shap_dependence(shap_f, Xf_test, feature=best_partner, title="Fan Vote Share (Best Partner)", figsize=(6, 5))

    # =========================
    # JUDGE plots
    # =========================
    plot_shap_top_feature_share(shap_j, Xj_test, title="Judge Score", top_k=10, figsize=(6.5, 6))
    plot_shap_bar(shap_j, Xj_test, title="Judge Score", top_k=15, figsize=(7, 5))
    plot_shap_beeswarm(shap_j, Xj_test, title="Judge Score", top_k=15, figsize=(7, 6))
    plot_shap_waterfall(shap_j, title="Judge Score", max_display=12, figsize=(8, 6))
    plot_shap_dependence(shap_j, Xj_test, feature=None, title="Judge Score", figsize=(6, 5))

    best_pro = pick_best_prefix_feature(shap_j, Xj_test, "pro_dancer_")
    if best_pro is not None:
        plot_shap_dependence(shap_j, Xj_test, feature=best_pro, title="Judge Score (Best Pro)", figsize=(6, 5))


if __name__ == "__main__":
    main()


# %matplotlib inline   # 如果你在 Jupyter，建议打开

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr

import shap
import xgboost as xgb

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 160


# =========================
# 1) Load X/y
# =========================
def load_Xy(X_path, y_path):
    X = pd.read_csv(X_path)
    y_df = pd.read_csv(y_path)
    y = y_df.iloc[:, 0] if y_df.shape[1] >= 1 else y_df

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean(numeric_only=True)).fillna(0.0).astype(float)

    y = pd.to_numeric(y, errors="coerce").astype(float)
    mask = y.notna()
    return X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)


# =========================
# 2) Train XGBoost
# =========================
def train_xgb_regressor(X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = xgb.XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_state
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    return model, X_train, X_test, y_train, y_test, r2, rmse


# =========================
# 3) SHAP helpers
# =========================
def get_shap_values(model, X_background, X_eval):
    explainer = shap.Explainer(model, X_background)
    return explainer(X_eval)


def mean_abs_shap(shap_values, feature_names):
    vals = np.abs(shap_values.values).mean(axis=0)
    return pd.Series(vals, index=feature_names)


# ============================================================
# Plot 1) Rank correlation scatter (coolwarm)
# ============================================================
def plot_shap_rank_correlation(imp_fan, imp_judge, top_n=30,
                               title="SHAP Rank Correlation"):
    df = pd.DataFrame({"fan": imp_fan, "judge": imp_judge}).fillna(0.0)
    df["max_imp"] = df[["fan", "judge"]].max(axis=1)
    df = df.sort_values("max_imp", ascending=False).head(top_n)

    df["rank_fan"] = df["fan"].rank(ascending=False)
    df["rank_judge"] = df["judge"].rank(ascending=False)
    df["rank_gap"] = df["rank_fan"] - df["rank_judge"]

    rho, p = spearmanr(df["rank_fan"], df["rank_judge"])

    plt.figure(figsize=(7, 6))
    sc = plt.scatter(
        df["rank_fan"], df["rank_judge"],
        c=df["rank_gap"],
        cmap="coolwarm",
        alpha=0.85
    )
    plt.colorbar(sc, label="Rank gap (Fan − Judge)")

    mn = min(df["rank_fan"].min(), df["rank_judge"].min())
    mx = max(df["rank_fan"].max(), df["rank_judge"].max())
    plt.plot([mn, mx], [mn, mx], linestyle="--", color="gray")

    plt.gca().invert_xaxis()
    plt.gca().invert_yaxis()
    plt.xlabel("Fan feature rank (1 = most important)")
    plt.ylabel("Judge feature rank (1 = most important)")
    plt.title(f"{title}\nSpearman ρ = {rho:.3f} (p = {p:.3g})",
              fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Plot 2) Importance difference bar (Spectral)
# ============================================================
def plot_shap_importance_difference(imp_fan, imp_judge, top_n=25,
                                   title="Importance Difference (Fan − Judge)"):
    df = pd.DataFrame({"fan": imp_fan, "judge": imp_judge}).fillna(0.0)
    df["delta"] = df["fan"] - df["judge"]
    df["max_imp"] = df[["fan", "judge"]].max(axis=1)
    df = df.sort_values("max_imp", ascending=False).head(top_n)
    df = df.sort_values("delta")

    # color by delta using Spectral
    norm = plt.Normalize(df["delta"].min(), df["delta"].max())
    colors = plt.cm.Spectral(norm(df["delta"].values))

    plt.figure(figsize=(8, 7))
    plt.barh(df.index, df["delta"], color=colors)
    plt.axvline(0, linestyle="--", color="black")
    plt.xlabel("Δ mean(|SHAP|) = Fan − Judge")
    plt.title(title, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Plot 3) Side-by-side dependence compare (Spectral)
# ============================================================
def _binned_mean(x, y, n_bins=12):
    bins = np.linspace(np.nanmin(x), np.nanmax(x), n_bins + 1)
    inds = np.digitize(x, bins) - 1
    centers, means = [], []
    for b in range(n_bins):
        mask = inds == b
        if mask.sum() >= 3:
            centers.append(np.nanmean(x[mask]))
            means.append(np.nanmean(y[mask]))
    return np.array(centers), np.array(means)


def plot_shap_dependence_compare(feature, X_fan, shap_fan,
                                 X_judge, shap_judge,
                                 title="Dependence Compare", n_bins=12):

    fan_color = plt.cm.Spectral(0.75)
    judge_color = plt.cm.Spectral(0.25)

    x_f = X_fan[feature].values
    y_f = shap_fan[:, feature].values
    x_j = X_judge[feature].values
    y_j = shap_judge[:, feature].values

    cx_f, my_f = _binned_mean(x_f, y_f, n_bins)
    cx_j, my_j = _binned_mean(x_j, y_j, n_bins)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    axes[0].scatter(x_f, y_f, alpha=0.35, color=fan_color)
    axes[0].plot(cx_f, my_f, linewidth=2, color=fan_color)
    axes[0].axhline(0, linestyle="--", color="gray")
    axes[0].set_title("Fan", fontweight="bold")
    axes[0].set_xlabel(feature)
    axes[0].set_ylabel("SHAP value")

    axes[1].scatter(x_j, y_j, alpha=0.35, color=judge_color)
    axes[1].plot(cx_j, my_j, linewidth=2, color=judge_color)
    axes[1].axhline(0, linestyle="--", color="gray")
    axes[1].set_title("Judge", fontweight="bold")
    axes[1].set_xlabel(feature)

    fig.suptitle(f"{title}: {feature}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =========================
# 4) Main
# =========================
def main():
    FAN_X_PATH   = "fan_X_shap_ready.csv"
    FAN_Y_PATH   = "fan_y_shap_ready.csv"
    JUDGE_X_PATH = "judge_X_shap_ready.csv"
    JUDGE_Y_PATH = "judge_y_shap_ready.csv"

    feature_for_dependence = "week"  # or age, etc.

    X_fan, y_fan = load_Xy(FAN_X_PATH, FAN_Y_PATH)
    X_jud, y_jud = load_Xy(JUDGE_X_PATH, JUDGE_Y_PATH)

    all_cols = sorted(set(X_fan.columns).union(set(X_jud.columns)))
    X_fan = X_fan.reindex(columns=all_cols, fill_value=0.0)
    X_jud = X_jud.reindex(columns=all_cols, fill_value=0.0)

    model_f, Xf_tr, Xf_te, *_ = train_xgb_regressor(X_fan, y_fan)
    model_j, Xj_tr, Xj_te, *_ = train_xgb_regressor(X_jud, y_jud)

    shap_f = get_shap_values(model_f, Xf_tr, Xf_te)
    shap_j = get_shap_values(model_j, Xj_tr, Xj_te)

    imp_f = mean_abs_shap(shap_f, Xf_te.columns)
    imp_j = mean_abs_shap(shap_j, Xj_te.columns)

    plot_shap_rank_correlation(imp_f, imp_j, top_n=35,
                               title="Feature Importance Agreement (Fan vs Judge)")

    plot_shap_importance_difference(imp_f, imp_j, top_n=30,
                                    title="Which Factors Matter More to Fans vs Judges?")

    plot_shap_dependence_compare(feature_for_dependence,
                                 Xf_te, shap_f,
                                 Xj_te, shap_j,
                                 title="Mechanism Difference")


if __name__ == "__main__":
    main()


# %matplotlib inline  # 在 Jupyter 里建议打开
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr

import shap
import xgboost as xgb

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 160


# =========================
# 1) Load X/y
# =========================
def load_Xy(X_path, y_path):
    X = pd.read_csv(X_path)
    y_df = pd.read_csv(y_path)
    y = y_df.iloc[:, 0] if y_df.shape[1] >= 1 else y_df

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean(numeric_only=True)).fillna(0.0).astype(float)

    y = pd.to_numeric(y, errors="coerce").astype(float)
    mask = y.notna()
    return X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)


# =========================
# 2) Train XGBoost
# =========================
def train_xgb_regressor(X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = xgb.XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_state
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    return model, X_train, X_test, y_train, y_test, r2, rmse


# =========================
# 3) SHAP helpers
# =========================
def get_shap_values(model, X_background, X_eval):
    explainer = shap.Explainer(model, X_background)
    return explainer(X_eval)


def mean_abs_shap(shap_values, feature_names):
    vals = np.abs(shap_values.values).mean(axis=0)
    return pd.Series(vals, index=feature_names)


# ============================================================
# Plot 1) Rank correlation scatter + side table for biggest gaps
# ============================================================
def plot_shap_rank_correlation(imp_fan, imp_judge, top_n=30, n_label=8,
                               title="SHAP Rank Correlation"):

    df = pd.DataFrame({"fan": imp_fan, "judge": imp_judge}).fillna(0.0)
    df["max_imp"] = df[["fan", "judge"]].max(axis=1)
    df = df.sort_values("max_imp", ascending=False).head(top_n).copy()

    # ranks (1 = most important)
    df["rank_fan"] = df["fan"].rank(ascending=False, method="average")
    df["rank_judge"] = df["judge"].rank(ascending=False, method="average")
    df["rank_gap"] = df["rank_fan"] - df["rank_judge"]
    df["abs_gap"] = df["rank_gap"].abs()

    rho, p = spearmanr(df["rank_fan"], df["rank_judge"])

    # pick biggest abs gaps for table + light annotation
    df_big = df.sort_values("abs_gap", ascending=False).head(min(n_label, len(df))).copy()

    # --- layout: scatter + table on the right
    fig, (ax, ax_tbl) = plt.subplots(
        1, 2, figsize=(10.8, 6),
        gridspec_kw={"width_ratios": [1.0, 0.72]}
    )

    sc = ax.scatter(
        df["rank_fan"], df["rank_judge"],
        c=df["rank_gap"],
        cmap="coolwarm",
        alpha=0.85
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Rank gap (Fan − Judge)")

    mn = min(df["rank_fan"].min(), df["rank_judge"].min())
    mx = max(df["rank_fan"].max(), df["rank_judge"].max())
    ax.plot([mn, mx], [mn, mx], linestyle="--", color="gray")

    # annotate the biggest-gap points lightly
    for feat in df_big.index:
        ax.annotate(
            feat,
            (df.loc[feat, "rank_fan"], df.loc[feat, "rank_judge"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            alpha=0.9
        )

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("Fan feature rank (1 = most important)")
    ax.set_ylabel("Judge feature rank (1 = most important)")
    ax.set_title(f"{title}\nSpearman ρ = {rho:.3f} (p = {p:.3g})", fontweight="bold")

    # ---- side table
    ax_tbl.axis("off")
    show_cols = ["rank_fan", "rank_judge", "rank_gap"]
    tbl_df = df_big[show_cols].copy()
    tbl_df = tbl_df.rename(columns={
        "rank_fan": "FanRank",
        "rank_judge": "JudgeRank",
        "rank_gap": "Gap"
    })
    tbl_df.insert(0, "Feature", tbl_df.index)

    cell_text = []
    for _, row in tbl_df.iterrows():
        cell_text.append([
            str(row["Feature"]),
            f"{row['FanRank']:.0f}",
            f"{row['JudgeRank']:.0f}",
            f"{row['Gap']:+.0f}",
        ])

    table = ax_tbl.table(
        cellText=cell_text,
        colLabels=["Feature", "Fan", "Judge", "Gap"],
        loc="center",
        cellLoc="left",
        colLoc="left"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.25)
    ax_tbl.set_title("Largest rank gaps", fontweight="bold", fontsize=10)

    plt.tight_layout()
    plt.show()


# ============================================================
# Plot 2) Importance difference bar (Spectral)
# ============================================================
def plot_shap_importance_difference(imp_fan, imp_judge, top_n=25,
                                   title="Importance Difference (Fan − Judge)"):
    df = pd.DataFrame({"fan": imp_fan, "judge": imp_judge}).fillna(0.0)
    df["delta"] = df["fan"] - df["judge"]
    df["max_imp"] = df[["fan", "judge"]].max(axis=1)
    df = df.sort_values("max_imp", ascending=False).head(top_n)
    df = df.sort_values("delta")

    norm = plt.Normalize(df["delta"].min(), df["delta"].max())
    colors = plt.cm.Spectral(norm(df["delta"].values))

    plt.figure(figsize=(8, 7))
    plt.barh(df.index, df["delta"], color=colors)
    plt.axvline(0, linestyle="--", color="black")
    plt.xlabel("Δ mean(|SHAP|) = Fan − Judge")
    plt.title(title, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Plot 3) Side-by-side dependence compare
# Fix: line connects last point by using discrete-mean for discrete x
# ============================================================
def _mean_by_unique_x(x, y, min_count=1):
    """For discrete x: return sorted unique x and mean y for each x."""
    x = np.asarray(x)
    y = np.asarray(y)
    df = pd.DataFrame({"x": x, "y": y})
    g = df.groupby("x")["y"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= min_count].sort_values("x")
    return g["x"].to_numpy(), g["mean"].to_numpy()


def _binned_mean(x, y, n_bins=12, min_count=1):
    """For continuous x: return bin centers and mean y in each bin."""
    x = np.asarray(x)
    y = np.asarray(y)

    # guard: avoid all-NaN
    if np.all(np.isnan(x)):
        return np.array([]), np.array([])

    bins = np.linspace(np.nanmin(x), np.nanmax(x), n_bins + 1)
    # right=True so max value falls into the last bin
    inds = np.digitize(x, bins, right=True) - 1

    centers, means = [], []
    for b in range(n_bins):
        mask = inds == b
        if mask.sum() >= min_count:
            centers.append(np.nanmean(x[mask]))
            means.append(np.nanmean(y[mask]))

    centers = np.array(centers)
    means = np.array(means)

    # ensure sorted so line connects in order
    if len(centers) > 1:
        order = np.argsort(centers)
        centers = centers[order]
        means = means[order]
    return centers, means


def plot_shap_dependence_compare(feature, X_fan, shap_fan,
                                 X_judge, shap_judge,
                                 title="Dependence Compare", n_bins=12):

    fan_color = plt.cm.Spectral(0.75)
    judge_color = plt.cm.Spectral(0.25)

    x_f = X_fan[feature].values
    y_f = shap_fan[:, feature].values
    x_j = X_judge[feature].values
    y_j = shap_judge[:, feature].values

    # if x is discrete (few unique values), compute mean per value so last point connects
    uniq_f = np.unique(x_f[~np.isnan(x_f)])
    uniq_j = np.unique(x_j[~np.isnan(x_j)])

    if len(uniq_f) <= n_bins:
        cx_f, my_f = _mean_by_unique_x(x_f, y_f, min_count=1)
    else:
        cx_f, my_f = _binned_mean(x_f, y_f, n_bins=n_bins, min_count=1)

    if len(uniq_j) <= n_bins:
        cx_j, my_j = _mean_by_unique_x(x_j, y_j, min_count=1)
    else:
        cx_j, my_j = _binned_mean(x_j, y_j, n_bins=n_bins, min_count=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    axes[0].scatter(x_f, y_f, alpha=0.35, color=fan_color)
    if len(cx_f) > 1:
        axes[0].plot(cx_f, my_f, linewidth=2, color=fan_color)
    axes[0].axhline(0, linestyle="--", color="gray")
    axes[0].set_title("Fan", fontweight="bold")
    axes[0].set_xlabel(feature)
    axes[0].set_ylabel("SHAP value")

    axes[1].scatter(x_j, y_j, alpha=0.35, color=judge_color)
    if len(cx_j) > 1:
        axes[1].plot(cx_j, my_j, linewidth=2, color=judge_color)
    axes[1].axhline(0, linestyle="--", color="gray")
    axes[1].set_title("Judge", fontweight="bold")
    axes[1].set_xlabel(feature)

    fig.suptitle(f"{title}: {feature}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =========================
# 4) Main
# =========================
def main():
    FAN_X_PATH   = "fan_X_shap_ready.csv"
    FAN_Y_PATH   = "fan_y_shap_ready.csv"
    JUDGE_X_PATH = "judge_X_shap_ready.csv"
    JUDGE_Y_PATH = "judge_y_shap_ready.csv"

    feature_for_dependence = "week"  # or age, etc.

    X_fan, y_fan = load_Xy(FAN_X_PATH, FAN_Y_PATH)
    X_jud, y_jud = load_Xy(JUDGE_X_PATH, JUDGE_Y_PATH)

    all_cols = sorted(set(X_fan.columns).union(set(X_jud.columns)))
    X_fan = X_fan.reindex(columns=all_cols, fill_value=0.0)
    X_jud = X_jud.reindex(columns=all_cols, fill_value=0.0)

    model_f, Xf_tr, Xf_te, *_ = train_xgb_regressor(X_fan, y_fan)
    model_j, Xj_tr, Xj_te, *_ = train_xgb_regressor(X_jud, y_jud)

    shap_f = get_shap_values(model_f, Xf_tr, Xf_te)
    shap_j = get_shap_values(model_j, Xj_tr, Xj_te)

    imp_f = mean_abs_shap(shap_f, Xf_te.columns)
    imp_j = mean_abs_shap(shap_j, Xj_te.columns)

    plot_shap_rank_correlation(
        imp_f, imp_j,
        top_n=35,
        n_label=10,
        title="Feature Importance Agreement (Fan vs Judge)"
    )

    plot_shap_importance_difference(
        imp_f, imp_j,
        top_n=30,
        title="Which Factors Matter More to Fans vs Judges?"
    )

    plot_shap_dependence_compare(
        feature_for_dependence,
        Xf_te, shap_f,
        Xj_te, shap_j,
        title="Mechanism Difference",
        n_bins=12
    )


if __name__ == "__main__":
    main()


# %matplotlib inline  # ✅ Jupyter 建议打开（如果你在 notebook 里）

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr

import shap
import xgboost as xgb

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 160


# =========================
# 1) Load X/y
# =========================
def load_Xy(X_path, y_path):
    X = pd.read_csv(X_path)
    y_df = pd.read_csv(y_path)
    y = y_df.iloc[:, 0] if y_df.shape[1] >= 1 else y_df

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean(numeric_only=True)).fillna(0.0).astype(float)

    y = pd.to_numeric(y, errors="coerce").astype(float)
    mask = y.notna()
    return X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)


# =========================
# 2) Train XGBoost
# =========================
def train_xgb_regressor(X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = xgb.XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=random_state
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    return model, X_train, X_test, y_train, y_test, r2, rmse


# =========================
# 3) SHAP helpers
# =========================
def get_shap_values(model, X_background, X_eval):
    explainer = shap.Explainer(model, X_background)
    return explainer(X_eval)


def mean_abs_shap(shap_values, feature_names):
    vals = np.abs(shap_values.values).mean(axis=0)
    return pd.Series(vals, index=feature_names)


# ============================================================
# Plot 1) Rank correlation scatter (fix overlap + return table)
# ============================================================
def plot_shap_rank_correlation(
    imp_fan, imp_judge, top_n=35, n_label=10,
    title="Feature Importance Agreement (Fan vs Judge)"
):
    df = pd.DataFrame({"fan": imp_fan, "judge": imp_judge}).fillna(0.0)
    df["max_imp"] = df[["fan", "judge"]].max(axis=1)
    df = df.sort_values("max_imp", ascending=False).head(top_n).copy()

    df["rank_fan"] = df["fan"].rank(ascending=False, method="average")
    df["rank_judge"] = df["judge"].rank(ascending=False, method="average")
    df["gap"] = df["rank_fan"] - df["rank_judge"]
    df["abs_gap"] = df["gap"].abs()

    rho, p = spearmanr(df["rank_fan"], df["rank_judge"])

    df_big = (
        df.sort_values("abs_gap", ascending=False)
          .head(n_label)
          .loc[:, ["rank_fan", "rank_judge", "gap"]]
          .rename(columns={"rank_fan": "Fan", "rank_judge": "Judge", "gap": "Gap"})
    )

    fig, ax = plt.subplots(figsize=(8.2, 6))

    sc = ax.scatter(
        df["rank_fan"], df["rank_judge"],
        c=df["gap"],
        cmap="coolwarm",
        alpha=0.85
    )

    mn = min(df["rank_fan"].min(), df["rank_judge"].min())
    mx = max(df["rank_fan"].max(), df["rank_judge"].max())
    ax.plot([mn, mx], [mn, mx], linestyle="--", color="gray")

    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("Fan feature rank (1 = most important)")
    ax.set_ylabel("Judge feature rank (1 = most important)")
    ax.set_title(f"{title}\nSpearman ρ = {rho:.3f} (p = {p:.3g})",
                 fontweight="bold")

    # 标注（保持你原来的方向：朝右）
    for feat in df_big.index:
        ax.annotate(
            feat,
            (df.loc[feat, "rank_fan"], df.loc[feat, "rank_judge"]),
            textcoords="offset points",
            xytext=(6, 5),
            ha="left",
            fontsize=9
        )

    # ✅ 关键修改：把 colorbar 明显往右移
    cbar = fig.colorbar(sc, ax=ax, pad=0.22)
    cbar.set_label("Rank gap (Fan − Judge)")

    plt.tight_layout()
    plt.show()

    return df_big



# ============================================================
# Plot 2) Importance difference bar (Spectral)
# ============================================================
def plot_shap_importance_difference(imp_fan, imp_judge, top_n=30,
                                   title="Which Factors Matter More to Fans vs Judges?"):
    df = pd.DataFrame({"fan": imp_fan, "judge": imp_judge}).fillna(0.0)
    df["delta"] = df["fan"] - df["judge"]
    df["max_imp"] = df[["fan", "judge"]].max(axis=1)
    df = df.sort_values("max_imp", ascending=False).head(top_n)
    df = df.sort_values("delta")

    norm = plt.Normalize(df["delta"].min(), df["delta"].max())
    colors = plt.cm.Spectral(norm(df["delta"].values))

    plt.figure(figsize=(8, 7))
    plt.barh(df.index, df["delta"], color=colors)
    plt.axvline(0, linestyle="--", color="black")
    plt.xlabel("Δ mean(|SHAP|) = Fan − Judge")
    plt.title(title, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ============================================================
# Plot 3) Side-by-side dependence compare (fix last point line)
# ============================================================
def _binned_mean(x, y, n_bins=12):
    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) == 0:
        return np.array([]), np.array([])

    bins = np.linspace(np.nanmin(x), np.nanmax(x), n_bins + 1)
    inds = np.digitize(x, bins) - 1

    centers, means = [], []
    for b in range(n_bins):
        mask = inds == b
        if mask.sum() >= 3:
            centers.append(np.nanmean(x[mask]))
            means.append(np.nanmean(y[mask]))

    if len(centers) == 0:
        return np.array([]), np.array([])

    centers = np.array(centers)
    means = np.array(means)

    # ✅ 关键：按 x 从小到大排序，保证折线不会“跳”或漏最后点
    order = np.argsort(centers)
    return centers[order], means[order]


def plot_shap_dependence_compare(feature, X_fan, shap_fan,
                                 X_judge, shap_judge,
                                 title="Mechanism Difference", n_bins=12):

    fan_color = plt.cm.Spectral(0.75)
    judge_color = plt.cm.Spectral(0.25)

    x_f = X_fan[feature].values
    y_f = shap_fan[:, feature].values
    x_j = X_judge[feature].values
    y_j = shap_judge[:, feature].values

    cx_f, my_f = _binned_mean(x_f, y_f, n_bins)
    cx_j, my_j = _binned_mean(x_j, y_j, n_bins)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    axes[0].scatter(x_f, y_f, alpha=0.35, color=fan_color)
    if len(cx_f) >= 2:  # ✅ 至少两个点再画线
        axes[0].plot(cx_f, my_f, linewidth=2, color=fan_color)
    axes[0].axhline(0, linestyle="--", color="gray")
    axes[0].set_title("Fan", fontweight="bold")
    axes[0].set_xlabel(feature)
    axes[0].set_ylabel("SHAP value")

    axes[1].scatter(x_j, y_j, alpha=0.35, color=judge_color)
    if len(cx_j) >= 2:
        axes[1].plot(cx_j, my_j, linewidth=2, color=judge_color)
    axes[1].axhline(0, linestyle="--", color="gray")
    axes[1].set_title("Judge", fontweight="bold")
    axes[1].set_xlabel(feature)

    fig.suptitle(f"{title}: {feature}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =========================
# 4) Main
# =========================
def main():
    FAN_X_PATH   = "fan_X_shap_ready.csv"
    FAN_Y_PATH   = "fan_y_shap_ready.csv"
    JUDGE_X_PATH = "judge_X_shap_ready.csv"
    JUDGE_Y_PATH = "judge_y_shap_ready.csv"

    feature_for_dependence = "week"  # or age, etc.

    X_fan, y_fan = load_Xy(FAN_X_PATH, FAN_Y_PATH)
    X_jud, y_jud = load_Xy(JUDGE_X_PATH, JUDGE_Y_PATH)

    # align feature spaces
    all_cols = sorted(set(X_fan.columns).union(set(X_jud.columns)))
    X_fan = X_fan.reindex(columns=all_cols, fill_value=0.0)
    X_jud = X_jud.reindex(columns=all_cols, fill_value=0.0)

    model_f, Xf_tr, Xf_te, *_ = train_xgb_regressor(X_fan, y_fan)
    model_j, Xj_tr, Xj_te, *_ = train_xgb_regressor(X_jud, y_jud)

    shap_f = get_shap_values(model_f, Xf_tr, Xf_te)
    shap_j = get_shap_values(model_j, Xj_tr, Xj_te)

    imp_f = mean_abs_shap(shap_f, Xf_te.columns)
    imp_j = mean_abs_shap(shap_j, Xj_te.columns)

    # ---- Plot 1 + return table ----
    df_gap = plot_shap_rank_correlation(
        imp_f, imp_j,
        top_n=35,
        n_label=10,
        title="Feature Importance Agreement (Fan vs Judge)"
    )

    # ✅ 单独输出表格（不作为图片）
    print("\nLargest rank gaps (table):")
    try:
        from IPython.display import display
        display(df_gap)
    except Exception:
        print(df_gap)

    # ---- Plot 2 ----
    plot_shap_importance_difference(
        imp_f, imp_j,
        top_n=30,
        title="Which Factors Matter More to Fans vs Judges?"
    )

    # ---- Plot 3 ----
    plot_shap_dependence_compare(
        feature_for_dependence,
        Xf_te, shap_f,
        Xj_te, shap_j,
        title="Mechanism Difference",
        n_bins=12
    )


if __name__ == "__main__":
    main()


# If you are in Jupyter/Notebook, keep this:
%matplotlib inline

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

import shap
import xgboost as xgb

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 160


# =========================
# Plot helpers (COLOR = reference scheme)
# =========================
def plot_shap_bar(shap_values, X_eval, title="Target", top_k=15, figsize=(7, 5)):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    idx = np.argsort(mean_abs)[::-1][:top_k]
    feats = X_eval.columns[idx]
    colors = plt.cm.Spectral(np.linspace(0, 1, len(feats)))

    plt.figure(figsize=figsize)
    plt.barh(
        range(len(feats)),
        mean_abs[idx][::-1],
        color=colors[::-1],
        alpha=0.85
    )
    plt.yticks(range(len(feats)), feats[::-1])
    plt.xlabel("Mean |SHAP value|")
    plt.title(f"SHAP importance ({title})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_shap_beeswarm(shap_values, X_eval, title="Target", top_k=15, figsize=(7, 6)):
    plt.figure(figsize=figsize)
    shap.summary_plot(
        shap_values,
        X_eval,
        max_display=top_k,
        show=False,
        cmap="coolwarm",
        color_bar=True,
        plot_size=None
    )
    plt.title(f"SHAP distribution ({title})", fontsize=14, fontweight="bold")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()


def plot_shap_top_feature_share(shap_values, X_eval, title="Target", top_k=10, figsize=(6.5, 6)):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    s = pd.Series(mean_abs, index=X_eval.columns).sort_values(ascending=False)
    top = s.head(top_k)

    colors = plt.cm.Spectral(np.linspace(0.1, 0.9, len(top)))

    plt.figure(figsize=figsize)
    wedges, *_ = plt.pie(
        top.values,
        labels=None,
        autopct="%1.1f%%",
        startangle=45,
        pctdistance=0.82,
        colors=colors,
        wedgeprops=dict(width=0.38, edgecolor="w")
    )
    plt.text(0, 0, "Impact\nshare", ha="center", va="center",
             fontsize=12, fontweight="bold")
    plt.title(f"Top feature share ({title})", fontsize=14, fontweight="bold")
    plt.legend(
        wedges, top.index.tolist(),
        title="Features",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False
    )
    plt.tight_layout()
    plt.show()


def plot_shap_waterfall(shap_values, title="Target", max_display=12, figsize=(8, 6)):
    idx = int(np.argmax(np.abs(shap_values.values).sum(axis=1)))

    plt.figure(figsize=figsize)
    shap.plots.waterfall(
        shap_values[idx],
        max_display=max_display,
        show=False
    )
    plt.title(f"Waterfall ({title})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_shap_dependence(shap_values, X_eval, feature=None, title="Target", figsize=(6, 5)):
    if feature is None:
        mean_abs = np.abs(shap_values.values).mean(axis=0)
        feature = X_eval.columns[int(np.argmax(mean_abs))]

    plt.figure(figsize=figsize)
    shap.plots.scatter(
        shap_values[:, feature],
        color=shap_values,
        show=False
    )
    plt.title(f"Dependence: {feature} ({title})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# =========================
# Main pipeline: within-week y + fan_long features + SHAP plots
# =========================
COMBINED_PATH = "derive_final_filled.csv"
FAN_LONG_PATH = "dwts_fan_long_for_regression.csv"

# ---- Load combined & build y ----
df = pd.read_csv(COMBINED_PATH)
df["rule_used"] = df["rule_used"].astype(str).str.lower()

grp = df.groupby(["season", "week"])
df["n_in_week"] = grp["contestant"].transform("nunique")

# percent weeks: bigger combined_percent => better => smaller rank
df["r_from_percent"] = grp["combined_percent"].rank(method="average", ascending=False)

# rank weeks: already rank (smaller better)
df["r_from_rank"] = pd.to_numeric(df["combined_rank"], errors="coerce")

df["r_within_week"] = np.where(df["rule_used"].eq("rank"), df["r_from_rank"], df["r_from_percent"])
df["r_within_week"] = pd.to_numeric(df["r_within_week"], errors="coerce")

df["y_within_week_pct"] = np.where(
    df["n_in_week"] > 1,
    1.0 - (df["r_within_week"] - 1.0) / (df["n_in_week"] - 1.0),
    np.nan
)

y = pd.to_numeric(df["y_within_week_pct"], errors="coerce").astype(float)

print("y_within_week_pct summary:")
print(y.describe())

# ---- Load fan_long & merge features ----
fan = pd.read_csv(FAN_LONG_PATH)

# standardize contestant strings to improve merge
df["contestant"] = df["contestant"].astype(str).str.strip()
fan["contestant"] = fan["contestant"].astype(str).str.strip()

feat_cols = [
    "season", "week", "contestant",
    "ballroom_partner",
    "celebrity_industry",
    "celebrity_homestate",
    "celebrity_homecountry_region",
    "celebrity_age_during_season"
]
feat_cols = [c for c in feat_cols if c in fan.columns]
fan_feat = fan[feat_cols].drop_duplicates(subset=["season", "week", "contestant"])

df2 = df.merge(fan_feat, on=["season", "week", "contestant"], how="left")

merge_rate = df2["celebrity_age_during_season"].notna().mean() if "celebrity_age_during_season" in df2.columns else np.nan
print(f"Merge fill rate (age not-null): {merge_rate:.3f}")

# ---- Build X ----
drop_cols = [
    "contestant",
    "y_within_week_pct", "n_in_week", "r_from_percent", "r_from_rank", "r_within_week",
    "est_fan_vote_share", "certainty_std", "ci_lower", "ci_upper", "sim_success_rate",
    "actual_eliminated", "is_final_week", "source",
    "rule_used",
    "vote_rank", "judge_rank", "judge_percent",
    "combined_rank", "combined_percent",
    "season", "week"
]
X = df2.drop(columns=[c for c in drop_cols if c in df2.columns], errors="ignore").copy()

cat_cols = ["ballroom_partner", "celebrity_industry", "celebrity_homestate", "celebrity_homecountry_region"]
valid_cat = [c for c in cat_cols if c in X.columns and X[c].nunique(dropna=True) > 1]
if valid_cat:
    X = pd.get_dummies(X, columns=valid_cat, drop_first=True)

X = X.replace([np.inf, -np.inf], np.nan)
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.mean(numeric_only=True)).fillna(0.0).astype(float)

mask = y.notna()
X = X.loc[mask].reset_index(drop=True)
y2 = y.loc[mask].reset_index(drop=True)

print("X shape:", X.shape, "y shape:", y2.shape)

# ---- Train XGB ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y2, test_size=0.2, random_state=42
)

model = xgb.XGBRegressor(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42
)

model.fit(X_train, y_train)
pred = model.predict(X_test)
r2 = r2_score(y_test, pred)
rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
print(f"[Within-week percentile] R2={r2:.4f}, RMSE={rmse:.4f}, X_test={X_test.shape}")

# ---- SHAP ----
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

# ---- Plots (FORCE SHOW one-by-one) ----
plot_shap_top_feature_share(shap_values, X_test, title="Within-week Percentile", top_k=10, figsize=(6.5, 6))
plot_shap_bar(shap_values, X_test, title="Within-week Percentile", top_k=15, figsize=(7, 5))
plot_shap_beeswarm(shap_values, X_test, title="Within-week Percentile", top_k=15, figsize=(7, 6))
plot_shap_waterfall(shap_values, title="Within-week Percentile", max_display=12, figsize=(8, 6))
plot_shap_dependence(shap_values, X_test, feature=None, title="Within-week Percentile", figsize=(6, 5))
