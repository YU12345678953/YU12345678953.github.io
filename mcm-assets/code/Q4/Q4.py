import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata

# =========================
# User settings
# =========================
CSV_PATH = "derive_final_filled.csv"  # <-- change to your file path
N_SIMS = 10000                                         # Monte Carlo per week
RANDOM_SEED = 42

# Parameter grid for sigmoid weights w_t = 1/(1+exp(-a*(disp-b)))
A_GRID = np.array([2, 4, 6, 8, 10, 12])                # steepness
B_GRID = np.array([0.02, 0.04, 0.06, 0.08, 0.10])      # midpoint (judge dispersion scale; adjust if needed)

# If certainty_std is missing, approximate sigma from CI: (upper-lower)/(2*1.96)
USE_CI_TO_FILL_STD = True

# Dispersion metric of judge_percent within a week: "sd" or "iqr"
DISP_METRIC = "sd"

# =========================
# Helpers
# =========================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_dispersion(judge_percent: np.ndarray, metric="sd") -> float:
    jp = np.asarray(judge_percent, dtype=float)
    if len(jp) <= 1:
        return 0.0
    if metric == "sd":
        return float(np.std(jp, ddof=1))
    elif metric == "iqr":
        q75, q25 = np.percentile(jp, [75, 25])
        return float(q75 - q25)
    else:
        raise ValueError("DISP_METRIC must be 'sd' or 'iqr'")

def sample_vote_shares(mu: np.ndarray, sigma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Approx posterior of vote shares using Normal(mu, sigma), then:
    - truncate at 0
    - renormalize to sum to 1
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, 0.0)

    draws = rng.normal(loc=mu, scale=sigma)
    draws = np.maximum(draws, 0.0)  # truncate at 0

    s = draws.sum()
    if s <= 0:
        # fallback: uniform if everything collapsed to 0
        return np.ones_like(draws) / len(draws)
    return draws / s

def elimination_entropy_from_probs(p_elim: np.ndarray, k_elim: int) -> float:
    """
    If k_elim==1: p_elim sums to 1 (approximately), entropy is standard.
    If k_elim>1: p_elim sums to k_elim (expected eliminated count), we normalize by k_elim
                to get a "who gets eliminated" distribution.
    """
    p = np.asarray(p_elim, dtype=float)
    if k_elim <= 0:
        return np.nan
    q = p / float(k_elim)
    q = np.clip(q, 0, 1)
    q = q / (q.sum() + 1e-12)
    q = np.clip(q, 1e-12, 1.0)
    return float(-np.sum(q * np.log(q)))

def pareto_frontier(points: np.ndarray):
    """
    points: array of shape (n,2) with columns [F, U], to be maximized.
    returns boolean mask indicating Pareto-efficient points (non-dominated).
    """
    F = points[:, 0]
    U = points[:, 1]
    n = len(points)
    is_eff = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_eff[i]:
            continue
        # point i is dominated if exists j with Fj>=Fi and Uj>=Ui and at least one strict
        dominates_i = (F >= F[i]) & (U >= U[i]) & ((F > F[i]) | (U > U[i]))
        if np.any(dominates_i):
            is_eff[i] = False
        else:
            # point i dominates others
            dominated_by_i = (F[i] >= F) & (U[i] >= U) & ((F[i] > F) | (U[i] > U))
            is_eff[dominated_by_i] = False
            is_eff[i] = True
    return is_eff

# =========================
# Load & validate
# =========================
df = pd.read_csv(CSV_PATH)

required_cols = [
    "season", "week", "contestant",
    "est_fan_vote_share", "certainty_std",
    "ci_lower", "ci_upper",
    "judge_percent", "judge_rank",
    "actual_eliminated", "is_final_week"
]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Clean / types
df["season"] = df["season"].astype(int)
df["week"] = df["week"].astype(int)
df["judge_percent"] = pd.to_numeric(df["judge_percent"], errors="coerce")
df["judge_rank"] = pd.to_numeric(df["judge_rank"], errors="coerce")
df["est_fan_vote_share"] = pd.to_numeric(df["est_fan_vote_share"], errors="coerce")
df["certainty_std"] = pd.to_numeric(df["certainty_std"], errors="coerce")
df["ci_lower"] = pd.to_numeric(df["ci_lower"], errors="coerce")
df["ci_upper"] = pd.to_numeric(df["ci_upper"], errors="coerce")

# Fill missing std from CI if desired
if USE_CI_TO_FILL_STD:
    approx_std = (df["ci_upper"] - df["ci_lower"]) / (2.0 * 1.96)
    df["certainty_std"] = df["certainty_std"].where(df["certainty_std"].notna(), approx_std)

# Any remaining missing std -> small epsilon (so simulation doesn't break)
df["certainty_std"] = df["certainty_std"].fillna(1e-6)

# Filter out rows missing key values
df = df.dropna(subset=["judge_percent", "judge_rank", "est_fan_vote_share"])

# =========================
# Precompute per-week structures
# =========================
# Decide k_elim per week from actual_eliminated count (fallback 1 for non-final; 0 for final week)
week_groups = {}
for (s, w), g in df.groupby(["season", "week"]):
    g = g.copy().reset_index(drop=True)
    is_final = bool(g["is_final_week"].iloc[0])
    k = int(g["actual_eliminated"].sum()) if "actual_eliminated" in g.columns else 1
    if is_final:
        # Usually no elimination in final week (ranking decides winner). We'll skip for uncertainty calc.
        k_elim = 0
    else:
        k_elim = k if k > 0 else 1

    # Dispersion of judges this week
    disp = compute_dispersion(g["judge_percent"].values, metric=DISP_METRIC)

    week_groups[(s, w)] = {
        "data": g,
        "is_final": is_final,
        "k_elim": k_elim,
        "disp": disp
    }

# =========================
# Core evaluation for one (a,b)
# =========================
def evaluate_system(a: float, b: float, n_sims=N_SIMS, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    entropies = []
    fairness_rhos = []

    for (s, w), info in week_groups.items():
        g = info["data"]
        is_final = info["is_final"]
        k_elim = info["k_elim"]
        disp = info["disp"]

        # Dynamic weight based on judge dispersion (bounded to [0,1])
        w_t = sigmoid(a * (disp - b))

        # --- Fairness (deterministic): use mean vote share ---
        J = g["judge_percent"].values.astype(float)
        V_mean = g["est_fan_vote_share"].values.astype(float)
        # ensure vote shares sum to 1 (sometimes they won't due to estimation noise)
        V_mean = np.maximum(V_mean, 0.0)
        V_mean = V_mean / (V_mean.sum() + 1e-12)

        S_det = (1.0 - w_t) * J + w_t * V_mean

        # Convert to ranks (lower rank number = better)
        # rankdata gives 1..n; we want higher score => better => smaller rank
        det_rank = rankdata(-S_det, method="average")
        judge_rank = g["judge_rank"].values.astype(float)

        rho = spearmanr(det_rank, judge_rank, nan_policy="omit").correlation
        if np.isfinite(rho):
            fairness_rhos.append(float(rho))

        # --- Uncertainty: simulate elimination probabilities (skip final weeks) ---
        if is_final or k_elim <= 0:
            continue

        mu = g["est_fan_vote_share"].values.astype(float)
        #sigma = g["certainty_std"].values.astype(float)
        SIGMA_MULT = 2.0  # 1.0, 1.5, 2.0, 3.0 都可以扫一下
        sigma = g["certainty_std"].to_numpy(float) * SIGMA_MULT


        n = len(g)
        elim_counts = np.zeros(n, dtype=int)

        for _ in range(n_sims):
            V = sample_vote_shares(mu, sigma, rng)
            S = (1.0 - w_t) * J + w_t * V

            # eliminate bottom k by score (lowest S)
            # If ties: stable argpartition handles; you can randomize ties if you want.
            idx = np.argpartition(S, k_elim - 1)[:k_elim]
            elim_counts[idx] += 1

        p_elim = elim_counts / float(n_sims)
        H = elimination_entropy_from_probs(p_elim, k_elim=k_elim)
        if np.isfinite(H):
            entropies.append(H)

    U = float(np.mean(entropies)) if entropies else np.nan
    F = float(np.mean(fairness_rhos)) if fairness_rhos else np.nan
    return F, U

# =========================
# Sweep grid -> Pareto frontier
# =========================
results = []
for a in A_GRID:
    for b in B_GRID:
        F, U = evaluate_system(a=float(a), b=float(b))
        results.append({"a": float(a), "b": float(b), "F_fairness": F, "U_uncertainty": U})

res_df = pd.DataFrame(results).dropna()

# Identify Pareto-efficient points (maximize both F and U)
pts = res_df[["F_fairness", "U_uncertainty"]].values
eff_mask = pareto_frontier(pts)
res_df["pareto"] = eff_mask

# =========================
# Plot
# =========================
plt.figure()
plt.scatter(res_df["F_fairness"], res_df["U_uncertainty"])
front = res_df[res_df["pareto"]].sort_values("F_fairness")
plt.plot(front["F_fairness"], front["U_uncertainty"], marker="o")
plt.xlabel("Fairness / Technical relevance (avg Spearman with judge_rank)")
plt.ylabel("Uncertainty / Suspense (avg elimination entropy)")
plt.title("Pareto frontier over (a,b) dynamic-weight systems")
plt.show()

# =========================
# Print top candidates (choose a knee or add constraints)
# =========================
print("\nPareto-efficient candidates:")
print(front[["a", "b", "F_fairness", "U_uncertainty"]].to_string(index=False))

# Example: choose best uncertainty subject to fairness >= 0.6
F0 = 0.6
cand = res_df[res_df["F_fairness"] >= F0].sort_values("U_uncertainty", ascending=False).head(10)
print(f"\nTop uncertainty with fairness >= {F0}:")
print(cand[["a", "b", "F_fairness", "U_uncertainty", "pareto"]].to_string(index=False))

# Save results
res_df.to_csv("pareto_results_dynamic_weight.csv", index=False)
print("\nSaved: pareto_results_dynamic_weight.csv")


# ============================================================
# Pareto Frontier for Voting-System Design (DWTS-style)
# Two objectives:
#   F = Technical relevance / Fairness (avg Spearman with judge_rank)
#   U = Uncertainty / Suspense (avg elimination entropy via Monte Carlo)
#
# INPUT: CSV with columns you listed:
# season, week, contestant, est_fan_vote_share, certainty_std, ci_lower, ci_upper,
# sim_success_rate, actual_eliminated, is_final_week, rule_used, vote_rank, judge_rank,
# judge_percent, combined_rank, combined_percent, source
#
# OUTPUTS:
# - pareto_results_dynamic_weight.csv
# - A Pareto scatter plot + frontier line
#
# Progress:
# - outer tqdm: parameter grid
# - optional inner tqdm: weeks within each parameter pair
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata
from tqdm import tqdm
from itertools import product

# =========================
# User settings
# =========================
CSV_PATH = "derive_final_filled.csv"   # <-- change this
N_SIMS = 1000                                          # start with 2000; 5000+ if you have time
RANDOM_SEED = 42

# Parameter grid for sigmoid weights: w_t = 1/(1+exp(-a*(disp-b)))
A_GRID = np.array([4, 8, 12])                          # steepness
B_GRID = np.array([0.03, 0.05, 0.07])                  # midpoint (scale depends on judge dispersion)

# If certainty_std missing, approximate sigma from CI: (upper-lower)/(2*1.96)
USE_CI_TO_FILL_STD = True

# Dispersion metric of judge_percent within a week: "sd" or "iqr"
DISP_METRIC = "sd"

# Progress toggles
SHOW_WEEK_PROGRESS = False   # True = nested tqdm for weeks (slower to render, but more feedback)

# Optional: treat weeks with missing/poor sim_success_rate
# If you want to ignore weeks with very low sim_success_rate, set a threshold (e.g., 0.2).
FILTER_BY_SIM_SUCCESS = False
SIM_SUCCESS_MIN = 0.0

# =========================
# Helpers
# =========================
def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

def compute_dispersion(judge_percent: np.ndarray, metric: str = "sd") -> float:
    jp = np.asarray(judge_percent, dtype=float)
    if len(jp) <= 1:
        return 0.0
    if metric == "sd":
        return float(np.std(jp, ddof=1))
    if metric == "iqr":
        q75, q25 = np.percentile(jp, [75, 25])
        return float(q75 - q25)
    raise ValueError("DISP_METRIC must be 'sd' or 'iqr'")

def sample_vote_shares(mu: np.ndarray, sigma: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Approx vote-share uncertainty via Normal(mu, sigma), then enforce simplex:
      - truncate at 0
      - renormalize to sum to 1
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, 0.0)

    draws = rng.normal(loc=mu, scale=sigma)
    draws = np.maximum(draws, 0.0)

    s = draws.sum()
    if s <= 0:
        return np.ones_like(draws) / len(draws)
    return draws / s

def elimination_entropy_from_probs(p_elim: np.ndarray, k_elim: int) -> float:
    """
    If k_elim==1, p_elim sums ~1 -> standard entropy.
    If k_elim>1, p_elim sums ~k_elim -> normalize by k_elim to form a distribution.
    """
    if k_elim <= 0:
        return np.nan
    p = np.asarray(p_elim, dtype=float)
    q = p / float(k_elim)
    q = np.clip(q, 1e-12, None)
    q = q / q.sum()
    return float(-np.sum(q * np.log(q)))

def pareto_frontier(points: np.ndarray) -> np.ndarray:
    """
    points: (n,2) columns [F, U], maximize both.
    returns boolean mask indicating Pareto-efficient points.
    """
    F = points[:, 0]
    U = points[:, 1]
    n = len(points)
    is_eff = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_eff[i]:
            continue
        dominated = (F >= F[i]) & (U >= U[i]) & ((F > F[i]) | (U > U[i]))
        if np.any(dominated):
            is_eff[i] = False
        else:
            dominates_others = (F[i] >= F) & (U[i] >= U) & ((F[i] > F) | (U[i] > U))
            is_eff[dominates_others] = False
            is_eff[i] = True
    return is_eff

# =========================
# Load & validate
# =========================
df = pd.read_csv(CSV_PATH)

required_cols = [
    "season", "week", "contestant",
    "est_fan_vote_share", "certainty_std",
    "ci_lower", "ci_upper",
    "actual_eliminated", "is_final_week",
    "judge_percent", "judge_rank"
]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Types & cleaning
df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
df["week"] = pd.to_numeric(df["week"], errors="coerce").astype("Int64")

for c in ["judge_percent", "judge_rank", "est_fan_vote_share", "certainty_std", "ci_lower", "ci_upper"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Fill missing std from CI
if USE_CI_TO_FILL_STD:
    approx_std = (df["ci_upper"] - df["ci_lower"]) / (2.0 * 1.96)
    df["certainty_std"] = df["certainty_std"].where(df["certainty_std"].notna(), approx_std)

df["certainty_std"] = df["certainty_std"].fillna(1e-6)

# Optional filter by sim_success_rate if present and enabled
if FILTER_BY_SIM_SUCCESS and "sim_success_rate" in df.columns:
    df["sim_success_rate"] = pd.to_numeric(df["sim_success_rate"], errors="coerce").fillna(1.0)
    df = df[df["sim_success_rate"] >= SIM_SUCCESS_MIN].copy()

# Drop rows missing core values
df = df.dropna(subset=["season", "week", "contestant", "judge_percent", "judge_rank", "est_fan_vote_share"]).copy()
df["season"] = df["season"].astype(int)
df["week"] = df["week"].astype(int)

# Ensure boolean-ish columns
# actual_eliminated can be 0/1 or True/False
df["actual_eliminated"] = df["actual_eliminated"].astype(int)
df["is_final_week"] = df["is_final_week"].astype(bool)

# =========================
# Precompute per-week structures
# =========================
week_groups = {}
for (s, w), g in df.groupby(["season", "week"], sort=True):
    g = g.copy().reset_index(drop=True)

    is_final = bool(g["is_final_week"].iloc[0])

    # number eliminated this week (from data)
    k = int(g["actual_eliminated"].sum())
    if is_final:
        k_elim = 0  # skip uncertainty on final week
    else:
        k_elim = k if k > 0 else 1  # if data says 0 but not final, assume 1 (safe fallback)

    disp = compute_dispersion(g["judge_percent"].values, metric=DISP_METRIC)

    week_groups[(s, w)] = {
        "data": g,
        "is_final": is_final,
        "k_elim": k_elim,
        "disp": disp
    }

if not week_groups:
    raise ValueError("No (season, week) groups found after cleaning. Check your CSV/path.")

# =========================
# Core evaluation for one (a,b)
# =========================
def evaluate_system(a: float, b: float, n_sims: int, seed: int, show_week_progress: bool):
    rng = np.random.default_rng(seed)

    entropies = []
    fairness_rhos = []

    items = list(week_groups.items())
    it = tqdm(items, desc=f"Weeks (a={a}, b={b})", leave=False) if show_week_progress else items

    for (s, w), info in it:
        g = info["data"]
        is_final = info["is_final"]
        k_elim = info["k_elim"]
        disp = info["disp"]

        # Dynamic weight for fan votes
        w_t = sigmoid(a * (disp - b))

        # ---------- Fairness ----------
        J = g["judge_percent"].values.astype(float)

        V_mean = g["est_fan_vote_share"].values.astype(float)
        V_mean = np.maximum(V_mean, 0.0)
        V_mean = V_mean / (V_mean.sum() + 1e-12)

        S_det = (1.0 - w_t) * J + w_t * V_mean
        det_rank = rankdata(-S_det, method="average")     # higher score => better (lower rank number)
        judge_rank = g["judge_rank"].values.astype(float)

        rho = spearmanr(det_rank, judge_rank, nan_policy="omit").correlation
        if np.isfinite(rho):
            fairness_rhos.append(float(rho))

        # ---------- Uncertainty (skip final weeks) ----------
        if is_final or k_elim <= 0:
            continue

        mu = g["est_fan_vote_share"].values.astype(float)
        sigma = g["certainty_std"].values.astype(float)

        n = len(g)
        elim_counts = np.zeros(n, dtype=int)

        # Monte Carlo simulations
        for _ in range(n_sims):
            V = sample_vote_shares(mu, sigma, rng)
            S = (1.0 - w_t) * J + w_t * V

            # eliminate bottom k by score (lowest S)
            idx = np.argpartition(S, k_elim - 1)[:k_elim]
            elim_counts[idx] += 1

        p_elim = elim_counts / float(n_sims)
        H = elimination_entropy_from_probs(p_elim, k_elim=k_elim)
        if np.isfinite(H):
            entropies.append(H)

    U = float(np.mean(entropies)) if entropies else np.nan
    F = float(np.mean(fairness_rhos)) if fairness_rhos else np.nan
    return F, U

# =========================
# Sweep grid -> results
# =========================
param_grid = list(product(A_GRID, B_GRID))

results = []
outer = tqdm(param_grid, desc="Sweeping (a,b) systems")

for a, b in outer:
    F, U = evaluate_system(
        a=float(a),
        b=float(b),
        n_sims=N_SIMS,
        seed=RANDOM_SEED,
        show_week_progress=SHOW_WEEK_PROGRESS
    )
    results.append({"a": float(a), "b": float(b), "F_fairness": F, "U_uncertainty": U})

res_df = pd.DataFrame(results).dropna()

if res_df.empty:
    raise ValueError("All results are NaN after evaluation. Check data columns and values.")

# Pareto-efficient points
pts = res_df[["F_fairness", "U_uncertainty"]].values
eff_mask = pareto_frontier(pts)
res_df["pareto"] = eff_mask

# =========================
# Plot
# =========================
plt.figure()
plt.scatter(res_df["F_fairness"], res_df["U_uncertainty"])
front = res_df[res_df["pareto"]].sort_values("F_fairness")
plt.plot(front["F_fairness"], front["U_uncertainty"], marker="o")
plt.xlabel("Fairness / Technical relevance (avg Spearman with judge_rank)")
plt.ylabel("Uncertainty / Suspense (avg elimination entropy)")
plt.title("Pareto frontier over dynamic-weight systems")
plt.show()

# =========================
# Print & save
# =========================
print("\nPareto-efficient candidates (sorted by fairness):")
print(front[["a", "b", "F_fairness", "U_uncertainty"]].to_string(index=False))

# Example: choose best uncertainty subject to fairness >= threshold
F0 = 0.60
cand = res_df[res_df["F_fairness"] >= F0].sort_values("U_uncertainty", ascending=False).head(10)
print(f"\nTop uncertainty with fairness >= {F0}:")
print(cand[["a", "b", "F_fairness", "U_uncertainty", "pareto"]].to_string(index=False))

OUT_PATH = "pareto_results_dynamic_weight.csv"
res_df.to_csv(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")

# =========================
# Quick runtime tips (change these and re-run)
# =========================
# 1) Start fast:
#    N_SIMS = 2000
#    A_GRID = [4, 8, 12]
#    B_GRID = [0.03, 0.05, 0.07]
# 2) If you have time later:
#    N_SIMS = 5000 or 10000
# 3) If weights all collapse to ~0 or ~1:
#    adjust B_GRID to match your judge dispersion scale.


import numpy as np
import pandas as pd

# =========================
# Config
# =========================
INPUT_CSV = "derive_final_filled.csv"
OUT_PANEL = "df_panel_ready.csv"
OUT_WEEK  = "df_week.csv"

# 小的数值下限，避免除零/全常数带来的数值问题
EPS = 1e-12
MIN_STD = 1e-6  # certainty_std 的最小下限（避免 0 导致模拟退化）

# =========================
# Helpers
# =========================
def coerce_numeric(df, cols):
    """Force columns to numeric (float), invalid -> NaN."""
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def compute_std_from_ci(ci_lower, ci_upper):
    """
    Normal approx: CI = mean +/- 1.96*std  (for 95% CI)
    std ≈ (upper - lower) / (2*1.96)
    """
    return (ci_upper - ci_lower) / (2.0 * 1.96)

def within_week_nunique(df, group_cols, col):
    return df.groupby(group_cols)[col].transform("nunique")

def compute_Y_from_pos(pos, n):
    """
    Yi = 1 - (pos - 1)/(n - 1)
    handle n<=1 gracefully.
    """
    denom = (n - 1).astype(float)
    y = 1.0 - (pos.astype(float) - 1.0) / denom.replace({0.0: np.nan})
    # 若 n==1（理论上不会），给 1.0
    y = y.fillna(1.0)
    # 数值安全：clip 到 [0,1]
    return y.clip(0.0, 1.0)

# =========================
# Load
# =========================
df = pd.read_csv(INPUT_CSV)

expected_cols = [
    "season","week","contestant","est_fan_vote_share","certainty_std","ci_lower","ci_upper",
    "sim_success_rate","actual_eliminated","is_final_week","rule_used",
    "vote_rank","judge_rank","judge_percent","combined_rank","combined_percent","source"
]
missing = [c for c in expected_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing expected columns: {missing}")

# Basic type cleanup
df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
df["week"]   = pd.to_numeric(df["week"], errors="coerce").astype("Int64")
df["contestant"] = df["contestant"].astype(str)

num_cols = [
    "est_fan_vote_share","certainty_std","ci_lower","ci_upper",
    "sim_success_rate","vote_rank","judge_rank","judge_percent",
    "combined_rank","combined_percent"
]
df = coerce_numeric(df, num_cols)

# Ensure boolean-ish columns
# actual_eliminated / is_final_week may be 0/1, True/False, or strings.
df["actual_eliminated"] = df["actual_eliminated"].astype(str).str.lower().map(
    {"true": True, "false": False, "1": True, "0": False}
).fillna(df["actual_eliminated"]).astype("bool", errors="ignore")

df["is_final_week"] = df["is_final_week"].astype(str).str.lower().map(
    {"true": True, "false": False, "1": True, "0": False}
).fillna(df["is_final_week"]).astype("bool", errors="ignore")

# =========================
# 1) De-duplicate: one row per (season, week, contestant)
# =========================
before = len(df)
df = df.sort_values(["season","week","contestant"]).drop_duplicates(
    subset=["season","week","contestant"], keep="first"
).reset_index(drop=True)
after = len(df)
if after < before:
    print(f"[INFO] Dropped duplicates: {before - after}")

# =========================
# 2) Add n_sw (within-week contestant count)
# =========================
df["n_sw"] = within_week_nunique(df, ["season","week"], "contestant").astype(int)

# =========================
# 3) Build judge comparable scale Y_judge_norm using your formula
#    Yi = 1 - (pos - 1)/(n - 1)
# where pos is implied position. Here we use judge_rank as pos_judge.
# =========================
# If judge_rank has missing values, we can reconstruct from judge_percent as fallback.
# judge_rank should be 1=best. If missing, rank judge_percent descending to get position.
missing_judge_rank = df["judge_rank"].isna().sum()
if missing_judge_rank > 0:
    print(f"[WARN] judge_rank has {missing_judge_rank} missing values. Recomputing pos_judge from judge_percent for those rows.")
    # rank judge_percent descending within week
    pos_from_pct = (
        df.groupby(["season","week"])["judge_percent"]
          .rank(ascending=False, method="average")
    )
    df["pos_judge"] = df["judge_rank"].copy()
    df.loc[df["pos_judge"].isna(), "pos_judge"] = pos_from_pct[df["pos_judge"].isna()]
else:
    df["pos_judge"] = df["judge_rank"]

df["Y_judge_norm"] = compute_Y_from_pos(df["pos_judge"], df["n_sw"])

# =========================
# 4) Certainty std cleanup: ensure certainty_std exists and is reasonable
# =========================
# 4.1 clip mu (vote share mean) into [0,1]
df["est_fan_vote_share"] = df["est_fan_vote_share"].clip(0.0, 1.0)

# 4.2 if certainty_std missing or <=0, try to infer from CI
bad_std = df["certainty_std"].isna() | (df["certainty_std"] <= 0)
if bad_std.any():
    inferred = compute_std_from_ci(df.loc[bad_std, "ci_lower"], df.loc[bad_std, "ci_upper"])
    df.loc[bad_std, "certainty_std"] = inferred
    print(f"[INFO] Replaced missing/<=0 certainty_std using CI for {bad_std.sum()} rows.")

# 4.3 still missing? fill with within-week median; still missing? global median; finally MIN_STD
still_bad = df["certainty_std"].isna() | (df["certainty_std"] <= 0)
if still_bad.any():
    # within-week median
    week_median = df.groupby(["season","week"])["certainty_std"].transform("median")
    df.loc[still_bad, "certainty_std"] = week_median[still_bad]
    still_bad = df["certainty_std"].isna() | (df["certainty_std"] <= 0)
    if still_bad.any():
        global_median = df["certainty_std"].median(skipna=True)
        df.loc[still_bad, "certainty_std"] = global_median
        still_bad = df["certainty_std"].isna() | (df["certainty_std"] <= 0)

# 4.4 enforce a minimum std
df["certainty_std"] = df["certainty_std"].clip(lower=MIN_STD)

# =========================
# 5) Create df_week: weekly aggregates for dynamic weight & diagnostics
# =========================
df_week = (
    df.groupby(["season","week"], as_index=False)
      .agg(
          n_sw=("contestant","nunique"),
          is_final_week=("is_final_week","max"),
          delta_t_judge_percent=("judge_percent","std"),
          delta_t_Y_judge_norm=("Y_judge_norm","std"),
          sim_success_rate_mean=("sim_success_rate","mean")
      )
)

# std can be NaN if only 1 contestant; set to 0
df_week["delta_t_judge_percent"] = df_week["delta_t_judge_percent"].fillna(0.0)
df_week["delta_t_Y_judge_norm"]  = df_week["delta_t_Y_judge_norm"].fillna(0.0)

# =========================
# 6) Save outputs
# =========================
# panel ready: keep everything plus new columns
panel_cols = [
    "season","week","contestant",
    "est_fan_vote_share","certainty_std","ci_lower","ci_upper",
    "sim_success_rate","actual_eliminated","is_final_week","rule_used",
    "vote_rank","judge_rank","judge_percent","combined_rank","combined_percent","source",
    "n_sw","pos_judge","Y_judge_norm"
]
df_panel_ready = df[panel_cols].copy()

df_panel_ready.to_csv(OUT_PANEL, index=False)
df_week.to_csv(OUT_WEEK, index=False)

print("\n[DONE] Wrote:")
print(f" - {OUT_PANEL}  (rows={len(df_panel_ready)}, cols={len(df_panel_ready.columns)})")
print(f" - {OUT_WEEK}   (rows={len(df_week)}, cols={len(df_week.columns)})")

# =========================
# 7) Quick sanity checks
# =========================
# Y range
print("\n[CHECK] Y_judge_norm range:", float(df_panel_ready["Y_judge_norm"].min()), "to", float(df_panel_ready["Y_judge_norm"].max()))
# n_sw range
print("[CHECK] n_sw range:", int(df_panel_ready["n_sw"].min()), "to", int(df_panel_ready["n_sw"].max()))
# any remaining NaNs in key columns
key_cols = ["est_fan_vote_share","certainty_std","pos_judge","Y_judge_norm","judge_percent"]
na_counts = df_panel_ready[key_cols].isna().sum()
print("\n[CHECK] NaN counts in key columns:\n", na_counts)


import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

# ==========================================================
# Inputs / Outputs
# ==========================================================
PANEL_CSV = "df_panel_ready.csv"
WEEK_CSV  = "df_week.csv"

OUT_SYSTEMS = "df_systems.csv"
OUT_WEEKMET = "df_week_metrics.csv"
OUT_PARETO  = "df_pareto.csv"

# ==========================================================
# Sweep settings
# ==========================================================
N_SIMS = 5000     # Monte Carlo per week
BOTTOM_K = 1       # bottom-k eliminated each non-final week
SEED = 42

# Grid for (a,b) in w_t = sigmoid(a*(delta_t - b))
A_VALUES = [0.5, 1, 2, 4, 8]
B_VALUES = [0.01, 0.03, 0.06, 0.10, 0.15, 0.20]

# Use which delta_t
DELTA_COL = "delta_t_judge_percent"  # from df_week.csv; alternative: delta_t_Y_judge_norm

# ==========================================================
# Utilities
# ==========================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def normalize_simplex(v):
    """Clip at 0 and renormalize to sum 1; if all zeros -> uniform."""
    v = np.asarray(v, dtype=float)
    v = np.maximum(0.0, v)
    s = v.sum()
    if s <= 0:
        return np.ones_like(v) / len(v)
    return v / s

def simulate_vote_shares(mu, sigma, n_sims, rng):
    """
    Draw ~ N(mu, sigma), clip at 0, renormalize to simplex (sum=1), repeat n_sims.
    Returns: (n_sims, n)
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    draws = rng.normal(loc=mu[None, :], scale=sigma[None, :], size=(n_sims, len(mu)))
    draws = np.maximum(0.0, draws)
    sums = draws.sum(axis=1, keepdims=True)

    # handle rare all-zero rows
    zero_rows = (sums[:, 0] <= 0)
    if np.any(zero_rows):
        draws[zero_rows, :] = 1.0
        sums[zero_rows, :] = draws[zero_rows, :].sum(axis=1, keepdims=True)

    return draws / sums

def elimination_probs_from_scores(S_sims, bottom_k=1):
    """
    S_sims: (n_sims, n), larger is better.
    Return p_elim: (n,) probability each contestant is eliminated (frequency in bottom_k).
    """
    n_sims, n = S_sims.shape
    # get indices of bottom_k smallest for each simulation
    idx = np.argpartition(S_sims, kth=bottom_k-1, axis=1)[:, :bottom_k]  # (n_sims, bottom_k)
    flat = idx.reshape(-1)
    counts = np.bincount(flat, minlength=n).astype(float)
    return counts / n_sims

def entropy(p):
    """Natural-log entropy of a probability vector."""
    p = np.asarray(p, dtype=float)
    s = p.sum()
    if s <= 0:
        return np.nan
    p = p / s
    p = np.clip(p, 1e-15, 1.0)
    return float(-np.sum(p * np.log(p)))

def spearman_week(S_mean, judge_rank):
    """
    Spearman correlation between rule-implied positions and judge positions.
    - S_mean larger is better -> position 1 is best
    - judge_rank already: 1 is best
    """
    S_mean = np.asarray(S_mean, dtype=float)
    judge_rank = np.asarray(judge_rank, dtype=float)

    # convert S_mean to positions (1 best)
    pos_rule = rankdata(-S_mean, method="average")

    # if constant -> undefined
    if np.allclose(pos_rule, pos_rule[0]) or np.allclose(judge_rank, judge_rank[0]):
        return np.nan

    return float(spearmanr(pos_rule, judge_rank, nan_policy="omit").correlation)

def pareto_mask_maximize(x, y):
    """
    Return boolean mask of Pareto-efficient points maximizing both x and y.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated = (x >= x[i]) & (y >= y[i]) & ((x > x[i]) | (y > y[i]))
        if np.any(dominated):
            keep[i] = False
    return keep

# ==========================================================
# Load & Validate
# ==========================================================
df_panel = pd.read_csv(PANEL_CSV)
df_week  = pd.read_csv(WEEK_CSV)

# Required columns in panel
req_panel = [
    "season", "week", "contestant",
    "est_fan_vote_share", "certainty_std",
    "judge_rank", "Y_judge_norm",
    "is_final_week"
]
missing = [c for c in req_panel if c not in df_panel.columns]
if missing:
    raise ValueError(f"Missing columns in {PANEL_CSV}: {missing}")

# Required columns in week
req_week = ["season", "week", "n_sw", DELTA_COL, "is_final_week"]
missing_w = [c for c in req_week if c not in df_week.columns]
if missing_w:
    raise ValueError(f"Missing columns in {WEEK_CSV}: {missing_w}")

# Coerce types (robust)
df_panel["season"] = pd.to_numeric(df_panel["season"], errors="coerce").astype(int)
df_panel["week"]   = pd.to_numeric(df_panel["week"], errors="coerce").astype(int)
df_panel["contestant"] = df_panel["contestant"].astype(str)

for c in ["est_fan_vote_share","certainty_std","judge_rank","Y_judge_norm"]:
    df_panel[c] = pd.to_numeric(df_panel[c], errors="coerce")

# bool-ish
df_panel["is_final_week"] = df_panel["is_final_week"].astype(bool)

df_week["season"] = pd.to_numeric(df_week["season"], errors="coerce").astype(int)
df_week["week"]   = pd.to_numeric(df_week["week"], errors="coerce").astype(int)
df_week["is_final_week"] = df_week["is_final_week"].astype(bool)
df_week[DELTA_COL] = pd.to_numeric(df_week[DELTA_COL], errors="coerce").fillna(0.0)

# Deduplicate panel rows (one row per season-week-contestant)
df_panel = (df_panel.sort_values(["season","week","contestant"])
                   .drop_duplicates(["season","week","contestant"], keep="first")
                   .reset_index(drop=True))

# Recompute n_sw in panel (do NOT trust file)
df_panel["n_sw"] = df_panel.groupby(["season","week"])["contestant"].transform("nunique").astype(int)

# Bring delta_t into panel (many-to-one merge)
df = df_panel.merge(
    df_week[["season","week",DELTA_COL]],
    on=["season","week"],
    how="left",
    validate="many_to_one"
)
df[DELTA_COL] = df[DELTA_COL].fillna(0.0)

# Filter out broken rows
df = df.dropna(subset=["est_fan_vote_share","certainty_std","judge_rank","Y_judge_norm"]).copy()
df["est_fan_vote_share"] = df["est_fan_vote_share"].clip(0.0, 1.0)
df["certainty_std"] = df["certainty_std"].clip(lower=1e-6)
df["Y_judge_norm"] = df["Y_judge_norm"].clip(0.0, 1.0)

# ==========================================================
# Build week groups
# ==========================================================
week_groups = []
for (s, w), g in df.groupby(["season","week"], sort=False):
    n = int(g["n_sw"].iloc[0])
    if n < 2:
        continue
    is_final = bool(g["is_final_week"].iloc[0])
    delta_t = float(g[DELTA_COL].iloc[0])

    # Ensure stable ordering inside week
    g = g.sort_values("contestant").reset_index(drop=True)

    week_groups.append((s, w, g, n, is_final, delta_t))

print(f"[INFO] Week groups ready: {len(week_groups)}")

# ==========================================================
# Sweep (a,b) systems
# ==========================================================
rng = np.random.default_rng(SEED)

systems = []
week_metrics = []

for a in A_VALUES:
    for b in B_VALUES:
        system_id = f"sigmoid_a{a}_b{b}"
        Hs, rhos = [], []
        used_U, used_F = 0, 0
        total_weeks = 0

        for s, w, g, n, is_final, delta_t in week_groups:
            total_weeks += 1
            w_t = float(sigmoid(a * (delta_t - b)))

            # vectors
            mu = g["est_fan_vote_share"].to_numpy(float)
            sigma = g["certainty_std"].to_numpy(float)
            J = g["Y_judge_norm"].to_numpy(float)
            judge_rank = g["judge_rank"].to_numpy(float)

            # ---- Fairness: deterministic weekly Spearman using mean rule score ----
            V_mean = normalize_simplex(mu)
            S_mean = (1.0 - w_t) * J + w_t * V_mean

            rho_t = spearman_week(S_mean, judge_rank)
            if np.isfinite(rho_t):
                rhos.append(rho_t)
                used_F += 1

            # ---- Suspense: only non-final weeks ----
            H_t = np.nan
            if not is_final:
                V_sims = simulate_vote_shares(mu, sigma, N_SIMS, rng)
                S_sims = (1.0 - w_t) * J[None, :] + w_t * V_sims
                p_elim = elimination_probs_from_scores(S_sims, bottom_k=BOTTOM_K)
                H_t = entropy(p_elim)
                if np.isfinite(H_t):
                    Hs.append(H_t)
                    used_U += 1

            week_metrics.append({
                "system_id": system_id,
                "a": a, "b": b,
                "season": s, "week": w,
                "n_sw": n,
                "is_final_week": is_final,
                "delta_t": delta_t,
                "w_t": w_t,
                "rho_t": rho_t,
                "H_t": H_t
            })

        systems.append({
            "system_id": system_id,
            "a": a, "b": b,
            "N_sims": N_SIMS,
            "BOTTOM_K": BOTTOM_K,
            "F_avg_spearman": float(np.nanmean(rhos)) if len(rhos) else np.nan,
            "U_avg_entropy": float(np.nanmean(Hs)) if len(Hs) else np.nan,
            "weeks_total": total_weeks,
            "weeks_used_F": used_F,
            "weeks_used_U": used_U
        })

        print(f"[{system_id}] F={systems[-1]['F_avg_spearman']:.4f}  U={systems[-1]['U_avg_entropy']:.4f}")

df_systems = pd.DataFrame(systems)
df_weekmet = pd.DataFrame(week_metrics)

# ==========================================================
# Pareto frontier (maximize both F and U)
# ==========================================================
valid = df_systems["F_avg_spearman"].notna() & df_systems["U_avg_entropy"].notna()
df_systems["pareto"] = False
if valid.any():
    x = df_systems.loc[valid, "F_avg_spearman"].to_numpy()
    y = df_systems.loc[valid, "U_avg_entropy"].to_numpy()
    mask = pareto_mask_maximize(x, y)
    df_systems.loc[df_systems.index[valid], "pareto"] = mask

df_pareto = df_systems[df_systems["pareto"]].sort_values(
    ["F_avg_spearman","U_avg_entropy"], ascending=[False, False]
)

# ==========================================================
# Save
# ==========================================================
df_systems.to_csv(OUT_SYSTEMS, index=False)
df_weekmet.to_csv(OUT_WEEKMET, index=False)
df_pareto.to_csv(OUT_PARETO, index=False)

print("\n[DONE] Outputs:")
print(f" - {OUT_SYSTEMS}  rows={len(df_systems)}")
print(f" - {OUT_WEEKMET}  rows={len(df_weekmet)}")
print(f" - {OUT_PARETO}   rows={len(df_pareto)}")

print("\n[TOP Pareto points]")
print(df_pareto[["system_id","a","b","F_avg_spearman","U_avg_entropy"]].head(10).to_string(index=False))


import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("df_systems.csv")

# 只用有数值的点
df = df.dropna(subset=["F_avg_spearman", "U_avg_entropy"]).copy()

# 如果你已经有 pareto 列就用；没有也能自己算（这里假设已经有）
if "pareto" not in df.columns:
    raise ValueError("df_systems.csv 没有 pareto 列，请确认你运行的是最新版 sweep 代码。")

# 画点云
plt.figure()
plt.scatter(df["F_avg_spearman"], df["U_avg_entropy"], marker="o", alpha=0.6)

# 高亮帕累托点
df_p = df[df["pareto"] == True].copy()
if len(df_p) > 0:
    plt.scatter(df_p["F_avg_spearman"], df_p["U_avg_entropy"], marker="x", s=80)

    # 把帕累托点按 F 从高到低排，标注前 5 个
    df_p = df_p.sort_values(["F_avg_spearman", "U_avg_entropy"], ascending=False)
    topk = df_p.head(5)
    for _, r in topk.iterrows():
        plt.text(r["F_avg_spearman"], r["U_avg_entropy"], r["system_id"], fontsize=8)

plt.xlabel("F_avg_spearman (Fairness / technical relevance)")
plt.ylabel("U_avg_entropy (Suspense / elimination entropy)")
plt.title("Pareto Frontier: Fairness vs Suspense")
plt.show()


import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

# ==========================================================
# Inputs / Outputs
# ==========================================================
PANEL_CSV = "df_panel_ready.csv"
WEEK_CSV  = "df_week.csv"

OUT_SYSTEMS = "df_systems.csv"
OUT_WEEKMET = "df_week_metrics.csv"
OUT_PARETO  = "df_pareto.csv"
OUT_TARGET  = "df_target_band.csv"

# ==========================================================
# Goal
# ==========================================================
U_MIN, U_MAX = 0.5, 1.0   # you want 1>U>0.5
F_MAX = 0.6               # you want F<0.6

# ==========================================================
# Sweep settings
# ==========================================================
N_SIMS = 4000       # 100太小会抖；4000比较稳
SEED = 42

# --- key knobs ---
SIGMA_MULT = 1.0    # 降低一些，避免 U 过高；你可以试 1.4~2.0
BOTTOM_K = 2        # danger-zone bottom-2 (提升U更稳定)

USE_W_POWER = True
W_POWER = 0.5      # <1 推 w 更偏 fan(降低F)，但不要太小，避免U过高

# Grid for (a,b) in w_t = sigmoid(a*(delta_t - b))
# 想 F<0.6：需要更多周 w_t 偏大 -> b 要更小、a 可大一点
A_VALUES = [2, 4, 8, 16]
B_VALUES = [-0.10, -0.08, -0.05, -0.02, 0.0, 0.005, 0.01, 0.02, 0.03]

DELTA_COL = "delta_t_judge_percent"

# ==========================================================
# Utilities
# ==========================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def normalize_simplex(v):
    v = np.asarray(v, dtype=float)
    v = np.maximum(0.0, v)
    s = v.sum()
    if s <= 0:
        return np.ones_like(v) / len(v)
    return v / s

def simulate_vote_shares(mu, sigma, n_sims, rng):
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    draws = rng.normal(loc=mu[None, :], scale=sigma[None, :], size=(n_sims, len(mu)))
    draws = np.maximum(0.0, draws)
    sums = draws.sum(axis=1, keepdims=True)
    zero_rows = (sums[:, 0] <= 0)
    if np.any(zero_rows):
        draws[zero_rows, :] = 1.0
        sums[zero_rows, :] = draws[zero_rows, :].sum(axis=1, keepdims=True)
    return draws / sums

def bottom_k_probs_from_scores(S_sims, bottom_k=1):
    n_sims, n = S_sims.shape
    idx = np.argpartition(S_sims, kth=bottom_k-1, axis=1)[:, :bottom_k]
    flat = idx.reshape(-1)
    counts = np.bincount(flat, minlength=n).astype(float)
    return counts / n_sims

def entropy(p):
    p = np.asarray(p, dtype=float)
    s = p.sum()
    if s <= 0:
        return np.nan
    p = p / s
    p = np.clip(p, 1e-15, 1.0)
    return float(-np.sum(p * np.log(p)))

def spearman_week(S_mean, judge_rank):
    S_mean = np.asarray(S_mean, dtype=float)
    judge_rank = np.asarray(judge_rank, dtype=float)
    pos_rule = rankdata(-S_mean, method="average")
    if np.allclose(pos_rule, pos_rule[0]) or np.allclose(judge_rank, judge_rank[0]):
        return np.nan
    return float(spearmanr(pos_rule, judge_rank, nan_policy="omit").correlation)

def pareto_mask_maximize(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dominated = (x >= x[i]) & (y >= y[i]) & ((x > x[i]) | (y > y[i]))
        if np.any(dominated):
            keep[i] = False
    return keep

# ==========================================================
# Load & Validate
# ==========================================================
df_panel = pd.read_csv(PANEL_CSV)
df_week  = pd.read_csv(WEEK_CSV)

req_panel = ["season","week","contestant","est_fan_vote_share","certainty_std","judge_rank","Y_judge_norm","is_final_week"]
for c in req_panel:
    if c not in df_panel.columns:
        raise ValueError(f"Missing {c} in {PANEL_CSV}")

req_week = ["season","week","n_sw",DELTA_COL,"is_final_week"]
for c in req_week:
    if c not in df_week.columns:
        raise ValueError(f"Missing {c} in {WEEK_CSV}")

# types
df_panel["season"] = pd.to_numeric(df_panel["season"], errors="coerce").astype(int)
df_panel["week"]   = pd.to_numeric(df_panel["week"], errors="coerce").astype(int)
df_panel["contestant"] = df_panel["contestant"].astype(str)
for c in ["est_fan_vote_share","certainty_std","judge_rank","Y_judge_norm"]:
    df_panel[c] = pd.to_numeric(df_panel[c], errors="coerce")
df_panel["is_final_week"] = df_panel["is_final_week"].astype(bool)

df_week["season"] = pd.to_numeric(df_week["season"], errors="coerce").astype(int)
df_week["week"]   = pd.to_numeric(df_week["week"], errors="coerce").astype(int)
df_week["is_final_week"] = df_week["is_final_week"].astype(bool)
df_week[DELTA_COL] = pd.to_numeric(df_week[DELTA_COL], errors="coerce").fillna(0.0)

# dedup and n_sw
df_panel = (df_panel.sort_values(["season","week","contestant"])
                   .drop_duplicates(["season","week","contestant"], keep="first")
                   .reset_index(drop=True))
df_panel["n_sw"] = df_panel.groupby(["season","week"])["contestant"].transform("nunique").astype(int)

# merge delta
df = df_panel.merge(df_week[["season","week",DELTA_COL]], on=["season","week"], how="left", validate="many_to_one")
df[DELTA_COL] = df[DELTA_COL].fillna(0.0)

# clean
df = df.dropna(subset=["est_fan_vote_share","certainty_std","judge_rank","Y_judge_norm"]).copy()
df["est_fan_vote_share"] = df["est_fan_vote_share"].clip(0.0, 1.0)
df["certainty_std"] = df["certainty_std"].clip(lower=1e-6) * SIGMA_MULT
df["Y_judge_norm"] = df["Y_judge_norm"].clip(0.0, 1.0)

# ==========================================================
# Build week groups
# ==========================================================
week_groups = []
for (s, w), g in df.groupby(["season","week"], sort=False):
    n = int(g["n_sw"].iloc[0])
    if n < 3:  # bottom-2 needs >=3
        continue
    is_final = bool(g["is_final_week"].iloc[0])
    delta_t = float(g[DELTA_COL].iloc[0])
    g = g.sort_values("contestant").reset_index(drop=True)
    week_groups.append((s, w, g, n, is_final, delta_t))

print(f"[INFO] Week groups ready: {len(week_groups)} | sigma_mult={SIGMA_MULT} | W_POWER={W_POWER} | bottom_k={BOTTOM_K}")

# ==========================================================
# Sweep (a,b) systems
# ==========================================================
rng = np.random.default_rng(SEED)
systems = []
week_metrics = []

for a in A_VALUES:
    for b in B_VALUES:
        system_id = f"normU_a{a}_b{b}_sig{SIGMA_MULT}_k{BOTTOM_K}_p{W_POWER}"
        Hs_norm, rhos = [], []
        used_U, used_F = 0, 0
        total_weeks = 0

        for s, w, g, n, is_final, delta_t in week_groups:
            total_weeks += 1

            w_raw = float(sigmoid(a * (delta_t - b)))
            w_t = (w_raw ** W_POWER) if USE_W_POWER else w_raw
            w_t = float(np.clip(w_t, 0.0, 1.0))

            mu = g["est_fan_vote_share"].to_numpy(float)
            sigma = g["certainty_std"].to_numpy(float)
            J = g["Y_judge_norm"].to_numpy(float)
            judge_rank = g["judge_rank"].to_numpy(float)

            # Fairness (weekly Spearman)
            V_mean = normalize_simplex(mu)
            S_mean = (1.0 - w_t) * J + w_t * V_mean
            rho_t = spearman_week(S_mean, judge_rank)
            if np.isfinite(rho_t):
                rhos.append(rho_t)
                used_F += 1

            # Suspense (normalized entropy) on non-final weeks
            H_norm = np.nan
            if not is_final:
                V_sims = simulate_vote_shares(mu, sigma, N_SIMS, rng)
                S_sims = (1.0 - w_t) * J[None, :] + w_t * V_sims
                p_bottom = bottom_k_probs_from_scores(S_sims, bottom_k=BOTTOM_K)
                H = entropy(p_bottom)
                # --- normalize by log(n) so U in [0,1] ---
                H_norm = float(H / np.log(n)) if np.isfinite(H) and n > 1 else np.nan

                if np.isfinite(H_norm):
                    Hs_norm.append(H_norm)
                    used_U += 1

            week_metrics.append({
                "system_id": system_id,
                "a": a, "b": b,
                "season": s, "week": w,
                "n_sw": n,
                "is_final_week": is_final,
                "delta_t": delta_t,
                "w_t": w_t,
                "rho_t": rho_t,
                "H_norm": H_norm
            })

        U_avg = float(np.nanmean(Hs_norm)) if len(Hs_norm) else np.nan
        F_avg = float(np.nanmean(rhos)) if len(rhos) else np.nan

        systems.append({
            "system_id": system_id,
            "a": a, "b": b,
            "N_sims": N_SIMS,
            "SIGMA_MULT": SIGMA_MULT,
            "BOTTOM_K": BOTTOM_K,
            "W_POWER": W_POWER,
            "F_avg_spearman": F_avg,
            "U_avg_entropy_norm": U_avg,
            "weeks_total": total_weeks,
            "weeks_used_F": used_F,
            "weeks_used_U": used_U
        })

        print(f"[{system_id}] F={F_avg:.4f}  U_norm={U_avg:.4f}")

df_systems = pd.DataFrame(systems)
df_weekmet = pd.DataFrame(week_metrics)

# ==========================================================
# Pareto frontier (maximize F and U_norm) + also output "target" region
# ==========================================================
valid = df_systems["F_avg_spearman"].notna() & df_systems["U_avg_entropy_norm"].notna()
df_systems["pareto"] = False
if valid.any():
    x = df_systems.loc[valid, "F_avg_spearman"].to_numpy()
    y = df_systems.loc[valid, "U_avg_entropy_norm"].to_numpy()
    mask = pareto_mask_maximize(x, y)
    df_systems.loc[df_systems.index[valid], "pareto"] = mask

df_pareto = df_systems[df_systems["pareto"]].sort_values(
    ["U_avg_entropy_norm","F_avg_spearman"], ascending=[False, True]
)

# Target region: 0.5<U<1 and F<0.6
df_target = df_systems[
    (df_systems["U_avg_entropy_norm"] > U_MIN) &
    (df_systems["U_avg_entropy_norm"] < U_MAX) &
    (df_systems["F_avg_spearman"] < F_MAX)
].sort_values(["U_avg_entropy_norm","F_avg_spearman"], ascending=[False, True])

# ==========================================================
# Save
# ==========================================================
df_systems.to_csv(OUT_SYSTEMS, index=False)
df_weekmet.to_csv(OUT_WEEKMET, index=False)
df_pareto.to_csv(OUT_PARETO, index=False)
df_target.to_csv(OUT_TARGET, index=False)

print("\n[DONE] Outputs:")
print(f" - {OUT_SYSTEMS}")
print(f" - {OUT_WEEKMET}")
print(f" - {OUT_PARETO}")
print(f" - {OUT_TARGET}  (target band U_norm in (0.5,1) and F<0.6)")

print("\n[TOP target systems (want U high, F low)]")
print(df_target[["system_id","a","b","F_avg_spearman","U_avg_entropy_norm"]].head(15).to_string(index=False))


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读数据
df = pd.read_csv("df_systems.csv")

# 防御
df = df.dropna(subset=["F_avg_spearman", "U_avg_entropy_norm"]).copy()

# =========================
# 折中指标（U 高 & F 低）
# =========================
df["tradeoff"] = df["U_avg_entropy_norm"] * (1.0 - df["F_avg_spearman"])

# 可选：防止极端值主导颜色（对 2%–98% 做 clip）
lo, hi = df["tradeoff"].quantile([0.02, 0.98])
df["tradeoff_clip"] = df["tradeoff"].clip(lo, hi)

# =========================
# 画图
# =========================
plt.figure()

sc = plt.scatter(
    df["F_avg_spearman"],
    df["U_avg_entropy_norm"],
    c=df["tradeoff_clip"],
    cmap="viridis",        # 学术论文非常常用、色盲友好
    alpha=0.8
)

plt.xlabel("F_avg_spearman (fairness / technical relevance)")
plt.ylabel("U_avg_entropy_norm (normalized suspense entropy)")
plt.title("Fairness–Suspense Tradeoff (Color = U × (1 − F))")

# 颜色条
cbar = plt.colorbar(sc)
cbar.set_label("Tradeoff score  U × (1 − F)")

plt.show()


import pandas as pd
import matplotlib.pyplot as plt

# 读数据
df = pd.read_csv("df_systems.csv")

# 防御
df = df.dropna(subset=["F_avg_spearman", "U_avg_entropy_norm"])

# =========================
# 画图：所有点同色
# =========================
plt.figure()

plt.scatter(
    df["F_avg_spearman"],
    df["U_avg_entropy_norm"],
    alpha=0.7
)

plt.xlabel("F_avg_spearman (fairness / technical relevance)")
plt.ylabel("U_avg_entropy_norm (normalized suspense entropy)")
plt.title("Fairness vs Suspense across Candidate Voting Systems")

plt.show()


import pandas as pd
import numpy as np

df = pd.read_csv("df_systems.csv").dropna(subset=["F_avg_spearman","U_avg_entropy_norm"]).copy()

# 归一化到 0-1，避免量纲影响
F = df["F_avg_spearman"].to_numpy()
U = df["U_avg_entropy_norm"].to_numpy()

F_norm = (F - F.min()) / (F.max() - F.min() + 1e-12)
U_norm = (U - U.min()) / (U.max() - U.min() + 1e-12)

# 理想点：F高、U高 => (1,1)
# 如果你更偏悬念，可以把 ideal_F 调低一点，比如 0.7；更偏公平就调高一点
ideal_F, ideal_U = 1.0, 1.0

dist = np.sqrt((F_norm - ideal_F)**2 + (U_norm - ideal_U)**2)
df["knee_score"] = dist

best = df.sort_values("knee_score").head(1)

print("=== Knee (closest-to-ideal) system ===")
print(best[["system_id","a","b","F_avg_spearman","U_avg_entropy_norm","knee_score","SIGMA_MULT","BOTTOM_K","W_POWER"]])


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SYSTEMS_CSV = "df_systems.csv"

# =========================
# 1) Load and validate
# =========================
df = pd.read_csv(SYSTEMS_CSV).copy()

# 兼容：U 列名可能是 U_avg_entropy_norm（归一化）或 U_avg_entropy（未归一化）
u_col_candidates = ["U_avg_entropy_norm", "U_avg_entropy"]
u_col = None
for c in u_col_candidates:
    if c in df.columns:
        u_col = c
        break
if u_col is None:
    raise ValueError(f"Cannot find U column. Expected one of {u_col_candidates} in {SYSTEMS_CSV}")

if "F_avg_spearman" not in df.columns:
    raise ValueError("Cannot find F_avg_spearman in df_systems.csv")

df = df.dropna(subset=["F_avg_spearman", u_col]).copy()

F = df["F_avg_spearman"].to_numpy(float)
U = df[u_col].to_numpy(float)

# =========================
# 2) Normalize to [0,1]
# =========================
F_min, F_max = float(np.min(F)), float(np.max(F))
U_min, U_max = float(np.min(U)), float(np.max(U))

F_norm = (F - F_min) / (F_max - F_min + 1e-12)
U_norm = (U - U_min) / (U_max - U_min + 1e-12)

df["F_norm"] = F_norm
df["U_norm"] = U_norm

# =========================
# 3) Distance to ideal point (1,1)
# =========================
ideal_F, ideal_U = 1.0, 1.0
df["dist_to_ideal"] = np.sqrt((df["F_norm"] - ideal_F) ** 2 + (df["U_norm"] - ideal_U) ** 2)

# Pick the final system: smallest distance
best_idx = df["dist_to_ideal"].idxmin()
best = df.loc[best_idx].copy()

# =========================
# 4) Plot: color by distance (smaller distance = better)
# =========================
plt.figure()

sc = plt.scatter(
    df["F_avg_spearman"],
    df[u_col],
    c=df["dist_to_ideal"],
    cmap="viridis_r",   # 反转：距离小更“亮/显眼”
    alpha=0.85
)

cbar = plt.colorbar(sc)
cbar.set_label("Distance to ideal (normalized space)")

# Mark the chosen point
plt.scatter(
    [best["F_avg_spearman"]],
    [best[u_col]],
    s=180,
    facecolors="none",
    edgecolors="black",
    linewidths=2
)

label = best.get("system_id", f"idx={best_idx}")
plt.text(
    best["F_avg_spearman"],
    best[u_col],
    f"  SELECTED: {label}",
    fontsize=9,
    va="center"
)

plt.xlabel("F_avg_spearman (fairness / technical relevance)")
plt.ylabel(f"{u_col} (suspense)")
plt.title("Candidate Systems colored by distance to Ideal (High Fairness, High Suspense)")
plt.show()

# =========================
# 5) Output: information you need
# =========================
print("\n=== Selected final system (closest to ideal in normalized space) ===")
cols_core = ["system_id", "a", "b", "F_avg_spearman", u_col, "dist_to_ideal", "F_norm", "U_norm"]

# 这些列如果存在也一起输出（兼容不同版本的 df_systems）
extra_cols = []
for c in ["SIGMA_MULT", "BOTTOM_K", "W_POWER", "N_sims", "N_sims", "N_SIMS", "weeks_total", "weeks_used_U", "weeks_used_F"]:
    if c in df.columns and c not in cols_core:
        extra_cols.append(c)

cols_out = [c for c in cols_core if c in df.columns] + extra_cols
print(best[cols_out].to_string())

print("\n=== Notes ===")
print(f"- Distance computed in normalized (F_norm, U_norm) space with ideal=(1,1).")
print(f"- F range: [{F_min:.4f}, {F_max:.4f}] ; U range: [{U_min:.4f}, {U_max:.4f}]")
print(f"- If you want to bias more toward suspense, set ideal_F < 1 (e.g., 0.8) and rerun.")


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SYSTEMS_CSV = "df_systems.csv"

# ==========================================================
# 1) Load systems
# ==========================================================
df = pd.read_csv(SYSTEMS_CSV).copy()

# 兼容不同版本列名：U 可能叫 U_avg_entropy_norm 或 U_avg_entropy
u_col_candidates = ["U_avg_entropy_norm", "U_avg_entropy"]
u_col = next((c for c in u_col_candidates if c in df.columns), None)
if u_col is None:
    raise ValueError(f"Cannot find U column in {SYSTEMS_CSV}. Expected one of {u_col_candidates}")

if "F_avg_spearman" not in df.columns:
    raise ValueError(f"Cannot find F_avg_spearman in {SYSTEMS_CSV}")

df = df.dropna(subset=["F_avg_spearman", u_col]).copy()

# ==========================================================
# 2) Normalize F and U to [0,1] and compute distance to ideal (1,1)
# ==========================================================
F = df["F_avg_spearman"].to_numpy(float)
U = df[u_col].to_numpy(float)

F_min, F_max = float(F.min()), float(F.max())
U_min, U_max = float(U.min()), float(U.max())

df["F_norm"] = (F - F_min) / (F_max - F_min + 1e-12)
df["U_norm"] = (U - U_min) / (U_max - U_min + 1e-12)

# Distance to ideal point (high fairness, high suspense) in normalized space
df["dist_to_ideal"] = np.sqrt((df["F_norm"] - 1.0)**2 + (df["U_norm"] - 1.0)**2)

# Selected point = minimum distance
best_idx = df["dist_to_ideal"].idxmin()
best = df.loc[best_idx].copy()

# ==========================================================
# 3) Plot: SHAP-like style (blue<->red) colored by distance
#    - Use a diverging colormap similar to SHAP (blue-white-red).
#    - Small distance = "better" (closer to ideal) -> make it RED.
#      So we color by "closeness" = 1 - normalized distance.
# ==========================================================
# Normalize distance for coloring
d = df["dist_to_ideal"].to_numpy(float)
d_min, d_max = float(d.min()), float(d.max())
df["dist_norm"] = (d - d_min) / (d_max - d_min + 1e-12)

# Closeness: higher is better (closer to ideal)
df["closeness"] = 1.0 - df["dist_norm"]  # 0..1

# SHAP-like diverging colormap
CMAP = "coolwarm"  # very similar vibe to SHAP's blue-red

# Pick an arrow/text color from the "high" end of the colormap (reddish)
# (Using a fixed hex keeps it consistent and clean)
SELECT_COLOR = "#E45756"  # warm red similar to coolwarm high end

plt.figure()

sc = plt.scatter(
    df["F_avg_spearman"],
    df[u_col],
    c=df["closeness"],
    cmap=CMAP,
    alpha=0.9
)

# Colorbar like SHAP
cbar = plt.colorbar(sc)
cbar.set_label("Closeness to ideal (higher = closer to high fairness & high suspense)")

plt.xlabel("F_avg_spearman (fairness / technical relevance)")
plt.ylabel(f"{u_col} (suspense)")
plt.title("Candidate Voting Systems (SHAP-style colors by closeness to ideal)")

# ==========================================================
# 4) Annotate selected point with a nice arrow (no black circle)
# ==========================================================
x_sel = float(best["F_avg_spearman"])
y_sel = float(best[u_col])

# Place label to the right & slightly above; adjust if you want
x_text = x_sel + 0.015
y_text = y_sel + 0.03

plt.annotate(
    "Selected",
    xy=(x_sel, y_sel),
    xytext=(x_text, y_text),
    textcoords="data",
    fontsize=11,
    color=SELECT_COLOR,
    arrowprops=dict(
        arrowstyle="->",
        color=SELECT_COLOR,
        lw=2.2,
        shrinkA=0,
        shrinkB=4
    ),
    ha="left",
    va="bottom"
)

plt.show()

# ==========================================================
# 5) Print the selected system info you need
# ==========================================================
print("\n=== Selected final system (Method B: closest to ideal in normalized space) ===")

core_cols = [
    "system_id", "a", "b",
    "F_avg_spearman", u_col,
    "F_norm", "U_norm",
    "dist_to_ideal", "dist_norm", "closeness"
]

# Optional extra columns if they exist
optional_cols = []
for c in ["SIGMA_MULT", "BOTTOM_K", "W_POWER", "N_sims", "N_SIMS", "weeks_total", "weeks_used_F", "weeks_used_U"]:
    if c in df.columns and c not in core_cols:
        optional_cols.append(c)

cols_out = [c for c in core_cols if c in df.columns] + optional_cols
print(best[cols_out].to_string())

print("\n=== Ranges used for normalization ===")
print(f"F range: [{F_min:.4f}, {F_max:.4f}]")
print(f"U range: [{U_min:.4f}, {U_max:.4f}]")
print(f"Distance range: [{d_min:.4f}, {d_max:.4f}]")


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SYSTEMS_CSV = "df_systems.csv"

# ==========================================================
# 1) Load systems
# ==========================================================
df = pd.read_csv(SYSTEMS_CSV).copy()

# U 列名兼容
u_col_candidates = ["U_avg_entropy_norm", "U_avg_entropy"]
u_col = next((c for c in u_col_candidates if c in df.columns), None)
if u_col is None:
    raise ValueError(f"Cannot find U column in {SYSTEMS_CSV}. Expected one of {u_col_candidates}")

if "F_avg_spearman" not in df.columns:
    raise ValueError(f"Cannot find F_avg_spearman in {SYSTEMS_CSV}")

df = df.dropna(subset=["F_avg_spearman", u_col]).copy()

# ==========================================================
# 2) Normalize F and U to [0,1] and compute distance to ideal (1,1)
# ==========================================================
F = df["F_avg_spearman"].to_numpy(float)
U = df[u_col].to_numpy(float)

F_min, F_max = float(F.min()), float(F.max())
U_min, U_max = float(U.min()), float(U.max())

df["F_norm"] = (F - F_min) / (F_max - F_min + 1e-12)
df["U_norm"] = (U - U_min) / (U_max - U_min + 1e-12)

# Distance to ideal point (1,1) in normalized space
df["dist_to_ideal"] = np.sqrt((df["F_norm"] - 1.0)**2 + (df["U_norm"] - 1.0)**2)

# Normalize distance for coloring
d = df["dist_to_ideal"].to_numpy(float)
d_min, d_max = float(d.min()), float(d.max())
df["dist_norm"] = (df["dist_to_ideal"] - d_min) / (d_max - d_min + 1e-12)

# Closeness = 1 - normalized distance (higher is better)
df["closeness"] = 1.0 - df["dist_norm"]

# Selected point = minimum distance
best_idx = df["dist_to_ideal"].idxmin()

# ==========================================================
# 3) Plot: SHAP-like style (blue-white-red) colored by closeness
# ==========================================================
CMAP = "coolwarm"          # SHAP-ish diverging palette
SELECT_COLOR = "#E45756"   # warm red similar to SHAP "high"

plt.figure()

sc = plt.scatter(
    df["F_avg_spearman"],
    df[u_col],
    c=df["closeness"],
    cmap=CMAP,
    alpha=0.9
)

cbar = plt.colorbar(sc)
cbar.set_label("Closeness to ideal (higher = closer)")

plt.xlabel("F_avg_spearman (fairness / technical relevance)")
plt.ylabel(f"{u_col} (suspense)")
plt.title("Candidate Voting Systems ")

# ==========================================================
# 4) Arrow annotation (no black circle)
# ==========================================================
x_sel = float(df.loc[best_idx, "F_avg_spearman"])
y_sel = float(df.loc[best_idx, u_col])

# 文本位置：右上偏移一点
x_text = x_sel + 0.015
y_text = y_sel + 0.03

plt.annotate(
    "Selected",
    xy=(x_sel, y_sel),
    xytext=(x_text, y_text),
    textcoords="data",
    fontsize=11,
    color=SELECT_COLOR,
    arrowprops=dict(
        arrowstyle="->",
        color=SELECT_COLOR,
        lw=2.2,
        shrinkA=0,
        shrinkB=4
    ),
    ha="left",
    va="bottom"
)

plt.show()

# ==========================================================
# 5) Output: print selected system info (robust, no KeyError)
# ==========================================================
print("\n=== Selected final system (Method B: closest to ideal in normalized space) ===")

core_cols = [
    "system_id", "a", "b",
    "F_avg_spearman", u_col,
    "F_norm", "U_norm",
    "dist_to_ideal", "dist_norm", "closeness"
]

optional_cols = []
for c in ["SIGMA_MULT", "BOTTOM_K", "W_POWER", "N_sims", "N_SIMS", "weeks_total", "weeks_used_F", "weeks_used_U"]:
    if c in df.columns and c not in core_cols:
        optional_cols.append(c)

cols_out = [c for c in core_cols if c in df.columns] + optional_cols

# 关键：用 df.loc[[best_idx], cols_out] 保证列一定存在
print(df.loc[[best_idx], cols_out].to_string(index=False))

print("\n=== Ranges used for normalization ===")
print(f"F range: [{F_min:.4f}, {F_max:.4f}]")
print(f"U range: [{U_min:.4f}, {U_max:.4f}]")
print(f"Distance range: [{d_min:.4f}, {d_max:.4f}]")
