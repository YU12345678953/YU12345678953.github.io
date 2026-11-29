import pandas as pd
import numpy as np

# =========================
# Load
# =========================
path = "derive_final_filled.csv"
df = pd.read_csv(path)

# =========================
# Required columns check
# =========================
required = ["season", "week", "rule_used", "combined_rank", "combined_percent", "actual_eliminated"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}\nAvailable columns: {list(df.columns)}")

# Make sure numeric/boolean fields are clean
df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
df["week"] = pd.to_numeric(df["week"], errors="coerce")
df["combined_rank"] = pd.to_numeric(df["combined_rank"], errors="coerce")
df["combined_percent"] = pd.to_numeric(df["combined_percent"], errors="coerce")

# Coerce actual_eliminated to boolean
if df["actual_eliminated"].dtype != bool:
    df["actual_eliminated"] = df["actual_eliminated"].astype(str).str.lower().map(
        {"true": True, "1": True, "yes": True, "y": True, "t": True,
         "false": False, "0": False, "no": False, "n": False, "f": False}
    )
df["actual_eliminated"] = df["actual_eliminated"].fillna(False).astype(bool)

# =========================
# Identify contestant/couple id column (must uniquely identify rows within a week)
# =========================
candidate_ids = ["celebrity", "contestant", "couple", "pair", "name", "celeb_name", "team"]
id_col = next((c for c in candidate_ids if c in df.columns), None)
if id_col is None:
    # fallback: use row index as unique id (works but less interpretable)
    df = df.reset_index().rename(columns={"index": "_row_id"})
    id_col = "_row_id"
print(f"Using id column: {id_col}")

# =========================
# Helper: compute final week per season and filter out
# =========================
# Final week = maximum week value within season (after dropping NaN weeks)
final_week = df.dropna(subset=["week"]).groupby("season")["week"].max()
df = df.merge(final_week.rename("final_week"), on="season", how="left")

# Skip final week and rows without season/week
base = df.dropna(subset=["season", "week"]).copy()
base = base[base["week"] != base["final_week"]].copy()

# Skip weeks with no elimination (actual_eliminated all False)
elim_counts = base.groupby(["season", "week"])["actual_eliminated"].sum().rename("k_actual")
base = base.merge(elim_counts, on=["season", "week"], how="left")
base = base[base["k_actual"] > 0].copy()

# =========================
# Core comparison logic per your rules
# =========================
def week_diff_flag(sub: pd.DataFrame, season: int) -> bool:
    """
    Returns True if "difference exists" for this (season, week) under your rules.
    Assumes sub contains only one season-week.
    """
    # Actual eliminated set
    actual = set(sub.loc[sub["actual_eliminated"], id_col].tolist())
    k = len(actual)

    if season in (1, 2):
        # Actual rule: rank. Compare against alt = percent method => choose k smallest combined_percent
        # (percent smaller = worse)
        alt = set(
            sub.sort_values("combined_percent", ascending=True)
               .head(k)[id_col].tolist()
        )
        return alt != actual

    if 3 <= season <= 27:
        # Actual rule: percent. Compare against alt = rank method => choose k largest combined_rank
        # (rank larger = worse)
        alt = set(
            sub.sort_values("combined_rank", ascending=False)
               .head(k)[id_col].tolist()
        )
        return alt != actual

    if 28 <= season <= 34:
        # Actual rule: rank with save. Compare using percent bottom-2:
        # If bottom-2 contains at least one actual eliminated => NO difference.
        # Else => difference.
        bottom2 = set(
            sub.sort_values("combined_percent", ascending=True)
               .head(2)[id_col].tolist()
        )
        return len(bottom2.intersection(actual)) == 0

    # Seasons outside requested ranges: ignore (treat as no comparison)
    return np.nan

# Compute difference flag for each season-week
diff_records = []
for (s, w), sub in base.groupby(["season", "week"], sort=True):
    flag = week_diff_flag(sub, int(s))
    if pd.isna(flag):
        continue
    diff_records.append({"season": int(s), "week": w, "diff": bool(flag)})

diff_df = pd.DataFrame(diff_records)

# =========================
# Aggregate into the three groups you requested
# =========================
def summarize_group(season_lo, season_hi, label):
    g = diff_df[(diff_df["season"] >= season_lo) & (diff_df["season"] <= season_hi)]
    total_weeks = len(g)
    diff_weeks = int(g["diff"].sum()) if total_weeks else 0
    pct = (diff_weeks / total_weeks * 100.0) if total_weeks else np.nan
    return {
        "group": label,
        "season_range": f"{season_lo}-{season_hi}",
        "weeks_compared": total_weeks,
        "weeks_with_difference": diff_weeks,
        "difference_percent": pct
    }

summary = pd.DataFrame([
    summarize_group(1, 2, "S1–S2 (actual=rank; compare alt=percent)"),
    summarize_group(3, 27, "S3–S27 (actual=percent; compare alt=rank)"),
    summarize_group(28, 34, "S28–S34 (actual=rank+save; compare alt=percent bottom2 hit)"),
])

# Pretty print
pd.set_option("display.max_colwidth", 120)
print("\n=== Difference Summary (by your rules) ===")
print(summary.to_string(index=False))

# If you want the season-week list where differences occurred (optional):
# print("\nSeason-weeks with differences:")
# print(diff_df[diff_df["diff"]].sort_values(["season","week"]).to_string(index=False))

summary_path = "difference_summary_by_rule.csv"
summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

print(f"Saved summary to {summary_path}")


detail_path = "difference_by_season_week.csv"
diff_df.to_csv(detail_path, index=False, encoding="utf-8-sig")

print(f"Saved detailed differences to {detail_path}")


import pandas as pd
import numpy as np

# =========================
# Load
# =========================
path = "derive_final_filled.csv"
df = pd.read_csv(path)

# =========================
# Identify columns
# =========================
# contestant identifier column
candidate_ids = ["celebrity", "contestant", "couple", "pair", "name", "celeb_name", "team"]
id_col = next((c for c in candidate_ids if c in df.columns), None)
if id_col is None:
    raise ValueError(f"Cannot find a contestant/name column. Available columns: {list(df.columns)}")

# elimination flag column (prefer actual_eliminated, fallback to is_eliminated)
elim_col = "actual_eliminated" if "actual_eliminated" in df.columns else (
    "is_eliminated" if "is_eliminated" in df.columns else None
)
if elim_col is None:
    raise ValueError("Cannot find elimination flag column: need 'actual_eliminated' or 'is_eliminated'.")

# required numeric columns
for c in ["season", "week", "combined_rank", "combined_percent"]:
    if c not in df.columns:
        raise ValueError(f"Missing required column: {c}. Available columns: {list(df.columns)}")

# =========================
# Clean types
# =========================
df["season"] = pd.to_numeric(df["season"], errors="coerce")
df["week"] = pd.to_numeric(df["week"], errors="coerce")
df["combined_rank"] = pd.to_numeric(df["combined_rank"], errors="coerce")
df["combined_percent"] = pd.to_numeric(df["combined_percent"], errors="coerce")

# Coerce elimination flag to bool
if df[elim_col].dtype != bool:
    df[elim_col] = df[elim_col].astype(str).str.lower().map(
        {"true": True, "1": True, "yes": True, "y": True, "t": True,
         "false": False, "0": False, "no": False, "n": False, "f": False}
    )
df[elim_col] = df[elim_col].fillna(False).astype(bool)

# Drop rows missing season/week
df = df.dropna(subset=["season", "week"]).copy()
df["season"] = df["season"].astype(int)
df["week"] = df["week"].astype(int)

# =========================
# Exclude final week + weeks with no elimination
# =========================
final_week = df.groupby("season")["week"].max().rename("final_week")
df = df.merge(final_week, on="season", how="left")
base = df[df["week"] != df["final_week"]].copy()

# keep only weeks with at least one elimination
k_actual = base.groupby(["season", "week"])[elim_col].sum().rename("k_actual")
base = base.merge(k_actual, on=["season", "week"], how="left")
base = base[base["k_actual"] > 0].copy()

# =========================
# Helper to build weekly comparison rows
# =========================
def join_names(names):
    names = [str(x) for x in names if pd.notna(x)]
    return ", ".join(names)

rows = []
for (s, w), sub in base.groupby(["season", "week"], sort=True):
    k = int(sub["k_actual"].iloc[0])  # number of actually eliminated contestants
    actual_names = sub.loc[sub[elim_col], id_col].tolist()
    actual_set = set(actual_names)

    # S1-2: compare against smallest combined_percent (bottom k)
    if s in (1, 2):
        pred = (
            sub.sort_values("combined_percent", ascending=True)
               .head(k)[id_col].tolist()
        )
        pred_set = set(pred)

        rows.append({
            "season": s,
            "week": w,
            "group": "S1–S2",
            "actual_eliminated_names": join_names(actual_names),
            "predicted_names_by_alt_method": join_names(pred),  # min combined_percent
            "match": (pred_set == actual_set)
        })

    # S3-27: compare against largest combined_rank (worst k)
    elif 3 <= s <= 27:
        pred = (
            sub.sort_values("combined_rank", ascending=False)
               .head(k)[id_col].tolist()
        )
        pred_set = set(pred)

        rows.append({
            "season": s,
            "week": w,
            "group": "S3–S27",
            "actual_eliminated_names": join_names(actual_names),
            "predicted_names_by_alt_method": join_names(pred),  # max combined_rank
            "match": (pred_set == actual_set)
        })

# Final table
out = pd.DataFrame(rows).sort_values(["season", "week"]).reset_index(drop=True)

# Show summary counts (optional)
summary = out.groupby("group")["match"].agg(
    weeks_compared="count",
    weeks_matched="sum"
).reset_index()
summary["match_rate"] = summary["weeks_matched"] / summary["weeks_compared"]

print("=== Summary ===")
print(summary.to_string(index=False))

print("\n=== First 20 rows of comparison table ===")
print(out.head(20).to_string(index=False))

# Save full table if you want
out_path = "compare_S1-2_and_S3-27_actual_vs_alt.csv"
out.to_csv(out_path, index=False)
print(f"\nSaved full table to: {out_path}")



import pandas as pd
import numpy as np

# =========================
# Load
# =========================
path = "derive_final_filled.csv"
df = pd.read_csv(path)

# =========================
# Identify columns
# =========================
candidate_ids = ["celebrity", "contestant", "couple", "pair", "name", "celeb_name", "team"]
id_col = next((c for c in candidate_ids if c in df.columns), None)
if id_col is None:
    raise ValueError(f"Cannot find a contestant/name column. Available columns: {list(df.columns)}")

elim_col = "actual_eliminated" if "actual_eliminated" in df.columns else (
    "is_eliminated" if "is_eliminated" in df.columns else None
)
if elim_col is None:
    raise ValueError("Cannot find elimination flag column: need 'actual_eliminated' or 'is_eliminated'.")

for c in ["season", "week", "combined_rank", "combined_percent"]:
    if c not in df.columns:
        raise ValueError(f"Missing required column: {c}. Available columns: {list(df.columns)}")

# =========================
# Clean types
# =========================
df["season"] = pd.to_numeric(df["season"], errors="coerce")
df["week"] = pd.to_numeric(df["week"], errors="coerce")
df["combined_rank"] = pd.to_numeric(df["combined_rank"], errors="coerce")
df["combined_percent"] = pd.to_numeric(df["combined_percent"], errors="coerce")

# Coerce elimination flag to bool
if df[elim_col].dtype != bool:
    df[elim_col] = df[elim_col].astype(str).str.lower().map(
        {"true": True, "1": True, "yes": True, "y": True, "t": True,
         "false": False, "0": False, "no": False, "n": False, "f": False}
    )
df[elim_col] = df[elim_col].fillna(False).astype(bool)

# Drop rows missing season/week
df = df.dropna(subset=["season", "week"]).copy()
df["season"] = df["season"].astype(int)
df["week"] = df["week"].astype(int)

# =========================
# Exclude final week + weeks with no elimination
# =========================
final_week = df.groupby("season")["week"].max().rename("final_week")
df = df.merge(final_week, on="season", how="left")
base = df[df["week"] != df["final_week"]].copy()

# keep only weeks with at least one elimination
k_actual = base.groupby(["season", "week"])[elim_col].sum().rename("k_actual")
base = base.merge(k_actual, on=["season", "week"], how="left")
base = base[base["k_actual"] > 0].copy()

# =========================
# Helper
# =========================
def join_names(names):
    names = [str(x) for x in names if pd.notna(x)]
    return ", ".join(names)

# =========================
# Build comparison rows
# =========================
rows = []
for (s, w), sub in base.groupby(["season", "week"], sort=True):
    k = int(sub["k_actual"].iloc[0])  # number of actually eliminated contestants (could be >1)
    actual_names = sub.loc[sub[elim_col], id_col].tolist()
    actual_set = set(actual_names)

    # --- S1–S2: actual=rank, compare alt=percent bottom-k ---
    if s in (1, 2):
        pred = (
            sub.sort_values("combined_percent", ascending=True)
               .head(k)[id_col].tolist()
        )
        pred_set = set(pred)

        rows.append({
            "season": s,
            "week": w,
            "group": "S1–S2",
            "actual_eliminated_names": join_names(actual_names),
            "predicted_names_by_alt_method": join_names(pred),  # min combined_percent
            "match": (pred_set == actual_set)
        })

    # --- S3–S27: actual=percent, compare alt=rank worst-k ---
    elif 3 <= s <= 27:
        pred = (
            sub.sort_values("combined_rank", ascending=False)
               .head(k)[id_col].tolist()
        )
        pred_set = set(pred)

        rows.append({
            "season": s,
            "week": w,
            "group": "S3–S27",
            "actual_eliminated_names": join_names(actual_names),
            "predicted_names_by_alt_method": join_names(pred),  # max combined_rank
            "match": (pred_set == actual_set)
        })

    # --- S28–S34: actual=rank+save, compare using percent bottom-2 hit ---
    elif 28 <= s <= 34:
        bottom2 = (
            sub.sort_values("combined_percent", ascending=True)
               .head(2)[id_col].tolist()
        )
        bottom2_set = set(bottom2)

        # match=True means "no difference" under your rule: bottom-2 contains >=1 actual eliminated
        match = (len(bottom2_set.intersection(actual_set)) > 0)

        rows.append({
            "season": s,
            "week": w,
            "group": "S28–S34",
            "actual_eliminated_names": join_names(actual_names),
            "predicted_names_by_alt_method": join_names(bottom2),  # bottom-2 combined_percent
            "match": match
        })

# Final table
out = pd.DataFrame(rows).sort_values(["season", "week"]).reset_index(drop=True)

# Summary by group
summary = out.groupby("group")["match"].agg(
    weeks_compared="count",
    weeks_matched="sum"
).reset_index()
summary["match_rate"] = summary["weeks_matched"] / summary["weeks_compared"]

print("=== Summary ===")
print(summary.to_string(index=False))

print("\n=== First 20 rows of comparison table ===")
print(out.head(20).to_string(index=False))

# Save full table
out_path = "compare_S1-2_S3-27_S28-34_actual_vs_alt.csv"
out.to_csv(out_path, index=False)
print(f"\nSaved full table to: {out_path}")



import pandas as pd
import numpy as np

# =========================
# Load data
# =========================
df = pd.read_csv("derive_final_filled.csv")
comp = pd.read_csv("compare_S1-2_S3-27_S28-34_actual_vs_alt.csv")

# =========================
# Keep only "difference weeks" (match == False)
# =========================
diff_weeks = comp.loc[comp["match"] == False, ["season", "week"]].drop_duplicates()

# sample restrictions consistent with your earlier logic:
# - remove final week
# - remove weeks with no elimination
df = df[df["is_final_week"] == False].copy()

elim_counts = df.groupby(["season", "week"])["actual_eliminated"].sum().rename("k_actual")
df = df.merge(elim_counts, on=["season", "week"], how="left")
df = df[df["k_actual"] > 0].copy()

# filter down to only weeks where rank vs percent produced differences
df_diff = df.merge(diff_weeks, on=["season", "week"], how="inner")

print("Difference weeks included:", df_diff[["season", "week"]].drop_duplicates().shape[0])

# =========================
# Helper: compute weekly fan/judge alignment for both methods
# =========================
def compute_week_metrics(sub):
    sub = sub.copy()

    # method-implied positions (1 = best)
    # Rank method: smaller combined_rank is better
    sub["pos_rank"] = sub["combined_rank"].rank(method="average", ascending=True)

    # Percent method: larger combined_percent is better (since small is "worst")
    sub["pos_pct"] = sub["combined_percent"].rank(method="average", ascending=False)

    def spearman(a, b):
        return pd.Series(a).corr(pd.Series(b), method="spearman")

    def mean_abs(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return np.nanmean(np.abs(a - b))

    out = {}
    # rank method
    out["rho_rank_fan"] = spearman(sub["pos_rank"], sub["vote_rank"])
    out["rho_rank_judge"] = spearman(sub["pos_rank"], sub["judge_rank"])
    out["dist_rank_fan"] = mean_abs(sub["pos_rank"], sub["vote_rank"])
    out["dist_rank_judge"] = mean_abs(sub["pos_rank"], sub["judge_rank"])

    # percent method
    out["rho_percent_fan"] = spearman(sub["pos_pct"], sub["vote_rank"])
    out["rho_percent_judge"] = spearman(sub["pos_pct"], sub["judge_rank"])
    out["dist_percent_fan"] = mean_abs(sub["pos_pct"], sub["vote_rank"])
    out["dist_percent_judge"] = mean_abs(sub["pos_pct"], sub["judge_rank"])

    return out

# =========================
# Compute per-week metrics (only weeks with differences)
# =========================
week_rows = []
for (s, w), sub in df_diff.groupby(["season", "week"], sort=True):
    m = compute_week_metrics(sub)
    m.update({"season": int(s), "week": int(w)})
    week_rows.append(m)

week_metrics = pd.DataFrame(week_rows)

# =========================
# Aggregate: means across difference weeks
# =========================
means = week_metrics.mean(numeric_only=True)

# FanLean metrics
fanlean_corr_rank = means["rho_rank_fan"] - means["rho_rank_judge"]
fanlean_corr_pct  = means["rho_percent_fan"] - means["rho_percent_judge"]

fanlean_dist_rank = means["dist_rank_judge"] - means["dist_rank_fan"]
fanlean_dist_pct  = means["dist_percent_judge"] - means["dist_percent_fan"]

summary = pd.DataFrame([
    {
        "method": "Rank method",
        "mean_spearman_to_fan": means["rho_rank_fan"],
        "mean_spearman_to_judge": means["rho_rank_judge"],
        "FanLean_corr": fanlean_corr_rank,
        "mean_absdist_to_fan": means["dist_rank_fan"],
        "mean_absdist_to_judge": means["dist_rank_judge"],
        "FanLean_dist": fanlean_dist_rank,
    },
    {
        "method": "Percent method",
        "mean_spearman_to_fan": means["rho_percent_fan"],
        "mean_spearman_to_judge": means["rho_percent_judge"],
        "FanLean_corr": fanlean_corr_pct,
        "mean_absdist_to_fan": means["dist_percent_fan"],
        "mean_absdist_to_judge": means["dist_percent_judge"],
        "FanLean_dist": fanlean_dist_pct,
    }
])

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n=== Fan vs Judge Alignment (ONLY difference weeks) ===")
print(summary.to_string(index=False))

# =========================
# Decide which method is more fan-leaning
# =========================
winner_corr = "Percent method" if fanlean_corr_pct > fanlean_corr_rank else "Rank method"
winner_dist = "Percent method" if fanlean_dist_pct > fanlean_dist_rank else "Rank method"

print("\nConclusion:")
print(f"- By correlation-based FanLean, more fan-leaning method = {winner_corr}")
print(f"- By distance-based FanLean, more fan-leaning method = {winner_dist}")

# Optional: save outputs
summary.to_csv("fanlean_summary_difference_weeks.csv", index=False)
week_metrics.to_csv("fanlean_by_week_difference_weeks.csv", index=False)
print("\nSaved:")
print("- fanlean_summary_difference_weeks.csv")
print("- fanlean_by_week_difference_weeks.csv")

# -*- coding: utf-8 -*-
"""
DWTS “争议选手”机制对比：Rank vs Percent + (可选) Judge Save
✅ 适配：每一季周数不一样（final week = 该季最大week）
✅ 适配：模拟淘汰顺序与真实不同导致“某选手在某周缺数据”的情况（自动视为当周极差表现）

数据文件（已挂载）：
/mnt/data/derive_final_filled.csv

输出：
对 4 个争议选手分别输出一张汇总表：
- Actual：真实淘汰周/最终名次（由你给定）
- Sim-Rank
- Sim-Percent
- Sim-Rank+Save（Bottom2 -> 评委决定淘汰谁）
- Sim-Percent+Save
并附带判断：不同方法是否同名次、是否更早淘汰
"""

import pandas as pd
import numpy as np

DATA_PATH = "derive_final_filled.csv"

# ---------------------------
# 0) 读入数据 & 校验列
# ---------------------------
df = pd.read_csv(DATA_PATH)

# 允许你数据里列名略有不同的话，可在这里加映射
# （如果你的列名完全一致就不用动）
COLS = {
    "season": "season",
    "week": "week",
    "contestant": "contestant",
    "actual_eliminated": "actual_eliminated",
    "combined_rank": "combined_rank",
    "combined_percent": "combined_percent",
    "judge_rank": "judge_rank",
    "judge_percent": "judge_percent",
}
for k, v in COLS.items():
    if v not in df.columns:
        raise ValueError(f"CSV缺少必要列：{v}（请检查derive_final_filled.csv列名）")

# 类型统一
df[COLS["season"]] = df[COLS["season"]].astype(int)
df[COLS["week"]] = df[COLS["week"]].astype(int)
df[COLS["actual_eliminated"]] = df[COLS["actual_eliminated"]].astype(bool)

# ---------------------------
# 1) 工具函数
# ---------------------------
def final_week_of_season(season: int) -> int:
    """每季决赛周 = 该季最大 week（因为每季周数不一样）"""
    s = df[df[COLS["season"]] == season]
    if s.empty:
        raise ValueError(f"Season {season} 在数据中不存在")
    return int(s[COLS["week"]].max())

def season_weeks(season_df: pd.DataFrame) -> list[int]:
    """该季真实存在的周列表"""
    return sorted(season_df[COLS["week"]].unique().tolist())

def elim_counts_by_week(season_df: pd.DataFrame) -> dict[int, int]:
    """该季每周实际淘汰人数（保持节目淘汰节奏一致）"""
    return (
        season_df.groupby(COLS["week"])[COLS["actual_eliminated"]]
        .sum()
        .astype(int)
        .to_dict()
    )

def worst_by_method(week_df: pd.DataFrame, method: str) -> pd.DataFrame:
    """
    返回从“最差 -> 最好”的排序（方便取最差/Bottom2）
    method:
      - 'rank'    : combined_rank 越大越差
      - 'percent' : combined_percent 越小越差
    """
    if method == "rank":
        return week_df.sort_values([COLS["combined_rank"], COLS["judge_rank"]],
                                   ascending=[False, False])
    if method == "percent":
        return week_df.sort_values([COLS["combined_percent"], COLS["judge_percent"]],
                                   ascending=[True, True])
    raise ValueError("method 必须是 'rank' 或 'percent'")

def judge_save_eliminate(bottom2: pd.DataFrame, method: str) -> str:
    """
    Bottom2 -> 评委决定淘汰谁（确定性规则）：
      - rank: judge_rank 大者更差 -> 淘汰 judge_rank 更大的
      - percent: judge_percent 小者更差 -> 淘汰 judge_percent 更小的
    """
    a = bottom2.iloc[0]
    b = bottom2.iloc[1]

    if method == "rank":
        if a[COLS["judge_rank"]] > b[COLS["judge_rank"]]:
            return a[COLS["contestant"]]
        if b[COLS["judge_rank"]] > a[COLS["judge_rank"]]:
            return b[COLS["contestant"]]
        # tie：用 combined_rank 更差者淘汰
        return a[COLS["contestant"]] if a[COLS["combined_rank"]] >= b[COLS["combined_rank"]] else b[COLS["contestant"]]

    if method == "percent":
        if a[COLS["judge_percent"]] < b[COLS["judge_percent"]]:
            return a[COLS["contestant"]]
        if b[COLS["judge_percent"]] < a[COLS["judge_percent"]]:
            return b[COLS["contestant"]]
        # tie：用 combined_percent 更差者淘汰
        return a[COLS["contestant"]] if a[COLS["combined_percent"]] <= b[COLS["combined_percent"]] else b[COLS["contestant"]]

    raise ValueError("method 必须是 'rank' 或 'percent'")

# ---------------------------
# 2) 核心：整季模拟（稳健版）
# ---------------------------
def simulate_season(season: int, method: str, judge_save: bool = False) -> pd.DataFrame:
    """
    模拟某一季淘汰：
      - final week = 该季 max week
      - 只循环该季真实存在的 weeks
      - 若模拟中某选手在某周缺数据（真实已淘汰导致CSV没那周记录），则视为当周极差表现（自动垫底）
    返回每位选手：
      - elim_week（若进入决赛则=final week）
      - final_rank（1=冠军）
    """
    season_df = df[df[COLS["season"]] == season].copy()
    if season_df.empty:
        raise ValueError(f"Season {season} 在数据中不存在")

    weeks = season_weeks(season_df)
    fw = final_week_of_season(season)
    elim_counts = elim_counts_by_week(season_df)

    # 初始选手：取该季最早一周出现的全部人
    w0 = weeks[0]
    initial = season_df[season_df[COLS["week"]] == w0][COLS["contestant"]].unique().tolist()
    remaining = set(initial)
    N = len(initial)

    elim_week = {}   # contestant -> week
    elim_order = []  # 按淘汰顺序（越早越靠前）

    def get_week_rows(w: int, remaining_set: set) -> pd.DataFrame:
        """
        取当周仍在赛的选手数据；如果缺数据（真实里早淘汰），自动补极差值让其垫底。
        """
        w_all = season_df[season_df[COLS["week"]] == w].copy()
        if w_all.empty:
            raise ValueError(f"Season {season} 没有 Week {w} 的数据（weeks={weeks})")

        wdf = w_all[w_all[COLS["contestant"]].isin(remaining_set)].copy()
        have = set(wdf[COLS["contestant"]].unique().tolist())
        missing = list(remaining_set - have)

        if missing:
            # 构造“极差表现”补齐（使其容易在该周被淘汰）
            if method == "rank":
                # rank越大越差
                worst_combined = float(w_all[COLS["combined_rank"]].max()) + 1000.0
                worst_judge = float(w_all[COLS["judge_rank"]].max()) + 1000.0
                filler = pd.DataFrame({
                    COLS["season"]: [season] * len(missing),
                    COLS["week"]: [w] * len(missing),
                    COLS["contestant"]: missing,
                    COLS["combined_rank"]: [worst_combined] * len(missing),
                    COLS["judge_rank"]: [worst_judge] * len(missing),
                    # 下面两列占位（不参与rank排序）
                    COLS["combined_percent"]: [0.0] * len(missing),
                    COLS["judge_percent"]: [0.0] * len(missing),
                    COLS["actual_eliminated"]: [False] * len(missing),
                })
            else:
                # percent越小越差
                worst_combined = float(w_all[COLS["combined_percent"]].min()) - 1.0
                worst_judge = float(w_all[COLS["judge_percent"]].min()) - 1.0
                filler = pd.DataFrame({
                    COLS["season"]: [season] * len(missing),
                    COLS["week"]: [w] * len(missing),
                    COLS["contestant"]: missing,
                    COLS["combined_percent"]: [worst_combined] * len(missing),
                    COLS["judge_percent"]: [worst_judge] * len(missing),
                    # 占位（不参与percent排序）
                    COLS["combined_rank"]: [9999.0] * len(missing),
                    COLS["judge_rank"]: [9999.0] * len(missing),
                    COLS["actual_eliminated"]: [False] * len(missing),
                })

            wdf = pd.concat([wdf, filler], ignore_index=True)

        return wdf

    # 主循环
    final_order = None

    for w in weeks:
        if not remaining:
            break

        # 决赛周：给剩余选手按该方法排最终名次
        if w == fw:
            wdf = get_week_rows(w, remaining)

            if method == "rank":
                # combined_rank 小者更好
                final_sorted = wdf.sort_values([COLS["combined_rank"], COLS["judge_rank"]],
                                               ascending=[True, True])
            else:
                # combined_percent 大者更好
                final_sorted = wdf.sort_values([COLS["combined_percent"], COLS["judge_percent"]],
                                               ascending=[False, False])

            final_order = final_sorted[COLS["contestant"]].tolist()  # 从最好 -> 最差
            for c in final_order:
                elim_week[c] = fw
            break

        # 非决赛周：按真实节目当周淘汰人数淘汰
        n_elim = int(elim_counts.get(w, 0))
        if n_elim <= 0:
            continue

        for _ in range(n_elim):
            if len(remaining) <= 1:
                break

            wdf = get_week_rows(w, remaining)
            ordered_worst = worst_by_method(wdf, method)

            if judge_save and len(ordered_worst) >= 2:
                bottom2 = ordered_worst.head(2).reset_index(drop=True)
                eliminated = judge_save_eliminate(bottom2, method)
            else:
                eliminated = ordered_worst.iloc[0][COLS["contestant"]]

            elim_week[eliminated] = w
            elim_order.append(eliminated)
            remaining.remove(eliminated)

    # 兜底：如果数据里没有走到 fw（极少见），用最后一周当决赛周
    if final_order is None:
        fw2 = weeks[-1]
        wdf = get_week_rows(fw2, remaining)
        if method == "rank":
            final_sorted = wdf.sort_values([COLS["combined_rank"], COLS["judge_rank"]],
                                           ascending=[True, True])
        else:
            final_sorted = wdf.sort_values([COLS["combined_percent"], COLS["judge_percent"]],
                                           ascending=[False, False])
        final_order = final_sorted[COLS["contestant"]].tolist()
        for c in final_order:
            elim_week[c] = fw2
        fw = fw2  # 同步

    # 计算最终名次：越早淘汰名次越后；决赛按 final_order 给 1,2,3...
    final_rank = {}

    # 先给被淘汰的
    for i, c in enumerate(elim_order):
        final_rank[c] = N - i  # 第一个淘汰=N名，第二个=N-1名...

    # 再给决赛剩余
    for r, c in enumerate(final_order, start=1):
        final_rank[c] = r

    out = pd.DataFrame({
        "contestant": initial,
        "elim_week": [int(elim_week.get(c, fw)) for c in initial],
        "final_rank": [int(final_rank.get(c, np.nan)) for c in initial],
        "season": season,
        "method": method,
        "judge_save": judge_save,
        "final_week": fw,
    })
    return out

# ---------------------------
# 3) 争议选手设定（你给的真实赛果）
#    注意：actual_week=None 表示“进决赛（最终名次给定）”
# ---------------------------
raw_controversial = [
    ("Jerry Rice", 2, None, 2),
    ("Billy Ray Cyrus", 4, 8, 5),
    ("Bristol Palin", 11, None, 3),
    ("Bobby Bones", 27, None, 1),
]

controversial = []
for name, season, actual_week, actual_rank in raw_controversial:
    fw = final_week_of_season(season)
    if actual_week is None:
        actual_week = fw
    else:
        actual_week = min(int(actual_week), fw)  # 防越界：你写的周数超过该季周数则截断到决赛周
    controversial.append((name, season, actual_week, actual_rank))

# ---------------------------
# 4) 输出汇总表
# ---------------------------
def fmt_week(week_num: int, final_week: int) -> str:
    week_num = int(week_num)
    return f"Final (Week {final_week})" if week_num == final_week else f"Week {week_num}"

def earlier_than(sim_week: int, actual_week: int) -> bool:
    return int(sim_week) < int(actual_week)

for name, season, actual_week, actual_rank in controversial:
    fw = final_week_of_season(season)

    sim_rank = simulate_season(season, method="rank", judge_save=False)
    sim_percent = simulate_season(season, method="percent", judge_save=False)
    sim_rank_save = simulate_season(season, method="rank", judge_save=True)
    sim_percent_save = simulate_season(season, method="percent", judge_save=True)

    def pick(sim_df: pd.DataFrame):
        row = sim_df[sim_df["contestant"] == name]
        if row.empty:
            raise ValueError(f"在 Season {season} 的模拟结果里找不到选手：{name}（检查拼写/数据）")
        r = row.iloc[0]
        return int(r["elim_week"]), int(r["final_rank"])

    rk_w, rk_r = pick(sim_rank)
    pc_w, pc_r = pick(sim_percent)
    rks_w, rks_r = pick(sim_rank_save)
    pcs_w, pcs_r = pick(sim_percent_save)

    summary = pd.DataFrame([
        ["Actual",          fmt_week(actual_week, fw), actual_rank, np.nan, np.nan],
        ["Sim-Rank",        fmt_week(rk_w, fw),        rk_r,       rk_r == actual_rank,  earlier_than(rk_w, actual_week)],
        ["Sim-Percent",     fmt_week(pc_w, fw),        pc_r,       pc_r == actual_rank,  earlier_than(pc_w, actual_week)],
        ["Sim-Rank+Save",   fmt_week(rks_w, fw),       rks_r,      rks_r == actual_rank, earlier_than(rks_w, actual_week)],
        ["Sim-Percent+Save",fmt_week(pcs_w, fw),       pcs_r,      pcs_r == actual_rank, earlier_than(pcs_w, actual_week)],
    ], columns=["Scenario", "Elim/Final Week", "Final Rank", "Match Actual Rank?", "Earlier Than Actual?"])

    # 额外比较：Rank vs Percent 是否同结果
    same_rank_rank_vs_percent = (rk_r == pc_r)
    same_week_rank_vs_percent = (rk_w == pc_w)

    print("\n" + "=" * 90)
    print(f"Controversial contestant: {name} | Season {season} | Final Week = {fw}")
    print(summary.to_string(index=False))

    print("\nChecks (Rank vs Percent):")
    print(f"- Same FINAL RANK?  {same_rank_rank_vs_percent}  (Rank={rk_r}, Percent={pc_r})")
    print(f"- Same ELIM/FINAL WEEK?  {same_week_rank_vs_percent}  (Rank={rk_w}, Percent={pc_w})")

print("\nDone.")

