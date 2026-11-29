import pandas as pd
df_perf =pd.read_csv("derive 3.csv")
df_perf_small = df_perf[
    ["season", "week", "contestant",
     'total_judge_score', 'num_judges','final_placement']]

df_vote = pd.read_csv("derive_final_filled.csv")
df_22 = df_vote.merge(
    df_perf_small,
    on=["season", "week", "contestant"],
    how="left"
)


df_12 = df_vote.merge(
    df_perf,
    on=["season", "week", "contestant"],
    how="left"
)
df_12

##静态

import pandas as pd
import numpy as np
from scipy.stats import rankdata
import re


# 第一部分：环境重建与数据准备


def get_data_environment(raw_data_path, estimates_path):
    """
    重新生成 df_long 并加载 df_estimates，为问题二做准备
    """
    # 1. 读取原始数据并生成 df_long
    print("正在重新读取原始数据并生成基础表 (df_long)...")
    df_raw = pd.read_csv(raw_data_path)
    df_raw.columns = [c.strip().lower() for c in df_raw.columns]

    # 简单的解析函数
    def parse_elim(x):
        if pd.isna(x): return 99
        match = re.search(r'week (\d+)', str(x).lower())
        if match: return int(match.group(1))
        return 99
    
    df_raw['elim_week'] = df_raw['results'].apply(parse_elim)
    
    long_data = []
    # 自动探测周数列
    week_cols = [c for c in df_raw.columns if 'week' in c and 'judge' in c]
    weeks = sorted(list(set([int(re.search(r'week(\d+)', c).group(1)) for c in week_cols if re.search(r'week(\d+)', c)])))
    
    for _, row in df_raw.iterrows():
        for w in weeks:
            scores = []
            for j in range(1, 5):
                col = f'week{w}_judge{j}_score'
                if col in df_raw.columns:
                    val = row[col]
                    try:
                        s = float(val)
                        if s > 0: scores.append(s)
                    except: pass
            
            if scores:
                long_data.append({
                    'season': row['season'],
                    'week': w,
                    'contestant': row['celebrity_name'],
                    'total_judge_score': sum(scores),
                    'is_eliminated': (row['elim_week'] == w)
                })
    
    df_long = pd.DataFrame(long_data)
    
    # 2. 读取问题一生成的粉丝投票估算结果
    print(f"正在加载问题一的估算结果: {estimates_path} ...")
    try:
        df_est = pd.read_csv(estimates_path)
    except FileNotFoundError:
        print("错误：找不到 fan_vote_estimates_final.csv，请确认该文件是否在当前目录下。")
        return None, None

    # 3. 合并数据
    print("正在合并数据...")
    # 确保列名一致，防止因空格导致合并失败
    df_long['contestant'] = df_long['contestant'].str.strip()
    df_est['contestant'] = df_est['contestant'].str.strip()
    
    df_merged = pd.merge(
        df_long,
        df_est[['season', 'week', 'contestant', 'est_fan_vote_share']], 
        on=['season', 'week', 'contestant'],
        how='inner'
    )
    
    print(f"环境准备完毕。合并后数据形状: {df_merged.shape}")
    return df_merged


# 第二部分：反事实模拟器


class CounterfactualSimulator:
    def __init__(self, df_merged):
        self.df = df_merged.copy()
        
    def _calculate_rank_score(self, df_week):
        # 评委排名 (分数越高，Rank值越小/好)
        j_ranks = rankdata(-df_week['total_judge_score'], method='min')
        # 粉丝排名 (份额越高，Rank值越小/好)
        f_ranks = rankdata(-df_week['est_fan_vote_share'], method='min')
        return j_ranks + f_ranks # Sum 越小越好，越大越危险

    def _calculate_percent_score(self, df_week):
        total_j = df_week['total_judge_score'].sum()
        if total_j == 0: total_j = 1
        j_percent = df_week['total_judge_score'] / total_j
        f_percent = df_week['est_fan_vote_share']
        return j_percent + f_percent # Sum 越大越好，越小越危险

    def simulate_week(self, df_week):
        results = {}
        
        # --- 1. Rank Rule (排名制) ---
        # 淘汰 Rank Sum 最大者
        rank_sums = self._calculate_rank_score(df_week)
        # argmax 找出最大值的索引
        worst_idx_rank = np.argmax(rank_sums)
        results['eliminated_rank'] = df_week.iloc[worst_idx_rank]['contestant']
        
        # --- 2. Percent Rule (百分比制) ---
        # 淘汰 Total Percent 最小者
        percents = self._calculate_percent_score(df_week)
        # argmin 找出最小值的索引
        worst_idx_pct = np.argmin(percents)
        results['eliminated_percent'] = df_week.iloc[worst_idx_pct]['contestant']
        
        # --- 3. Judge Save Rule (排名制 + 评委拯救) ---
        # 找出 Rank Sum 最大的两个 (Bottom 2)
        sorted_indices = np.argsort(rank_sums)
        bottom2_indices = sorted_indices[-2:] 
        
        if len(bottom2_indices) < 2:
            results['eliminated_save'] = results['eliminated_rank']
        else:
            # 获取这两人
            idx1, idx2 = bottom2_indices[0], bottom2_indices[1]
            # 比较评委分，分高的幸存 -> 分低的被淘汰
            s1 = df_week.iloc[idx1]['total_judge_score']
            s2 = df_week.iloc[idx2]['total_judge_score']
            
            elim_idx = idx1 if s1 < s2 else idx2
            results['eliminated_save'] = df_week.iloc[elim_idx]['contestant']
            
        return results

    def run_simulation(self):
        simulation_log = []
        # 只处理实际发生过淘汰的周次，或者处理所有周次
        groups = self.df.groupby(['season', 'week'])
        
        for (season, week), group in groups:
            if len(group) > 1:
                # 获取该周实际被淘汰者
                actual_elim = group[group['is_eliminated'] == True]['contestant'].values
                actual_elim_str = ", ".join(actual_elim) if len(actual_elim) > 0 else "None"
                
                # 运行模拟
                sim_res = self.simulate_week(group)
                
                # 标记当前赛季原本规则
                if season <= 2: rule = 'Rank'
                elif season <= 27: rule = 'Percent'
                else: rule = 'Rank+Save'
                    
                simulation_log.append({
                    'season': season,
                    'week': week,
                    'actual_eliminated': actual_elim_str,
                    'original_rule': rule,
                    'sim_eliminated_rank': sim_res['eliminated_rank'],
                    'sim_eliminated_percent': sim_res['eliminated_percent'],
                    'sim_eliminated_save': sim_res['eliminated_save']
                })
        return pd.DataFrame(simulation_log)


# 第三部分：执行入口


# 1. 配置文件路径 (请确保这两个文件在当前目录下)
raw_file = '2026_MCM_Problem_C_Data.csv'
estimates_file = 'derive_final_filled.csv' # 或者是 'fan_vote_estimates.csv'

# 2. 准备数据
df_merged = df_22

# 确保布尔列是bool
df_merged["actual_eliminated"] = df_merged["actual_eliminated"].astype(bool)

# 为了兼容你模拟器，把它复制成 is_eliminated
df_merged["is_eliminated"] = df_merged["actual_eliminated"]

simulator = CounterfactualSimulator(df_merged)
df_sim_results = simulator.run_simulation()


if df_merged is not None:
    # 3. 运行模拟
    simulator = CounterfactualSimulator(df_merged)
    df_sim_results = simulator.run_simulation()

    # 4. 结果展示
    print("\n--- 反事实模拟结果预览 ---")
    print(df_sim_results[['season', 'week', 'actual_eliminated', 'original_rule', 'sim_eliminated_rank', 'sim_eliminated_percent']].head())


    # 6. 保存结果
    df_sim_results.to_csv('simulation_results_Q2.csv', index=False)
    print("\n结果已保存至 'simulation_results_Q2.csv'")

import pandas as pd
import numpy as np
from scipy.stats import rankdata
from collections import Counter

# ============================================================
# 0) k_actual: (season, week) -> k
# ============================================================
def get_k_actual(df):
    """
    Return dict: (season:int, week:int) -> k_actual(int)
    computed from actual_eliminated count per (season,week).
    """
    tmp = df.copy()
    tmp["season"] = pd.to_numeric(tmp["season"], errors="coerce").astype("Int64")
    tmp["week"]   = pd.to_numeric(tmp["week"], errors="coerce").astype("Int64")

    # robust bool parse: if already bool, ok; if 'TRUE'/'FALSE', astype(bool) is WRONG.
    # We'll normalize via string for safety.
    if tmp["actual_eliminated"].dtype != bool:
        tmp["actual_eliminated"] = (
            tmp["actual_eliminated"].astype(str).str.strip().str.lower()
            .isin(["true", "1", "yes", "y", "t"])
        )
    else:
        tmp["actual_eliminated"] = tmp["actual_eliminated"].astype(bool)

    k_map = (
        tmp.dropna(subset=["season","week"])
           .groupby(["season","week"])["actual_eliminated"]
           .sum().astype(int).to_dict()
    )
    return {(int(s), int(w)): int(k) for (s, w), k in k_map.items()}


# ============================================================
# 1) 完整面板：每周×全赛季参赛者，一人一行（允许 NaN）
# ============================================================
def make_complete_panel(df_season):
    """
    Build complete panel for a single season:
    rows = weeks × roster
    roster = contestants appearing at/before final week.
    final_roster_size determined from is_final_week==True if available,
    else from week==final_week.
    """
    d = df_season.copy()
    d["contestant"] = d["contestant"].astype(str).str.strip()
    d["season"] = pd.to_numeric(d["season"], errors="coerce").astype("Int64")
    d["week"]   = pd.to_numeric(d["week"], errors="coerce").astype("Int64")

    if d["season"].dropna().empty:
        return d, None, None, None, None

    season_id = int(d["season"].dropna().iloc[0])
    weeks = sorted(d["week"].dropna().astype(int).unique().tolist())
    if not weeks:
        return d, None, None, None, None

    final_week = max(weeks)

    # final roster size
    if "is_final_week" in d.columns:
        # robust parse
        is_final = d["is_final_week"]
        if is_final.dtype != bool:
            is_final = is_final.astype(str).str.strip().str.lower().isin(["true","1","yes","y","t"])
        else:
            is_final = is_final.astype(bool)

        final_roster = set(d.loc[is_final, "contestant"].unique().tolist())
        if len(final_roster) == 0:
            final_roster = set(d.loc[d["week"] == final_week, "contestant"].unique().tolist())
    else:
        final_roster = set(d.loc[d["week"] == final_week, "contestant"].unique().tolist())

    final_roster_size = int(len(final_roster))

    # roster: anyone appearing up to final_week
    roster = set(d.loc[d["week"] <= final_week, "contestant"].unique().tolist())

    mi = pd.MultiIndex.from_product([weeks, sorted(roster)], names=["week", "contestant"])
    panel = (
        d.set_index(["week", "contestant"])
         .reindex(mi)
         .reset_index()
    )
    panel["season"] = season_id

    return panel, weeks, final_week, final_roster_size, season_id


# ============================================================
# 2) 缺失外推：past mean + 兜底（确保永远有值）
# ============================================================
def impute_week_with_history(wk, history, cols, min_obs=1):
    """
    Impute missing values in wk:
    1) contestant past mean if enough obs
    2) fallback to history overall mean
    3) fallback to current week mean
    4) final fallback: judge=0, fan=uniform or 0
    """
    wk = wk.copy()

    # 1) contestant past mean
    if history is not None and len(history) > 0:
        for c in cols:
            hist = history.groupby("contestant")[c].agg(["mean","count"])
            mean_map = hist["mean"]
            cnt_map  = hist["count"]
            missing = wk[c].isna()
            if missing.any():
                m = wk.loc[missing, "contestant"].map(mean_map)
                n = wk.loc[missing, "contestant"].map(cnt_map).fillna(0)
                wk.loc[missing, c] = np.where(n >= min_obs, m, np.nan)

    # 2) fallback overall mean (history then week)
    for c in cols:
        if wk[c].isna().any():
            overall = np.nan
            if history is not None and len(history) > 0:
                overall = history[c].mean()
            if pd.isna(overall):
                overall = wk[c].mean()
            wk[c] = wk[c].fillna(overall)

    # 3) final hard fallback
    wk["total_judge_score"] = wk["total_judge_score"].fillna(0.0)

    # fan share: if all NaN, set uniform over active roster
    if wk["est_fan_vote_share"].notna().any():
        wk["est_fan_vote_share"] = wk["est_fan_vote_share"].fillna(wk["est_fan_vote_share"].mean())
    else:
        # uniform
        n = len(wk)
        wk["est_fan_vote_share"] = 1.0 / n if n > 0 else 0.0

    return wk


# ============================================================
# 3) MC tie-break helpers
# ============================================================
def choose_from_tie_mc(cands, B=1000, seed=0):
    """
    MC tie-break among candidates (uniform).
    Returns a deterministic MAP choice:
    - sample B times uniformly
    - choose most frequent
    - if still tied, alphabetical
    """
    cands = list(pd.Series(cands).dropna().astype(str))
    if len(cands) == 0:
        return None, {}
    if len(cands) == 1:
        return cands[0], {cands[0]: 1.0}

    rng = np.random.default_rng(seed)
    cnt = Counter()
    for _ in range(B):
        pick = cands[int(rng.integers(0, len(cands)))]
        cnt[pick] += 1

    prob = {k: v / B for k, v in cnt.items()}
    best_p = max(prob.values())
    best = sorted([name for name, p in prob.items() if p == best_p])[0]
    return best, prob


def mc_save_elimination_map(wk, B=1000, seed=0):
    """
    True MC for rank-with-save when k=1.

    Steps:
      1) compute pool = contestants with _rank_sum >= cutoff (2nd-worst)
         - if pool==2: bottom2 fixed
         - if pool>2: sample bottom2 uniformly from pool
      2) judge save: higher judge score survives -> lower eliminated
         - if judge tie: random between the two
      3) count elimination frequency -> prob
      4) return MAP elimination (highest prob; tie => alphabetical)

    Returns:
      elim_map: str
      prob_dict: dict[name->prob]
      meta: dict with pool_size, cutoff
    """
    rng = np.random.default_rng(seed)
    tmp = wk.copy().reset_index(drop=True)

    if len(tmp) < 2:
        name = str(tmp.loc[0, "contestant"])
        return name, {name: 1.0}, {"pool_size": 1, "cutoff": float(tmp.loc[0, "_rank_sum"])}

    wk_sorted = tmp.sort_values("_rank_sum", ascending=False).reset_index(drop=True)
    cutoff = float(wk_sorted.loc[1, "_rank_sum"])
    pool = wk_sorted[wk_sorted["_rank_sum"] >= cutoff].copy().reset_index(drop=True)

    cnt = Counter()

    if len(pool) == 2:
        a, b = pool.loc[0], pool.loc[1]
        if a["total_judge_score"] > b["total_judge_score"]:
            elim = str(b["contestant"])
            return elim, {elim: 1.0}, {"pool_size": 2, "cutoff": cutoff}
        elif a["total_judge_score"] < b["total_judge_score"]:
            elim = str(a["contestant"])
            return elim, {elim: 1.0}, {"pool_size": 2, "cutoff": cutoff}
        else:
            # judge tie -> MC 50/50
            for _ in range(B):
                elim = str([a["contestant"], b["contestant"]][int(rng.integers(0, 2))])
                cnt[elim] += 1
    else:
        m = len(pool)
        for _ in range(B):
            idx = rng.choice(m, size=2, replace=False)
            x = pool.loc[int(idx[0])]
            y = pool.loc[int(idx[1])]

            if x["total_judge_score"] > y["total_judge_score"]:
                elim = str(y["contestant"])
            elif x["total_judge_score"] < y["total_judge_score"]:
                elim = str(x["contestant"])
            else:
                elim = str([x["contestant"], y["contestant"]][int(rng.integers(0, 2))])

            cnt[elim] += 1

    prob = {k: v / B for k, v in cnt.items()}
    best_p = max(prob.values())
    elim_map = sorted([name for name, p in prob.items() if p == best_p])[0]
    return elim_map, prob, {"pool_size": int(len(pool)), "cutoff": cutoff}


# ============================================================
# 4) 单赛季严格动态模拟（核心）
# ============================================================
def simulate_season_strict_mc(df_season, k_map, rule="rank", B=1000):
    """
    Strict constraints:
      - elimination per week uses k_map[(season, week)]
      - stop BEFORE final_week (no elimination in final week)
      - survivors count MUST equal final_roster_size
      - complete panel ensures wk is never empty
      - imputation ensures wk has usable numbers

    Returns:
      elim_df: DataFrame with columns [season, week, rule, k, eliminated]
      save_prob_df: DataFrame with save elimination probability details (empty for rank/percent)
    """
    panel, weeks, final_week, final_roster_size, season_id = make_complete_panel(df_season)
    if weeks is None:
        return pd.DataFrame(columns=["season","week","rule","k","eliminated"]), pd.DataFrame()

    active = set(panel["contestant"].unique().tolist())
    history = pd.DataFrame(columns=panel.columns)

    elim_log = []
    save_prob_log = []  # only filled under save rule

    for w in weeks:
        if int(w) == int(final_week):
            # no elimination in final week; we stop here
            break

        wk = panel.loc[(panel["week"] == w) & (panel["contestant"].isin(active))].copy()
        if wk.empty:
            # should not happen due to complete panel
            raise ValueError(f"Season {season_id} week {w}: wk unexpectedly empty.")

        # impute + fallback
        wk = impute_week_with_history(
            wk, history,
            cols=["total_judge_score","est_fan_vote_share"],
            min_obs=1
        )

        # k eliminations this week
        k = int(k_map.get((int(season_id), int(w)), 0))
        if k < 0:
            k = 0

        if k == 0:
            history = pd.concat([history, wk], ignore_index=True)
            continue

        # strict: cannot eliminate below final_roster_size
        if len(active) - k < final_roster_size:
            raise ValueError(
                f"Season {season_id} week {w}: eliminating k={k} would reduce active "
                f"{len(active)} -> {len(active)-k} below final_roster_size={final_roster_size}."
            )

        # compute rank sums
        j_ranks = rankdata(-wk["total_judge_score"].values, method="min")
        f_ranks = rankdata(-wk["est_fan_vote_share"].values, method="min")
        wk = wk.assign(_rank_sum=j_ranks + f_ranks)

        eliminated_this_week = []

        if rule == "rank":
            tmp = wk.copy()
            for i in range(k):
                max_d = tmp["_rank_sum"].max()
                tied = tmp.loc[tmp["_rank_sum"] == max_d, "contestant"].tolist()
                if len(tied) == 1:
                    chosen = tied[0]
                else:
                    chosen, _ = choose_from_tie_mc(
                        tied, B=B, seed=int(season_id)*10_000 + int(w)*100 + i
                    )
                eliminated_this_week.append(chosen)
                tmp = tmp[tmp["contestant"] != chosen]

        elif rule == "percent":
            total_j = wk["total_judge_score"].sum() or 1.0
            wk = wk.assign(_pct_score=(wk["total_judge_score"]/total_j) + wk["est_fan_vote_share"])
            tmp = wk.copy()
            for i in range(k):
                min_s = tmp["_pct_score"].min()
                tied = tmp.loc[tmp["_pct_score"] == min_s, "contestant"].tolist()
                if len(tied) == 1:
                    chosen = tied[0]
                else:
                    chosen, _ = choose_from_tie_mc(
                        tied, B=B, seed=int(season_id)*10_000 + int(w)*100 + i
                    )
                eliminated_this_week.append(chosen)
                tmp = tmp[tmp["contestant"] != chosen]

        elif rule == "save":
            if k != 1:
                # if multi-elim week, save mechanism unclear -> degrade to rank
                tmp = wk.copy()
                for i in range(k):
                    max_d = tmp["_rank_sum"].max()
                    tied = tmp.loc[tmp["_rank_sum"] == max_d, "contestant"].tolist()
                    if len(tied) == 1:
                        chosen = tied[0]
                    else:
                        chosen, _ = choose_from_tie_mc(
                            tied, B=B, seed=int(season_id)*10_000 + int(w)*100 + i
                        )
                    eliminated_this_week.append(chosen)
                    tmp = tmp[tmp["contestant"] != chosen]
            else:
                # TRUE MC for save bottom2 pool>2
                elim_map, prob_dict, meta = mc_save_elimination_map(
                    wk, B=B, seed=int(season_id)*10_000 + int(w)
                )
                eliminated_this_week = [elim_map]

                # record probabilities
                for name, p in prob_dict.items():
                    save_prob_log.append({
                        "season": int(season_id),
                        "week": int(w),
                        "rule": "save",
                        "candidate": str(name),
                        "elim_prob": float(p),
                        "pool_size": int(meta["pool_size"]),
                        "cutoff_rank_sum": float(meta["cutoff"])
                    })

        else:
            raise ValueError("rule must be rank/percent/save")

        # strict: must eliminate exactly k
        if len(eliminated_this_week) != k:
            raise ValueError(
                f"Season {season_id} week {w}: eliminated {len(eliminated_this_week)} != k={k}"
            )

        # update active and log
        for name in eliminated_this_week:
            if name not in active:
                # should not happen
                continue
            active.remove(name)
            elim_log.append({
                "season": int(season_id),
                "week": int(w),
                "rule": str(rule),
                "k": int(k),
                "eliminated": str(name)
            })

        history = pd.concat([history, wk], ignore_index=True)

    # final strict constraint: survivors count equals final_roster_size
    if len(active) != final_roster_size:
        raise ValueError(
            f"Season {season_id}: survivors={len(active)} but final_roster_size={final_roster_size}. "
            f"Survivors sample={sorted(list(active))[:10]}"
        )

    return pd.DataFrame(elim_log), pd.DataFrame(save_prob_log)


# ============================================================
# 5) 跑所有赛季，输出你要的 summary + 完整淘汰表 + save概率表
# ============================================================
def run_all_seasons_strict_mc(df, seasons=None, B=1000):
    df = df.copy()
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    df["week"]   = pd.to_numeric(df["week"], errors="coerce").astype("Int64")
    df["contestant"] = df["contestant"].astype(str).str.strip()

    k_map = get_k_actual(df)

    if seasons is None:
        seasons = sorted(df["season"].dropna().astype(int).unique().tolist())

    summary_rows = []
    elim_tables = []
    save_prob_tables = []

    for s in seasons:
        d = df[df["season"] == s].copy()
        if d.empty:
            continue

        panel, weeks, final_week, final_roster_size, season_id = make_complete_panel(d)
        roster = set(panel["contestant"].unique().tolist())

        for rule in ["rank", "percent", "save"]:
            elim_df, save_prob_df = simulate_season_strict_mc(d, k_map, rule=rule, B=B)

            eliminated = set(elim_df["eliminated"].tolist())
            survivors = sorted(list(roster - eliminated))

            summary_rows.append({
                "season": int(s),
                "rule": rule,
                "final_roster_size": int(final_roster_size),
                "n_eliminated": int(len(elim_df)),
                "survivors": ",".join(survivors),
                "elim_order_preview": "; ".join([
                    f"W{int(r['week'])}:{r['eliminated']}"
                    for _, r in elim_df.head(10).iterrows()
                ])
            })

            elim_tables.append(elim_df)
            if len(save_prob_df) > 0:
                save_prob_tables.append(save_prob_df)

    summary_strict = pd.DataFrame(summary_rows)
    elim_table = pd.concat(elim_tables, ignore_index=True) if len(elim_tables) > 0 else pd.DataFrame()
    save_prob_table = pd.concat(save_prob_tables, ignore_index=True) if len(save_prob_tables) > 0 else pd.DataFrame()

    return summary_strict, elim_table, save_prob_table


# ============================================================
# 用法（你只需要 df_merged ）
# ============================================================
summary_strict, elim_table, save_prob_table = run_all_seasons_strict_mc(df_merged, B=1000)
summary_strict.head(10)
# elim_table.head(20)
# save_prob_table.head(20)

save_prob_table.to_csv("save_elimination_probabilities.csv", index=False)
elim_table.to_csv("elimination_log_all_rules.csv", index=False)
summary_strict.to_csv("summary_strict_mc.csv", index=False)


summary_strict.to_csv('dynamic_simulation_results_Q2.csv', index=False)

import pandas as pd
import numpy as np

def get_final_week_map(df_merged):
    """
    season -> final_week
    优先用 is_final_week=True 的周，否则用该season最大week
    """
    d = df_merged.copy()
    d["season"] = pd.to_numeric(d["season"], errors="coerce").astype("Int64")
    d["week"]   = pd.to_numeric(d["week"], errors="coerce").astype("Int64")

    final_week_map = {}
    for s, g in d.dropna(subset=["season","week"]).groupby("season"):
        s = int(s)
        if "is_final_week" in g.columns:
            gg = g[g["is_final_week"].astype(bool)]
            if len(gg) > 0:
                final_week_map[s] = int(gg["week"].max())
                continue
        final_week_map[s] = int(g["week"].max())
    return final_week_map


def get_roster_map(df_merged, final_week_map):
    """
    season -> roster(set of contestants)
    用所有 week<=final_week 出现过的 contestant 当 roster
    """
    d = df_merged.copy()
    d["season"] = pd.to_numeric(d["season"], errors="coerce").astype("Int64")
    d["week"]   = pd.to_numeric(d["week"], errors="coerce").astype("Int64")
    d["contestant"] = d["contestant"].astype(str).str.strip()

    roster_map = {}
    for s, g in d.dropna(subset=["season","week"]).groupby("season"):
        s = int(s)
        fw = final_week_map[s]
        roster_map[s] = set(g.loc[g["week"] <= fw, "contestant"].unique().tolist())
    return roster_map


def build_pos_table(elim_long, df_merged, survivor_value="final_week"):
    """
    elim_long: columns must contain [season, week, rule, eliminated]
    df_merged: to infer roster + final_week
    survivor_value:
      - "final_week": survivors pos = final_week (推荐)
      - "final_week_plus_one": survivors pos = final_week + 1 (更清晰区分“被淘汰” vs “幸存”)
    return: wide table with pos_rank/pos_percent/pos_save + (optional) survivor flags
    """
    e = elim_long.copy()
    e["season"] = pd.to_numeric(e["season"], errors="coerce").astype("Int64")
    e["week"]   = pd.to_numeric(e["week"], errors="coerce").astype("Int64")
    e["rule"]   = e["rule"].astype(str).str.strip().str.lower()
    e["eliminated"] = e["eliminated"].astype(str).str.strip()

    final_week_map = get_final_week_map(df_merged)
    roster_map = get_roster_map(df_merged, final_week_map)

    out_rows = []

    # 对每个 season + rule 生成 position
    for (s, rule), g in e.dropna(subset=["season","week"]).groupby(["season","rule"]):
        s = int(s)
        rule = str(rule)

        fw = final_week_map.get(s, int(g["week"].max()))
        roster = roster_map.get(s, set(g["eliminated"].unique().tolist()))

        # 1) 被淘汰者：pos=淘汰周（若一个人出现多次，取最早淘汰周）
        elim_week = (
            g.groupby("eliminated")["week"]
             .min()
             .to_dict()
        )

        eliminated_set = set(elim_week.keys())
        survivors = sorted(list(roster - eliminated_set))

        # 2) 幸存者：pos=final_week or final_week+1
        if survivor_value == "final_week":
            surv_pos = fw
        elif survivor_value == "final_week_plus_one":
            surv_pos = fw + 1
        else:
            raise ValueError("survivor_value must be 'final_week' or 'final_week_plus_one'")

        # 写入 rows
        for name, w in elim_week.items():
            out_rows.append({
                "season": s,
                "contestant": name,
                "rule": rule,
                "pos": int(w),
                "is_survivor": False
            })

        for name in survivors:
            out_rows.append({
                "season": s,
                "contestant": name,
                "rule": rule,
                "pos": int(surv_pos),
                "is_survivor": True
            })

    pos_long = pd.DataFrame(out_rows)

    # 变宽：pos_rank/pos_percent/pos_save
    pos_wide = (
        pos_long.pivot_table(index=["season","contestant"], columns="rule", values="pos", aggfunc="min")
        .reset_index()
        .rename_axis(None, axis=1)
        .rename(columns={
            "rank": "pos_rank",
            "percent": "pos_percent",
            "save": "pos_save"
        })
    )

    return pos_wide, pos_long


# ===== 用法 =====
pos_wide, pos_long = build_pos_table(elim_long=elim_table, df_merged=df_merged, survivor_value="final_week")
pos_wide.head(10)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# Helper: 取每个 season 的 final_week
# ==============================
def get_final_week_map(df_merged=None, pos_df=None):
    if df_merged is not None and "week" in df_merged.columns:
        fw = (df_merged.groupby("season")["week"].max()).to_dict()
        return {int(k): int(v) for k, v in fw.items()}
    # fallback：用 pos_df 的最大 pos 当 final_week
    if pos_df is not None:
        mx = pos_df[["pos_rank","pos_percent","pos_save"]].max(axis=1)
        tmp = pos_df.assign(_mx=mx).groupby("season")["_mx"].max().to_dict()
        return {int(k): int(v) for k, v in tmp.items()}
    raise ValueError("Need df_merged or pos_df to infer final_week.")

# ==============================
# Plot A: 单季三规则淘汰位置对比
# ==============================
def plot_season_positions(pos_df, season, final_week=None, top_n=None):
    d = pos_df[pos_df["season"] == season].copy()
    if d.empty:
        print(f"[plot_season_positions] season {season} not found")
        return

    # final_week
    if final_week is None:
        final_week = int(d[["pos_rank","pos_percent","pos_save"]].max().max())

    # 如果你想只画最“有戏剧性”的选手：按三规则的最大差异排序
    d["range"] = d[["pos_rank","pos_percent","pos_save"]].max(axis=1) - d[["pos_rank","pos_percent","pos_save"]].min(axis=1)
    d = d.sort_values(["range","pos_save","pos_rank"], ascending=False)

    if top_n is not None:
        d = d.head(top_n)

    # y 轴：选手列表
    d = d.reset_index(drop=True)
    y = np.arange(len(d))

    # 颜色（你要粉色：给 save 用粉色，rank/percent 用对比色）
    c_rank = "#4C78A8"     # blue
    c_percent = "#F58518"  # orange
    c_save = "#E377C2"     # pink

    plt.figure(figsize=(10, max(4, 0.35*len(d)+1)))
    # jitter：避免三个点完全重叠（固定偏移，不影响含义）
    j_rank, j_percent, j_save = -0.05, 0.00, 0.05


    plt.scatter(d["pos_rank"] + j_rank, y, s=55, label="Rank", color=c_rank)
    plt.scatter(d["pos_percent"] + j_percent, y, s=55, label="Percent", color=c_percent)
    plt.scatter(d["pos_save"] + j_save, y, s=55, label="Rank+Save", color=c_save)


    # 连接线：帮助你看同一个人三规则的变化
    for i, row in d.iterrows():
        xs = [row["pos_rank"], row["pos_percent"], row["pos_save"]]
        plt.plot(xs, [i, i, i], linewidth=1, alpha=0.35, color="gray")

    plt.yticks(y, d["contestant"])
    plt.xticks(range(1, final_week+1))
    plt.xlabel("Elimination week / Final week position")
    plt.title(f"Season {season}: Elimination position under three rules")
    plt.grid(axis="x", alpha=0.25)
    plt.gca().invert_yaxis()
    plt.legend()
    plt.tight_layout()
    plt.show()

# ==============================
# Plot B: 单季名次变化分布（Δ）
# ==============================
def plot_season_deltas(pos_df, season):
    d = pos_df[pos_df["season"] == season].copy()
    if d.empty:
        print(f"[plot_season_deltas] season {season} not found")
        return

    d["delta_save_vs_rank"] = d["pos_save"] - d["pos_rank"]
    d["delta_percent_vs_rank"] = d["pos_percent"] - d["pos_rank"]

    plt.figure(figsize=(10,4))
    plt.hist(d["delta_save_vs_rank"].dropna(), bins=np.arange(d["delta_save_vs_rank"].min()-0.5, d["delta_save_vs_rank"].max()+1.5, 1),
             alpha=0.7, label="(Rank+Save) - Rank", color="#E377C2")
    plt.hist(d["delta_percent_vs_rank"].dropna(), bins=np.arange(d["delta_percent_vs_rank"].min()-0.5, d["delta_percent_vs_rank"].max()+1.5, 1),
             alpha=0.5, label="Percent - Rank", color="#F58518")

    plt.axvline(0, linewidth=1, color="black", alpha=0.8)
    plt.xlabel("Δ position (positive = survives longer)")
    plt.ylabel("Number of contestants")
    plt.title(f"Season {season}: Outcome shifts caused by rule changes")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ==============================
# Plot C: 5季小面板（每季一张 Plot A）
# ==============================
def plot_multiple_seasons(pos_df, seasons, final_week_map=None, top_n=18):
    n = len(seasons)
    fig_h = max(3.5*n, 6)
    plt.figure(figsize=(12, fig_h))

    for idx, s in enumerate(seasons, start=1):
        d = pos_df[pos_df["season"] == s].copy()
        if d.empty:
            continue
        final_week = final_week_map[s] if final_week_map and s in final_week_map else int(d[["pos_rank","pos_percent","pos_save"]].max().max())

        d["range"] = d[["pos_rank","pos_percent","pos_save"]].max(axis=1) - d[["pos_rank","pos_percent","pos_save"]].min(axis=1)
        d = d.sort_values(["range","pos_save"], ascending=False).head(top_n).reset_index(drop=True)
        y = np.arange(len(d))

        ax = plt.subplot(n, 1, idx)
        j_rank, j_percent, j_save = -0.05, 0.00, 0.05
        ax.scatter(d["pos_rank"], y+j_rank, s=40, color="#4C78A8", label="Rank" if idx==1 else None)
        ax.scatter(d["pos_percent"], y+j_percent, s=40, color="#F58518", label="Percent" if idx==1 else None)
        ax.scatter(d["pos_save"], y+j_save, s=40, color="#E377C2", label="Rank+Save" if idx==1 else None)

        for i, row in d.iterrows():
            xs = [row["pos_rank"], row["pos_percent"], row["pos_save"]]
            ax.plot(xs, [i, i, i], linewidth=1, alpha=0.3, color="gray")

        ax.set_yticks(y)
        ax.set_yticklabels(d["contestant"])
        ax.set_xticks(range(1, final_week+1))
        ax.grid(axis="x", alpha=0.2)
        ax.set_title(f"Season {s}", loc="left")
        ax.invert_yaxis()

    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()

# ==============================
# 用法示例
# ==============================
final_week_map = get_final_week_map(df_merged=df_merged, pos_df=pos_wide)
plot_season_positions(pos_wide, season=1, final_week=final_week_map[1], top_n=20)
plot_season_deltas(pos_wide, season=1)
plot_multiple_seasons(pos_wide, seasons=[2,4,11,15,27], final_week_map=final_week_map, top_n=18)


RULE_COLORS = {
    "rank":    "#4DBBD5",   # muted blue
    "percent": "#FF9F1C",   # soft coral orange
    "save":    "#E377C2"    # pink (Rank + Save)
}
plt.figure(figsize=(6,4))

plt.bar(
    bias_rate_dyn['rule'],
    bias_rate_dyn['dynamic_bias_rate'],
    color=[RULE_COLORS[r] for r in bias_rate_dyn['rule']],
    edgecolor='black',
    linewidth=0.6
)

plt.ylabel('Probability of eliminating above-median judge score')
plt.xlabel('Voting rule')
plt.title('Dynamic bias rate across voting rules')

plt.ylim(0, 1)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

bias_rate_dyn



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from collections import Counter
import matplotlib.patches as mpatches

# =============================
# 统一三规则配色（全论文一致）
# =============================
RULE_COLORS = {
    "rank":    "#4DBBD5",   # muted blue
    "percent": "#FF9F1C",   # bright orange
    "save":    "#E377C2"    # pink (Rank + Save)
}

# 显示用名称（legend更一致）
RULE_LABEL = {
    "rank": "Rank",
    "percent": "Percent",
    "save": "Rank + Save"
}

# =============================
# A) 把动态淘汰结果 attach 上评委分
# =============================
elim_scored = elim_table.merge(
    df_merged[['season','week','contestant','total_judge_score']],
    left_on=['season','week','eliminated'],
    right_on=['season','week','contestant'],
    how='left'
).rename(columns={'total_judge_score':'elim_judge_score'}).drop(columns=['contestant'])

# 变成 wide：每周每规则一个淘汰者 + 对应评委分
wide = (
    elim_scored
    .pivot_table(index=['season','week'], columns='rule',
                 values=['eliminated','elim_judge_score'], aggfunc='first')
)

# =============================
# B) pairwise 分析函数：flip weeks + 方向（谁淘汰了更高的评委分）
# =============================
def pairwise_flip_bias(wide, ruleA, ruleB):
    """
    返回：
      - flip_df: 只包含 flip weeks 的记录
      - counts: 三类计数（A 淘汰更高 / B 淘汰更高 / tie）
    """
    a_elim = wide[('eliminated', ruleA)]
    b_elim = wide[('eliminated', ruleB)]
    a_sc   = wide[('elim_judge_score', ruleA)]
    b_sc   = wide[('elim_judge_score', ruleB)]

    # flip weeks: 两规则都给出了淘汰且淘汰者不同
    flip_mask = (a_elim.notna()) & (b_elim.notna()) & (a_elim != b_elim)

    flip_df = wide.loc[
        flip_mask,
        [
            ('eliminated', ruleA), ('eliminated', ruleB),
            ('elim_judge_score', ruleA), ('elim_judge_score', ruleB)
        ]
    ].copy()

    # bias label：谁淘汰了“更高评委分”的那个人
    labels = []
    for _, row in flip_df.iterrows():
        sa = row[('elim_judge_score', ruleA)]
        sb = row[('elim_judge_score', ruleB)]
        if sa > sb:
            labels.append(f"{ruleA} Eliminates Higher Score")
        elif sa < sb:
            labels.append(f"{ruleB} Eliminates Higher Score")
        else:
            labels.append("Same Judge Score")

    flip_df['bias_type'] = labels
    counts = pd.Series(labels).value_counts()

    return flip_df, counts

# =============================
# C) 跑 3 个 pairwise：rank vs percent, rank vs save, percent vs save
# =============================
pairs = [('rank','percent'), ('rank','save'), ('percent','save')]

results = []
counts_dict = {}

for a, b in pairs:
    flip_df, counts = pairwise_flip_bias(wide, a, b)
    counts_dict[(a, b)] = counts

    results.append({
        'pair': f'{a} vs {b}',
        'flip_weeks': int(len(flip_df)),
        f'{a}_elim_higher': int(counts.get(f'{a} Eliminates Higher Score', 0)),
        f'{b}_elim_higher': int(counts.get(f'{b} Eliminates Higher Score', 0)),
        'ties': int(counts.get('Same Judge Score', 0))
    })

pairwise_summary = pd.DataFrame(results)
display(pairwise_summary)

# =============================
# D) 画柱状图：每个 pair 两根柱子（颜色=规则），legend=规则
# =============================
fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)

x = np.arange(len(pairs))
width = 0.35

A_counts, B_counts, tie_counts = [], [], []

for a, b in pairs:
    A_counts.append(counts_dict[(a, b)].get(f'{a} Eliminates Higher Score', 0))
    B_counts.append(counts_dict[(a, b)].get(f'{b} Eliminates Higher Score', 0))
    tie_counts.append(counts_dict[(a, b)].get('Same Judge Score', 0))

for i, (a, b) in enumerate(pairs):
    # 左柱：A 规则淘汰了更高评委分的人
    ax.bar(
        x[i] - width/2,
        A_counts[i],
        width,
        color=RULE_COLORS.get(a, "#999999"),
        edgecolor='black',
        linewidth=0.5
    )

    # 右柱：B 规则淘汰了更高评委分的人
    ax.bar(
        x[i] + width/2,
        B_counts[i],
        width,
        color=RULE_COLORS.get(b, "#999999"),
        edgecolor='black',
        linewidth=0.5
    )

    # 标数字
    ax.text(x[i] - width/2, A_counts[i] + 0.5, str(A_counts[i]), ha='center', va='bottom', fontsize=9)
    ax.text(x[i] + width/2, B_counts[i] + 0.5, str(B_counts[i]), ha='center', va='bottom', fontsize=9)

    # 在每个 pair 下方标 ties
    ax.text(
        x[i],
        -0.06 * max(max(A_counts), max(B_counts), 1),
        f"ties={tie_counts[i]}",
        ha='center',
        va='top',
        fontsize=8,
        transform=ax.get_xaxis_transform()
    )

ax.set_xticks(x)
ax.set_xticklabels([f'{a} vs {b}' for a, b in pairs])

ax.set_ylabel('Count in flip weeks')
ax.set_title('Dynamic Pairwise Bias (Flip Weeks): Which rule eliminates the higher judge-score contestant?')

ax.grid(axis='y', alpha=0.25)

legend_patches = [
    mpatches.Patch(color=RULE_COLORS["rank"],    label=RULE_LABEL["rank"]),
    mpatches.Patch(color=RULE_COLORS["percent"], label=RULE_LABEL["percent"]),
    mpatches.Patch(color=RULE_COLORS["save"],    label=RULE_LABEL["save"]),
]
ax.legend(handles=legend_patches, title="Voting rule", frameon=True)

plt.tight_layout()
plt.show()

print("Tie counts (same judge score among eliminated):")
for (a, b), t in zip(pairs, tie_counts):
    print(f"{a} vs {b}: ties={t}")




def compute_flip_rate(wide, ruleA, ruleB):
    a_elim = wide[('eliminated', ruleA)]
    b_elim = wide[('eliminated', ruleB)]

    comparable = (a_elim.notna()) & (b_elim.notna())
    n_comp = comparable.sum()

    if n_comp == 0:
        return np.nan, 0, 0

    flips = (comparable) & (a_elim != b_elim)
    n_flip = flips.sum()

    return n_flip / n_comp, int(n_flip), int(n_comp)
for a, b in pairs:
    rate, n_flip, n_comp = compute_flip_rate(wide, a, b)
    print(f"{a} vs {b}: flip rate = {rate:.2%} ({n_flip}/{n_comp})")
pie_data = []

for a, b in pairs:
    rate, n_flip, n_comp = compute_flip_rate(wide, a, b)
    pie_data.append({
        "pair": f"{a} vs {b}",
        "flip": n_flip,
        "no_flip": n_comp - n_flip
    })

pie_df = pd.DataFrame(pie_data)
pie_df
fig, axes = plt.subplots(1, len(pairs), figsize=(12, 4), dpi=150)

for ax, row in zip(axes, pie_df.itertuples()):
    sizes = [row.flip, row.no_flip]
    labels = ["Flip", "No Flip"]
    colors = ["#D62728", "#DDDDDD"]  # 红 = flip, 灰 = same

    ax.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
        startangle=90,
        colors=colors,
        wedgeprops=dict(edgecolor="black", linewidth=0.5)
    )

    ax.set_title(row.pair)

fig.suptitle(
    "Flip Rate Between Voting Rules\n(Proportion of weeks with different eliminated contestants)",
    y=1.05
)

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 统一规则配色（你刚给的）
# =========================
RULE_COLORS = {
    "rank":    "#4DBBD5",   # muted blue
    "percent": "#FF9F1C",   # bright orange
    "save":    "#E377C2"    # pink (Rank + Save)
}

# 显示用标签（假设你之前已定义；这里补全以防遗漏）
RULE_LABELS = {
    "rank": "Rank",
    "percent": "Percent",
    "save": "Rank + Save"
}

# =========================
# 动态 pairwise violin 图
# =========================
def plot_dynamic_pairwise_violin_row(elim_table, df_merged):
    pairs = [
        ("rank", "percent"),
        ("rank", "save"),
        ("percent", "save")
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 3.6),
        dpi=150,
        sharey=True
    )

    # 构建被淘汰者在当周的 judge percentile 表
    elim_pct = build_elim_percentile_table(elim_table, df_merged)

    for ax, (ruleA, ruleB) in zip(axes, pairs):

        # 只保留 flip weeks
        flip_weeks = get_flip_weeks_for_pair(elim_table, ruleA, ruleB)

        d = elim_pct.merge(
            flip_weeks,
            on=["season", "week"],
            how="inner"
        )

        d = d[d["rule"].isin([ruleA, ruleB])].copy()
        d["rule_label"] = d["rule"].map(lambda x: RULE_LABELS[x])

        sns.violinplot(
            data=d,
            x="rule_label",
            y="judge_pctile",
            ax=ax,
            inner="box",
            cut=0,
            scale="width",
            width=0.45,
            palette={
                RULE_LABELS[ruleA]: RULE_COLORS[ruleA],
                RULE_LABELS[ruleB]: RULE_COLORS[ruleB],
            },
            order=[RULE_LABELS[ruleA], RULE_LABELS[ruleB]]
        )

        ax.set_title(
            f"{RULE_LABELS[ruleA]} vs {RULE_LABELS[ruleB]}",
            fontsize=11,
            pad=8
        )

        ax.set_xlabel("")
        ax.grid(True, axis="y", alpha=0.25)

        # 只在最左边保留 y 轴标签
        if ax is axes[0]:
            ax.set_ylabel("Judge-score Percentile\nwithin Week")
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])

    plt.suptitle(
        "Dynamic Model (Flip Weeks):\nJudge-score Percentile of Eliminated Contestants",
        fontsize=13,
        y=1.05
    )

    plt.tight_layout()
    plt.show()


# =========================
# 调用
# =========================
plot_dynamic_pairwise_violin_row(elim_table, df_merged)


import pandas as pd
import re

# 读入你的汇总表（换成你的文件名）
df_sum = pd.read_csv("dynamic_simulation_results_Q2 copy.csv")

def parse_elim_preview(preview):
    """
    "W2:Trista Sutter; W3:Evander Holyfield; ..."
    -> list of (week:int, eliminated:str)
    """
    if pd.isna(preview) or str(preview).strip() == "":
        return []
    parts = [p.strip() for p in str(preview).split(";") if p.strip()]
    out = []
    for p in parts:
        m = re.match(r"^W(\d+)\s*:\s*(.+)$", p)
        if m:
            out.append((int(m.group(1)), m.group(2).strip()))
    return out

rows = []
for _, r in df_sum.iterrows():
    pairs = parse_elim_preview(r.get("elim_order_preview"))
    for (w, name) in pairs:
        rows.append({
            "season": int(r["season"]),
            "rule": r["rule"],
            "final_roster_size": int(r["final_roster_size"]),
            "n_eliminated": int(r["n_eliminated"]),
            "week": int(w),
            "eliminated": name
        })

elim_long = pd.DataFrame(rows).sort_values(["season", "rule", "week"])
elim_long.to_csv("elim_order_long.csv", index=False)

elim_long.head(20)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 你要比较的规则对
pairs = [('rank','percent'), ('rank','save'), ('percent','save')]

# ============================================================
# 0) long -> wide（每个 season-week 一行，每个 rule 一个 eliminated）
#    这一步就是把 elim_table 变成你之前 wide[('eliminated', rule)] 那种信息
# ============================================================
wide_elim = (
    elim_long
    .pivot_table(index=['season','week'], columns='rule', values='eliminated', aggfunc='first')
)

# ============================================================
# 1) 等价版 compute_flip_rate（输入来自 long->wide 后的表）
# ============================================================
def compute_flip_rate_from_long(wide_elim, ruleA, ruleB):
    a_elim = wide_elim[ruleA]
    b_elim = wide_elim[ruleB]

    comparable = a_elim.notna() & b_elim.notna()
    n_comp = int(comparable.sum())

    if n_comp == 0:
        return np.nan, 0, 0

    flips = comparable & (a_elim != b_elim)
    n_flip = int(flips.sum())

    return n_flip / n_comp, n_flip, n_comp

# ============================================================
# 2) 打印 flip rate + 准备饼图数据
# ============================================================
pie_data = []
for a, b in pairs:
    rate, n_flip, n_comp = compute_flip_rate_from_long(wide_elim, a, b)
    print(f"{a} vs {b}: flip rate = {rate:.2%} ({n_flip}/{n_comp})")
    pie_data.append({
        "pair": f"{a} vs {b}",
        "flip": n_flip,
        "no_flip": n_comp - n_flip,
        "rate": rate
    })

pie_df = pd.DataFrame(pie_data)

# ============================================================
# 3) 画饼图（每个 pair 一个）
# ============================================================
fig, axes = plt.subplots(1, len(pairs), figsize=(12, 4), dpi=150)

colors = ["#D62728", "#DDDDDD"]  # red = flip, gray = no flip

for ax, row in zip(axes, pie_df.itertuples()):
    sizes = [row.flip, row.no_flip]
    labels = ["Flip", "No Flip"]

    ax.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
        startangle=90,
        colors=colors,
        wedgeprops=dict(edgecolor="black", linewidth=0.6)
    )
    ax.set_title(f"{row.pair}\nFlip rate = {row.rate:.1%}", fontsize=11)

fig.suptitle(
    "Flip Rate Between Voting Rules\n(Proportion of Comparable Weeks with Different Eliminated Contestants)",
    fontsize=13,
    y=1.08
)

plt.tight_layout()
plt.show()


import pandas as pd
import numpy as np

RULE_LABELS = {"rank":"Rank", "percent":"Percent", "save":"Rank+Save"}

def season_rule_elim_map(elim_table, season):
    """
    返回：dict[rule] = DataFrame(week, eliminated) （按周排序）
    """
    d = elim_table[elim_table["season"] == season].copy()
    d["week"] = pd.to_numeric(d["week"], errors="coerce")
    out = {}
    for r, g in d.groupby("rule"):
        out[r] = g.sort_values(["week"]).loc[:, ["week", "eliminated"]].reset_index(drop=True)
    return out

def survivors_from_elim(summary_strict, season, rule):
    """
    从 summary_strict 里直接读 survivors（逗号分隔）
    """
    row = summary_strict[(summary_strict["season"]==season) & (summary_strict["rule"]==rule)]
    if row.empty:
        return []
    s = row.iloc[0]["survivors"]
    return [x.strip() for x in str(s).split(",") if str(x).strip() != ""]

def contestant_elim_week(elim_table, season, rule, contestant):
    d = elim_table[(elim_table["season"]==season) & (elim_table["rule"]==rule)].copy()
    d["week"] = pd.to_numeric(d["week"], errors="coerce")
    hit = d[d["eliminated"].astype(str).str.strip() == str(contestant).strip()]
    if hit.empty:
        return None
    return int(hit["week"].min())
from scipy.stats import rankdata

def weekly_rank_trajectory(df_merged, season, contestant):
    d = df_merged[df_merged["season"]==season].copy()
    d["contestant"] = d["contestant"].astype(str).str.strip()
    d = d[d["contestant"].notna()].copy()
    d["week"] = pd.to_numeric(d["week"], errors="coerce")

    rows = []
    for w, g in d.groupby("week"):
        g = g.copy()
        # judge rank: higher score -> better (smaller rank)
        g["judge_rank"] = rankdata(-g["total_judge_score"].values, method="min")
        # fan rank: higher share -> better (smaller rank)
        g["fan_rank"] = rankdata(-g["est_fan_vote_share"].values, method="min")

        sub = g[g["contestant"]==contestant]
        if sub.empty:
            continue

        rows.append({
            "season": int(season),
            "week": int(w),
            "judge_score": float(sub.iloc[0]["total_judge_score"]),
            "fan_share": float(sub.iloc[0]["est_fan_vote_share"]),
            "judge_rank": int(sub.iloc[0]["judge_rank"]),
            "fan_rank": int(sub.iloc[0]["fan_rank"]),
            "rank_gap(fan-judge)": int(sub.iloc[0]["fan_rank"]) - int(sub.iloc[0]["judge_rank"])
        })
    return pd.DataFrame(rows).sort_values("week")
def save_risk_profile(save_prob_table, season, contestant, top_k=10):
    if save_prob_table is None or len(save_prob_table)==0:
        return pd.DataFrame()
    d = save_prob_table.copy()
    d = d[(d["season"]==season) & (d["candidate"].astype(str).str.strip()==str(contestant).strip())]
    if d.empty:
        return d
    d = d.sort_values(["elim_prob"], ascending=False)
    return d.head(top_k)
def build_case_analysis(season, contestant, summary_strict, elim_table, df_merged, save_prob_table=None):
    rules = ["rank","percent","save"]

    # 1) 三规则结局：淘汰周 or 存活到决赛组
    outcome = []
    for r in rules:
        w_elim = contestant_elim_week(elim_table, season, r, contestant)
        surv = survivors_from_elim(summary_strict, season, r)
        outcome.append({
            "season": season,
            "contestant": contestant,
            "rule": r,
            "eliminated_week": w_elim,
            "survived_to_final_roster": (contestant in surv)
        })
    outcome_df = pd.DataFrame(outcome)

    # 2) 每周 judge vs fan 分歧轨迹
    traj = weekly_rank_trajectory(df_merged, season, contestant)

    # 3) Rank+Save 下的 MC 风险（如果有）
    save_risk = save_risk_profile(save_prob_table, season, contestant) if save_prob_table is not None else pd.DataFrame()

    # 4) 自动写一句“是否同结果”
    # 定义：如果三规则都存活到同一“final roster”，我们说“总体结果一致”；否则“规则会改变命运”
    survived_flags = outcome_df.set_index("rule")["survived_to_final_roster"].to_dict()
    same_final = (len(set(survived_flags.values())) == 1)

    if same_final:
        conclusion = (f"在 Season {season} 中，{contestant} 在三种规则下的最终去留一致"
                      f"（均{'进入' if list(survived_flags.values())[0] else '未进入'}决赛组）。")
    else:
        conclusion = (f"在 Season {season} 中，规则选择会改变 {contestant} 的去留："
                      f"不同规则下其淘汰周/是否进入决赛组不一致。")

    # 5) Rank+Save 影响句（基于 elim_week 或 MC 风险）
    if not save_risk.empty:
        extra = f"在 Rank+Save 机制中，{contestant} 在部分周次进入扩大危险池（pool>2），且最高估计淘汰概率约为 {save_risk['elim_prob'].max():.2%}。"
    else:
        extra = "Rank+Save 机制的额外影响主要体现在：当“危险池”因并列而扩大时，评委保留会改变淘汰路径；若未出现危险池扩大，则该机制更接近确定性 bottom2 决策。"

    return outcome_df, traj, save_risk, conclusion, extra
cases = [
    (2,  "Jerry Rice"),
    (4,  "Billy Ray Cyrus"),
    (11, "Bristol Palin"),
    (27, "Bobby Bones"),
    (1,"Kelly Monaco")
]

all_reports = []

for season, name in cases:
    outcome_df, traj, save_risk, conclusion, extra = build_case_analysis(
        season=season,
        contestant=name,
        summary_strict=summary_strict,
        elim_table=elim_table,
        df_merged=df_merged,
        save_prob_table=save_prob_table
    )

    print("\n" + "="*80)
    print(f"CASE: Season {season} – {name}")
    print(conclusion)
    print(extra)

    print("\n[Outcome by rule]")
    print(outcome_df)

    print("\n[Weekly judge vs fan ranks (first 12 rows)]")
    print(traj.head(12))

    if len(save_risk) > 0:
        print("\n[Rank+Save MC risk profile (top rows)]")
        print(save_risk.head(10))

    # 你也可以把表保存下来写报告
    all_reports.append((season, name, outcome_df, traj, save_risk))



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.cm as cm

# =========================
# 1) 手动构造你的案例结果表
# =========================
data = [
    (2,  "Jerry Rice",       "rank",    np.nan, True),
    (2,  "Jerry Rice",       "percent", np.nan, True),
    (2,  "Jerry Rice",       "save",    7,      False),

    (4,  "Billy Ray Cyrus",  "rank",    8,      False),
    (4,  "Billy Ray Cyrus",  "percent", 8,      False),
    (4,  "Billy Ray Cyrus",  "save",    7,      False),

    (11, "Bristol Palin",    "rank",    8,      False),
    (11, "Bristol Palin",    "percent", np.nan, True),
    (11, "Bristol Palin",    "save",    8,      False),

    (27, "Bobby Bones",      "rank",    8,      False),
    (27, "Bobby Bones",      "percent", np.nan, True),
    (27, "Bobby Bones",      "save",    8,      False),

    (1,  "Kelly Monaco",     "rank",    np.nan, True),
    (1,  "Kelly Monaco",     "percent", np.nan, True),
    (1,  "Kelly Monaco",     "save",    2,      False),
]

df = pd.DataFrame(data, columns=["season","contestant","rule","eliminated_week","survived"])
df["season"] = pd.to_numeric(df["season"], errors="coerce").astype(int)
df["eliminated_week"] = pd.to_numeric(df["eliminated_week"], errors="coerce")
df["survived"] = df["survived"].astype(bool)
df["case"] = df["season"].astype(str) + " – " + df["contestant"].astype(str)

# =========================
# 2) 数值：Final=0；淘汰=week（1..max_week）
# =========================
df["heat_value"] = np.where(df["survived"], 0, df["eliminated_week"].fillna(0))

def make_cell_label(row):
    if row["survived"]:
        return "Final"
    wk = row["eliminated_week"]
    return f"W{int(wk)}" if not pd.isna(wk) else "Elim"

df["cell_label"] = df.apply(make_cell_label, axis=1)

RULE_ORDER = ["rank", "percent", "save"]
RULE_LABEL = {"rank": "Rank", "percent": "Percent", "save": "Rank+Save"}

heat_df = df.pivot(index="case", columns="rule", values="heat_value").reindex(columns=RULE_ORDER)
text_df = df.pivot(index="case", columns="rule", values="cell_label").reindex(columns=RULE_ORDER)

# =========================
# 3) 离散 colormap：0=蓝；1..max_week=红（越大越深）
#    关键：用 BoundaryNorm 强制 0 和 1..max 分段
# =========================
max_week = int(np.nanmax(df.loc[~df["survived"], "eliminated_week"].values)) if (~df["survived"]).any() else 1
max_week = max(max_week, 1)

# 更好看的蓝/红（你也可以换成你论文风格的色号）
BLUE_FINAL = "#2563EB"   # vivid blue
RED_DARK   = "#DC2626"   # vivid red

# 生成红色梯度：week=1浅红 -> week=max深红
reds = cm.get_cmap("Reds")
red_list = [reds(0.35 + 0.6*(k/(max_week-1) if max_week>1 else 1.0)) for k in range(max_week)]
# colormap: index 0 -> blue, index 1..max_week -> reds
cmap = ListedColormap([BLUE_FINAL] + red_list)

# 边界：[-0.5, 0.5, 1.5, 2.5, ..., max_week+0.5]
boundaries = [-0.5, 0.5] + [k + 0.5 for k in range(1, max_week+1)]
norm = BoundaryNorm(boundaries, cmap.N)

# =========================
# 4) 画图
# =========================
fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
im = ax.imshow(heat_df.values, cmap=cmap, norm=norm, aspect="auto")

# 轴标签
ax.set_xticks(np.arange(len(RULE_ORDER)))
ax.set_xticklabels([RULE_LABEL[r] for r in RULE_ORDER], fontsize=10)
ax.set_yticks(np.arange(len(heat_df.index)))
ax.set_yticklabels(list(heat_df.index), fontsize=9)

ax.set_xlabel("Voting Rule", fontsize=10)
ax.set_ylabel("Season – Contestant", fontsize=10)
ax.set_title("Controversial Contestants:\nOutcomes Under Different Voting Rules", fontsize=12, pad=10)

# 表格网格线
ax.set_xticks(np.arange(-.5, len(RULE_ORDER), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(heat_df.index), 1), minor=True)
ax.grid(which="minor", color="black", linestyle="-", linewidth=0.6)
ax.tick_params(which="minor", bottom=False, left=False)

# 写字
for i in range(heat_df.shape[0]):
    for j in range(heat_df.shape[1]):
        ax.text(j, i, text_df.iloc[i, j], ha="center", va="center", fontsize=9, color="black")

# colorbar：只标淘汰周（Final 单独说明）
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Elimination week (red deeper = later)", fontsize=9)
# 把 tick 设成 0..max_week
cbar.set_ticks(list(range(0, max_week+1)))
cbar.set_ticklabels(["Final"] + [f"W{k}" for k in range(1, max_week+1)])

plt.tight_layout()
plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.cm as cm

# =========================
# 1) 手动构造你的案例结果表
# =========================
data = [
    (2,  "Jerry Rice",       "rank",    np.nan, True),
    (2,  "Jerry Rice",       "percent", np.nan, True),
    (2,  "Jerry Rice",       "save",    7,      False),

    (4,  "Billy Ray Cyrus",  "rank",    8,      False),
    (4,  "Billy Ray Cyrus",  "percent", 8,      False),
    (4,  "Billy Ray Cyrus",  "save",    7,      False),

    (11, "Bristol Palin",    "rank",    8,      False),
    (11, "Bristol Palin",    "percent", np.nan, True),
    (11, "Bristol Palin",    "save",    8,      False),

    (27, "Bobby Bones",      "rank",    8,      False),
    (27, "Bobby Bones",      "percent", np.nan, True),
    (27, "Bobby Bones",      "save",    8,      False),

    (1,  "Kelly Monaco",     "rank",    np.nan, True),
    (1,  "Kelly Monaco",     "percent", np.nan, True),
    (1,  "Kelly Monaco",     "save",    2,      False),
]

df = pd.DataFrame(
    data,
    columns=["season", "contestant", "rule", "eliminated_week", "survived"]
)

df["case"] = df["season"].astype(str) + " – " + df["contestant"]

# =========================
# 2) Heat value & label
# =========================
df["heat_value"] = np.where(df["survived"], 0, df["eliminated_week"])

def cell_label(row):
    return "Final" if row["survived"] else f"W{int(row['eliminated_week'])}"

df["label"] = df.apply(cell_label, axis=1)

RULE_ORDER = ["rank", "percent", "save"]
RULE_LABEL = {"rank": "Rank", "percent": "Percent", "save": "Rank+Save"}

heat_df = df.pivot(index="case", columns="rule", values="heat_value")[RULE_ORDER]
text_df = df.pivot(index="case", columns="rule", values="label")[RULE_ORDER]

# =========================
# 3) 🌈 好看版高明度红蓝配色
# =========================
max_week = int(np.nanmax(df["eliminated_week"]))

# 👉 明亮天蓝（Final）
BLUE_FINAL = "#60A5FA"   # Tailwind blue-400

# 👉 明亮珊瑚红 → 清爽红（不发暗）
reds = cm.get_cmap("Reds")
red_list = [
    reds(0.25 + 0.45 * (k / (max_week - 1) if max_week > 1 else 1))
    for k in range(max_week)
]

cmap = ListedColormap([BLUE_FINAL] + red_list)

boundaries = [-0.5, 0.5] + [k + 0.5 for k in range(1, max_week + 1)]
norm = BoundaryNorm(boundaries, cmap.N)

# =========================
# 4) Plot
# =========================
fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)

im = ax.imshow(
    heat_df.values,
    cmap=cmap,
    norm=norm,
    aspect="auto"
)

ax.set_xticks(range(len(RULE_ORDER)))
ax.set_xticklabels([RULE_LABEL[r] for r in RULE_ORDER])
ax.set_yticks(range(len(heat_df.index)))
ax.set_yticklabels(heat_df.index)

ax.set_xlabel("Voting Rule")
ax.set_ylabel("Season – Contestant")
ax.set_title(
    "Controversial Contestants:\nOutcomes Under Different Voting Rules",
    fontsize=12,
    pad=10
)

# 网格线（更细、更干净）
ax.set_xticks(np.arange(-.5, len(RULE_ORDER), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(heat_df.index), 1), minor=True)
ax.grid(which="minor", color="#333333", linewidth=0.4)
ax.tick_params(which="minor", bottom=False, left=False)

# 写字
for i in range(heat_df.shape[0]):
    for j in range(heat_df.shape[1]):
        ax.text(
            j, i,
            text_df.iloc[i, j],
            ha="center", va="center",
            fontsize=9
        )

# colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Elimination week (deeper red = later)")
cbar.set_ticks(range(0, max_week + 1))
cbar.set_ticklabels(["Final"] + [f"W{k}" for k in range(1, max_week + 1)])

plt.tight_layout()
plt.show()




def compute_flip_rate(wide, ruleA, ruleB):
    a_elim = wide[('eliminated', ruleA)]
    b_elim = wide[('eliminated', ruleB)]

    comparable = (a_elim.notna()) & (b_elim.notna())
    n_comp = comparable.sum()

    if n_comp == 0:
        return np.nan, 0, 0

    flips = (comparable) & (a_elim != b_elim)
    n_flip = flips.sum()

    return n_flip / n_comp, int(n_flip), int(n_comp)
for a, b in pairs:
    rate, n_flip, n_comp = compute_flip_rate(wide, a, b)
    print(f"{a} vs {b}: flip rate = {rate:.2%} ({n_flip}/{n_comp})")
pie_data = []

for a, b in pairs:
    rate, n_flip, n_comp = compute_flip_rate(wide, a, b)
    pie_data.append({
        "pair": f"{a} vs {b}",
        "flip": n_flip,
        "no_flip": n_comp - n_flip
    })

pie_df = pd.DataFrame(pie_data)
pie_df
fig, axes = plt.subplots(1, len(pairs), figsize=(12, 4), dpi=150)

for ax, row in zip(axes, pie_df.itertuples()):
    sizes = [row.flip, row.no_flip]
    labels = ["Flip", "No Flip"]
    colors = ["#D62728", "#DDDDDD"]  # 红 = flip, 灰 = same

    ax.pie(
        sizes,
        labels=labels,
        autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
        startangle=90,
        colors=colors,
        wedgeprops=dict(edgecolor="black", linewidth=0.5)
    )

    ax.set_title(row.pair)

fig.suptitle(
    "Flip Rate Between Voting Rules\n(Proportion of weeks with different eliminated contestants)",
    y=1.05
)

plt.tight_layout()
plt.show()




import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# 统一规则配色（你刚给的）
# =========================
RULE_COLORS = {
    "rank":    "#4DBBD5",   # muted blue
    "percent": "#FF9F1C",   # bright orange
    "save":    "#E377C2"    # pink (Rank + Save)
}

# 显示用标签（假设你之前已定义；这里补全以防遗漏）
RULE_LABELS = {
    "rank": "Rank",
    "percent": "Percent",
    "save": "Rank + Save"
}

# =========================
# 动态 pairwise violin 图
# =========================
def plot_dynamic_pairwise_violin_row(elim_table, df_merged):
    pairs = [
        ("rank", "percent"),
        ("rank", "save"),
        ("percent", "save")
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 3.6),
        dpi=150,
        sharey=True
    )

    # 构建被淘汰者在当周的 judge percentile 表
    elim_pct = build_elim_percentile_table(elim_table, df_merged)

    for ax, (ruleA, ruleB) in zip(axes, pairs):

        # 只保留 flip weeks
        flip_weeks = get_flip_weeks_for_pair(elim_table, ruleA, ruleB)

        d = elim_pct.merge(
            flip_weeks,
            on=["season", "week"],
            how="inner"
        )

        d = d[d["rule"].isin([ruleA, ruleB])].copy()
        d["rule_label"] = d["rule"].map(lambda x: RULE_LABELS[x])

        sns.violinplot(
            data=d,
            x="rule_label",
            y="judge_pctile",
            ax=ax,
            inner="box",
            cut=0,
            scale="width",
            width=0.45,
            palette={
                RULE_LABELS[ruleA]: RULE_COLORS[ruleA],
                RULE_LABELS[ruleB]: RULE_COLORS[ruleB],
            },
            order=[RULE_LABELS[ruleA], RULE_LABELS[ruleB]]
        )

        ax.set_title(
            f"{RULE_LABELS[ruleA]} vs {RULE_LABELS[ruleB]}",
            fontsize=11,
            pad=8
        )

        ax.set_xlabel("")
        ax.grid(True, axis="y", alpha=0.25)

        # 只在最左边保留 y 轴标签
        if ax is axes[0]:
            ax.set_ylabel("Judge-score Percentile\nwithin Week")
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])

    plt.suptitle(
        "Dynamic Model (Flip Weeks):\nJudge-score Percentile of Eliminated Contestants",
        fontsize=13,
        y=1.05
    )

    plt.tight_layout()
    plt.show()


# =========================
# 调用
# =========================
plot_dynamic_pairwise_violin_row(elim_long, df_merged)


import sys
!{sys.executable} -m pip install seaborn

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# ==========================================
# 步骤 2.1: 宏观统计与可视化 (Macro Statistics & Visualization)
# ==========================================

# --- 1. 设置绘图风格 ---
plt.style.use('default') # 重置为默认
plt.rcParams['font.family'] = 'Arial' 
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['xtick.major.width'] = 1.0
plt.rcParams['ytick.major.width'] = 1.0
plt.rcParams['xtick.color'] = '#333333'
plt.rcParams['ytick.color'] = '#333333'
plt.rcParams['figure.dpi'] = 150 

# --- 2. 定义颜色 
COLOR_RANK_BIAS = '#4DBBD5'   # 蓝色：Rank rule
COLOR_PCT_BIAS  = '#FF9F1C'# 蓝色系 (代表 Percent 偏向)
COLOR_CONSISTENT = '#ADD8E6' # 绿色系 (一致)
COLOR_FLIP       = 'pink' # 深蓝 (翻转)

# --- 3. 计算宏观统计数据 ---
# 找出结果不一致的周次
diff_df = df_sim_results[df_sim_results['sim_eliminated_rank'] != df_sim_results['sim_eliminated_percent']].copy()
total_weeks = len(df_sim_results)
flip_weeks = len(diff_df)
flip_rate = flip_weeks / total_weeks

print(f"--- Macro Analysis Report ---")
print(f"Total Simulated Weeks: {total_weeks}")
print(f"Inconsistent Results (Flips): {flip_weeks}")
print(f"Flip Rate: {flip_rate:.2%}")

# 计算偏向性 (Bias Analysis)
bias_log = []
for idx, row in diff_df.iterrows():
    # 获取当周数据
    week_data = df_merged[(df_merged['season'] == row['season']) & (df_merged['week'] == row['week'])]
    
    # 找到 Rank 淘汰者的评委分
    rank_loser = row['sim_eliminated_rank']
    try:
        score_rank = week_data[week_data['contestant'] == rank_loser]['total_judge_score'].values[0]
    except: score_rank = 0
    
    # 找到 Percent 淘汰者的评委分
    pct_loser = row['sim_eliminated_percent']
    try:
        score_pct = week_data[week_data['contestant'] == pct_loser]['total_judge_score'].values[0]
    except: score_pct = 0
    
    if score_rank > score_pct:
        bias_log.append("Rank Eliminates Higher Score") # Rank 更偏向粉丝(淘汰了分高的)
    elif score_rank < score_pct:
        bias_log.append("Percent Eliminates Higher Score") # Percent 更偏向粉丝
    else:
        bias_log.append("Same Judge Score")

diff_df['bias_type'] = bias_log
bias_counts = pd.Series(bias_log).value_counts()

print("\nBias Distribution (in Flip Weeks):")
print(bias_counts)

# --- 4. 绘图---

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# 图 1: 一致性比例 (Pie Chart)
# 数据
sizes = [total_weeks - flip_weeks, flip_weeks]
labels = [f'Consistent\n({(1-flip_rate):.1%})', f'Outcome Flip\n({flip_rate:.1%})']
colors = [COLOR_CONSISTENT, COLOR_FLIP]
explode = (0, 0.08)  # 突出显示 Flip 部分

axes[0].pie(sizes, explode=explode, labels=labels, colors=colors,
        autopct='', shadow=False, startangle=140, 
        textprops={'fontsize': 10, 'weight': 'bold'})
axes[0].set_title('Sensitivity of Elimination to Rules', fontsize=12, pad=15)

# 图 2: 偏向性分析 (Bar Chart)
# 只展示 "Rank Eliminates Higher Score" 和 "Percent Eliminates Higher Score"
count_rank_bias = bias_counts.get("Rank Eliminates Higher Score", 0)
count_pct_bias = bias_counts.get("Percent Eliminates Higher Score", 0)

bars = ['Rank System\nEliminates High Score', 'Percent System\nEliminates High Score']
counts = [count_rank_bias, count_pct_bias]
bar_colors = [COLOR_RANK_BIAS, COLOR_PCT_BIAS]

axes[1].bar(bars, counts, color=bar_colors, width=0.6, edgecolor='black', linewidth=0.5)

# 添加数值标签
for i, v in enumerate(counts):
    axes[1].text(i, v + 1, str(v), ha='center', fontweight='bold', fontsize=10)

axes[1].set_ylabel('Number of Occurrences', fontsize=10)
axes[1].set_title('Bias in flipped Weeks', fontsize=9, pad=15, loc='center')
axes[1].grid(axis='y', linestyle='--', alpha=0.3)
axes[1].set_ylim(0, max(counts)*1.2) # 留出顶部空间

# 调整布局
plt.tight_layout()
plt.subplots_adjust(wspace=0.3)
plt.show()

print("\n可视化分析:")
print("图 A 展示了规则改变对结果的总体影响概率(Flip Rate)。")
print("图 B 揭示了当结果不同时，哪种规则更容易淘汰'评委分更高'的选手（即更加无视专业评分）。")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 选择评委表现列
MERIT_COL = "weekly_avg_judge_score" if "weekly_avg_judge_score" in df_12.columns else "total_judge_score"
print("Using merit column:", MERIT_COL)

# 过滤掉final week（通常规则不一样）
df_main = df_12.copy()
if "is_final_week" in df_main.columns:
    df_main = df_main[~df_main["is_final_week"].astype(bool)].copy()

# 只保留模拟里出现的 season-week
sim_weeks = df_sim_results[["season","week"]].drop_duplicates()
df_main = df_main.merge(sim_weeks, on=["season","week"], how="inner")

# flip weeks
flip = df_sim_results[df_sim_results["sim_eliminated_rank"] != df_sim_results["sim_eliminated_percent"]].copy()

records = []
for _, r in flip.iterrows():
    wk = df_main[(df_main["season"]==r["season"]) & (df_main["week"]==r["week"])].copy()

    # 当周评委分位数：越大越强
    wk["judge_percentile"] = wk[MERIT_COL].rank(pct=True, method="average")

    a = r["sim_eliminated_rank"]
    b = r["sim_eliminated_percent"]

    pa = float(wk.loc[wk["contestant"]==a, "judge_percentile"].iloc[0]) if (wk["contestant"]==a).any() else np.nan
    pb = float(wk.loc[wk["contestant"]==b, "judge_percentile"].iloc[0]) if (wk["contestant"]==b).any() else np.nan

    # 同时算“原始分差”（更直观）
    sa = float(wk.loc[wk["contestant"]==a, MERIT_COL].iloc[0]) if (wk["contestant"]==a).any() else np.nan
    sb = float(wk.loc[wk["contestant"]==b, MERIT_COL].iloc[0]) if (wk["contestant"]==b).any() else np.nan

    records.append({
        "season": int(r["season"]),
        "week": int(r["week"]),
        "rank_elim": a,
        "percent_elim": b,
        "rank_elim_judge_pctile": pa,
        "percent_elim_judge_pctile": pb,
        "delta_pctile": pa - pb,
        "delta_merit": sa - sb,   # >0 表示 Rank 淘汰者评委分更高
    })

bias_df = pd.DataFrame(records)

print("Flip weeks:", len(flip), " / total simulated weeks:", len(df_sim_results))
print(bias_df[["delta_pctile","delta_merit"]].describe())
# 每赛季 flip rate
# 图一
tmp = df_sim_results.copy()
tmp["flip"] = tmp["sim_eliminated_rank"] != tmp["sim_eliminated_percent"]
season_flip = tmp.groupby("season")["flip"].agg(["mean","count"]).reset_index()
season_flip.rename(columns={"mean":"flip_rate","count":"weeks"}, inplace=True)

plt.figure(figsize=(10,4))
plt.plot(season_flip["season"], season_flip["flip_rate"], marker="o")
plt.ylim(0, 1)
plt.xlabel("Season")
plt.ylabel("Flip Rate")
plt.title("Figure 1. Flip Rate by Season (Sensitivity to Rule Choice)")
plt.grid(True, alpha=0.3)
plt.show()


COLOR_RANK = '#4DBBD5'     # 青蓝 '   # 蓝色：Rank rule
COLOR_PERCENT  = '#FF9F1C'# 



# reshape 成长表用于箱线/小提琴
plot2 = bias_df.melt(
    id_vars=["season","week"],
    value_vars=["rank_elim_judge_pctile","percent_elim_judge_pctile"],
    var_name="rule",
    value_name="judge_percentile"
)
plot2["rule"] = plot2["rule"].map({
    "rank_elim_judge_pctile": "Rank rule eliminated",
    "percent_elim_judge_pctile": "Percent rule eliminated"
})

plt.figure(figsize=(4,4))
sns.violinplot(
    data=plot2,
    x="rule",
    y="judge_percentile",
    inner="box",
    cut=0,
    palette={
        "Rank rule eliminated": COLOR_RANK,
        "Percent rule eliminated": COLOR_PERCENT
    }
)

plt.ylim(0,1)
plt.ylabel("Judge-score Percentile within Week")
plt.xlabel("")
plt.title("Where Eliminated Contestants Sit in Judge Score (Flip Weeks)")
plt.grid(True, axis="y", alpha=0.25)
plt.show()


plt.figure(figsize=(8,4))
plt.hist(bias_df["delta_merit"].dropna(), bins=25, color )
plt.axvline(0, linestyle="--")
plt.xlabel(f"ΔMerit = {MERIT_COL}(Rank eliminated) - {MERIT_COL}(Percent eliminated)")
plt.ylabel("Count (Flip Weeks)")
plt.title("Figure 3. Merit Difference Between the Two Eliminated Candidates")
plt.grid(True, axis="y", alpha=0.25)
plt.show()


pts = []
for _, r in flip.iterrows():
    wk = df_main[(df_main["season"]==r["season"]) & (df_main["week"]==r["week"])].copy()
    wk["judge_percentile"] = wk[MERIT_COL].rank(pct=True, method="average")

    for rule_key, label in [("sim_eliminated_rank","Rank eliminated"), ("sim_eliminated_percent","Percent eliminated")]:
        name = r[rule_key]
        row = wk[wk["contestant"]==name]
        if len(row)==0:
            continue
        pts.append({
            "season": int(r["season"]),
            "week": int(r["week"]),
            "rule": label,
            "judge_percentile": float(row["judge_percentile"].iloc[0]),
            "est_fan_vote_share": float(row["est_fan_vote_share"].iloc[0]),
        })

pts_df = pd.DataFrame(pts)

plt.figure(figsize=(4,4))
sns.scatterplot(
    data=pts_df,
    x="judge_percentile",
    y="est_fan_vote_share",
    hue="rule",
    alpha=0.7
)
plt.xlabel("Judge-score Percentile within Week (Merit ↑)")
plt.ylabel("Estimated Fan Vote Share (Popularity ↑)")
plt.title("Mechanism of Disagreement: Merit vs Popularity (Flip Weeks)")
plt.grid(True, alpha=0.25)
plt.show()


# 1. 提取所有结果不一致的行
# 条件: Rank规则下的淘汰者 != Percent规则下的淘汰者
all_flipped_cases = df_sim_results[
    df_sim_results['sim_eliminated_rank'] != df_sim_results['sim_eliminated_percent']
].copy()

# 2. 整理表格列名
# 我们保留赛季、周次、实际淘汰者、以及两种规则下的模拟淘汰者
output_table = all_flipped_cases[[
    'season', 'week', 'actual_eliminated', 
    'sim_eliminated_rank', 'sim_eliminated_percent'
]]

# 重命名列名，方便论文引用或查看
output_table.columns = [
    'Season', 'Week', 'Actual Eliminated', 
    'Eliminated (Rank System)', 'Eliminated (Percent System)'
]

# 3. 保存为 CSV
output_table.to_csv('flipped_cases_full.csv', index=False)
print(f"成功提取 {len(output_table)} 个翻转案例，已保存为 'flipped_cases_full.csv'")


# 步骤 2.3: 修正后的特定案例查找 (Corrected)


# 1. 定义我们要查的“争议人物”
targets = ["Jerry Rice", "Billy Ray Cyrus", "Bristol Palin", "Bobby Bones", "Kelly Monaco"]

print(f"--- 深度反事实扫描: {targets} ---\n")

for star in targets:
    # 在模拟结果中查找该选手的名字是否出现在“被淘汰者”列中
    # 检查他是否在 Rank 规则下被淘汰
    rank_elim_rows = df_sim_results[df_sim_results['sim_eliminated_rank'] == star]
    
    # 检查他是否在 Percent 规则下被淘汰
    pct_elim_rows = df_sim_results[df_sim_results['sim_eliminated_percent'] == star]
    
    # 获取他的赛季信息 (从 df_merged 中找)
    try:
        season = df_merged[df_merged['contestant']==star]['season'].iloc[0]
    except:
        season = "Unknown"

    print(f"★ 选手: {star} (Season {season})")
    
    # 分析 Rank 规则结果
    if len(rank_elim_rows) > 0:
        weeks = rank_elim_rows['week'].values
        print(f"  [Rank规则] 结局: 淘汰! (在第 {weeks} 周)")
    else:
        print(f"  [Rank规则] 结局: 安全 (全赛季幸存)")

    # 分析 Percent 规则结果
    if len(pct_elim_rows) > 0:
        weeks = pct_elim_rows['week'].values
        print(f"  [Percent规则] 结局: 淘汰! (在第 {weeks} 周)")
    else:
        print(f"  [Percent规则] 结局: 安全 (全赛季幸存)")
        
    print("-" * 30)

# 2. 寻找最佳论文示例：那些“命运被改写”的人
# 找出所有在两种规则下结果不同的人
flipped_cases = df_sim_results[
    df_sim_results['sim_eliminated_rank'] != df_sim_results['sim_eliminated_percent']
]

print(f"\n--- 最佳论文示例：命运翻转的 {len(flipped_cases)} 个案例 ---")
print("以下案例最适合用来证明规则的重要性：")
# 显示前 5 个翻转案例
print(flipped_cases[['season', 'week', 'sim_eliminated_rank', 'sim_eliminated_percent']].head(10))


# 方案 A: 展示前 10 个 (Head)
# print("\n--- 方案 A: 顺序展示 (前 5 个) ---")
# print(output_table.head(5))

# 方案 B: 随机抽样展示 (Random Sample)
# 如果你想在论文中展示多样性，可以随机抽 5 个
# print("\n--- 方案 B: 随机抽样展示 (5 个示例) ---")
# print(output_table.sample(5, random_state=42)) # random_state 固定随机种子，保证每次结果一样

# 方案 C: 按赛季筛选展示
# 例如，只看第 20 赛季以后的翻转案例
# print("\n--- 方案 C: 特定赛季筛选 (Season > 20) ---")
# print(output_table[output_table['Season'] > 20])

df_12 = df_12.copy()

# season/week 转数值，避免字符串匹配出错
df_12["season"] = pd.to_numeric(df_12["season"], errors="coerce")
df_12["week"] = pd.to_numeric(df_12["week"], errors="coerce")

# contestant 清洗
df_12["contestant_clean"] = (
    df_12["contestant"].astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)   # 多空格合并
        .str.lower()
)

# 确保 actual_eliminated 是 bool（如果本来就是 bool 这句也安全）
if "actual_eliminated" in df_12.columns:
    df_12["actual_eliminated"] = df_12["actual_eliminated"].astype(bool)


def locate_contestant(df, name, season):
    name_clean = str(name).strip().lower()
    out = df[(df["season"] == season) & (df["contestant_clean"] == name_clean)].copy()
    return out.sort_values(["week"])
jerry = locate_contestant(df_12, "Jerry Rice", 2)
print("Jerry Rice rows:", jerry.shape)

from IPython.display import display

display(jerry)


import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ==========================================
# 步骤 2.4: 特定案例命运对比可视化 (Status Heatmap)
# ==========================================

# 1. 准备数据
# 根据你的截图手动整理的数据 (确保准确性)
case_data = [
    {"Star": "Jerry Rice (S2)", "Rank System": "Safe", "Percent System": "Eliminated (Wk 8)"},
    {"Star": "Billy Ray Cyrus (S4)", "Rank System": "Eliminated (Wk 8)", "Percent System": "Eliminated (Wk 8)"},
    {"Star": "Bristol Palin (S11)", "Rank System": "Eliminated (Wk 4)", "Percent System": "Eliminated (Wk 4)"},
    {"Star": "Bobby Bones (S27)", "Rank System": "Safe", "Percent System": "Eliminated (Wk 9)"},
    {"Star": "Kelly Monaco (S1)", "Rank System": "Safe", "Percent System": "Eliminated (Wk 15)"}
]

df_cases = pd.DataFrame(case_data).set_index("Star")

# 2. 转换为数值以便绘图 (Safe=1, Eliminated=0)
df_plot = df_cases.applymap(lambda x: 1 if "Safe" in x else 0)

# 3. 绘图
plt.figure(figsize=(8, 4))
plt.rcParams['font.family'] = 'Arial'

# 自定义颜色: 绿色=Safe, 红色=Eliminated
cmap = sns.color_palette(["#E64B35", "#00A087"]) # Red, Green

ax = sns.heatmap(df_plot, annot=df_cases, fmt="", cmap=cmap, 
                 cbar=False, linewidths=1, linecolor='white',
                 annot_kws={"size": 10, "weight": "bold"})

# 调整标签
ax.set_title("C. Counterfactual Fate of Controversial Stars", fontsize=12, weight='bold', pad=15, loc='left')
ax.set_ylabel("")
ax.xaxis.tick_top() 
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

print("可视化说明: 图 C 直观展示了特定选手在不同规则下的命运。绿色代表存活，红色代表被模型模拟淘汰。")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ==========================================
# 步骤 3: 子问题 2.3 - 评委拯救机制的影响分析
# ==========================================

# 1. 提取“评委拯救”发挥作用的案例
# 条件: Rank规则淘汰者 != Rank+Save规则淘汰者
# 这意味着评委介入了，把原本Rank垫底的人救了，淘汰了倒数第二
saved_cases = df_sim_results[
    df_sim_results['sim_eliminated_rank'] != df_sim_results['sim_eliminated_save']
].copy()

print(f"--- 评委拯救机制分析 (Judges' Save Impact) ---")
print(f"总模拟周次: {len(df_sim_results)}")
print(f"评委拯救机制改变结果的次数: {len(saved_cases)}")
print(f"拯救生效频率 (Intervention Rate): {len(saved_cases) / len(df_sim_results):.2%}")

# 2. 分析被拯救者的特征
# 我们想看看，被救回来的人，评委分是不是真的比较高？
save_analysis = []

for idx, row in saved_cases.iterrows():
    season = row['season']
    week = row['week']
    
    # 原本该死的人 (Rank淘汰者) -> 被救者
    original_loser = row['sim_eliminated_rank']
    # 后来死的人 (Save淘汰者) -> 替死鬼
    new_loser = row['sim_eliminated_save']
    
    # 获取分数
    week_data = df_merged[(df_merged['season'] == season) & (df_merged['week'] == week)]
    
    try:
        score_saved = week_data[week_data['contestant'] == original_loser]['total_judge_score'].values[0]
        score_eliminated = week_data[week_data['contestant'] == new_loser]['total_judge_score'].values[0]
        
        # 验证是否符合逻辑：被救者的分 > 被淘汰者的分
        is_justice_served = score_saved > score_eliminated
        
        save_analysis.append({
            'Season': season,
            'Week': week,
            'Saved Contestant': original_loser,
            'Saved Score': score_saved,
            'Eliminated Contestant': new_loser,
            'Eliminated Score': score_eliminated,
            'Judge Preference': 'Saved Higher Score' if is_justice_served else 'Saved Lower Score'
        })
    except:
        pass

df_save_analysis = pd.DataFrame(save_analysis)

# 3. 展示典型的“拯救”案例
print("\n--- 典型的'评委显灵'案例 (Top 5) ---")
print("这些选手原本会被粉丝票投死，但评委因为他们技术好，把他们救回来了：")
print(df_save_analysis[['Season', 'Week', 'Saved Contestant', 'Saved Score', 'Eliminated Contestant', 'Eliminated Score']].head(5))

# 4. 可视化：评委拯救机制的效果
if not df_save_analysis.empty:
    plt.figure(figsize=(8, 5))
    plt.style.use('default') 
    plt.rcParams['font.family'] = 'Arial'
    
    # 散点图比较分数
    plt.scatter(df_save_analysis['Eliminated Score'], df_save_analysis['Saved Score'], 
                color='#00A087', s=100, alpha=0.7, edgecolors='k', label='Intervention Cases')
    
    # 画一条 y=x 线
    max_score = max(df_save_analysis['Saved Score'].max(), df_save_analysis['Eliminated Score'].max())
    min_score = min(df_save_analysis['Saved Score'].min(), df_save_analysis['Eliminated Score'].min())
    plt.plot([min_score, max_score], [min_score, max_score], '--', color='gray', alpha=0.5, label='Equal Score Line')
    
    plt.title("D. Meritocracy Check: Impact of Judges' Save", fontsize=12, weight='bold', loc='left', pad=15)
    plt.xlabel("Score of Contestant Eliminated by Judges", fontsize=10)
    plt.ylabel("Score of Contestant Saved by Judges", fontsize=10)
    
    # 添加注释
    plt.text(min_score, max_score, "Points above line:\nJudges saved the\nbetter dancer", 
             verticalalignment='top', fontsize=10, color='#00A087', weight='bold')
    
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\n可视化分析 (Fig D):")
    print("图表展示了每一次评委介入时，被救者与被淘汰者的分数对比。")
else:
    print("未发现评委拯救机制改变结果的案例。")

import matplotlib.pyplot as plt


# ==========================================
# 可视化: 帕累托前沿图 (Fixed Visuals)
# ==========================================
plt.figure(figsize=(10, 7))
plt.style.use('default')
plt.rcParams['font.family'] = 'Arial'

# 提取数据
x = df_pareto['Popularity Index (Avg Fan Share of Survivors)']
y = df_pareto['Meritocracy Index (Avg Judge Score of Survivors)']
labels = df_pareto['System']

# 定义颜色和标记
colors = ['#E64B35', '#4DBBD5', '#00A087', '#3C5488'] 
markers = ['o', 's', 'D', '^']

# 绘制散点
for i in range(len(labels)):
    plt.scatter(x[i], y[i], color=colors[i], s=250, label=labels[i], marker=markers[i], edgecolors='k', zorder=10)

# 调整文字位置 
# 偏移量字典: {SystemName: (x_offset, y_offset)}
offsets = {
    'Rank Only': (0, -0.015),       # 向下移
    'Percent Only': (0, 0.012),     # 向上移
    'Rank + Save': (-0.0001, 0.010), # 向左上移
    'Percent + Save': (0.0001, 0.010) # 向右上移
}

for i, label in enumerate(labels):
    x_off, y_off = offsets.get(label, (0, 0.01))
    
    # 特殊处理：Rank + Save 和 Percent + Save 靠得近，需要错开
    ha_align = 'center'
    if label == 'Rank + Save': ha_align = 'right'
    if label == 'Percent + Save': ha_align = 'left'
    
    plt.text(x[i] + x_off, y[i] + y_off, label, fontsize=11, 
             ha=ha_align, va='center', fontweight='bold', 
             bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

# 绘制帕累托前沿趋势箭头
plt.arrow(x.min(), y.min(), (x.max()-x.min())*0.6, (y.max()-y.min())*0.6, 
          head_width=0.001, head_length=0.01, fc='gray', ec='gray', alpha=0.15, width=0.0001)
plt.text(x.min() + (x.max()-x.min())*0.3, y.min() + (y.max()-y.min())*0.3, 
         "Optimization Direction", rotation=35, color='gray', fontsize=10)

plt.title("E. Pareto Optimization: Balancing Popularity & Meritocracy", fontsize=14, weight='bold', pad=20)
plt.xlabel("Popularity Index (Fan Share Preservation)", fontsize=12)
plt.ylabel("Meritocracy Index (Technical Score Preservation)", fontsize=12)

plt.grid(True, linestyle='--', alpha=0.5)
# 调整坐标轴范围，给文字留出空间
plt.ylim(y.min() - 0.03, y.max() + 0.03)
plt.xlim(x.min() - 0.003, x.max() + 0.003)

plt.legend(loc='lower right', fontsize=10, frameon=True)
plt.tight_layout()
plt.show()

print("--- 多目标优化评估结果 ---")
print(df_pareto)

