import numpy as np
import pandas as pd
from tqdm import tqdm

class FanVoteEstimator:
    def __init__(self,
                 n_samples=50000,
                 alpha=0.5,            # FW_z 权重（当周发挥）
                 beta_pop=0.6,         # 人气 P_i 权重（pop_gap 先验）
                 gamma_pop=1.0,        # pop_gap -> P_i 先验均值的缩放
                 sigma_pop=0.8,        # P_i 先验标准差（越大先验越弱）
                 noise_std=0.3,
                 concentration=20.0,
                 use_fw_col='FW_z',
                 use_fi_col='Fi_z',
                 pop_gap_col='pop_gap'):
        self.n_samples = int(n_samples)
        self.alpha = float(alpha)
        self.beta_pop = float(beta_pop)
        self.gamma_pop = float(gamma_pop)
        self.sigma_pop = float(sigma_pop)
        self.noise_std = float(noise_std)
        self.concentration = float(concentration)
        self.use_fw_col = use_fw_col
        self.use_fi_col = use_fi_col
        self.pop_gap_col = pop_gap_col

        self.final_week_by_season = {}
        self.pop_prior_by_season = {}   # season -> {'names':..., 'P_samples':...}

    def get_season_rule(self, season):
        if season <= 2:
            return 'rank'
        elif season <= 27:
            return 'percent'
        else:
            return 'rank_with_save'

    @staticmethod
    def _softmax(x, axis=-1):
        x = x - np.max(x, axis=axis, keepdims=True)
        ex = np.exp(x)
        return ex / np.sum(ex, axis=axis, keepdims=True)

    @staticmethod
    def _rank_high_is_1(scores):
        from scipy.stats import rankdata
        return rankdata(-np.asarray(scores), method="min")

    def simulate_week(self, df_week):
        if len(df_week) <= 1:
            return []

        dfw = df_week.copy()

        season = int(dfw['season'].iloc[0])
        week = int(dfw['week'].iloc[0])
        rule = self.get_season_rule(season)

        contestants = dfw['contestant'].astype(str).values
        judge_scores = dfw['total_judge_score'].astype(float).values
        is_elim = dfw['is_eliminated'].astype(bool).values
        n_contestants = len(contestants)

        # ----- final week & placement order -----
        final_week = self.final_week_by_season.get(season, None)
        is_final_week = (final_week is not None and week == int(final_week))

        fp = pd.to_numeric(dfw['final_placement'], errors='coerce').values.astype(float)
        placement_order = None if np.any(~np.isfinite(fp)) else np.argsort(fp)  # 1最好 -> 升序

        # ----- Fi_z & FW_z -----
        Fi_z = dfw[self.use_fi_col].astype(float).values
        FW_z = dfw[self.use_fw_col].astype(float).values

        # ----- season popularity prior P_i (aligned to this week) -----
        pack = self.pop_prior_by_season.get(season, None)
        if pack is None:
            P_week = np.zeros((self.n_samples, n_contestants), dtype=float)
        else:
            idx_map = {n:i for i,n in enumerate(pack['names'])}
            P_week = np.zeros((self.n_samples, n_contestants), dtype=float)
            for j, name in enumerate(contestants):
                kidx = idx_map.get(name, None)
                if kidx is not None:
                    P_week[:, j] = pack['P_samples'][:, kidx]

        # ----- logits -----
        # 你想 Fi_z 不乘系数：OK
        base_eta = Fi_z + self.alpha * FW_z   # (N,)
        noise = np.random.normal(0.0, self.noise_std, size=(self.n_samples, n_contestants))
        eta = base_eta[None, :] + self.beta_pop * P_week + noise  # (S,N)

        pi = self._softmax(eta, axis=1)
        alpha_dir = np.clip(self.concentration * pi, 1e-8, None)

        fan_vote_samples = np.vstack([
            np.random.dirichlet(alpha_dir[s]) for s in range(self.n_samples)
        ])  # (S,N)

        # ----- rejection mask -----
        valid = np.zeros(self.n_samples, dtype=bool)
        actual_elim_idx = np.where(is_elim)[0]
        k = len(actual_elim_idx)

        if k == 0:
            # 决赛周无人淘汰：强制最终排序匹配
            if is_final_week and placement_order is not None and n_contestants >= 2:
                if rule == 'percent':
                    judge_pct = judge_scores / max(judge_scores.sum(), 1.0)
                    total_pct = judge_pct[None, :] + fan_vote_samples
                    sim_order = np.argsort(-total_pct, axis=1)  # 大的更好
                    valid = np.all(sim_order == placement_order[None, :], axis=1)
                else:
                    judge_rank = self._rank_high_is_1(judge_scores)           # (N,)
                    fan_rank = np.argsort(np.argsort(-fan_vote_samples, axis=1), axis=1) + 1
                    rank_sum = judge_rank[None, :] + fan_rank
                    sim_order = np.argsort(rank_sum, axis=1)                  # 小的更好
                    valid = np.all(sim_order == placement_order[None, :], axis=1)
            else:
                valid[:] = True

        else:
            # 有淘汰：单淘汰保持你原来的逻辑；多淘汰要求“每个淘汰对象都对上”
            if rule == 'percent':
                judge_pct = judge_scores / max(judge_scores.sum(), 1.0)
                total_pct = judge_pct[None, :] + fan_vote_samples

                if k == 1:
                    sim_elim = np.argmin(total_pct, axis=1)
                    valid = (sim_elim == actual_elim_idx[0])
                else:
                    # 多人淘汰：取最低的 k 个，要求集合完全覆盖所有被淘汰者
                    sim_k = np.argpartition(total_pct, k-1, axis=1)[:, :k]  # (S,k), 最小k个
                    in_set = np.zeros((self.n_samples, n_contestants), dtype=bool)
                    in_set[np.arange(self.n_samples)[:, None], sim_k] = True
                    valid = np.all(in_set[:, actual_elim_idx], axis=1)

            else:
                judge_rank = self._rank_high_is_1(judge_scores)
                fan_rank = np.argsort(np.argsort(-fan_vote_samples, axis=1), axis=1) + 1
                rank_sum = judge_rank[None, :] + fan_rank

                if rule == 'rank':
                    if k == 1:
                        sim_elim = np.argmax(rank_sum, axis=1)
                        valid = (sim_elim == actual_elim_idx[0])
                    else:
                        # 多人淘汰：取最差(最大)的 k 个，要求集合完全覆盖所有被淘汰者
                        sim_k = np.argpartition(rank_sum, -k, axis=1)[:, -k:]  # (S,k), 最大k个
                        in_set = np.zeros((self.n_samples, n_contestants), dtype=bool)
                        in_set[np.arange(self.n_samples)[:, None], sim_k] = True
                        valid = np.all(in_set[:, actual_elim_idx], axis=1)

                else:
                    # rank_with_save：你的原逻辑是“淘汰者在bottom2即可”
                    bottom2 = np.argpartition(rank_sum, -2, axis=1)[:, -2:]

                    if k == 1:
                        valid = np.any(bottom2 == actual_elim_idx[0], axis=1)
                    else:
                        # 多人淘汰：要求每个被淘汰者都在 bottom2 中（k通常=2）
                        in_set = np.zeros((self.n_samples, n_contestants), dtype=bool)
                        in_set[np.arange(self.n_samples)[:, None], bottom2] = True
                        valid = np.all(in_set[:, actual_elim_idx], axis=1)


        valid_votes = fan_vote_samples[valid]
        if len(valid_votes) > 0:
            mean_votes = valid_votes.mean(axis=0)
            std_votes = valid_votes.std(axis=0)
            ci_low = np.percentile(valid_votes, 5, axis=0)
            ci_high = np.percentile(valid_votes, 95, axis=0)
            success_rate = len(valid_votes) / self.n_samples
        else:
            mean_votes = np.ones(n_contestants) / n_contestants
            std_votes = np.full(n_contestants, np.nan)
            ci_low = mean_votes.copy()
            ci_high = mean_votes.copy()
            success_rate = 0.0

        out = []
        for i, name in enumerate(contestants):
            out.append({
                'season': season,
                'week': week,
                'contestant': name,
                'est_fan_vote_share': float(mean_votes[i]),
                'certainty_std': float(std_votes[i]) if np.isfinite(std_votes[i]) else np.nan,
                'ci_lower': float(ci_low[i]),
                'ci_upper': float(ci_high[i]),
                'sim_success_rate': float(success_rate),
                'actual_eliminated': bool(is_elim[i]),
                'is_final_week': bool(is_final_week),
                'rule_used': rule,
            })
        return out

    def fit(self, df_long):
        # final week by season
        self.final_week_by_season = df_long.groupby('season')['week'].max().to_dict()

        # ---- build popularity prior by season from pop_gap ----
        if self.pop_gap_col in df_long.columns:
            for season, g in df_long.groupby('season'):
                tmp = g[['season','contestant', self.pop_gap_col, 'final_placement']].drop_duplicates(['season','contestant']).copy()
                tmp['contestant'] = tmp['contestant'].astype(str)

                # 赛季参赛人数 N（按 contestant 去重）
                N = tmp['contestant'].nunique()
                top_third_cutoff = N // 3   # floor(N/3)

                pop_gap = pd.to_numeric(tmp[self.pop_gap_col], errors='coerce').fillna(0.0).values.astype(float)
                placement = pd.to_numeric(tmp['final_placement'], errors='coerce').fillna(np.inf).values.astype(float)

                # 原始先验均值
                P_mean = self.gamma_pop * pop_gap

                # ✅ 严格前1/3：给人气先验一个下限（避免 pop_gap<0 就被压太低）
                top_third_mask = placement <= top_third_cutoff

                # 你可以设一个“最低人气均值”，例如 0（中性）或 +0.2（偏高一点）
                P_floor = 0.0
                P_mean = np.where(top_third_mask, np.maximum(P_mean, P_floor), P_mean)

                # 再采样
                P_samples = np.random.normal(loc=P_mean[None, :], scale=self.sigma_pop, size=(self.n_samples, len(P_mean)))

                # 注意：names 顺序要和 P_mean 对齐
                names = tmp['contestant'].values
                self.pop_prior_by_season[int(season)] = {'names': names, 'P_samples': P_samples}

        else:
            # 没有 pop_gap 就退化为 P=0
            self.pop_prior_by_season = {}

        all_rows = []
        groups = df_long.groupby(['season','week'], sort=True)
        print(f"开始模拟... 总共 {len(groups)} 个比赛周次")

        for (_, _), g in tqdm(groups):
            if len(g) > 1:
                all_rows.extend(self.simulate_week(g))

        return pd.DataFrame(all_rows)
estimator = FanVoteEstimator(
    n_samples=100000,
    alpha=0.5,
    beta_pop=1.0,
    gamma_pop=2.0,
    sigma_pop=0.4,     # 人气先验不确定性（越大越弱先验）
    noise_std=0.3,
    concentration=20.0,
    use_fw_col='FW',   # 你的列名
    use_fi_col='Fi_z',
    pop_gap_col='pop_gap'
)

df_long=pd.read_csv("derive data.csv")

df_estimates = estimator.fit(df_long)
df_estimates.to_csv('fan_vote_estimates_new2_averagetomin.csv', index=False)


import numpy as np
import pandas as pd

def rank_high_is_1(scores):
    from scipy.stats import rankdata
    return rankdata(-np.asarray(scores, dtype=float), method="average")

def get_rule(season: int) -> str:
    if season <= 2:
        return "rank"
    elif season <= 27:
        return "percent"
    else:
        return "rank_with_save"

def compute_pred_order(g: pd.DataFrame, fan_col: str, rule: str):
    names = g["contestant"].astype(str).tolist()
    judge = g["total_judge_score"].astype(float).to_numpy()
    fan = g[fan_col].astype(float).to_numpy()

    if rule == "percent":
        judge_pct = judge / max(judge.sum(), 1.0)
        total = judge_pct + fan
        pred_order = [names[i] for i in np.argsort(-total)]  # 好 → 差
    else:
        jrank = rank_high_is_1(judge)
        frank = np.argsort(np.argsort(-fan)) + 1
        rsum = jrank + frank
        pred_order = [names[i] for i in np.argsort(rsum)]    # 好 → 差

    return pred_order

def actual_order_from_placement(g: pd.DataFrame):
    fp = pd.to_numeric(g["final_placement"], errors="coerce").to_numpy()
    return [g.iloc[i]["contestant"] for i in np.argsort(fp)]  # 1最好

def verify_consistency(df_long, df_fan, df_estimates, fan_col):
    # merge 三张表：原始数据 + fan vote + is_final_week
    key = ["season", "week", "contestant"]
    dfm = (
        df_long
        .merge(df_fan[key + [fan_col]], on=key, how="left")
        .merge(df_estimates[key + ["is_final_week"]], on=key, how="left")
    )

    rows = []
    for (season, week), g in dfm.groupby(["season", "week"], sort=True):
        season = int(season); week = int(week)
        rule = get_rule(season)

        # 真实淘汰集合
        actual_elims = g.loc[g["is_eliminated"].astype(bool), "contestant"].tolist()
        actual_set = set(actual_elims)
        k = len(actual_elims)

        # 是否决赛周：✅ 唯一标准
        final_flag = bool(g["is_final_week"].iloc[0])

        # 推算排名
        pred_order = compute_pred_order(g, fan_col, rule)

        # 一致性判定（严格按你的定义）
        if k == 0:
            if final_flag:
                actual_order = actual_order_from_placement(g)
                consistent = (pred_order == actual_order)
                criterion = "final_full_ranking_match"
            else:
                consistent = True
                criterion = "no_elimination_auto_consistent"
            pred_elims = []

        elif k == 1:
            pred_last = pred_order[-1]
            consistent = (pred_last in actual_set)
            criterion = "single_elim_last_place_match"
            pred_elims = [pred_last]

        else:
            pred_bottom_k = set(pred_order[-k:])
            consistent = (pred_bottom_k == actual_set)
            criterion = "multi_elim_bottomk_set_match"
            pred_elims = sorted(list(pred_bottom_k))

        rows.append({
            "season": season,
            "week": week,
            "rule": rule,
            "is_final_week": final_flag,
            "k_actual_elims": k,
            "actual_elims": sorted(list(actual_set)),
            "pred_elims": pred_elims,
            "consistent": bool(consistent),
            "criterion": criterion,
            "pred_order": pred_order if final_flag else None,
            "actual_order": actual_order if (final_flag and k == 0) else None,
        })

    week_summary = pd.DataFrame(rows).sort_values(["season", "week"]).reset_index(drop=True)
    inconsistent_weeks = week_summary[~week_summary["consistent"]].copy()
    overall = week_summary["consistent"].mean()

    return week_summary, inconsistent_weeks, overall


df_long = pd.read_csv("derive data.csv")
df_fan  = pd.read_csv("fan_vote_results.csv")   # 你已有的 fan vote 文件
fan_col = "est_fan_vote_share"                  # 改成你文件里那列名
week_summary, inconsistent_weeks, overall = verify_consistency(df_long, df_fan, fan_col)
print("Overall consistency (weekly) =", overall)
inconsistent_weeks.to_csv("inconsistent_weeks.csv", index=False)

df_long = pd.read_csv("derive data.csv")
df_estimates = pd.read_csv("fan_vote_estimates_new2_averagetomin.csv")
week_summary, inconsistent_weeks, overall = verify_consistency(df_long, df_estimates)
print("Overall weekly consistency:", overall)
inconsistent_weeks.to_csv("inconsistent_weeks.csv", index=False)

import numpy as np
import pandas as pd

# -------------------------
# 0) 规则（和你 estimator 一样）
# -------------------------
def get_rule(season: int) -> str:
    if season <= 2:
        return "rank"
    elif season <= 27:
        return "percent"
    else:
        return "rank_with_save"

def rank_high_is_1(scores):
    """
    高分=rank 1；并列用 average（与之前一致）
    """
    from scipy.stats import rankdata
    return rankdata(-np.asarray(scores, dtype=float), method="average")


# -------------------------
# 1) 自动识别 fan vote 列
# -------------------------
def infer_fan_col(df_fan: pd.DataFrame) -> str:
    """
    在 df_fan 里自动找 fan vote share 那一列。
    优先找常见名字；找不到就从数值列中排除明显不是的列。
    """
    candidates = [
        "est_fan_vote_share",
        "fan_vote_share",
        "fan_share",
        "mean_votes",
        "mean_vote_share",
        "vote_share",
    ]
    for c in candidates:
        if c in df_fan.columns:
            return c

    # 兜底：从数值列里排除 season/week/is_final_week/sim_success_rate 等
    numeric_cols = df_fan.select_dtypes(include=[np.number]).columns.tolist()
    bad = set(["season", "week", "is_final_week", "sim_success_rate",
               "certainty_std", "ci_lower", "ci_upper"])
    numeric_cols = [c for c in numeric_cols if c not in bad]
    if len(numeric_cols) == 1:
        return numeric_cols[0]

    raise ValueError(
        "找不到 fan vote share 列。请在 df_fan 里确认哪一列是每周每人的 fan vote 占比，"
        "然后把 fan_col 手动指定。"
    )


# -------------------------
# 2) 用 judge + fan vote 算“预测排名”（好->差）
# -------------------------
def compute_pred_order(g: pd.DataFrame, fan_col: str, rule: str):
    names = g["contestant"].astype(str).tolist()
    judge = g["total_judge_score"].astype(float).to_numpy()
    fan = g[fan_col].astype(float).to_numpy()

    if rule == "percent":
        judge_pct = judge / max(judge.sum(), 1.0)
        combined = judge_pct + fan
        pred_order = [names[i] for i in np.argsort(-combined)]  # 大->小，好->差
    else:
        jrank = rank_high_is_1(judge)              # 高分=1（可能 2.5）
        frank = np.argsort(np.argsort(-fan)) + 1   # 高fan=1（整数）
        rsum = jrank + frank                       # 小更好
        pred_order = [names[i] for i in np.argsort(rsum)]       # 小->大，好->差

    return pred_order


def actual_order_from_placement(g: pd.DataFrame):
    """
    用 final_placement 得到真实名次顺序（好->差）
    """
    fp = pd.to_numeric(g["final_placement"], errors="coerce").to_numpy()
    if not np.all(np.isfinite(fp)):
        return None
    return [g.iloc[i]["contestant"] for i in np.argsort(fp)]  # 1最好


# -------------------------
# 3) 主函数：验证 consistency + 挑出不一致周
# -------------------------
def verify_consistency_two_files(
    path_long="derive data.csv",
    path_fan="fan_vote_estimates_new2_averagetomin.csv",
    save_inconsistent_csv=True
):
    # 读数据
    df_long = pd.read_csv(path_long)
    df_fan = pd.read_csv(path_fan)

    # key 列检查
    required_long = {"season","week","contestant","total_judge_score","is_eliminated"}
    missing_long = required_long - set(df_long.columns)
    if missing_long:
        raise ValueError(f"derive data.csv 缺少必要列: {missing_long}")

    required_fan = {"season","week","contestant"}
    missing_fan = required_fan - set(df_fan.columns)
    if missing_fan:
        raise ValueError(f"fan_vote 文件缺少必要列: {missing_fan}")

    # 决赛周标记：优先用 df_fan 里的 is_final_week；否则用“每季最大week”兜底
    has_final_col = "is_final_week" in df_fan.columns

    # 自动识别 fan vote 列
    fan_col = infer_fan_col(df_fan)
    print(f"[Info] 使用的 fan vote 列: {fan_col}")
    if has_final_col:
        print("[Info] 使用 df_fan 里的 is_final_week 作为决赛周标记")
    else:
        print("[Info] df_fan 没有 is_final_week，将用每季最大 week 作为决赛周")

    # merge：把 fan vote（+ is_final_week 可选）合并到原始数据
    key = ["season","week","contestant"]
    cols_to_merge = key + [fan_col] + (["is_final_week"] if has_final_col else [])
    dfm = df_long.merge(df_fan[cols_to_merge], on=key, how="left")

    # merge 缺失检查：缺 fan vote 会导致预测排名出问题
    miss = dfm[fan_col].isna().mean()
    if miss > 0:
        print(f"[Warning] merge 后有 {miss:.1%} 的行缺少 {fan_col}，这些周结果不可靠。")

    # 兜底 final week：每季最大 week
    final_week_by_season = dfm.groupby("season")["week"].max().to_dict()

    # 按周验证
    rows = []
    for (season, week), g in dfm.groupby(["season","week"], sort=True):
        season = int(season); week = int(week)
        rule = get_rule(season)

        # 真实淘汰集合 & k
        actual_elims = g.loc[g["is_eliminated"].astype(bool), "contestant"].astype(str).tolist()
        actual_set = set(actual_elims)
        k = len(actual_elims)

        # 决赛周？
        if has_final_col:
            # 这一周所有行应该一样；取第一行即可
            final_flag = bool(g["is_final_week"].iloc[0])
        else:
            final_flag = (week == int(final_week_by_season[season]))

        # 预测排名（好->差）
        # 如果 fan vote 有缺失，先跳过（否则会报错或产生NaN排名）
        if g[fan_col].isna().any():
            consistent = False
            criterion = "missing_fan_vote"
            pred_order = None
            pred_elims = None
            actual_order = None
        else:
            pred_order = compute_pred_order(g, fan_col, rule)

            # 一致性判定（完全按你定义）
            if k == 0:
                if final_flag:
                    actual_order = actual_order_from_placement(g)
                    consistent = (actual_order is not None) and (pred_order == actual_order)
                    criterion = "final_full_ranking_match"
                else:
                    actual_order = None
                    consistent = True
                    criterion = "no_elimination_auto_consistent"
                pred_elims = []
            elif k == 1:
                actual_order = None
                pred_last = pred_order[-1]
                consistent = (pred_last in actual_set)
                criterion = "single_elim_last_place_match"
                pred_elims = [pred_last]
            else:
                actual_order = None
                pred_bottom_k = set(pred_order[-k:])
                consistent = (pred_bottom_k == actual_set)
                criterion = "multi_elim_bottomk_set_match"
                pred_elims = sorted(list(pred_bottom_k))

        rows.append({
            "season": season,
            "week": week,
            "rule": rule,
            "is_final_week": bool(final_flag),
            "k_actual_elims": k,
            "actual_elims": sorted(list(actual_set)),
            "pred_elims": pred_elims,
            "consistent": bool(consistent),
            "criterion": criterion,
            # 决赛周才输出排序对比，便于定位 mismatch
            "pred_order": pred_order if (pred_order is not None and final_flag and k == 0) else None,
            "actual_order": actual_order if (final_flag and k == 0) else None,
        })

    week_summary = pd.DataFrame(rows).sort_values(["season","week"]).reset_index(drop=True)
    inconsistent_weeks = week_summary[~week_summary["consistent"]].copy()
    overall = float(week_summary["consistent"].mean()) if len(week_summary) else float("nan")

    print(f"\n[Result] Overall weekly consistency = {overall:.4f}")
    print(f"[Result] #Inconsistent weeks = {len(inconsistent_weeks)} / {len(week_summary)}")

    if save_inconsistent_csv:
        inconsistent_weeks.to_csv("inconsistent_weeks.csv", index=False)
        week_summary.to_csv("week_consistency_summary.csv", index=False)
        print("[Saved] inconsistent_weeks.csv")
        print("[Saved] week_consistency_summary.csv")

    # ✅ 关键 sanity check：非决赛周 k=0 不应出现 inconsistent（除非缺fan vote）
    bad = week_summary.query(
        "k_actual_elims == 0 and is_final_week == False and consistent == False and criterion != 'missing_fan_vote'"
    )
    if len(bad) > 0:
        print("\n[Warning] 发现非决赛周 k=0 仍 inconsistent（且不是缺 fan vote）。这通常表示 is_final_week 标记/数据周次有问题：")
        print(bad[["season","week","criterion"]].head(20).to_string(index=False))

    return week_summary, inconsistent_weeks, overall


# -------------------------
# 4) 直接运行
# -------------------------
if __name__ == "__main__":
    week_summary, inconsistent_weeks, overall = verify_consistency_two_files(
        path_long="derive data.csv",
        path_fan="fan_vote_estimates_new2_averagetomin.csv",
        save_inconsistent_csv=True
    )
