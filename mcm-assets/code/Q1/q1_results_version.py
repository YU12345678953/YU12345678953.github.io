import os
import sys
import warnings

warnings.filterwarnings("ignore")

sys.stderr = open(os.devnull, 'w')
import sys
!{sys.executable} -m pip install seaborn -i https://pypi.tuna.tsinghua.edu.cn/simple
!{sys.executable} -m pip install scipy -i https://pypi.tuna.tsinghua.edu.cn/simple
!{sys.executable} -m pip install statsmodels -i https://pypi.tuna.tsinghua.edu.cn/simple
!{sys.executable} -m pip install tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import re

def preprocess_dwts_data(file_path):
    """
    读取并预处理DWTS数据，将其转换为适合建模的长格式 (Long Format)。
    
    参数:
        file_path: csv文件路径
        
    返回:
        df_long: 处理后的长格式DataFrame，包含每一周每一位选手的得分和状态
        df_contestants: 选手的基础信息表 (用于后续Q3特征分析)
    """
    
    # 1. 读取数据
    # 注意：原始数据中可能有 'N/A' 字符串，pandas读取时需注意处理
    df_raw = pd.read_csv(file_path)
    
    # 清理列名：去除可能的空格，统一小写
    df_raw.columns = [c.strip().lower() for c in df_raw.columns]
    
    # 2. 解析淘汰周数 (Parsing Elimination Week)
    # 我们需要知道每位选手是在第几周被淘汰的，或者是进入了决赛
    def parse_elimination_week(result_str, total_weeks_estimate=15):
        if pd.isna(result_str):
            return total_weeks_estimate # 如果没有结果，假设坚持到了最后（或数据缺失）
        
        result_str = str(result_str).lower()
        
        # 提取 "Eliminated Week X" 中的数字
        match = re.search(r'eliminated week (\d+)', result_str)
        if match:
            return int(match.group(1))
        
        # 处理决赛选手 (1st, 2nd, 3rd Place)
        # 如果是 Place, Winner, Runner-up，说明他们参加了所有周次
        # 我们给一个很大的数字，表示他们直到该季最后一周都在
        if 'place' in result_str or 'winner' in result_str or 'runner' in result_str:
            return 99 # 99 代表“存活至决赛”
            
        return 99 # 默认其他情况也存活

    # 应用解析函数
    df_raw['eliminated_week_num'] = df_raw['results'].apply(parse_elimination_week)
    
    # 3. 构建长格式数据 (Wide to Long Transformation)
    long_data = []
    
    # 获取最大周数 (根据列名推断，比如 week10, week11...)
    week_columns = [c for c in df_raw.columns if 'week' in c and 'judge' in c]
    # 提取所有出现的周数
    weeks = sorted(list(set([int(re.search(r'week(\d+)', c).group(1)) for c in week_columns if re.search(r'week(\d+)', c)])))
    
    print(f"检测到的最大周数范围: {weeks}")

    for idx, row in df_raw.iterrows():
        season = row['season']
        contestant = row['celebrity_name']
        elim_week = row['eliminated_week_num']
        
        for w in weeks:
            # 构建该周评委分数的列名列表
            judge_cols = [f'week{w}_judge{j}_score' for j in range(1, 5)] # 假设最多4个评委
            
            week_scores = []
            valid_judges_count = 0
            
            # 提取该周分数
            for col in judge_cols:
                if col in df_raw.columns:
                    val = row[col]
                    # 处理 N/A 和 空值
                    if pd.isna(val) or str(val).strip().upper() == 'N/A':
                        continue
                    try:
                        score = float(val)
                        # 数据说明：0分代表该选手已被淘汰，或者本周未参赛
                        if score > 0:
                            week_scores.append(score)
                    except ValueError:
                        continue
            
            # 只有当该周有有效分数 (>0) 时，才记录该条数据
            # 这一步会自动过滤掉被淘汰后的周次（因为得分为0）
            if len(week_scores) > 0:
                total_score = sum(week_scores)
                
                # 判断该选手在本周结束后是否被淘汰
                # 如果 row['eliminated_week_num'] == w，说明他在本周节目结束时走了
                is_eliminated = (elim_week == w)
                
                long_data.append({
                    'season': season,
                    'week': w,
                    'contestant': contestant,
                    'judges_scores_list': week_scores, # 保留原始列表备查
                    'total_judge_score': total_score,  # 评委总分
                    'num_judges': len(week_scores),    # 评委数量(有的周3个，有的4个)
                    'is_eliminated': is_eliminated,     # 本周由于结果被淘汰
                    'eliminated_week_global': elim_week, # 全局记录该人何时淘汰
                    'final_placement': row['placement']  # 最终名次
                })

    df_long = pd.DataFrame(long_data)
    
    # 4. 提取基础信息表 (用于Q3)
    # 去重保留每个选手的静态特征
    df_contestants = df_raw[['celebrity_name', 'season', 'celebrity_industry', 
                             'celebrity_homestate', 'celebrity_homecountry/region', 
                             'celebrity_age_during_season', 'ballroom_partner',
                             'placement', 'results']].drop_duplicates()

    return df_long, df_contestants

# --- 运行处理 ---
file_path = '2026_MCM_Problem_C_Data.csv' 


try:
    df_long, df_info = preprocess_dwts_data(file_path)
    
    # --- 5. 结果检查与初步分析 ---
    print("-" * 30)
    print("数据预处理完成！")
    print(f"长表数据形状: {df_long.shape}")
    print(f"包含的赛季数量: {df_long['season'].nunique()}")
    print("-" * 30)
    
    # 检查一个具体的例子：S1 被淘汰的 Rachel Hunter (Week 4 淘汰)
    print("样例检查：Season 1 - Rachel Hunter (应在 Week 4 被标记为淘汰)")
    sample = df_long[(df_long['season'] == 1) & (df_long['contestant'].str.contains("Rachel Hunter"))]
    print(sample[['season', 'week', 'total_judge_score', 'is_eliminated']])
    
    print("-" * 30)
    # 检查一个具体的例子：S1 冠军 Kelly Monaco (应一直存在，从未被标记淘汰)
    print("样例检查：Season 1 - Kelly Monaco (冠军)")
    sample_winner = df_long[(df_long['season'] == 1) & (df_long['contestant'].str.contains("Kelly Monaco"))]
    print(sample_winner[['season', 'week', 'total_judge_score', 'is_eliminated']].tail())

except FileNotFoundError:
    print(f"错误：找不到文件 {file_path}，请确认文件名和路径。")
except Exception as e:
    print(f"发生错误：{e}")

# 保存结果供后续步骤使用
df_long.to_csv('预处理后数据.csv', index=False)

import numpy as np
import pandas as pd
from tqdm import tqdm
df_long = pd.read_csv("预处理后数据2.csv")

import numpy as np
import pandas as pd
from tqdm import tqdm  # 用于显示进度条

class FanVoteEstimator:
    def __init__(self, n_samples=50000):
        """
        初始化估算器
        :param n_samples: 每次模拟生成的随机样本数量 (建议 50000+)
        """
        self.n_samples = n_samples
    
    def get_season_rule(self, season):
        """
        根据赛季返回对应的规则类型
        """
        if season <= 2:
            return 'rank'
        elif season <= 27:
            return 'percent'
        else:
            return 'rank_with_save' # S28+ 排名制 + 评委拯救

    def calculate_ranks(self, scores, ascending=False):
        """
        计算排名。
        注意：DWTS中，分数越高排名越靠前(1st)。
        rankdata默认小的数排前，所以通常对负分数排名，或者反转。
        这里我们输出：分数最高的 rank=1, 分数最低的 rank=N
        """
        from scipy.stats import rankdata
        # method='min' 表示并列时取最小排名(如两个并列第1，则都为1，下一名是3)
        # 或者 'average'。DWTS通常是累加排名，如果有并列，通常取平均或占位。
        # 为了简化，我们使用 'average' 以平滑模拟
        return rankdata(-np.array(scores), method='average')

    def simulate_week(self, df_week):
        """
        对单周数据进行蒙特卡洛模拟
        """
        contestants = df_week['contestant'].values
        judge_scores = df_week['total_judge_score'].values
        is_eliminated_actual = df_week['is_eliminated'].values
        
        n_contestants = len(contestants)
        season = df_week['season'].iloc[0]
        rule = self.get_season_rule(season)
        
        # 1. 生成随机粉丝投票样本 (Dirichlet分布)
        # 每一行是一个样本(和为1)，列对应各个选手
        # alpha=1 表示均匀分布(对所有选手无先验偏好)
        fan_vote_samples = np.random.dirichlet(np.ones(n_contestants), self.n_samples)
        
        valid_samples_mask = np.zeros(self.n_samples, dtype=bool)
        
        # 2. 根据规则计算综合得分
        if rule == 'percent':
            # --- 百分比制 ---
            # 评委分占比
            total_judge_score = np.sum(judge_scores)
            if total_judge_score == 0: total_judge_score = 1 # 防止除0
            judge_percents = judge_scores / total_judge_score
            
            # 综合占比 = 评委% + 粉丝%
            # 广播加法: (N,) + (Samples, N)
            total_percents = judge_percents + fan_vote_samples
            
            # 找出每个样本中得分最低的索引 (axis=1)
            # 在百分比制中，最低分被淘汰
            simulated_elim_indices = np.argmin(total_percents, axis=1)
            
            # 3. 验证一致性
            # 找出实际被淘汰者的索引
            actual_elim_indices = np.where(is_eliminated_actual)[0]
            
            if len(actual_elim_indices) > 0:
                # 只要模拟出的淘汰者 在 实际淘汰者列表里，就算成功
                # (处理双淘汰情况：只要抓到一个对的就行)
                for idx in actual_elim_indices:
                    valid_samples_mask |= (simulated_elim_indices == idx)
            else:
                # 本周没人淘汰 (非淘汰周)，这种情况下无法推断粉丝票，只能假设所有分布都可能
                # 为了不引入噪声，可以选择跳过或保留全部。这里选择保留全部。
                valid_samples_mask[:] = True

        elif rule == 'rank' or rule == 'rank_with_save':
            # --- 排名制 ---
            # 计算评委排名 (分数越高排名越小/好: 1, 2, 3...)
            judge_ranks = self.calculate_ranks(judge_scores) # Rank 1 is Best
            
            # 计算粉丝排名
            # 样本中投票份额越高，排名越小/好
            # argsort的argsort技巧可以得到排名
            # 注意：fan_vote_samples 越大越好。
         
            # -fan_votes 使得最大的排最前
            fan_ranks = np.argsort(np.argsort(-fan_vote_samples, axis=1), axis=1) + 1
            
            # 综合排名 = 评委排名 + 粉丝排名
            # 注意：在DWTS排名制中，Rank Sum 越大 越危险 (1+1=2最好, N+N最差)
            total_rank_sums = judge_ranks + fan_ranks
            
            actual_elim_indices = np.where(is_eliminated_actual)[0]
            
            if len(actual_elim_indices) == 0:
                 valid_samples_mask[:] = True
            else:
                if rule == 'rank':
                    # 传统排名制：总Rank和 最大者 淘汰
                    # 这里的 argmax 找出 Rank Sum 最大的
                    simulated_elim_indices = np.argmax(total_rank_sums, axis=1)
                    
                    for idx in actual_elim_indices:
                        valid_samples_mask |= (simulated_elim_indices == idx)
                        
                else: # rule == 'rank_with_save' (S28+)
                    # 评委拯救机制：
                    # 找出 Bottom 2 (Rank Sum 最大的两个)
                    # argpartition 可以找出最大的两个
                    # 如果 实际淘汰者 在 模拟的 Bottom 2 中，则认为该样本可行
                    
                    # 对每一行找到最大的两个值的索引
                    
                    bottom_2_indices = np.argpartition(total_rank_sums, -2, axis=1)[:, -2:]
                    
                    # 检查实际淘汰者是否在 bottom_2 中
                    for idx in actual_elim_indices:
                        # 检查 idx 是否存在于 bottom_2_indices 的每一行中
                        # 使用 broadcasting
                        is_in_bottom2 = np.any(bottom_2_indices == idx, axis=1)
                        valid_samples_mask |= is_in_bottom2

        # 4. 提取有效样本并聚合结果
        valid_fan_votes = fan_vote_samples[valid_samples_mask]
        
        results = []
        if len(valid_fan_votes) > 0:
            # 计算均值和标准差作为估计值和确定性
            mean_votes = np.mean(valid_fan_votes, axis=0)
            std_votes = np.std(valid_fan_votes, axis=0)
            # 计算置信区间 (例如 5% - 95%)
            lower_bound = np.percentile(valid_fan_votes, 5, axis=0)
            upper_bound = np.percentile(valid_fan_votes, 95, axis=0)
            
            success_rate = len(valid_fan_votes) / self.n_samples
        else:
            # 如果没找到可行解 (说明历史结果在当前规则下概率极低，或数据异常)
            # 使用均匀分布作为兜底，但标记 success_rate = 0
            mean_votes = np.ones(n_contestants) / n_contestants
            std_votes = np.zeros(n_contestants) # 不确定性最大，这里置0或标记为NaN
            lower_bound = mean_votes
            upper_bound = mean_votes
            success_rate = 0.0
            
        for i, contestant_name in enumerate(contestants):
            results.append({
                'season': season,
                'week': df_week['week'].iloc[0],
                'contestant': contestant_name,
                'est_fan_vote_share': mean_votes[i],
                'certainty_std': std_votes[i],
                'ci_lower': lower_bound[i],
                'ci_upper': upper_bound[i],
                'sim_success_rate': success_rate,
                'actual_eliminated': is_eliminated_actual[i]
            })
            
        return results

    def fit(self, df_long):
        """
        对所有赛季的所有周进行迭代求解
        """
        all_results = []
        
        # 按赛季和周分组
        # 只需要处理发生过淘汰的周，或者决赛前的周
        # 但为了完整性，我们跑所有周
        groups = df_long.groupby(['season', 'week'])
        
        print(f"开始模拟... 总共 {len(groups)} 个比赛周次")
        
        for (season, week), group in tqdm(groups):
            # 只有当该周有2人以上才模拟
            if len(group) > 1:
                week_results = self.simulate_week(group)
                all_results.extend(week_results)
                
        return pd.DataFrame(all_results)

# --- 运行模拟 ---
# 实例化求解器 (这里设为 10000，也可以 50000-100000)
estimator = FanVoteEstimator(n_samples=10000)

# 确保传入的是步骤一生成的 df_long
df_estimates = estimator.fit(df_long)

# --- 结果展示与检查 ---
print("\n模拟完成！结果样例：")
# 查看 S1 Week 4 的结果 (Rachel Hunter 被淘汰那周)
subset = df_estimates[(df_estimates['season']==1) & (df_estimates['week']==4)].sort_values('est_fan_vote_share', ascending=False)
print(subset[['contestant', 'est_fan_vote_share', 'certainty_std', 'actual_eliminated', 'sim_success_rate']])

# 保存结果供后续步骤使用
df_estimates.to_csv('fan_vote_estimates111.csv', index=False)


# 将份额转换为绝对票数 (Post-processing)

def convert_share_to_votes(df_estimates, base_total_votes=10000000):
    """
    将估算的份额转换为具体的票数。
    
    策略：
    为了使结果更符合题目附录的格式，我们需要引入一个"假设的总票数"。
    根据DWTS的收视率历史，早期赛季极火爆，后期略有下降。
    为了模型简洁，我们可以设定一个随赛季衰减的函数，或者设定一个固定的基准值。
    这里为了稳健，我们设定：
    - S1-S10: 1500万票 (15,000,000)
    - S11-S20: 1000万票 (10,000,000)
    - S21-S34: 600万票 (6,000,000)
    (这些数值是基于一般美综收视率趋势的合理假设)
    """
    
    def get_total_votes(season):
        if season <= 10:
            return 15000000
        elif season <= 20:
            return 10000000
        else:
            return 6000000
    
    df = df_estimates.copy()
    
    # 应用转换
    # Estimated Votes = Share * Total Season Votes
    df['assumed_total_votes'] = df['season'].apply(get_total_votes)
    df['est_fan_votes_count'] = (df['est_fan_vote_share'] * df['assumed_total_votes']).astype(int)
    
    # 同样转换置信区间，这样在图表中可以用票数而不是百分比
    df['ci_lower_votes'] = (df['ci_lower'] * df['assumed_total_votes']).astype(int)
    df['ci_upper_votes'] = (df['ci_upper'] * df['assumed_total_votes']).astype(int)
    
    return df

# 执行转换
df_final = convert_share_to_votes(df_estimates)

# 查看转换后的结果 (S1 Week 1)
print("转换后的票数示例 (S1 Week 1):")
print(df_final[['season', 'week', 'contestant', 'est_fan_vote_share', 'est_fan_votes_count']].head())

# 保存最终版数据
df_final.to_csv('fan_vote_estimates_final.csv', index=False)
print("\n最终结果已保存为 'fan_vote_estimates_final.csv'")

import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号

class ResultAnalyzer:
    def __init__(self, df_estimates):
        self.df = df_estimates
        
    def analyze_consistency(self):
        """
        子问题 1.2: 一致性分析
        计算有多少个周次，模型成功找到了符合历史结果的解。
        """
        # 统计每一周是否至少有一个可行解 (sim_success_rate > 0)
        # 做个统计
        
        # 统计总模拟周数
        total_weeks_simulated = len(self.df)
        
        # 统计成功复现的周数 (success_rate > 0)
    
        # 我们认为 rate > 0 才是有效复现
        successful_rows = self.df[self.df['sim_success_rate'] > 0]
        
        # 按 (season, week) 去重统计
        unique_weeks = self.df[['season', 'week']].drop_duplicates()
        unique_success_weeks = successful_rows[['season', 'week']].drop_duplicates()
        
        accuracy = len(unique_success_weeks) / len(unique_weeks)
        
        print(f"--- 一致性分析报告 ---")
        print(f"总模拟比赛周次: {len(unique_weeks)}")
        print(f"成功复现历史结果的周次: {len(unique_success_weeks)}")
        print(f"模型历史一致性 (Accuracy): {accuracy:.2%}")
        
        if accuracy < 1.0:
            print("注意：存在部分周次无法复现历史结果（可能是数据录入错误或发生退赛等特殊情况）。")
            # 找出失败的周次供检查
            failed_weeks = pd.concat([unique_weeks, unique_success_weeks]).drop_duplicates(keep=False)
            if len(failed_weeks) > 0:
                print("未找到解的周次示例 (Season, Week):")
                print(failed_weeks.head(5).values)

    def plot_fan_vote_trajectory(self, season_num, highlight_contestant=None):
        """
        子问题 1.1 & 1.3: 粉丝投票趋势与确定性可视化
        绘制某赛季所有选手的粉丝得票率随时间的变化
        """
        df_season = self.df[self.df['season'] == season_num].copy()
        
        if df_season.empty:
            print(f"Season {season_num} 无数据。")
            return
        
        plt.figure(figsize=(12, 6))
        

        
        # 获取该季前 n 名选手 (按最后一周的粉丝票排名) 
        last_week = df_season['week'].max()
        top_contestants = df_season[df_season['week'] == last_week].sort_values('est_fan_vote_share', ascending=False)['contestant'].head(5).values
        
        # 过滤数据
        plot_data = df_season[df_season['contestant'].isin(top_contestants)]
        
        # 绘制主趋势线
        sns.lineplot(data=plot_data, x='week', y='est_fan_vote_share', hue='contestant', marker='o', palette="tab10", linewidth=2.5)
        # palette可以选择其他调色板, 如"tab10" 'viridis', 'plasma', 'magma', 'cividis' 'mako', 'rocket', 'crest', 'muted' 等。
        
        # 添加不确定性阴影 (CI Lower to CI Upper)
        # 手动添加 fill_between
        colors = sns.color_palette("tab10", n_colors=len(top_contestants))
         # palette可以选择其他调色板, 如 "tab10" 'viridis', 'plasma', 'magma', 'cividis' 'mako', 'rocket', 'crest', 'muted' 等。
        for idx, contestant in enumerate(top_contestants):
            c_data = plot_data[plot_data['contestant'] == contestant]
            plt.fill_between(c_data['week'], c_data['ci_lower'], c_data['ci_upper'], alpha=0.15, color=colors[idx])

        plt.title(f"Season {season_num}: 粉丝投票占比估算与不确定性范围", fontsize=15)
        plt.xlabel("比赛周 (Week)", fontsize=12)
        plt.ylabel("估算粉丝得票份额 (Estimated Fan Vote Share)", fontsize=12)
        plt.legend(title="选手", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

    def plot_certainty_heatmap(self, season_num):
        """
        子问题 1.3: 确定性可视化 (热力图)
        展示某赛季 每周、每位选手的估算标准差 (Standard Deviation)
        颜色越深代表确定性越低 (Std 越大)
        """
        df_season = self.df[self.df['season'] == season_num].pivot(index='contestant', columns='week', values='certainty_std')
        
        if df_season.empty:
            return

        plt.figure(figsize=(10, 8))
        # 颜色映射：YlGnBu (黄色=低不确定性/高确定性, 蓝色=高不确定性)
        sns.heatmap(df_season, annot=True, fmt=".3f", cmap="YlOrRd", cbar_kws={'label': '不确定性 (标准差 Std)'})
        # 修改颜色：通过修改 cmap 参数为： 'viridis', 'plasma', 'Greens', 'Reds' 'coolwarm'等。
        plt.title(f"Season {season_num}: 粉丝投票估算的不确定性热力图\n(颜色越红表示越不确定)", fontsize=15)
        plt.ylabel("选手", fontsize=12)
        plt.xlabel("比赛周", fontsize=12)
        plt.tight_layout()
        plt.show()

# --- 运行分析 ---

# 1. 实例化分析器
analyzer = ResultAnalyzer(df_estimates)

# 2. 输出一致性报告 (对应子问题 1.2)
analyzer.analyze_consistency()

# 3. 可视化展示 (对应子问题 1.1 和 1.3)
# 可以修改 season_num 来查看不同赛季
# 建议查看 Season 1 (Rank制) 和 Season 27 (Percent制，Bobby Bones那一季)
print("\n正在生成 Season 1 的趋势图...")
analyzer.plot_fan_vote_trajectory(season_num=1)

print("\n正在生成 Season 1 的不确定性热力图...")
analyzer.plot_certainty_heatmap(season_num=1)

# “争议”最大的 Season 27 (Bobby Bones)
print("\n正在生成 Season 27 的趋势图 (Bobby Bones)...")
analyzer.plot_fan_vote_trajectory(season_num=27)

print("\n正在生成 Season 27 的不确定性热力图...")
analyzer.plot_certainty_heatmap(season_num=27)

