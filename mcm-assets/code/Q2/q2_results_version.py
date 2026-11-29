import pandas as pd
df_perf =pd.read_csv("derive 3.csv")
df_perf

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
estimates_file = 'fan_vote_estimates_final.csv' # 或者是 'fan_vote_estimates.csv'

# 2. 准备数据
df_merged = get_data_environment(raw_file, estimates_file)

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

# --- 2. 定义颜色 (可在此处修改!) ---
COLOR_RANK_BIAS = '#E64B35'  # 红色系 (代表 Rank 偏向)
COLOR_PCT_BIAS  = '#4DBBD5'  # 蓝色系 (代表 Percent 偏向)
COLOR_CONSISTENT = '#00A087' # 绿色系 (一致)
COLOR_FLIP       = '#3C5488' # 深蓝 (翻转)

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
axes[0].set_title('A. Sensitivity of Elimination to Rules', fontsize=12, pad=15, loc='left', weight='bold')

# 图 2: 偏向性分析 (Bar Chart)
# 只展示 "Rank Eliminates Higher Score" 和 "Percent Eliminates Higher Score"
count_rank_bias = bias_counts.get("Rank Eliminates Higher Score", 0)
count_pct_bias = bias_counts.get("Percent Eliminates Higher Score", 0)

bars = ['Rank System\nEliminates Merit', 'Percent System\nEliminates Merit']
counts = [count_rank_bias, count_pct_bias]
bar_colors = [COLOR_RANK_BIAS, COLOR_PCT_BIAS]

axes[1].bar(bars, counts, color=bar_colors, width=0.6, edgecolor='black', linewidth=0.5)

# 添加数值标签
for i, v in enumerate(counts):
    axes[1].text(i, v + 1, str(v), ha='center', fontweight='bold', fontsize=10)

axes[1].set_ylabel('Number of Occurrences', fontsize=10)
axes[1].set_title('B. Systemic Bias in Disputed Weeks', fontsize=12, pad=15, loc='left', weight='bold')
axes[1].grid(axis='y', linestyle='--', alpha=0.3)
axes[1].set_ylim(0, max(counts)*1.2) # 留出顶部空间

# 调整布局
plt.tight_layout()
plt.subplots_adjust(wspace=0.3)
plt.show()

print("\n可视化分析:")
print("图 A 展示了规则改变对结果的总体影响概率(Flip Rate)。")
print("图 B 揭示了当结果不同时，哪种规则更容易淘汰'评委分更高'的选手（即更加无视专业评分）。")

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

