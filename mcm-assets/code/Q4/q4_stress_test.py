import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
plt.style.use('seaborn-whitegrid')
# 确保字体设置
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei'] 


# 1. 核心算法定义 


def calculate_ranks(df, score_col, ascending=False):
    """辅助函数：计算排名（支持并列，数值越小排名越高）"""
    return df[score_col].rank(ascending=ascending, method='min')

def scheme_A_z_score(df_week):
    """
    方案 A: 标准分融合制 (Z-Score Fusion)
    逻辑：S = 0.5 * Z_judge + 0.5 * Z_fan
    特点：强制拉平评委和粉丝的方差，消除粉丝刷票的统治力。
    """
    df = df_week.copy()
    
    # 计算 Z-Score (标准化)
    cols = ['total_judge_score', 'est_fan_vote_share']
    for col in cols:
        mean = df[col].mean()
        std = df[col].std()
        if pd.isna(std) or std == 0: std = 1 # 防止除以0或NaN
        df[f'z_{col}'] = (df[col] - mean) / std
        
    # 综合得分 (50/50权重)
    df['score_scheme_A'] = 0.5 * df['z_total_judge_score'] + 0.5 * df['z_est_fan_vote_share']
    # 计算新排名 (分数越高排名越靠前 -> ascending=False)
    df['rank_scheme_A'] = calculate_ranks(df, 'score_scheme_A', ascending=False)
    
    return df

def scheme_B_dance_off(df_week):
    """
    方案 B: 末位对决制 (Bottom-Two Dance-Off)
    逻辑：计算综合排名 -> 找出倒数两名 -> 评委分高者幸存
    特点：保护技术好的选手不被粉丝票“冤死”。
    """
    df = df_week.copy()
    
    # 1. 先按传统排名（模拟现有规则：排名和 Rank Sum）
    
    df['rank_judge'] = calculate_ranks(df, 'total_judge_score', ascending=False)
    df['rank_fan'] = calculate_ranks(df, 'est_fan_vote_share', ascending=False)
    df['score_combined'] = df['rank_judge'] + df['rank_fan'] # 值越小越好
    
    # 初始排名 (数值越小越好)
    df['temp_rank'] = df['score_combined'].rank(ascending=True, method='min')
    
    # 2. 识别 Bottom 2 (倒数两名)
    # 获取唯一的排名值，找出最大的两个（即倒数第一和倒数第二）
    unique_ranks = sorted(df['temp_rank'].unique())
    if len(unique_ranks) >= 2:
        cutoff = unique_ranks[-2] # 倒数第二的排名值
        bottom_2_mask = df['temp_rank'] >= cutoff
    else:
        bottom_2_mask = df['temp_rank'] == unique_ranks[-1] # 只有一组排名

    # 3. 模拟 Dance-Off 判决
    # 规则：在 Bottom 2 中，评委分高的胜出
    bottom_2_df = df[bottom_2_mask].copy()
    
    # 默认状态
    df['dance_off_result'] = 'Safe'
    
    if len(bottom_2_df) > 0:
        # 找出评委分较高的那个 (Winner) 和 较低的 (Loser)
        # idxmax 返回索引
        try:
            winner_idx = bottom_2_df['total_judge_score'].idxmax()
            loser_idx = bottom_2_df['total_judge_score'].idxmin()
            
            # 如果是同一个人（例如只有1个人或者分数相同取了第一个），需要处理
            if len(bottom_2_df) > 1 and winner_idx != loser_idx:
                df.loc[bottom_2_mask, 'dance_off_result'] = 'Eliminated' # 先全标记淘汰
                df.loc[winner_idx, 'dance_off_result'] = 'Saved by Dance-Off' # 赢家复活
            elif len(bottom_2_df) > 1:
                 # 平分情况，简单模拟：分数最低的淘汰
                 df.loc[bottom_2_mask, 'dance_off_result'] = 'In Danger'
        except:
            pass

    return df

def scheme_C_dynamic_weight(df_week, week_num):
    """
    方案 C: 动态权重制 (Dynamic Weighting)
    逻辑：后期评委权重更大。
    Week 1-6: 50/50
    Week 7-9: 60/40
    Week 10+: 70/30 (评委70%)
    """
    df = df_week.copy()
    
    # 确定权重
    if week_num <= 6:
        w_judge = 0.5
    elif week_num <= 9:
        w_judge = 0.6
    else:
        w_judge = 0.7
        
    # 计算加权排名分 (Rank Points)
    # 假设 N 个人，第 1 名得 N 分，第 N 名得 1 分
    df['points_judge'] = df['total_judge_score'].rank(ascending=True, method='min') 
    df['points_fan'] = df['est_fan_vote_share'].rank(ascending=True, method='min')
    
    # 综合得分
    df['score_scheme_C'] = w_judge * df['points_judge'] + (1 - w_judge) * df['points_fan']
    # 排名 (分数越高越好)
    df['rank_scheme_C'] = calculate_ranks(df, 'score_scheme_C', ascending=False)
    
    return df


# 2. 数据加载与压力测试


def run_stress_test(raw_file, est_file):
    print("--- 开始关键场景压力测试 ---")
    
    # 1. 加载数据
    try:
        # 尝试加载粉丝估算数据
        df_est = pd.read_csv(est_file)
        df_est.columns = [c.strip().lower() for c in df_est.columns]
        
        # 检查是否包含评委分
        if 'total_judge_score' not in df_est.columns:
            print("提示：估算表中缺少评委分，正在从 '预处理后数据.csv' 合并...")
            try:
                df_long = pd.read_csv('预处理后数据.csv')
                df_long.columns = [c.strip().lower() for c in df_long.columns]
                # 合并
                df_data = pd.merge(df_est, df_long[['season','week','contestant','total_judge_score']], 
                                   on=['season','week','contestant'], how='left')
            except FileNotFoundError:
                print("错误：找不到 '预处理后数据.csv'，无法获取评委分。")
                return None
        else:
            df_data = df_est.copy()
            
        # 填充缺失的评委分
        df_data['total_judge_score'] = df_data['total_judge_score'].fillna(0)
            
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None

    # 2. 定义关键案例 
    cases = [
        # Case 1: Bobby Bones (S27 W8) - 评委分垫底但晋级
        # 目标：测试 Scheme A 是否能将他拉入淘汰区
        {'season': 27, 'week': 8, 'name': 'Bobby Bones', 'desc': 'Case 1: The "Bobby Bones" Anomaly'},
        
        # Case 2: Juan Pablo (S27 W8) - 满分/高分被淘汰（或处于危险边缘）
        # 目标：测试 Scheme B 是否能保护他
        {'season': 27, 'week': 8, 'name': 'Juan Pablo Di Pace', 'desc': 'Case 2: The "Perfect Score" Shock'},
        
        # Case 3: Sean Spicer (S28 W9) - 政治人物刷票
        # 目标：测试 Scheme C 是否能通过高评委权重压制他
        {'season': 28, 'week': 9, 'name': 'Sean Spicer', 'desc': 'Case 3: The "Political Vote" Effect'}
    ]
    
    results = []
    
    print(f"正在处理 {len(cases)} 个案例...")
    
    for case in cases:
        s, w, target_person = case['season'], case['week'], case['name']
        
        # 提取当周数据
        df_week = df_data[(df_data['season'] == s) & (df_data['week'] == w)].copy()
        
        if df_week.empty:
            print(f"警告：未找到 S{s} W{w} 的数据，跳过此案例。")
            continue
            
        # 检查该选手是否在当周数据中
        if target_person not in df_week['contestant'].values:
            print(f"警告：选手 {target_person} 不在 S{s} W{w} 数据中。")
            # 尝试模糊匹配名字
            possible_names = [n for n in df_week['contestant'].unique() if target_person.split()[0] in n]
            if possible_names:
                print(f" -> 自动匹配为: {possible_names[0]}")
                target_person = possible_names[0]
            else:
                continue

        # --- 计算各种排名的基准 ---
        
        # 1. 原始排名 (Baseline)
        # 模拟“排名和”规则：(Judge Rank + Fan Rank) 越小越好
        df_week['rank_j'] = calculate_ranks(df_week, 'total_judge_score', ascending=False)
        df_week['rank_f'] = calculate_ranks(df_week, 'est_fan_vote_share', ascending=False)
        df_week['score_base'] = df_week['rank_j'] + df_week['rank_f']
        df_week['rank_base'] = calculate_ranks(df_week, 'score_base', ascending=True)

        # 2. Scheme A: Z-Score
        df_A = scheme_A_z_score(df_week)
        rank_A = df_A.loc[df_A['contestant'] == target_person, 'rank_scheme_A'].values[0]
        
        # 3. Scheme B: Dance-Off
        df_B = scheme_B_dance_off(df_week)
        status_B = df_B.loc[df_B['contestant'] == target_person, 'dance_off_result'].values[0]
        
        # 4. Scheme C: Dynamic
        df_C = scheme_C_dynamic_weight(df_week, w)
        rank_C = df_C.loc[df_C['contestant'] == target_person, 'rank_scheme_C'].values[0]
        
        # 获取原始排名
        rank_base = df_week.loc[df_week['contestant'] == target_person, 'rank_base'].values[0]
        
        # 获取评委分和粉丝份额（用于展示）
        j_score = df_week.loc[df_week['contestant'] == target_person, 'total_judge_score'].values[0]
        f_share = df_week.loc[df_week['contestant'] == target_person, 'est_fan_vote_share'].values[0]

        results.append({
            'Case Description': case['desc'],
            'Contestant': target_person,
            'Season/Week': f"S{s} W{w}",
            'Judge Score': j_score,
            'Fan Share': f"{f_share:.1%}",
            'Original Rank': rank_base,
            'Scheme A (Z-Score) Rank': rank_A,
            'Scheme C (Dynamic) Rank': rank_C,
            'Scheme B (Dance-Off) Result': status_B
        })
        
    return pd.DataFrame(results)


# 3. 可视化绘图


def plot_stress_test(df_res):
    if df_res is None or df_res.empty: return

    # 准备绘图数据 (只对比 Rank 变化的方案)
    # 我们把 Rank 数据转换成长表格式
    plot_data = df_res.melt(
        id_vars=['Case Description', 'Contestant'], 
        value_vars=['Original Rank', 'Scheme A (Z-Score) Rank', 'Scheme C (Dynamic) Rank'],
        var_name='System', value_name='Rank'
    )
    
    # 简化图例名称
    plot_data['System'] = plot_data['System'].str.replace(' Rank', '')
    
    plt.figure(figsize=(12, 6))
    
    # 绘制分组条形图
    # palette: 使用比较专业的颜色组合 (Grey, Red, Blue)
    colors = {'Original': '#95a5a6', 'Scheme A (Z-Score)': '#e74c3c', 'Scheme C (Dynamic)': '#3498db'}
    
    ax = sns.barplot(
        data=plot_data, 
        x='Case Description', 
        y='Rank', 
        hue='System', 
        palette=colors
    )
    
    # 在柱子上标数值
    for container in ax.containers:
        ax.bar_label(container, fmt='%.0f', padding=3)
        
    # 反转Y轴 (排名1在上面)
    plt.gca().invert_yaxis()
    
    plt.title('Stress Test: Performance of New Scoring Systems on Controversial Cases', fontsize=14, weight='bold')
    plt.ylabel('Rank (Lower is Better, 1 = Top)', fontsize=12)
    plt.xlabel('')
    plt.legend(title='Scoring Logic', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig('problem4_stress_test.png') # 保存图片
    plt.show()
    


# 执行
raw_data_file = '2026_MCM_Problem_C_Data.csv'
estimates_file = 'fan_vote_estimates_final.csv'

df_results = run_stress_test(raw_data_file, estimates_file)

if df_results is not None:
    print("\n--- 关键案例评估结果表 ---")
    # 调整列顺序以便查看
    cols = ['Case Description', 'Contestant', 'Judge Score', 'Fan Share', 
            'Original Rank', 'Scheme A (Z-Score) Rank', 'Scheme C (Dynamic) Rank', 'Scheme B (Dance-Off) Result']
    print(df_results[cols].to_string(index=False))
    
    # 保存CSV供论文使用
    df_results.to_csv('problem4_results_final.csv', index=False)
    
    # 绘图
    plot_stress_test(df_results)



