import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
plt.style.use('seaborn-whitegrid')
plt.rcParams['font.family'] = 'Arial' 


# 1. 读取数据

raw_file = '2026_MCM_Problem_C_Data.csv'

try:
    df = pd.read_csv(raw_file)
    # 统一列名格式：去除空格并转小写
    df.columns = [c.strip().lower() for c in df.columns]
    print(">>> 数据加载成功！")
    print(f"数据形状: {df.shape}")
    print(">>> 列名列表:", df.columns.tolist())
except Exception as e:
    print(f"读取失败: {e}")
    exit()


# 2. 行业 (Celebrity Industry) 分布统计

if 'celebrity_industry' in df.columns:
    print("\n>>> [重要] 行业分布 (Top 20) ---")
    industry_counts = df['celebrity_industry'].value_counts()
    print(industry_counts.head(20))
    
    # 绘图代码
    plt.figure(figsize=(10, 6))
    top_15 = industry_counts.head(15)
    sns.barplot(
        x=top_15.values, 
        y=top_15.index, 
        hue=top_15.index,  # 将 y 赋值给 hue
        palette='viridis', 
        # palette可以选择其他调色板, 如 'viridis', 'plasma', 'magma', 'cividis' 'mako', 'rocket', 'crest', 'muted' 等。
        legend=False       # 隐藏图例
    )
    plt.title('Top 15 Celebrity Industries', fontsize=14, weight='bold')
    plt.xlabel('Count')
    plt.tight_layout()
    plt.show()
else:
    print("\n[警告] 未找到 'celebrity_industry' 列！请检查列名。")


# 3. 年龄 (Age) 分布统计

if 'celebrity_age_during_season' in df.columns:
    print("\n>>> 年龄统计描述 ---")
    print(df['celebrity_age_during_season'].describe())

    plt.figure(figsize=(8, 5))
    sns.histplot(df['celebrity_age_during_season'], bins=20, kde=True, color='#4DBBD5')
    plt.title('Distribution of Celebrity Age', fontsize=14, weight='bold')
    plt.xlabel('Age')
    plt.show()
else:
    print("\n[警告] 未找到 'celebrity_age_during_season' 列！")



# 4. 职业舞伴 (Pro Partner)

if 'ballroom_partner' in df.columns:
    print("\n>>> 职业舞伴出场次数 (Top 10) ---")
    print(df['ballroom_partner'].value_counts().head(10))

import pandas as pd
import numpy as np


# 问题三步骤 1: 特征工程与数据预处理


def prepare_modeling_data_v3(raw_path, preprocessed_path, estimates_path):
    print("--- 开始特征工程与数据清洗 (V3) ---")
    
    # 1. 读取三个数据源
    # raw_path: 原数据 (提取静态特征)
    # preprocessed_path: 预处理后数据 (提取评委分 total_judge_score)
    # estimates_path: 粉丝估算结果 (提取 est_fan_vote_share)
    
    try:
        df_raw = pd.read_csv(raw_path)
        df_long = pd.read_csv(preprocessed_path)
        df_est = pd.read_csv(estimates_path)
    except FileNotFoundError as e:
        print(f"错误：文件未找到 - {e}")
        return None

    # 规范化列名 (全部转小写，去空格)
    df_raw.columns = [c.strip().lower() for c in df_raw.columns]
    df_long.columns = [c.strip().lower() for c in df_long.columns]
    df_est.columns = [c.strip().lower() for c in df_est.columns]
    
    print(f"读取成功: Raw {df_raw.shape}, Long {df_long.shape}, Est {df_est.shape}")

    # 2. 提取静态特征 (从原数据)
    # 选取列: 赛季, 姓名, 年龄, 行业, 舞伴, 国籍
    
    feature_cols = [
        'season', 'celebrity_name', 'celebrity_age_during_season', 
        'celebrity_industry', 'ballroom_partner', 'celebrity_homecountry/region'
    ]
    
    # 提取并去重 (每个选手一行)
    df_static = df_raw[feature_cols].drop_duplicates(subset=['season', 'celebrity_name']).copy()
    
    # 重命名列以方便使用
    df_static = df_static.rename(columns={
        'celebrity_age_during_season': 'age',
        'celebrity_industry': 'industry_raw',
        'celebrity_homecountry/region': 'country',
        'ballroom_partner': 'pro_partner',
        'celebrity_name': 'contestant' # 统一键名
    })
    
    # 3. 特征清洗与构造
    
    # 3.1 行业归纳
    def map_industry_final(job):
        job = str(job).lower()
        if 'actor' in job or 'actress' in job: return 'Actor'
        if 'athlete' in job or 'nfl' in job or 'nba' in job or 'olympian' in job: return 'Athlete'
        if 'tv personality' in job or 'reality' in job: return 'TV Personality'
        if 'singer' in job or 'rapper' in job or 'musician' in job: return 'Musician'
        return 'Other' 
        
    df_static['industry_group'] = df_static['industry_raw'].apply(map_industry_final)
    
    # 3.2 国籍特征 (1=International)
    df_static['is_international'] = df_static['country'].apply(
        lambda x: 0 if str(x).strip() == 'United States' else 1
    )
    
    # 3.3 年龄填充
    mean_age = df_static['age'].mean()
    df_static['age'] = df_static['age'].fillna(mean_age)
    
    # 4. 数据合并 (Merge Strategy)
    
    # 4.1 先合并 动态数据 (Long + Est)
    # 键: season, week, contestant
    
    
    df_dynamic = pd.merge(
        df_long[['season', 'week', 'contestant', 'total_judge_score']], # 只取需要的
        df_est[['season', 'week', 'contestant', 'est_fan_vote_share']], 
        on=['season', 'week', 'contestant'],
        how='inner'
    )
    
    # 4.2 再合并 静态特征
    # 键: season, contestant
    df_modeling = pd.merge(
        df_dynamic,
        df_static[['season', 'contestant', 'age', 'industry_group', 'pro_partner', 'is_international']],
        on=['season', 'contestant'],
        how='inner'
    )
    
    # 5. 因变量变换 (Target Transformations)
    
    # 5.1 针对粉丝模型：Logit 变换
    df_modeling['share_clipped'] = df_modeling['est_fan_vote_share'].clip(0.001, 0.999)
    df_modeling['logit_fan_share'] = np.log(df_modeling['share_clipped'] / (1 - df_modeling['share_clipped']))
    
    # 5.2 针对评委模型：Z-Score 标准化 (使用 total_judge_score)
    if 'total_judge_score' in df_modeling.columns:
        df_modeling['std_judge_score'] = (
            df_modeling['total_judge_score'] - df_modeling['total_judge_score'].mean()
        ) / df_modeling['total_judge_score'].std()
    else:
        print("严重错误：合并后的数据中仍缺少 'total_judge_score'。请检查 df_long 是否正确。")
        return None

    print(f"数据处理完成。建模数据形状: {df_modeling.shape}")
    print("包含特征: ", df_modeling.columns.tolist())
    
    return df_modeling


# 执行

# 文件路径配置
raw_file = '2026_MCM_Problem_C_Data.csv'
preprocessed_file = '预处理后数据.csv'  # 问题一保存的包含评委分的文件
estimates_file = 'fan_vote_estimates_final.csv'

df_final_model = prepare_modeling_data_v3(raw_file, preprocessed_file, estimates_file)

if df_final_model is not None:
    # 保存结果
    df_final_model.to_csv('dwts_modeling_data_final.csv', index=False)
    print("\n已保存用于建模的数据集: 'dwts_modeling_data_final.csv'")
    
    # 检查数据完整性
    print("\n前5行数据预览:")
    print(df_final_model[['contestant', 'total_judge_score', 'est_fan_vote_share', 'industry_group', 'age']].head())

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns


# 问题三步骤 2 OLS + 残差分析法


def run_robust_analysis(data_path):
    print("--- 开始稳健回归分析 (OLS + Residuals) ---")
    
    # 1. 加载数据
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("错误：找不到 dwts_modeling_data_final.csv")
        return None, None

    # 2. 标准化年龄
    df['age_std'] = (df['age'] - df['age'].mean()) / df['age'].std()
    
    # 3. 定义公式 
    # 目标: 剥离出明星自身特征的影响
    formula = " ~ age_std + C(industry_group, Treatment(reference='Actor')) + is_international"
    
    print(f"回归公式: Target {formula}")

    
    # 模型 A: 粉丝偏好 (OLS)
    
    print("\n正在拟合粉丝模型 (OLS)...")
    model_fan = smf.ols("logit_fan_share" + formula, data=df)
    result_fan = model_fan.fit()
    
    # 计算残差：实际值 - 预测值
    # 正残差意味着：明星表现超出了基于其年龄/行业的预期 -> 归功于舞伴
    df['resid_fan'] = result_fan.resid

    
    # 模型 B: 评委偏好 (OLS)
    
    print("正在拟合评委模型 (OLS)...")
    model_judge = smf.ols("std_judge_score" + formula, data=df)
    result_judge = model_judge.fit()
    
    df['resid_judge'] = result_judge.resid

   
    # 4. 结果提取 (明星特征的影响)
    
    def extract_ols_results(res, model_name):
        summary = pd.DataFrame({
            'Factor': res.params.index,
            'Coefficient': res.params.values,
            'P-value': res.pvalues.values,
            'CI_Lower': res.conf_int()[0].values,
            'CI_Upper': res.conf_int()[1].values,
            'Model': model_name
        })
        # 移除截距项，只看特征
        summary = summary[summary['Factor'] != 'Intercept']
        return summary

    df_res_fan = extract_ols_results(result_fan, "Fan Preference")
    df_res_judge = extract_ols_results(result_judge, "Judge Preference")
    df_combined = pd.concat([df_res_fan, df_res_judge])

    
    # 5. 职业舞伴排名 (基于平均残差)
    
    # 逻辑：舞伴的得分为其所有搭档的“超预期表现”的平均值
    
    pro_stats = df.groupby('pro_partner')[['resid_fan', 'resid_judge']].agg(['mean', 'count'])
    pro_stats.columns = ['Fan_Boost', 'Count', 'Judge_Boost', 'Count_Judge']
    
    # 过滤掉只带过1-2个明星的舞伴（样本太少不稳定），只看带过3个以上的
    
    pro_stats_filtered = pro_stats[pro_stats['Count'] >= 3].copy()
    
    # 按粉丝增益排名
    df_pro_ranking = pro_stats_filtered.sort_values('Fan_Boost', ascending=False).reset_index()
    
    return df_combined, df_pro_ranking


# 执行与可视化

data_file = 'dwts_modeling_data_final.csv'
df_results, df_pro_ranking = run_robust_analysis(data_file)

if df_results is not None:
    # 清洗名称
    df_results['Factor_Clean'] = df_results['Factor'].replace({
        "age_std": "Age (Standardized)",
        "is_international": "Intl. Status",
        "C(industry_group, Treatment(reference='Actor'))[T.Athlete]": "Athlete",
        "C(industry_group, Treatment(reference='Actor'))[T.Musician]": "Musician",
        "C(industry_group, Treatment(reference='Actor'))[T.Other]": "Other Industry",
        "C(industry_group, Treatment(reference='Actor'))[T.TV Personality]": "TV Personality"
    })

    # 1. 打印特征影响结果
    print("\n--- 明星特征影响分析 (OLS Coefficients) ---")
    print(df_results[['Model', 'Factor_Clean', 'Coefficient', 'P-value']].round(4))
    
    # 2. 打印舞伴排名
    print("\n--- 职业舞伴'带飞'能力排名 (Top 10 based on Residuals) ---")
    print("Fan_Boost > 0 表示该舞伴能让明星获得比预期更多的粉丝票")
    print(df_pro_ranking[['pro_partner', 'Fan_Boost', 'Judge_Boost', 'Count']].head(10))
    
    # 保存
    df_results.to_csv('regression_results_robust.csv', index=False)
    df_pro_ranking.to_csv('pro_partner_ranking_robust.csv', index=False)

    # 3. 可视化
    plt.figure(figsize=(10, 6))
    plt.style.use('default')
    plt.rcParams['font.family'] = 'Arial'
    
    sns.barplot(
        data=df_results, 
        x='Coefficient', 
        y='Factor_Clean', 
        hue='Model', 
        palette=['#E64B35', '#4DBBD5']
    # palette可以选择其他调色板, 如 'viridis', 'plasma', 'magma', 'cividis' 'mako', 'rocket', 'crest', 'muted' 等。
    )
    
    plt.axvline(0, color='black', linewidth=0.8, linestyle='--')
    plt.title('F. Impact of Celebrity Characteristics (OLS Robust Model)', fontsize=12, weight='bold', loc='left', pad=15)
    plt.xlabel('Effect Size (Coefficient)', fontsize=10)
    plt.ylabel('')
    plt.legend(title=None)
    plt.tight_layout()
    plt.show()




