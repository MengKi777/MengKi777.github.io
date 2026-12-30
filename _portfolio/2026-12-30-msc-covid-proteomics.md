# ============================================================
# 新冠（MSCs）预后蛋白质组学数据分析 —— 完整流程
# 数据：MSCs 组 52 例，1168 蛋白 × 52 样本
# 分组：1 年 SF-36 GH 中位数 90.00；应答 n=31，非应答 n=21
# 划分：3:1 随机 → 训练 n=39，验证 n=13
# ============================================================
import numpy as np
import pandas as pd
from scipy import stats

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ------------------------------------------------------------
# 1. 数据读取与预处理
# ------------------------------------------------------------
df = pd.read_excel("MSC组-summary.proteins.xlsx", sheet_name="process_data")
print("原始矩阵:", df.shape)          # (1168, 52)：1168 蛋白 × 52 样本
print("重复值:", df.duplicated().sum())  # 0
print("数据类型:\n", df.dtypes.value_counts())

# 样本分组（应答/非应答）与训练/验证划分
# 实际项目中从临床表读取 SF-36 GH 得分；此处给出分组逻辑
# gh_scores: Series, index 为样本名
# responder = gh_scores >= 90.00
# group = responder.map({True: "Responder", False: "Non-responder"})
# 3:1 随机划分
# train_idx, valid_idx = train_test_split(
#     df.columns, test_size=0.25, stratify=group, random_state=RANDOM_STATE)

# 缺失值：检测限附近正态分布填补（均值下移 1.8 SD、宽度 0.25 SD）
def impute_ln_normal(series, shift=1.8, width=0.25):
    miss = series.isna()
    if miss.sum() == 0:
        return series
    mu = series.mean() - shift * series.std()
    sigma = width * series.std()
    series = series.copy()
    series[miss] = np.random.normal(mu, sigma, miss.sum())
    return series

df = df.apply(impute_ln_normal, axis=1)

# 剔除两组缺失率均 >50% 的蛋白（在填补前统计更合理，此处演示接口）
# miss_rate = raw_df.isna().groupby(group, axis=1).mean()
# keep = ~((miss_rate["Responder"] > 0.5) & (miss_rate["Non-responder"] > 0.5))
# df = df.loc[keep]

# IQR 法检测异常值（仅标记，不剔除；差异检验用 Wilcoxon 提高稳健性）
def iqr_outlier_mask(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)

outlier_ratio = df.apply(iqr_outlier_mask, axis=1).mean(axis=1)
print("异常值比例 >10% 的蛋白数:", (outlier_ratio > 0.1).sum())

# ------------------------------------------------------------
# 2. 差异蛋白分析
#    两组均正态 → t 检验；否则 Wilcoxon 秩和检验
#    阈值：P < 0.05 且 |log2FC| >= 0.26
# ------------------------------------------------------------
def is_normal(x, alpha=0.05):
    if len(x) < 3:
        return False
    return stats.shapiro(x).pvalue > alpha

def diff_test(row, group):
    a = row[group == "Responder"].dropna()
    b = row[group == "Non-responder"].dropna()
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    if is_normal(a) and is_normal(b):
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
    else:
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    log2fc = np.log2((a.mean() + 1e-9) / (b.mean() + 1e-9))
    return p, log2fc

# 需要 group（样本 → 组别）对齐 df.columns
# res = df.apply(lambda r: pd.Series(diff_test(r, group), index=["P", "log2FC"]), axis=1)
# deps = res[(res.P < 0.05) & (res.log2FC.abs() >= 0.26)]
# print("DEPs:", len(deps), "上调:", (deps.log2FC > 0).sum(), "下调:", (deps.log2FC < 0).sum())
# 预期：90 个 DEPs（31 上调、59 下调）

# PCA 与聚类热图（对 DEPs）
# from sklearn.decomposition import PCA
# pca = PCA(n_components=2).fit_transform(deps_matrix.T)
# sns.clustermap(deps_matrix, cmap="vlag", z_score=0)

# ------------------------------------------------------------
# 3. 功能注释与富集分析（GO / KEGG / DO）
#    双侧超几何检验，P < 0.05
# ------------------------------------------------------------
from scipy.stats import hypergeom

def enrich_hypergeom(dep_genes, term2genes, universe, p_cut=0.05):
    """term2genes: dict[term] -> set(genes); universe: set(genes)"""
    N = len(universe)
    results = []
    for term, genes in term2genes.items():
        genes = genes & universe
        K = len(genes)
        n = len(dep_genes & universe)
        k = len(dep_genes & genes)
        if K == 0 or k == 0:
            continue
        p = hypergeom.sf(k - 1, N, K, n)  # 右侧；双侧需按需调整
        results.append((term, k, K, p))
    out = pd.DataFrame(results, columns=["term", "overlap", "term_size", "P"])
    return out[out.P < p_cut].sort_values("P")

# 原文富集结果（用于核对/展示）
ENRICH_EXPECTED = {
    "GO-BP": ["regulation of DNA repair", "gas transport", "telomere organization"],
    "GO-CC": ["protein-containing complex", "proton-transporting two-sector ATPase complex"],
    "GO-MF": ["integrin binding", "transmembrane transporter activity",
              "protein heterodimerization activity"],
    "KEGG": ["PI3K-Akt signaling pathway", "Diabetic cardiomyopathy",
             "Arrhythmogenic right ventricular cardiomyopathy"],
    "DO":   ["lung disease", "anemia", "nephritis"],
}
# 实际运行需 gseapy / clusterProfiler 导出的 term2genes 字典
# for db, terms in ENRICH_EXPECTED.items():
#     print(db, enrich_hypergeom(dep_set, term2genes[db], universe))

# ------------------------------------------------------------
# 4. 蛋白互作网络与枢纽蛋白（STRING + Cytoscape/CytoHubba）
#    具体枢纽蛋白名单原文“暂未公开”，此处留占位
# ------------------------------------------------------------
HUB_PROTEINS = None  # TODO: 填入 CytoHubba 多算法共同筛选的枢纽蛋白
# 可用 networkx 读 STRING edges 并计算度/介数中心性
# import networkx as nx
# G = nx.from_pandas_edgelist(string_edges, "preferredName_A", "preferredName_B")
# degree = dict(G.degree())
# betweenness = nx.betweenness_centrality(G)
# 多算法交集 → HUB_PROTEINS

# ------------------------------------------------------------
# 5. 预测模型构建与评估
#    Lasso(5 折 CV) 筛特征 → Logistic 组合 → AUC/Brier/HL/校准/决策曲线
# ------------------------------------------------------------
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve

# X = deps_matrix.T  # 样本 × DEPs
# y = (group == "Responder").astype(int)
# X_tr, X_va, y_tr, y_va = train_test_split(
#     X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)  # 39 / 13

def fit_lasso_logistic(X_tr, y_tr):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", LassoCV(cv=StratifiedKFold(5, shuffle=True,
                                             random_state=RANDOM_STATE),
                          random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_tr, y_tr)
    sel = pipe.named_steps["lasso"].coef_ != 0
    selected = X_tr.columns[sel].tolist()
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("logit", LogisticRegression(max_iter=1000)),
    ]).fit(X_tr[selected], y_tr)
    return selected, clf

# selected, clf = fit_lasso_logistic(X_tr, y_tr)
# 预期最终为“四蛋白组合模型”，具体蛋白名原文暂未公开
FOUR_PROTEIN_MODEL = None  # TODO: 填入 Lasso 选出的 4 个蛋白

def evaluate(y_true, y_prob):
    auc = roc_auc_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=5)
    return {"AUC": auc, "Brier": brier,
            "calibration": list(zip(mean_pred, frac_pos))}

# Hosmer-Lemeshow 检验
def hosmer_lemeshow(y_true, y_prob, g=10):
    df_hl = pd.DataFrame({"y": y_true, "p": y_prob})
    df_hl["bin"] = pd.qcut(df_hl.p, g, duplicates="drop")
    obs = df_hl.groupby("bin").y.sum()
    exp = df_hl.groupby("bin").p.sum()
    n = df_hl.groupby("bin").size()
    hl = (((obs - exp) ** 2) / (exp * (1 - exp / n))).sum()
    dof = len(obs) - 2
    return hl, 1 - stats.chi2.cdf(hl, dof)

# 决策曲线（DCA）可用 dcurves 或手写 net_benefit
# from dcurves import dca
# dca(data=pd.DataFrame({"y": y_va, "p": prob_va}), outcome="y", modelnames="p")

# ------------------------------------------------------------
# 主要结论（代码内固化，便于报告输出）
# ------------------------------------------------------------
CONCLUSIONS = {
    "identified_proteins": 1589,
    "identified_peptides": 17028,
    "analyzed_proteins": 1168,
    "DEPs": 90,
    "DEPs_up": 31,
    "DEPs_down": 59,
    "enrichment_focus": ["DNA repair regulation", "gas transport",
                         "PI3K-Akt pathway", "lung disease", "anemia", "nephritis"],
    "key_finding": "治疗前血浆蛋白低表达与 MSCs 治疗后 1 年生活质量改善相关；"
                   "四蛋白预后模型区分度与校准度良好（未发表细节暂不公开）。",
}
print(CONCLUSIONS)

# ------------------------------------------------------------
# 局限与展望（结构化输出）
# ------------------------------------------------------------
LIMITATIONS = [
    "样本量较小（52 例），存在过拟合风险",
    "尚未在独立外部队列验证",
    "仅以 1 年随访结局定义应答，未纳入远期指标",
    "仅分析 MSCs 治疗组，缺乏同期安慰剂对照组横向比较",
]
FUTURE_WORK = [
    "外部队列验证",
    "多时间点纵向采样",
    "多组学整合以提升模型可靠性与转化价值",
]
print("局限:", LIMITATIONS)
print("展望:", FUTURE_WORK)
