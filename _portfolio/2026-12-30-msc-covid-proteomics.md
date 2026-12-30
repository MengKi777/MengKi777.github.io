---
title: "新冠（MSCs）预后蛋白质组学数据分析"
collection: portfolio
permalink: /portfolio/msc-covid-proteomics/
excerpt: "基于 DIA 定量蛋白质组学数据，用 Python 完成数据读取、预处理、差异蛋白分析、功能富集与预后模型构建。"
date: 2026-12-30
---

## 项目背景

本项目基于 MSCs 治疗重型 COVID-19 随机、双盲、安慰剂对照临床试验（NCT04288102）MSCs 组受试者数据，利用 DIA 定量蛋白质组学技术，用 Python 完成数据读取、预处理、差异蛋白筛选、功能富集、PPI 网络分析及预后预测模型构建与评价，旨在筛选可区分 MSCs 治疗后 1 年生活质量改善（应答）与未改善（非应答）患者的血浆蛋白标志物。

- 纳入 MSCs 组 **52 例**受试者
- 以 1 年 SF-36 整体健康（GH）得分中位数 **90.00** 为截断值：应答组 n=31，非应答组 n=21
- 按 3:1 随机分为训练集（n=39）与验证集（n=13）

## 研究设计与流程

![受试者筛选流程图](/images/msc-covid-proteomics/fig1_screening.png)

![研究设计与数据分析流程](/images/msc-covid-proteomics/fig2_flow.png)

## 核心实现

### 1. 数据读取与预处理

- 使用 `pandas.read_excel` 读取质谱定量工作簿的 `process_data` 工作表：**1168 个蛋白 × 52 个样本**
- 缺失值以检测限附近正态分布填补（均值下移 1.8 SD、宽度 0.25 SD）
- 剔除两组缺失率均 >50% 的蛋白
- 重复值检测为 0；数据类型检查正常；IQR 法检测异常值但不直接剔除，差异检验采用 Wilcoxon 秩和检验提高稳健性

```python
import pandas as pd

df = pd.read_excel("MSC组-summary.proteins.xlsx", sheet_name="process_data")
df.shape  # (1168, 52)：1168 个蛋白 × 52 个样本
df.isna().mean()
df.duplicated().sum()  # 0
df.dtypes
```

### 2. 差异蛋白分析

在 1168 个蛋白矩阵上逐行做两组间差异检验：两组均正态用 t 检验，否则用 Wilcoxon 秩和检验；以 P < 0.05 且 |log2FC| ≥ 0.26 为阈值。

- 共筛选出 90 个 DEPs：上调 31 个，下调 59 个
- 对 DEPs 做 PCA 与聚类热图，两组样本可明显区分

```python
from scipy import stats
import numpy as np

def is_normal(x, alpha=0.05):
    return len(x) >= 3 and stats.shapiro(x).pvalue > alpha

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

res = df.apply(lambda r: pd.Series(diff_test(r, group), index=["P", "log2FC"]), axis=1)
deps = res[(res["P"] < 0.05) & (res["log2FC"].abs() >= 0.26)]
print("DEPs:", len(deps), "上调:", (deps["log2FC"] > 0).sum(), "下调:", (deps["log2FC"] < 0).sum())
```

![差异蛋白分析](/images/msc-covid-proteomics/fig3_diff.png.png)

### 3. 功能注释与富集分析

对 90 个 DEPs 做 GO、KEGG、DO 富集分析（双侧超几何检验，P < 0.05）：

- **GO-BP**：regulation of DNA repair、gas transport、telomere organization
- **GO-CC**：protein-containing complex、proton-transporting two-sector ATPase complex
- **GO-MF**：integrin binding、transmembrane transporter activity、protein heterodimerization activity
- **KEGG**：PI3K-Akt signaling pathway、Diabetic cardiomyopathy、Arrhythmogenic right ventricular cardiomyopathy
- **DO**：lung disease、anemia、nephritis

```python
from scipy.stats import hypergeom

def enrich_hypergeom(dep_genes, term2genes, universe, p_cut=0.05):
    N = len(universe)
    out = []
    for term, genes in term2genes.items():
        genes = genes & universe
        K, n = len(genes), len(dep_genes & universe)
        k = len(dep_genes & genes)
        if K == 0 or k == 0:
            continue
        p = hypergeom.sf(k - 1, N, K, n)
        out.append((term, k, K, p))
    df_out = pd.DataFrame(out, columns=["term", "overlap", "term_size", "P"])
    return df_out[df_out["P"] < p_cut].sort_values("P")
```

![功能富集分析](/images/msc-covid-proteomics/fig4_enrich.png.png)

### 4. 蛋白互作网络与枢纽蛋白

基于 STRING 数据库与 Cytoscape/CytoHubba 对 DEPs 进行 PPI 网络分析，按多种拓扑算法共同筛选出若干枢纽蛋白（具体结果暂未公开）。

```python
import networkx as nx

# G = nx.from_pandas_edgelist(string_edges, "preferredName_A", "preferredName_B")
# degree = dict(G.degree())
# betweenness = nx.betweenness_centrality(G)
HUB_PROTEINS = None  # TODO: 填入 CytoHubba 多算法共同筛选结果
```

### 5. 预测模型构建与评估

以 DEPs 为特征进行 Lasso 回归（5 折交叉验证）筛选候选蛋白，再用 Logistic 回归组合建模，并以 AUC、Brier 分数、Hosmer-Lemeshow 检验、校准曲线与决策曲线进行评价。四蛋白组合模型在训练集与验证集均表现出良好的区分度与校准度（具体数值与列线图暂未公开）。

```python
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve

X = deps_matrix.T
y = (group == "Responder").astype(int)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", LassoCV(cv=StratifiedKFold(5, shuffle=True, random_state=42), random_state=42)),
])
pipe.fit(X_tr, y_tr)
selected = X_tr.columns[pipe.named_steps["lasso"].coef_ != 0].tolist()

clf = Pipeline([
    ("scaler", StandardScaler()),
    ("logit", LogisticRegression(max_iter=1000)),
]).fit(X_tr[selected], y_tr)

prob = clf.predict_proba(X_va[selected])[:, 1]
print("AUC:", roc_auc_score(y_va, prob))
print("Brier:", brier_score_loss(y_va, prob))
```

## 主要结论

- 共鉴定 1589 个血浆蛋白、17028 条肽段，质控过滤后 1168 个蛋白进入分析。
- 筛选出 90 个 DEPs（31 上调、59 下调），富集指向 DNA 修复调控、气体运输、PI3K-Akt 通路及肺部疾病、贫血、肾炎。
- 治疗前血浆蛋白低表达与 MSCs 治疗后 1 年生活质量改善相关，四蛋白预后模型区分度与校准度良好（未发表细节暂不公开）。

## 局限与展望

- 样本量较小（52 例），存在过拟合风险
- 尚未在独立外部队列验证
- 仅以 1 年随访结局定义应答，未纳入远期指标
- 仅分析 MSCs 治疗组，缺乏同期安慰剂对照组横向比较
- 未来可通过外部队列验证、多时间点纵向采样及多组学整合提升模型可靠性与转化价值
