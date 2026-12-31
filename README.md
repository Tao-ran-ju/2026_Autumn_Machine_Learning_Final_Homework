<<<<<<< HEAD
# TE 过程故障分类与预测 · 机器学习大作业

基于田纳西-伊斯曼（Tennessee Eastman, TE）化工过程数据集的**机器学习分类**与**深度学习预测**实验项目。

项目包含两道题目：

| 题目 | 分值 | 任务 | 技术栈 |
|---|---|---|---|
| 必做题 | 80 分 | TE 过程 22 类运行状态分类 | 逻辑回归、随机森林、SVM、KNN、K-Means（scikit-learn） |
| 选做题 | 20 分 | TE 过程关键变量时间序列预测 | LSTM（PyTorch，GPU 加速） |

---

## 目录结构

```
.
├── README.md                      # 本文档
├── requirements.txt               # Python 依赖
├── download_data.py               # 一键下载原始 TE 数据集
├── 实验报告.docx                   # 完整实验报告（含图表）
├── 选题与实验方法参考.md            # 选题与方法规划参考
│
├── code/
│   ├── task1_classification.py    # 必做题：22 类故障分类
│   ├── task2_prediction.py        # 选做题：LSTM 变量预测
│   └── generate_report.py         # 自动生成 Word 实验报告
│
├── data/
│   ├── train_data.csv             # 划分后的训练集（含标签）
│   ├── test_data.csv              # 划分后的测试集（含标签）
│   └── raw_tennessee-eastman-PCA/ # 原始 TE 数据（由 download_data.py 下载，不随仓库提交）
│
├── figures/                       # 可视化结果图（11 张 PNG）
│   ├── fig_model_comparison.png   # 各模型分类结果对比
│   ├── fig_confusion_matrix.png   # 最优模型混淆矩阵
│   ├── fig_learning_curve.png     # 学习曲线
│   ├── fig_feature_importance.png # 特征重要性
│   ├── fig_pca_kmeans.png         # PCA 投影与 K-Means 聚类
│   ├── fig_optimization.png       # 分类优化前后对比
│   ├── fig_confusion_matrix_opt.png # 优化后混淆矩阵
│   ├── fig_loss_curve.png         # LSTM 训练/验证 loss
│   ├── fig_prediction.png         # 预测值 vs 真实值
│   ├── fig_window_ablation.png    # 窗口长度消融
│   └── fig_pred_optimization.png  # LSTM 优化前后 RMSE
│
└── results/                       # 实验结果（JSON / CSV）
    ├── metrics_task1.json         # 分类任务全部指标
    ├── metrics_task2.json         # 预测任务全部指标
    └── optimization_comparison.csv # 分类优化前后对比
```

---

## 数据集

### 来源

[田纳西-伊斯曼（TE）过程](https://depts.washington.edu/control/LARRY/TE/download.html) 是由 Downs & Vogel 于 1993 年提出的标准化工过程仿真基准，广泛用于过程监控、故障检测与诊断研究。原始数据由伊利诺伊大学 Braatz 研究组发布，本项目使用其公开镜像（`qiuruiyu/tennessee-eastman-PCA`）。

运行 `python download_data.py` 即可下载原始数据（`data/raw_tennessee-eastman-PCA/`）。

### 变量与类别

TE 过程包含反应器、冷凝器、气液分离器、汽提塔与压缩机等单元。每个采样时刻包含 **52 个过程变量**：

| 变量 | 数量 | 含义 |
|---|---|---|
| `XMEAS(1)~XMEAS(41)` | 41 | 测量变量（流量、压力、温度、液位、组分等） |
| `XMV(1)~XMV(11)` | 11 | 操纵变量（阀门开度、设定值等） |

数据集共包含 **22 类运行状态**：1 类正常工况（标签 0）与 21 类人为引入的故障工况（标签 1~21，如进料配比扰动、温度扰动、阀门卡滞等）。

### 原始文件格式

| 文件 | 说明 | 规模 |
|---|---|---|
| `d00.dat ~ d21.dat` | 训练文件（正常 + 21 类故障） | 每类 480 样本（正常 500） |
| `d00_te.dat ~ d21_te.dat` | 测试文件 | 每类 960 样本 |

### 处理后的数据

将原始 `.dat` 文件合并后按 **75% : 25%** 分层抽样（stratify）划分，得到：

| 文件 | 规模 | 说明 |
|---|---|---|
| `data/train_data.csv` | 31,710 × 53 | 52 维特征 + 1 列标签 |
| `data/test_data.csv` | 10,570 × 53 | 同上 |

---

## 实验方法

### 必做题：TE 故障分类（22 类）

**4 类有监督方法 + 1 类无监督方法对比：**

| 方法 | 类型 | 说明 |
|---|---|---|
| 逻辑回归（Logistic Regression） | 线性判别 | `multi_class='multinomial'` |
| 随机森林（Random Forest） | 集成学习 | 决策树 Bagging 集成 |
| 支持向量机（SVM, RBF 核） | 核方法 | 高维空间最大间隔分类 |
| K 近邻（KNN） | 基于实例 | `k=5` |
| K-Means | 无监督聚类 | `k=22`，用于对比 |

**评估指标**：准确率（Accuracy）、精确率（Precision）、召回率（Recall）、F1 值、混淆矩阵；聚类用调整兰德指数（ARI）、归一化互信息（NMI）与聚类准确率。

**优化策略**（针对表现最优的随机森林）：
- PCA 降维（保留 95% 方差）
- 特征选择（`SelectKBest`，`f_classif`）
- 网格搜索调参（`GridSearchCV`，3 折交叉验证）

### 选做题：TE 变量预测（LSTM）

以滑动窗口构造监督样本：用前 `w` 个时间步的 **52 维过程变量**预测下一时刻目标变量 `XMEAS(1)` 的取值。

| 组件 | 配置 |
|---|---|
| 模型 | `LSTM + 全连接层`（PyTorch，GPU 加速） |
| 基线 | 窗口 30、隐层 32、单层 |
| 优化 | 窗口消融 + 增大容量（隐层 128、双层）+ Dropout 正则化 |
| 损失 | MSE，Adam 优化器 |
| 评估 | MAE、MSE、RMSE、R² |

---

## 实验结果

### 分类结果（必做题，22 类）

| 方法 | 准确率 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|
| 逻辑回归 | 0.4777 | 0.4870 | 0.4777 | 0.4774 |
| **随机森林** | **0.7974** | **0.8414** | **0.7974** | **0.8136** |
| SVM(RBF) | 0.5798 | 0.7109 | 0.5798 | 0.6204 |
| K 近邻 | 0.4371 | 0.5133 | 0.4371 | 0.4576 |

无监督对比：K-Means 的 ARI = 0.0823，NMI = 0.2498，聚类准确率 = 0.2178（远低于有监督方法）。

### 随机森林优化（必做题）

| 优化阶段 | 准确率 | F1 |
|---|---|---|
| 基线随机森林（100 棵树） | 0.7974 | 0.8136 |
| + PCA 降维（23 维） | 0.5091 | 0.5282 |
| + 特征选择（Top 30） | 0.7634 | 0.7774 |
| **网格搜索调参后（500 棵树）** | **0.8194** | **0.8331** |

> 结论：TE 的故障判别信息主要分布在**低方差方向**，因此 PCA 降维反而有害；特征选择也略有损失；真正有效的是**超参数调优**。

### 预测结果（选做题）

| 模型 | 配置 | MAE | RMSE | R² |
|---|---|---|---|---|
| 基线 LSTM | 窗口 30、隐层 32、单层 | 0.0035 | 0.0043 | 0.9867 |
| **优化 LSTM** | 窗口 50、隐层 128、双层 + Dropout | **0.0024** | **0.0030** | **0.9932** |

---

## 环境依赖

- Python 3.10+
- 推荐使用 conda 创建独立环境，或直接：

```bash
pip install -r requirements.txt
```

> 深度学习部分如需 GPU 加速，请到 [PyTorch 官网](https://pytorch.org) 按你的 CUDA 版本安装 GPU 版 `torch`。本项目在 NVIDIA RTX 5090（CUDA 13.0，算力 sm_120）上验证通过，`torch.cuda.is_available() == True`。

---

## 快速开始（复现步骤）

```bash
# 1. 克隆仓库
git clone <你的仓库地址>
cd <仓库目录>

# 2. 下载原始 TE 数据集（体积较大，未随仓库提交）
python download_data.py

# 3. 安装依赖
pip install -r requirements.txt

# 4. 运行必做题（22 类故障分类，约 3~4 分钟）
python code/task1_classification.py

# 5. 运行选做题（LSTM 变量预测，约 1~2 分钟，自动使用 GPU）
python code/task2_prediction.py

# 6. 生成 Word 实验报告（读取 results/*.json 与 figures/*.png）
python code/generate_report.py
```

运行后：
- 训练/测试数据写入 `data/train_data.csv`、`data/test_data.csv`
- 可视化图像写入 `figures/`
- 指标写入 `results/`
- 报告生成到根目录 `实验报告.docx`

---

## 主要结论

1. 在 TE 22 类故障分类任务上，**随机森林**表现最优（准确率 0.7974），经调参后提升至 **0.8194**；线性模型与 KNN 对高维、非线性过程数据的判别能力有限。
2. 无监督 K-Means 的聚类效果远逊于有监督方法，说明该任务的类别边界需依赖标签信息学习。
3. 降维/特征选择在本数据集上未必有益——TE 故障判别信息分散在低方差方向，简单按方差/单变量相关性筛选会丢失关键信息。
4. LSTM 能高精度拟合 TE 过程变量动态（R² ≈ 0.99），增大窗口与网络容量并引入 Dropout 后可进一步降低预测误差。

---

## 数据来源与参考

- Downs, J. J. & Vogel, E. F. (1993). *A plant-wide industrial process control problem*. Computers & Chemical Engineering.
- 原始数据集镜像：[qiuruiyu/tennessee-eastman-PCA](https://github.com/qiuruiyu/tennessee-eastman-PCA)
- 实验环境：`2026_Spring` conda 虚拟环境，PyTorch 2.13.0+cu130

---

## 许可

本项目代码仅供学习与课程实验用途；TE 原始数据集版权归原作者（伊利诺伊大学 Braatz 研究组）所有，请遵循其许可条款。
=======
# 2026_Autumn_Machine_Learning_Final_Homework
北京化工大学2026秋季机器学习实验课大作业仓库：包含实验所用的数据集和可复现的源代码
>>>>>>> 6a83233fc167f76942e711a8acfba91a0b6ee84e
