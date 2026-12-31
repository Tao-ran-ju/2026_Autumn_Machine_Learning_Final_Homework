# -*- coding: utf-8 -*-
"""
大作业 · 必做题（80分）：基于多类机器学习的 TE 工业过程数据集故障分类
========================================================================
任务：应用 >=3 类经典机器学习方法（含 1 类无监督方法对比），对 TE 过程
      22 类运行状态（正常 + 21 种故障）进行分类，比较各指标、可视化训练
      过程与结果，并对表现最好的方法（随机森林）做降维/特征选择/调参优化。

输出：
  - data/train_data.csv, data/test_data.csv     （提交用训练/测试数据文件）
  - figures/*.png                               （可视化结果图）
  - results/metrics_task1.json                  （所有指标）
  - results/optimization_comparison.csv         （优化前后对比）
  - results/best_model.joblib                   （最优模型）
"""
import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import linear_sum_assignment

from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, adjusted_rand_score, normalized_mutual_info_score,
)
import joblib


class NpEncoder(json.JSONEncoder):
    """让 json.dump 能序列化 numpy 的标量/数组，避免 int64 报错。"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ----------------------------- 全局配置 -----------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根目录（相对脚本位置，便于移植）
PCA_DIR = os.path.join(BASE, "data", "raw_tennessee-eastman-PCA", "PCA")
FIG_DIR = os.path.join(BASE, "figures")
RES_DIR = os.path.join(BASE, "results")
DATA_OUT = os.path.join(BASE, "data")
for d in (FIG_DIR, RES_DIR, DATA_OUT):
    os.makedirs(d, exist_ok=True)

RANDOM = 42
sns.set_style("whitegrid")
# 注意：sns.set_style 会重置字体，故字体配置必须放在其后
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 22 类运行状态名称（0=正常，1~21=故障）
FAULT_NAMES = ["正常"] + [f"故障{i}" for i in range(1, 22)]


# ----------------------------- 1. 读取原始数据 -----------------------------
def load_raw_tep(pca_dir):
    """读取 d00.dat ~ d21.dat（训练）与 d00_te.dat ~ d21_te.dat（测试），
    处理 d00.dat 转置问题，返回 (X_train, y_train, X_test, y_test)。"""
    Xtr_parts, ytr_parts, Xte_parts, yte_parts = [], [], [], []
    for fault in range(22):
        for suffix, kind, parts_x, parts_y in [
            (f"{fault:02d}.dat", "train", Xtr_parts, ytr_parts),
            (f"{fault:02d}_te.dat", "test", Xte_parts, yte_parts),
        ]:
            arr = np.loadtxt(os.path.join(pca_dir, "d" + suffix))
            # 正常工况训练文件被存成 (52, N) 转置形式，转回 (N, 52)
            if arr.ndim == 2 and arr.shape[0] == 52 and arr.shape[1] > 52:
                arr = arr.T
            parts_x.append(arr)
            parts_y.append(np.full(arr.shape[0], fault))
    Xtr = np.vstack(Xtr_parts); ytr = np.concatenate(ytr_parts)
    Xte = np.vstack(Xte_parts); yte = np.concatenate(yte_parts)
    return Xtr, ytr, Xte, yte


def cluster_accuracy(y_true, y_pred):
    """通过匈牙利算法做簇-类最优匹配，得到聚类准确率。"""
    cm = confusion_matrix(y_true, y_pred)
    r, c = linear_sum_assignment(-cm)
    return cm[r, c].sum() / cm.sum()


def plot_confusion(y_true, y_pred, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    # 按行归一化，便于观察每类召回情况
    cmn = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(cmn, cmap="Blues", ax=ax, cbar_kws={"label": "归一化比例"},
                xticklabels=FAULT_NAMES, yticklabels=FAULT_NAMES)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    plt.xticks(rotation=90, fontsize=7); plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    print("=" * 70)
    print("[1/5] 读取 TE 原始 .dat 数据并构建 22 类数据集 ...")
    Xtr, ytr, Xte, yte = load_raw_tep(PCA_DIR)
    print(f"      原始训练集: {Xtr.shape}, 原始测试集: {Xte.shape}")

    # 合并并重新划分训练/测试集（stratify 保证类别均衡）
    X = np.vstack([Xtr, Xte]); y = np.concatenate([ytr, yte])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM, stratify=y)
    print(f"      划分后训练集: {X_train.shape}, 测试集: {X_test.shape}")

    # 保存训练/测试数据文件（提交用）
    cols = [f"XMEAS{i}" for i in range(1, 42)] + [f"XMV{i}" for i in range(1, 12)] + ["label"]
    pd.DataFrame(np.c_[X_train, y_train], columns=cols).to_csv(
        os.path.join(DATA_OUT, "train_data.csv"), index=False)
    pd.DataFrame(np.c_[X_test, y_test], columns=cols).to_csv(
        os.path.join(DATA_OUT, "test_data.csv"), index=False)
    print("      训练/测试数据已保存: train_data.csv / test_data.csv")

    # 标准化
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # ----------------------------- 2. 有监督方法 -----------------------------
    print("[2/5] 训练 4 类有监督模型 ...")
    models = {
        "逻辑回归": LogisticRegression(max_iter=3000, multi_class="multinomial",
                                     n_jobs=-1, random_state=RANDOM),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=RANDOM, n_jobs=-1),
        "SVM(RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM),
        "K近邻": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }
    results = {}
    for name, mdl in models.items():
        t = time.time()
        mdl.fit(X_train_s, y_train)
        y_pred = mdl.predict(X_test_s)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        results[name] = {
            "accuracy": round(float(acc), 4), "precision": round(float(prec), 4),
            "recall": round(float(rec), 4), "f1": round(float(f1), 4),
            "train_seconds": round(time.time() - t, 2),
        }
        print(f"      {name:<8} acc={acc:.4f}  f1={f1:.4f}  ({results[name]['train_seconds']}s)")

    # ----------------------------- 3. 无监督方法对比 -----------------------------
    print("[3/5] 训练 K-Means（无监督）做对比 ...")
    km = KMeans(n_clusters=22, n_init=10, random_state=RANDOM).fit(X_train_s)
    y_pred_km = km.predict(X_test_s)
    ari = adjusted_rand_score(y_test, y_pred_km)
    nmi = normalized_mutual_info_score(y_test, y_pred_km)
    cacc = cluster_accuracy(y_test, y_pred_km)
    results["K-Means聚类"] = {"ARI": round(float(ari), 4), "NMI": round(float(nmi), 4),
                              "聚类准确率": round(float(cacc), 4)}
    print(f"      K-Means  ARI={ari:.4f}  NMI={nmi:.4f}  聚类准确率={cacc:.4f}")

    # ----------------------------- 4. 可视化 -----------------------------
    print("[4/5] 生成可视化图像 ...")
    # 4.1 各模型准确率/F1 对比柱状图
    sup_names = list(models.keys())
    accs = [results[n]["accuracy"] for n in sup_names]
    f1s = [results[n]["f1"] for n in sup_names]
    x = np.arange(len(sup_names)); w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, accs, w, label="准确率", color="#4C72B0")
    ax.bar(x + w / 2, f1s, w, label="加权 F1", color="#DD8452")
    for xi, v in zip(x - w / 2, accs):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    for xi, v in zip(x + w / 2, f1s):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(sup_names)
    ax.set_ylim(0, 1.05); ax.set_ylabel("得分"); ax.set_title("各机器学习模型分类结果对比")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_model_comparison.png"), dpi=150); plt.close(fig)

    # 4.2 最优模型（随机森林）混淆矩阵
    best_name = max(sup_names, key=lambda n: results[n]["accuracy"])
    best_mdl = models[best_name]
    y_pred_best = best_mdl.predict(X_test_s)
    plot_confusion(y_test, y_pred_best, f"{best_name} 混淆矩阵（22 类）", "fig_confusion_matrix.png")

    # 4.3 学习曲线（随机森林）
    train_sizes, tr_scores, va_scores = learning_curve(
        best_mdl, X_train_s, y_train, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 8),
        scoring="accuracy", random_state=RANDOM)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, tr_scores.mean(axis=1), "o-", label="训练准确率", color="#4C72B0")
    ax.plot(train_sizes, va_scores.mean(axis=1), "s-", label="交叉验证准确率", color="#DD8452")
    ax.fill_between(train_sizes, va_scores.mean(axis=1) - va_scores.std(axis=1),
                    va_scores.mean(axis=1) + va_scores.std(axis=1), alpha=0.2, color="#DD8452")
    ax.set_xlabel("训练样本数"); ax.set_ylabel("准确率"); ax.set_title(f"{best_name} 学习曲线")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_learning_curve.png"), dpi=150); plt.close(fig)

    # 4.4 特征重要性（随机森林 Top 20）
    imp = pd.Series(best_mdl.feature_importances_, index=cols[:-1]).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=imp.values, y=imp.index, ax=ax, color="#4C72B0")
    ax.set_title("随机森林特征重要性（Top 20）"); ax.set_xlabel("重要性")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig_feature_importance.png"), dpi=150); plt.close(fig)

    # 4.5 PCA 二维可视化（数据可分性 + KMeans 聚类结果）
    pca2 = PCA(n_components=2, random_state=RANDOM).fit(X_train_s)
    Xt2 = pca2.transform(X_test_s)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sc1 = axes[0].scatter(Xt2[:, 0], Xt2[:, 1], c=y_test, cmap="tab20", s=6, alpha=0.6)
    axes[0].set_title("PCA 二维投影（按真实类别着色）"); axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    axes[1].scatter(Xt2[:, 0], Xt2[:, 1], c=y_pred_km, cmap="tab20", s=6, alpha=0.6)
    axes[1].set_title("PCA 二维投影（按 K-Means 簇着色）"); axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig_pca_kmeans.png"), dpi=150); plt.close(fig)

    # ----------------------------- 5. 对最优方法做优化 -----------------------------
    print("[5/5] 对随机森林做优化（PCA 降维 / 特征选择 / 调参）...")
    opt = {"baseline": results[best_name].copy()}
    # 5.1 PCA 降维（保留 95% 方差）
    pca = PCA(n_components=0.95, random_state=RANDOM).fit(X_train_s)
    Xtr_pca = pca.transform(X_train_s); Xte_pca = pca.transform(X_test_s)
    rf_pca = RandomForestClassifier(n_estimators=100, random_state=RANDOM, n_jobs=-1).fit(Xtr_pca, y_train)
    opt["PCA降维"] = {"accuracy": round(accuracy_score(y_test, rf_pca.predict(Xte_pca)), 4),
                      "f1": round(f1_score(y_test, rf_pca.predict(Xte_pca), average="weighted"), 4),
                      "n_components": int(pca.n_components_)}
    print(f"      PCA 降维 -> {pca.n_components_} 维, acc={opt['PCA降维']['accuracy']}")

    # 5.2 特征选择（SelectKBest, 取 30 个）
    skb = SelectKBest(f_classif, k=30).fit(X_train_s, y_train)
    Xtr_skb = skb.transform(X_train_s); Xte_skb = skb.transform(X_test_s)
    rf_skb = RandomForestClassifier(n_estimators=100, random_state=RANDOM, n_jobs=-1).fit(Xtr_skb, y_train)
    opt["特征选择"] = {"accuracy": round(accuracy_score(y_test, rf_skb.predict(Xte_skb)), 4),
                       "f1": round(f1_score(y_test, rf_skb.predict(Xte_skb), average="weighted"), 4),
                       "k_features": 30}
    print(f"      特征选择 Top30 -> acc={opt['特征选择']['accuracy']}")

    # 5.3 网格搜索调参（在分层子样本上做 3 折 CV）
    sub_idx, _ = train_test_split(np.arange(len(X_train_s)), train_size=12000,
                                  stratify=y_train, random_state=RANDOM)
    gs = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM, n_jobs=-1),
        {"n_estimators": [200, 500], "max_depth": [None, 25], "min_samples_leaf": [1, 2]},
        cv=3, scoring="accuracy", n_jobs=-1, verbose=0)
    gs.fit(X_train_s[sub_idx], y_train[sub_idx])
    rf_best = gs.best_estimator_.fit(X_train_s, y_train)
    y_pred_opt = rf_best.predict(X_test_s)
    _clean = lambda v: int(v) if isinstance(v, np.integer) else (float(v) if isinstance(v, np.floating) else v)
    opt["调参后(最终)"] = {"accuracy": round(accuracy_score(y_test, y_pred_opt), 4),
                          "f1": round(f1_score(y_test, y_pred_opt, average="weighted"), 4),
                          "best_params": {k: _clean(v) for k, v in gs.best_params_.items()}}
    print(f"      调参后 -> acc={opt['调参后(最终)']['accuracy']}, best_params={gs.best_params_}")

    # 5.4 优化前后对比柱状图
    labels = ["基线\n随机森林", "+PCA\n降维", "+特征\n选择", "调参后\n(最终)"]
    acc_opt = [opt["baseline"]["accuracy"], opt["PCA降维"]["accuracy"],
               opt["特征选择"]["accuracy"], opt["调参后(最终)"]["accuracy"]]
    f1_opt = [opt["baseline"]["f1"], opt["PCA降维"]["f1"],
              opt["特征选择"]["f1"], opt["调参后(最终)"]["f1"]]
    xo = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xo, acc_opt, "o-", label="准确率", color="#4C72B0", linewidth=2)
    ax.plot(xo, f1_opt, "s-", label="加权 F1", color="#DD8452", linewidth=2)
    for xi, (a, f) in enumerate(zip(acc_opt, f1_opt)):
        # 准确率标签放在数据点下方、F1 标签放在数据点上方，避免相互重叠
        ax.text(xi, a - 0.022, f"{a:.3f}", ha="center", fontsize=9, color="#4C72B0")
        ax.text(xi, f + 0.012, f"{f:.3f}", ha="center", fontsize=9, color="#DD8452")
    ax.set_xticks(xo); ax.set_xticklabels(labels)
    ax.set_ylim(min(acc_opt) - 0.08, max(f1_opt) + 0.06)
    ax.set_ylabel("得分"); ax.set_title("随机森林优化前后效果对比"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig_optimization.png"), dpi=150); plt.close(fig)

    # 最优模型最终混淆矩阵
    plot_confusion(y_test, y_pred_opt, "优化后随机森林混淆矩阵（22 类）", "fig_confusion_matrix_opt.png")

    # ----------------------------- 保存结果 -----------------------------
    results["优化"] = {k: v for k, v in opt.items() if k != "baseline"}
    results["最优方法"] = best_name
    with open(os.path.join(RES_DIR, "metrics_task1.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, cls=NpEncoder)
    joblib.dump(rf_best, os.path.join(RES_DIR, "best_model.joblib"))

    # 优化对比表
    opt_df = pd.DataFrame([
        {"阶段": "基线随机森林", "accuracy": opt["baseline"]["accuracy"], "f1": opt["baseline"]["f1"]},
        {"阶段": "PCA降维", "accuracy": opt["PCA降维"]["accuracy"], "f1": opt["PCA降维"]["f1"]},
        {"阶段": "特征选择Top30", "accuracy": opt["特征选择"]["accuracy"], "f1": opt["特征选择"]["f1"]},
        {"阶段": "调参后(最终)", "accuracy": opt["调参后(最终)"]["accuracy"], "f1": opt["调参后(最终)"]["f1"]},
    ])
    opt_df.to_csv(os.path.join(RES_DIR, "optimization_comparison.csv"), index=False, encoding="utf-8-sig")

    print("=" * 70)
    print(f"完成！总耗时 {time.time() - t0:.1f}s")
    print(f"最优方法: {best_name}, 测试准确率 {opt['baseline']['accuracy']:.4f} -> 优化后 {opt['调参后(最终)']['accuracy']:.4f}")
    print(f"图像已保存到 figures/, 指标已保存到 results/ 和 data/")


if __name__ == "__main__":
    main()
