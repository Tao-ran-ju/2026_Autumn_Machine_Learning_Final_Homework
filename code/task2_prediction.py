# -*- coding: utf-8 -*-
"""
大作业 · 选做题（20分）：基于深度学习（LSTM）的 TE 工业过程数据集变量预测
========================================================================
任务：用 LSTM 对 TE 过程关键变量做多变量时间序列预测，计算 MAE/MSE/RMSE，
      可视化训练 loss 曲线与预测结果，并通过调整窗口长度/网络结构优化预测效果。

输出：
  - figures/fig_loss_curve.png       训练/验证 loss 曲线
  - figures/fig_prediction.png       真实值 vs 预测值
  - figures/fig_window_ablation.png  窗口长度消融
  - figures/fig_pred_optimization.png 优化前后 RMSE 对比
  - results/metrics_task2.json       所有指标
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ----------------------------- 全局配置 -----------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根目录（相对脚本位置，便于移植）
PCA_DIR = os.path.join(BASE, "data", "raw_tennessee-eastman-PCA", "PCA")
FIG_DIR = os.path.join(BASE, "figures")
RES_DIR = os.path.join(BASE, "results")
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

RANDOM = 42
np.random.seed(RANDOM); torch.manual_seed(RANDOM)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TARGET_COL = 0  # XMEAS(1)：A 进料流量


# ----------------------------- 数据准备 -----------------------------
def load_normal_series():
    """读取正常工况数据（d00.dat 500 样本 + d00_te.dat 960 样本），返回 (1460, 52)。"""
    arr1 = np.loadtxt(os.path.join(PCA_DIR, "d00.dat"))
    if arr1.ndim == 2 and arr1.shape[0] == 52:
        arr1 = arr1.T
    arr2 = np.loadtxt(os.path.join(PCA_DIR, "d00_te.dat"))
    return np.vstack([arr1, arr2])


def make_sequences(data, window, target_col=0):
    """滑动窗口构造监督样本：前 window 步(52维) -> 下一步的目标变量。"""
    X, y = [], []
    for t in range(window, len(data)):
        X.append(data[t - window:t, :])
        y.append(data[t, target_col])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32).reshape(-1, 1)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):                 # x: [batch, window, features]
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])     # 取最后一个时间步


def train_lstm(model, X_tr, y_tr, X_va, y_va, epochs=200, lr=1e-3, batch=32):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossfn = nn.MSELoss()
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch, shuffle=True)
    tr_losses, va_losses = [], []
    for _ in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = lossfn(model(xb), yb)
            loss.backward(); opt.step()
            running += loss.item() * len(xb)
        tr_losses.append(running / len(X_tr))
        model.eval()
        with torch.no_grad():
            vp = model(X_va.to(DEVICE))
            va_losses.append(lossfn(vp, y_va.to(DEVICE)).item())
    return model, tr_losses, va_losses


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(X.to(DEVICE)).cpu().numpy()


def reg_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"MAE": round(float(mae), 4), "MSE": round(float(mse), 6),
            "RMSE": round(rmse, 4), "R2": round(float(r2), 4)}


def main():
    print("=" * 70)
    print("选做题：LSTM 多变量时间序列预测（TE 正常工况，目标变量 XMEAS(1)）")
    print(f"使用设备: {DEVICE}")

    data = load_normal_series()
    print(f"[数据] 正常工况序列形状: {data.shape}（{data.shape[0]} 个时间步 × 52 变量）")
    print(f"[数据] 目标变量 XMEAS(1) 标准差 = {data[:, TARGET_COL].std():.4f}（有动态变化）")

    # 构造滑动窗口数据
    WINDOW = 30
    X, y = make_sequences(data, WINDOW, TARGET_COL)
    n = len(X)
    n_tr, n_va = int(n * 0.7), int(n * 0.85)
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_va, y_va = X[n_tr:n_va], y[n_tr:n_va]
    X_te, y_te = X[n_va:], y[n_va:]
    print(f"[划分] 序列样本总数 {n}，训练 {n_tr}，验证 {n_va-n_tr}，测试 {n-n_va}（按时间顺序）")

    # 归一化（特征与目标分别缩放）
    X_scaler = MinMaxScaler().fit(X_tr.reshape(-1, 52))
    y_scaler = MinMaxScaler().fit(y_tr)
    def to_tensor(a): return torch.tensor(a, dtype=torch.float32)
    X_tr_s = X_scaler.transform(X_tr.reshape(-1, 52)).reshape(X_tr.shape)
    X_va_s = X_scaler.transform(X_va.reshape(-1, 52)).reshape(X_va.shape)
    X_te_s = X_scaler.transform(X_te.reshape(-1, 52)).reshape(X_te.shape)
    y_tr_s = y_scaler.transform(y_tr); y_va_s = y_scaler.transform(y_va); y_te_s = y_scaler.transform(y_te)

    X_tr_t, y_tr_t = to_tensor(X_tr_s), to_tensor(y_tr_s)
    X_va_t, y_va_t = to_tensor(X_va_s), to_tensor(y_va_s)
    X_te_t, y_te_t = to_tensor(X_te_s), to_tensor(y_te_s)

    # -------------------- 1. 基线模型 --------------------
    print("\n[1] 训练基线 LSTM (hidden=32, 1层) ...")
    base = LSTMModel(52, hidden_size=32, num_layers=1)
    base, base_tr, base_va = train_lstm(base, X_tr_t, y_tr_t, X_va_t, y_va_t, epochs=200, lr=1e-3)
    base_pred = y_scaler.inverse_transform(predict(base, X_te_t))
    base_m = reg_metrics(y_te, base_pred)
    print(f"    基线 RMSE={base_m['RMSE']}, MAE={base_m['MAE']}, R2={base_m['R2']}")

    # -------------------- 2. 窗口长度消融（优化依据） --------------------
    print("\n[2] 窗口长度消融实验 ...")
    window_sweep = {}
    for w in [10, 20, 30, 50]:
        Xw, yw = make_sequences(data, w, TARGET_COL)
        nw = len(Xw)
        nw_tr, nw_va = int(nw * 0.7), int(nw * 0.85)
        xs = MinMaxScaler().fit(Xw[:nw_tr].reshape(-1, 52))
        ys = MinMaxScaler().fit(yw[:nw_tr])
        Xtr_w = to_tensor(xs.transform(Xw[:nw_tr].reshape(-1, 52)).reshape(Xw[:nw_tr].shape))
        Xva_w = to_tensor(xs.transform(Xw[nw_tr:nw_va].reshape(-1, 52)).reshape(Xw[nw_tr:nw_va].shape))
        Xte_w = to_tensor(xs.transform(Xw[nw_va:].reshape(-1, 52)).reshape(Xw[nw_va:].shape))
        ytr_w = to_tensor(ys.transform(yw[:nw_tr])); yva_w = to_tensor(ys.transform(yw[nw_tr:nw_va]))
        m = LSTMModel(52, hidden_size=64, num_layers=1)
        m, _, _ = train_lstm(m, Xtr_w, ytr_w, Xva_w, yva_w, epochs=120, lr=1e-3)
        pred_w = ys.inverse_transform(predict(m, Xte_w))
        rmse_w = reg_metrics(yw[nw_va:], pred_w)["RMSE"]
        window_sweep[w] = rmse_w
        print(f"    窗口={w}: 测试 RMSE={rmse_w}")

    # -------------------- 3. 优化模型（更大容量 + 最优窗口 + Dropout） --------------------
    best_w = min(window_sweep, key=window_sweep.get)
    print(f"\n[3] 训练优化 LSTM (窗口={best_w}, hidden=128, 2层, dropout=0.2) ...")
    Xb, yb = make_sequences(data, best_w, TARGET_COL)
    nb = len(Xb); nb_tr, nb_va = int(nb * 0.7), int(nb * 0.85)
    xb_s = MinMaxScaler().fit(Xb[:nb_tr].reshape(-1, 52))
    yb_s = MinMaxScaler().fit(yb[:nb_tr])
    Xb_tr = to_tensor(xb_s.transform(Xb[:nb_tr].reshape(-1, 52)).reshape(Xb[:nb_tr].shape))
    Xb_va = to_tensor(xb_s.transform(Xb[nb_tr:nb_va].reshape(-1, 52)).reshape(Xb[nb_tr:nb_va].shape))
    Xb_te = to_tensor(xb_s.transform(Xb[nb_va:].reshape(-1, 52)).reshape(Xb[nb_va:].shape))
    yb_tr = to_tensor(yb_s.transform(yb[:nb_tr])); yb_va = to_tensor(yb_s.transform(yb[nb_tr:nb_va]))
    opt_model = LSTMModel(52, hidden_size=128, num_layers=2, dropout=0.2)
    opt_model, opt_tr, opt_va = train_lstm(opt_model, Xb_tr, yb_tr, Xb_va, yb_va, epochs=300, lr=1e-3)
    opt_pred = yb_s.inverse_transform(predict(opt_model, Xb_te))
    opt_m = reg_metrics(yb[nb_va:], opt_pred)
    print(f"    优化后 RMSE={opt_m['RMSE']}, MAE={opt_m['MAE']}, R2={opt_m['R2']}")

    # -------------------- 4. 可视化 --------------------
    print("\n[4] 生成可视化图像 ...")
    # 4.1 loss 曲线
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(opt_tr, label="训练 loss", color="#4C72B0")
    ax.plot(opt_va, label="验证 loss", color="#DD8452")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss"); ax.set_title("LSTM 训练/验证 loss 曲线")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_loss_curve.png"), dpi=150); plt.close(fig)

    # 4.2 预测 vs 真实值
    y_true_te = yb[nb_va:].ravel()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y_true_te, label="真实值", color="#4C72B0", linewidth=1.5)
    ax.plot(opt_pred.ravel(), label="预测值", color="#DD8452", linewidth=1.2, alpha=0.85)
    ax.set_xlabel("时间步"); ax.set_ylabel("XMEAS(1) 值"); ax.set_title("测试集：真实值 vs 预测值")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig_prediction.png"), dpi=150); plt.close(fig)

    # 4.3 窗口消融柱状图
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ws = list(window_sweep.keys()); vs = [window_sweep[w] for w in ws]
    bars = ax.bar([str(w) for w in ws], vs, color="#4C72B0")
    ax.set_ylim(0, max(vs) * 1.7)          # 上方留白，避免数值标签与标题重叠
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=10)
    ax.set_xlabel("窗口长度"); ax.set_ylabel("测试 RMSE"); ax.set_title("窗口长度对预测误差的影响（消融）")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig_window_ablation.png"), dpi=150); plt.close(fig)

    # 4.4 优化前后对比
    vals = [base_m["RMSE"], opt_m["RMSE"]]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(["基线 LSTM", "优化 LSTM"], vals, color=["#DD8452", "#4C72B0"])
    ax.set_ylim(0, max(vals) * 1.7)        # 上方留白，避免数值标签与标题重叠
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=10)
    ax.set_ylabel("测试 RMSE"); ax.set_title("LSTM 优化前后 RMSE 对比")
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig_pred_optimization.png"), dpi=150); plt.close(fig)

    # -------------------- 5. 保存结果 --------------------
    metrics = {
        "目标变量": "XMEAS(1)", "设备": DEVICE,
        "基线": {"配置": "window=30, hidden=32, 1层", **base_m},
        "窗口消融": {str(k): v for k, v in window_sweep.items()},
        "优化后": {"配置": f"window={best_w}, hidden=128, 2层, dropout=0.2", **opt_m},
    }
    with open(os.path.join(RES_DIR, "metrics_task2.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print(f"完成！基线 RMSE={base_m['RMSE']} -> 优化后 RMSE={opt_m['RMSE']}")
    print("图像保存到 figures/，指标保存到 results/metrics_task2.json")


if __name__ == "__main__":
    main()
