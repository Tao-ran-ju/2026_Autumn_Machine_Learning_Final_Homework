# -*- coding: utf-8 -*-
"""
根据 results/*.json 与 figures/*.png 自动生成 Word 实验报告。
"""
import os
import json
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根目录（相对脚本位置，便于移植）
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
OUT = os.path.join(BASE, "实验报告.docx")


def set_font(run, name="宋体", size=12, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_heading(doc, text, level=1):
    p = doc.add_heading("", level=level)
    run = p.add_run(text)
    set_font(run, name="微软雅黑", size={0: 22, 1: 16, 2: 14, 3: 12}.get(level, 12),
             bold=True, color=(0x1F, 0x3B, 0x73))
    return p


def add_para(doc, text, size=12, indent=True, bold=False):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    run = p.add_run(text)
    set_font(run, name="宋体", size=size, bold=bold)
    return p


def add_image(doc, path, width=6.2, caption=None):
    if not os.path.exists(path):
        return
    doc.add_picture(path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(caption)
        set_font(r, name="宋体", size=10, color=(0x55, 0x55, 0x55))


def add_table(doc, header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        r = hdr[i].paragraphs[0].add_run(str(h))
        set_font(r, name="微软雅黑", size=10.5, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            set_font(r, name="宋体", size=10.5)
    return t


def main():
    t1 = json.load(open(os.path.join(RES, "metrics_task1.json"), encoding="utf-8"))
    t2 = json.load(open(os.path.join(RES, "metrics_task2.json"), encoding="utf-8"))

    doc = Document()
    # 页面标题
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("机器学习大作业实验报告")
    set_font(r, name="微软雅黑", size=26, bold=True, color=(0x1F, 0x3B, 0x73))
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("基于多类机器学习与深度学习的 TE 工业过程数据分类与预测")
    set_font(r, name="微软雅黑", size=15, bold=True, color=(0x33, 0x33, 0x33))
    for line in ["姓名：____________    学号：____________    班级：____________",
                 "课程：机器学习实验        日期：2026 年 12 月"]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(line); set_font(r, name="宋体", size=12)
    doc.add_paragraph()

    # ---------- 一、数据集背景 ----------
    add_heading(doc, "一、数据集背景", 1)
    add_para(doc, "本次实验选用田纳西-伊斯曼（Tennessee Eastman, TE）化工过程数据集。TE 过程是 "
                  "Downs & Vogel 于 1993 年提出的标准化工仿真基准，广泛用于过程监控、故障检测与诊断研究。"
                  "该过程包含反应器、冷凝器、气液分离器、汽提塔和压缩机等主要单元。")
    add_para(doc, "每个采样时刻包含 52 个过程变量，其中 XMEAS(1)~XMEAS(41) 为 41 个测量变量（流量、"
                  "压力、温度、液位、组分等），XMV(1)~XMV(11) 为 11 个操纵变量（阀门开度、设定值等）。")
    add_para(doc, "数据集共包含 22 类运行状态：1 类正常工况（标签 0）与 21 类人为引入的故障工况"
                  "（标签 1~21，如进料配比扰动、温度扰动、阀门卡滞等）。原始数据以 .dat 文件形式提供，"
                  "每个故障的训练文件含 480 个样本、测试文件含 960 个样本。")
    add_para(doc, "本实验将原始 .dat 文件读取、合并为完整的 22 类样本集后，按 75% : 25% 的比例、"
                  "采用分层抽样（stratify）划分为训练集与测试集，并对特征做标准化处理，用于后续建模。")

    # ---------- 二、方法概述 ----------
    add_heading(doc, "二、方法概述", 1)
    add_para(doc, "必做题（分类）采用 4 类有监督方法与 1 类无监督方法：", bold=True)
    add_para(doc, "（1）逻辑回归（Logistic Regression）：线性判别模型，通过 softmax/多元逻辑函数对多类"
                  "概率建模，训练高效、可解释性强。")
    add_para(doc, "（2）随机森林（Random Forest）：集成学习方法，通过对多个决策树的结果投票，"
                  "具有较强的非线性拟合能力与抗过拟合能力。")
    add_para(doc, "（3）支持向量机（SVM）：通过核函数（本实验采用 RBF 核）将数据映射到高维空间，"
                  "寻找最大间隔超平面进行分类。")
    add_para(doc, "（4）K 近邻（KNN）：基于实例的方法，按特征空间中最近的 K 个样本投票分类。")
    add_para(doc, "（5）K-Means 聚类（无监督）：在无标签条件下将样本划分为 22 个簇，用于与有监督方法"
                  "对比，采用调整兰德指数（ARI）、归一化互信息（NMI）与聚类准确率评估。")
    add_para(doc, "选做题（预测）采用长短期记忆网络（LSTM）：", bold=True)
    add_para(doc, "LSTM 通过门控机制（输入门、遗忘门、输出门）建模长时间依赖，适合处理过程变量的"
                  "时间序列。本实验以滑动窗口构造监督样本，用前 w 个时间步的 52 维过程变量预测下一时刻"
                  "目标变量 XMEAS(1) 的取值。")

    # ---------- 三、实验过程 ----------
    add_heading(doc, "三、实验过程", 1)
    add_para(doc, "1. 数据预处理：读取 22 个故障的训练文件 d00.dat~d21.dat 与测试文件 d00_te.dat~"
                  "d21_te.dat；对以转置形式存储的正常工况文件做转置还原；合并得到 52 维特征与 22 类标签；"
                  "使用 StandardScaler 标准化特征，消除量纲差异。")
    add_para(doc, "2. 模型构建与训练：分别训练逻辑回归、随机森林、SVM、KNN 四种分类器；训练 K-Means "
                  "聚类器用于无监督对比；训练 LSTM 网络用于选做部分的变量预测（使用 GPU 加速）。")
    add_para(doc, "3. 评估：分类任务计算准确率、精确率、召回率、F1 值与混淆矩阵；预测任务计算 "
                  "MAE、MSE、RMSE 与 R²，并可视化训练过程与结果。")

    # ---------- 四、结果展示 ----------
    add_heading(doc, "四、结果展示", 1)
    add_heading(doc, "4.1 必做题：TE 故障分类结果", 2)
    sup = ["逻辑回归", "随机森林", "SVM(RBF)", "K近邻"]
    add_table(doc, ["方法", "准确率", "精确率", "召回率", "F1"],
              [[n, t1[n]["accuracy"], t1[n]["precision"], t1[n]["recall"], t1[n]["f1"]] for n in sup])
    add_para(doc, "表1  各机器学习模型分类指标对比（22 类）", size=10)
    doc.add_paragraph()

    km = t1["K-Means聚类"]
    add_table(doc, ["无监督方法", "ARI", "NMI", "聚类准确率"],
              [["K-Means", km["ARI"], km["NMI"], km["聚类准确率"]]])
    add_para(doc, "表2  K-Means 无监督聚类评估", size=10)
    doc.add_paragraph()

    add_image(doc, os.path.join(FIG, "fig_model_comparison.png"), 6.2, "图1  各模型分类结果对比")
    add_image(doc, os.path.join(FIG, "fig_confusion_matrix.png"), 6.4,
              f"图2  最优模型（{t1['最优方法']}）混淆矩阵")
    add_image(doc, os.path.join(FIG, "fig_learning_curve.png"), 6.0, "图3  随机森林学习曲线")
    add_image(doc, os.path.join(FIG, "fig_feature_importance.png"), 6.0, "图4  随机森林特征重要性（Top20）")
    add_image(doc, os.path.join(FIG, "fig_pca_kmeans.png"), 6.8, "图5  PCA 二维投影与 K-Means 聚类结果")

    add_heading(doc, "4.2 选做题：TE 变量预测结果", 2)
    b = t2["基线"]; o = t2["优化后"]
    add_table(doc, ["模型", "配置", "MAE", "MSE", "RMSE", "R²"],
              [["基线 LSTM", b["配置"], b["MAE"], b["MSE"], b["RMSE"], b["R2"]],
               ["优化 LSTM", o["配置"], o["MAE"], o["MSE"], o["RMSE"], o["R2"]]])
    add_para(doc, "表3  LSTM 预测结果对比", size=10)
    doc.add_paragraph()
    add_image(doc, os.path.join(FIG, "fig_loss_curve.png"), 6.0, "图6  LSTM 训练/验证 loss 曲线")
    add_image(doc, os.path.join(FIG, "fig_prediction.png"), 6.4, "图7  测试集真实值与预测值对比")

    # ---------- 五、优化 ----------
    add_heading(doc, "五、方法优化", 1)
    add_heading(doc, "5.1 随机森林优化（必做）", 2)
    add_para(doc, "选择分类表现最优的随机森林进行优化，依次引入 PCA 降维、特征选择与网格搜索调参，"
                  "各阶段测试集指标如下：")
    opt_rows = []
    base_acc = t1["优化"]["baseline"]["accuracy"] if "baseline" in t1["优化"] else \
        t1["随机森林"]["accuracy"]
    # 从 optimization_comparison.csv 读取更可靠
    import csv
    opt_rows = []
    with open(os.path.join(RES, "optimization_comparison.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            opt_rows.append([row["阶段"], row["accuracy"], row["f1"]])
    add_table(doc, ["优化阶段", "准确率", "F1"], opt_rows)
    add_para(doc, "表4  随机森林优化前后对比", size=10)
    doc.add_paragraph()
    add_para(doc, "结果表明：PCA 降维（保留 95% 方差）后精度明显下降，这是因为 TE 过程的故障判别"
                  "信息主要分布在低方差方向上，PCA 按方差大小筛选主成分会丢弃这部分关键信息；"
                  "特征选择同样略有损失，说明 52 维原始特征整体均具有判别价值。相比之下，网格搜索"
                  "调参（增加决策树数量并限制叶子节点最小样本数）带来了稳定的精度提升。")
    add_image(doc, os.path.join(FIG, "fig_optimization.png"), 6.0, "图8  随机森林优化前后效果对比")
    add_image(doc, os.path.join(FIG, "fig_confusion_matrix_opt.png"), 6.4, "图9  优化后随机森林混淆矩阵")

    add_heading(doc, "5.2 LSTM 优化（选做）", 2)
    add_para(doc, "通过窗口长度消融实验确定最优滑动窗口，并增大网络容量、引入 Dropout 正则化，"
                  f"测试集 RMSE 由基线的 {b['RMSE']} 降至优化后的 {o['RMSE']}，说明优化有效。")
    add_image(doc, os.path.join(FIG, "fig_window_ablation.png"), 6.0, "图10  窗口长度消融实验")
    add_image(doc, os.path.join(FIG, "fig_pred_optimization.png"), 5.5, "图11  LSTM 优化前后 RMSE 对比")

    # ---------- 六、总结 ----------
    add_heading(doc, "六、总结", 1)
    add_para(doc, f"本实验完成了 TE 工业过程数据集的分类与预测两大任务。在分类任务中，"
                  f"对比了逻辑回归、随机森林、SVM 与 KNN 四种方法，其中随机森林表现最优，"
                  f"测试准确率达 {t1['随机森林']['accuracy']}。对随机森林分别尝试 PCA 降维、特征选择与"
                  f"网格搜索调参：PCA 降维与特征选择因损失了故障判别信息而使精度有所下降，"
                  f"而网格搜索调参使准确率提升至 {opt_rows[-1][1]}。K-Means 无监督聚类的 ARI 为 "
                  f"{km['ARI']}，表明有监督方法在该任务上更具优势。在预测任务中，LSTM 网络取得了 "
                  f"RMSE = {o['RMSE']} 的预测精度，且优化后误差进一步下降。")
    add_para(doc, "实验不足与改进方向：（1）部分故障类型样本间的特征差异较小，可尝试引入故障机理"
                  "特征或更深层的特征提取；（2）可进一步尝试 XGBoost、卷积神经网络等模型；（3）预测任务"
                  "可扩展为多步预测或异常检测。")
    add_para(doc, "通过本次实验，深入理解了机器学习分类、聚类与深度学习时间序列预测的完整流程，"
                  "掌握了数据预处理、模型评估、可视化与调参优化的方法。")

    doc.save(OUT)
    print("报告已生成:", OUT)


if __name__ == "__main__":
    main()
