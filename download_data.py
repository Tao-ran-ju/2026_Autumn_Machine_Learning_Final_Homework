# -*- coding: utf-8 -*-
"""
下载 TE（Tennessee Eastman）过程原始数据集。

本仓库不内置第三方原始数据（体积较大），运行本脚本会把原始 .dat 数据
克隆到 data/raw_tennessee-eastman-PCA/ 目录，供以下脚本使用：
    - code/task1_classification.py
    - code/task2_prediction.py

数据来源（GitHub 镜像，含 d00.dat ~ d21.dat 与 d00_te.dat ~ d21_te.dat）：
    https://github.com/qiuruiyu/tennessee-eastman-PCA
"""
import os
import shutil
import subprocess
import sys

REPO_URL = "https://github.com/qiuruiyu/tennessee-eastman-PCA.git"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "data", "raw_tennessee-eastman-PCA")


def main():
    if os.path.isdir(os.path.join(DEST, "PCA")):
        print("原始数据已存在：", DEST)
        return

    print("正在下载原始 TE 数据集 ...")
    cmd = ["git", "clone", "--depth", "1", REPO_URL, DEST]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("下载失败，请手动执行：", " ".join(cmd), file=sys.stderr)
        sys.exit(1)

    # 删除克隆自带的 .git，避免被当作嵌套子模块
    gitdir = os.path.join(DEST, ".git")
    if os.path.isdir(gitdir):
        shutil.rmtree(gitdir, ignore_errors=True)

    print("完成：", DEST)


if __name__ == "__main__":
    main()
