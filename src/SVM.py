from __future__ import annotations

from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_preprocess import fill_missing, one_hot_align


def find_label_column(df: pd.DataFrame) -> str:
    """自动识别标签列名，兼容常见二分类数据命名。"""
    for cand in ["2urvived", "label", "target", "y"]:
        if cand in df.columns:
            return cand
    raise ValueError("No label column found. Expected one of: 2urvived, label, target, y")


def main() -> None:
    # 1) 解析项目路径并定位数据文件
    base_dir = Path(__file__).resolve().parent
    project_root = base_dir.parent
    train_path = project_root / "data" / "titanic" / "train.csv"
    test_path = project_root / "data" / "titanic" / "test.csv"

    # 若训练/测试数据缺失，直接报错并终止
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Missing Titanic train/test data under data/titanic")

    # 2) 读取原始数据
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # 3) 切分特征与标签
    label_col = find_label_column(train_df)
    if label_col not in test_df.columns:
        raise ValueError(f"Test data must include label column: {label_col}")

    # 4) 调用公共预处理模块：缺失填补 + One-Hot 对齐
    train_df, test_df = fill_missing(train_df, test_df)
    train_df, test_df = one_hot_align(train_df, test_df, label_col=label_col)

    x_train = train_df.drop(columns=[label_col], errors="ignore")
    x_test = test_df.drop(columns=[label_col], errors="ignore")
    y_train = pd.to_numeric(train_df[label_col], errors="coerce").fillna(0).astype(int).to_numpy()
    y_test = pd.to_numeric(test_df[label_col], errors="coerce").fillna(0).astype(int).to_numpy()

    # 5) 数值化与缺失值处理
    x_train = x_train.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    x_test = x_test.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # 6) 标准化：仅在训练集上拟合，再作用于测试集
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # 7) 训练 SVM 模型（RBF 核）
    model = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=42)
    model.fit(x_train, y_train)

    # 8) 评估训练/测试准确率
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    # 9) 准备输出目录
    models_dir = project_root / "models"
    results_dir = project_root / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 10) 保存模型参数，便于后续直接加载做推理
    date_tag = datetime.now().strftime("%Y%m%d")
    model_path = models_dir / f"svm_titanic_{date_tag}.pkl"
    joblib.dump({"scaler": scaler, "model": model, "label_col": label_col}, model_path)

    # 11) 输出评估报告
    report_path = results_dir / "svm_titanic_metrics.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"train_accuracy={train_acc:.6f}\n")
        f.write(f"test_accuracy={test_acc:.6f}\n")
        f.write(f"model_path={model_path}\n")

    # 12) 计算并保存混淆矩阵（图片 + CSV）
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    cm_path = results_dir / "svm_titanic_confusion_matrix.csv"
    cm_df = pd.DataFrame(
        cm,
        index=["true_0", "true_1"],
        columns=["pred_0", "pred_1"],
    )
    cm_df.to_csv(cm_path, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1]).plot(
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("SVM Titanic Confusion Matrix")
    fig.tight_layout()
    cm_fig_path = results_dir / "svm_titanic_confusion_matrix.png"
    fig.savefig(cm_fig_path, dpi=160)
    plt.close(fig)

    print(f"SVM train accuracy: {train_acc:.4f}")
    print(f"SVM test accuracy: {test_acc:.4f}")
    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {report_path}")
    print(f"Confusion matrix saved to: {cm_path}")
    print(f"Confusion matrix plot saved to: {cm_fig_path}")


if __name__ == "__main__":
    main()
