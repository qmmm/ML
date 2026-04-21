import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
def load_data(path):
    df = pd.read_csv(path)
    X = df[["x1", "x2", "x3", "x4"]].values
    y = df["y"].values
    return X, y


def add_bias(X):
    """增加偏置项"""
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def least_squares(X, y):
    """
    最小二乘法求解（闭式解）
    公式：beta = (X.T @ X)⁻¹ @ X.T @ y
    """
    # ====== 已实现 ======
    beta = np.linalg.inv(X.T @ X) @ X.T @ y
    return beta
#1111111111111111111111111111111


def plot_prediction(y_true, y_pred, out_path):
    # ====== 绘图已实现 ======
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, color='blue', label='Prediction')
    
    # 绘制 y=x 参考线
    min_val = np.min(y_true)
    max_val = np.max(y_true)
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='y=x')
    
    plt.xlabel('True Value')
    plt.ylabel('Predicted Value')
    plt.title('Least Squares Prediction')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def main():
    base_dir = Path(__file__).resolve().parent
    project_root = base_dir.parent
    csv_path = project_root / "data" / "house" / "house_data.csv"
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    X, y = load_data(str(csv_path))

    """
    特征归一化（Z-score 标准化）
    """
    # ====== 已实现 ======
    def z_score_normalize(X):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = 1  # 防止除0
        return (X - mean) / std

    X = z_score_normalize(X)
    
    X = add_bias(X)
    beta = least_squares(X, y)

    print("最小二乘法求解参数 beta：\n", beta)
    
    # ====== 可视化 ======
    y_pred = X @ beta
    out_path = results_dir / "linear_regression_fit.jpg"
    plot_prediction(y, y_pred, out_path)
    print(f"拟合图已保存: {out_path}")

if __name__ == "__main__":
    main()