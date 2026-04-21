import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os  # 用来解决路径问题

def plot_loss(loss_dict):
    """
    loss_dict = {
        "BGD": [...],
        "SGD": [...],
        "Mini-batch": [...]
    }
    """
    
    plt.figure()
    for name, losses in loss_dict.items():
        plt.plot(losses, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    
    plt.show()
    #plt.pause(0.1)


def plot_prediction(y_true, y_pred, title):
    
    plt.figure()
    plt.scatter(y_true, y_pred)
    plt.xlabel("True Price")
    plt.ylabel("Predicted Price")
    plt.title(title)

    # 对角线
    min_val = min(y_true)
    max_val = max(y_true)
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')

    
    plt.show()
    #plt.pause(0.1)

def load_data(path):
    df = pd.read_csv(path)
    X = df[["x1", "x2", "x3", "x4"]].values
    y = df["y"].values
    return X, y


def add_bias(X):
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])


def compute_loss(X, y, beta):
    """均方误差"""
    pred = X @ beta
    return np.mean((pred - y) ** 2)


# =========================
# 1️⃣ 批量梯度下降
# =========================
def batch_gradient_descent(X, y, lr=1e-3, epochs=1000):
    beta = np.zeros(X.shape[1])
    loss_history = []

    n = X.shape[0]

    for epoch in range(epochs):
        """
        批量梯度下降
        TODO: 学生需要实现这里
        """
        # ====== 学生作业区域 ======
        # 梯度
        pred = X @ beta
        error = pred - y
        grad = (2 / n) * X.T @ error

        # 更新
        beta = beta - lr * grad
    
        # ====== 新增（不用删）======
        loss = compute_loss(X, y, beta)
        loss_history.append(loss)

    return beta, loss_history

# =========================
# 2️⃣ 随机梯度下降
# =========================
def stochastic_gradient_descent(X, y, lr=1e-3, epochs=10):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    for epoch in range(epochs):
        for i in range(n):
            xi = X[i]
            yi = y[i]

            """
            随机梯度下降
            TODO: 学生需要实现这里
            """

            # ====== 学生作业区域 ======
            # 梯度（单样本）
            pred = xi @ beta
            error = pred - yi
            grad = 2 * xi * error

            # 更新
            beta = beta - lr * grad

        # 每轮记录一次loss
        loss_history.append(compute_loss(X, y, beta))

    return beta, loss_history


# =========================
# 3️⃣ 小批量梯度下降
# =========================
def mini_batch_gradient_descent(X, y, lr=1e-3, epochs=100, batch_size=16):
    beta = np.zeros(X.shape[1])
    n = X.shape[0]
    loss_history = []

    for epoch in range(epochs):
        """
        小批量梯度下降
        """
        indices = np.random.permutation(n)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(0, n, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]

            pred = X_batch @ beta
            error = pred - y_batch
            grad = (2 / batch_size) * X_batch.T @ error

            beta = beta - lr * grad

        loss_history.append(compute_loss(X, y, beta))

    return beta, loss_history


def main():
    # ✅ 修复路径问题（这就是你一直报错的根源！）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, "house_data.csv")
    X, y = load_data(csv_path)

    """
    对X的特征进行归一化
    TODO: 学生需要实现这里
    """
    # ====== 学生作业区域：Z-score 标准化 ======
    def z_score_normalize(X):
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std[std == 0] = 1  # 避免除以0
        return (X - mean) / std

    X = z_score_normalize(X)
    
    X = add_bias(X)

    loss_dict = {}

    print("=== 批量梯度下降 ===")
    beta_bgd, loss_bgd = batch_gradient_descent(X, y)
    loss_dict["BGD"] = loss_bgd
    
    print("=== 随机梯度下降 ===")
    beta_sgd, loss_sgd = stochastic_gradient_descent(X, y)
    loss_dict["SGD"] = loss_sgd

    print("=== 小批量梯度下降 ===")
    beta_mgd, loss_mgd = mini_batch_gradient_descent(X, y)
    loss_dict["Mini-batch"] = loss_mgd

    # ====== 损失可视化 ======
    plot_loss(loss_dict)
    
    # ====== 预测结果可视化 ======
    plot_prediction(y, X @ beta_bgd, "BGD Prediction")
    plot_prediction(y, X @ beta_sgd, "SGD Prediction")
    plot_prediction(y, X @ beta_mgd, "Mini-batch Prediction")

    # ====== 预测结果的量化误差 ======
    def mse(y_true, y_pred):
        return np.mean((y_true - y_pred)**2)
    def rmse(y_true, y_pred):
        return np.sqrt(mse(y_true, y_pred))
    def mae(y_true, y_pred):
        return np.mean(np.abs(y_true - y_pred))

    # BGD
    y_pred_bgd = X @ beta_bgd
    mse_bgd = mse(y, y_pred_bgd)
    rmse_bgd = rmse(y, y_pred_bgd)
    mae_bgd = mae(y, y_pred_bgd)

    print(f"\nBGD MSE: {mse_bgd:.2f}")
    print(f"BGD RMSE: {rmse_bgd:.2f}")
    print(f"BGD MAE: {mae_bgd:.2f}")

    # SGD
    y_pred_sgd = X @ beta_sgd
    mse_sgd = mse(y, y_pred_sgd)
    rmse_sgd = rmse(y, y_pred_sgd)
    mae_sgd = mae(y, y_pred_sgd)

    print(f"\nSGD MSE: {mse_sgd:.2f}")
    print(f"SGD RMSE: {rmse_sgd:.2f}")
    print(f"SGD MAE: {mae_sgd:.2f}")

    # Mini-batch
    y_pred_mgd = X @ beta_mgd
    mse_mgd = mse(y, y_pred_mgd)
    rmse_mgd = rmse(y, y_pred_mgd)
    mae_mgd = mae(y, y_pred_mgd)

    print(f"\nMGD MSE: {mse_mgd:.2f}")
    print(f"MGD RMSE: {rmse_mgd:.2f}")
    print(f"MGD MAE: {mae_mgd:.2f}")

if __name__ == "__main__":
    main()