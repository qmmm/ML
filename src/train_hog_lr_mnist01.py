from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_hog_features(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """从 data_dir/0 和 data_dir/1 读取图片，并提取 HOG 特征。

    返回:
    - x: 形状为 (样本数, 特征维度) 的特征矩阵
    - y: 形状为 (样本数,) 的标签向量，标签只包含 0 和 1
    """
    features: list[np.ndarray] = []
    labels: list[int] = []
    # 支持常见图片格式，方便你后续替换数据源。
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")

    # 约定目录名就是类别名：0 文件夹存数字 0，1 文件夹存数字 1。
    for label in (0, 1):
        class_dir = data_dir / str(label)
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        image_paths: list[Path] = []
        for ext in exts:
            image_paths.extend(sorted(class_dir.glob(ext)))

        if not image_paths:
            raise ValueError(f"No images found in {class_dir}")

        for image_path in image_paths:
            # 统一转成灰度图，保证输入通道一致。
            img = Image.open(image_path).convert("L")
            # 像素归一化到 [0,1]，更利于数值稳定。
            arr = np.asarray(img, dtype=np.float32) / 255.0

            # HOG 参数说明：
            # - orientations=9: 梯度方向分成 9 个bin。
            # - pixels_per_cell=(4,4): 每个 cell 是 4x4 像素。
            # - cells_per_block=(2,2): 每个 block 由 2x2 个 cell 组成。
            # 这些参数会影响特征维度和细节敏感度。
            feat = hog(
                arr,
                orientations=9,
                pixels_per_cell=(4, 4),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True,
            )
            features.append(feat)
            labels.append(label)

    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    return x, y


def train_hog_logistic_regression(
    data_dir: Path,
    epochs: int = 60,
    random_seed: int = 42,
    test_size: float = 0.2,
    loss_curve_path: Path | None = None,
) -> None:
    # 第一步：读取全部样本并提取 HOG 特征。
    x, y = load_hog_features(data_dir)

    # 第二步：划分训练集/测试集。
    # stratify=y 表示按标签分层抽样，保证训练集和测试集中的 0/1 比例接近原始数据。
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y,
    )

    # 使用独立随机数生成器，保证可复现实验结果。
    rng = np.random.default_rng(random_seed)

    # 第三步：标准化特征。
    # 注意：只在训练集上 fit，再用同一个变换去处理测试集，避免数据泄漏。
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # 这里用 SGDClassifier + log_loss，本质上就是“用 SGD 训练的逻辑回归”。
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        learning_rate="constant",
        eta0=0.01,
        random_state=random_seed,
    )

    classes = np.array([0, 1], dtype=np.int32)
    train_losses: list[float] = []
    test_losses: list[float] = []

    # 第四步：按 epoch 迭代训练。
    for epoch in range(1, epochs + 1):
        # 每个 epoch 打乱训练数据，减少样本顺序带来的影响。
        epoch_perm = rng.permutation(len(y_train))
        x_epoch = x_train[epoch_perm]
        y_epoch = y_train[epoch_perm]

        # partial_fit 支持增量训练；首轮提供 classes，让模型知道所有类别。
        model.partial_fit(x_epoch, y_epoch, classes=classes)

        # 计算训练/测试损失，用于观察拟合过程和泛化表现。
        train_prob = model.predict_proba(x_train)[:, 1]
        test_prob = model.predict_proba(x_test)[:, 1]
        epoch_train_loss = log_loss(y_train, train_prob, labels=[0, 1])
        epoch_test_loss = log_loss(y_test, test_prob, labels=[0, 1])

        train_losses.append(epoch_train_loss)
        test_losses.append(epoch_test_loss)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            train_pred = model.predict(x_train)
            test_pred = model.predict(x_test)
            train_acc = accuracy_score(y_train, train_pred)
            test_acc = accuracy_score(y_test, test_pred)
            # 间隔打印训练日志：看 loss 是否下降、是否出现过拟合。
            print(
                f"Epoch {epoch:>3}/{epochs} | "
                f"train_loss={epoch_train_loss:.6f} | test_loss={epoch_test_loss:.6f} | "
                f"train_acc={train_acc:.4f} | test_acc={test_acc:.4f}"
            )

    # 第五步：输出最终准确率。
    final_train_pred = model.predict(x_train)
    final_test_pred = model.predict(x_test)
    final_train_acc = accuracy_score(y_train, final_train_pred)
    final_test_acc = accuracy_score(y_test, final_test_pred)

    print("\nTraining finished.")
    print(
        f"Train/Test split: {len(y_train)} train, {len(y_test)} test "
        f"(test_size={test_size:.2f})"
    )
    print(f"Final train accuracy: {final_train_acc * 100:.2f}%")
    print(f"Final test accuracy : {final_test_acc * 100:.2f}%")

    # 第六步：绘制并保存 loss 曲线。
    # 同时画 train/test 两条曲线，便于判断是否过拟合。
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), train_losses, marker="o", markersize=3, label="Train")
    plt.plot(range(1, epochs + 1), test_losses, marker="o", markersize=3, label="Test")
    plt.title("HOG + Logistic Regression (SGD) Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Log Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if loss_curve_path is None:
        # 默认把曲线保存到数据集目录的上一级。
        loss_curve_path = data_dir.parent / "hog_lr_loss_curve.png"

    plt.savefig(loss_curve_path, dpi=150)
    print(f"Loss curve saved to: {loss_curve_path}")


def parse_args() -> argparse.Namespace:
    # 命令行参数设计：方便你后续改数据路径、训练轮数、测试集比例等。
    parser = argparse.ArgumentParser(
        description="Train a binary MNIST (0/1) classifier with HOG + logistic regression."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("mnis_01") / "mnist",
        help="Path to dataset root containing class folders 0 and 1.",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs.")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of samples used as test set (0~1).",
    )
    parser.add_argument(
        "--loss-curve-path",
        type=Path,
        default=None,
        help="Where to save the loss curve image.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # 脚本入口：解析参数并启动训练流程。
    args = parse_args()
    train_hog_logistic_regression(
        data_dir=args.data_dir,
        epochs=args.epochs,
        random_seed=args.seed,
        test_size=args.test_size,
        loss_curve_path=args.loss_curve_path,
    )