from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "titanic" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "titanic" / "test.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "knn"

LABEL_COL = "2urvived"
ID_COL = "Passengerid"
K_RANGE = range(3, 11)
KD_FEATURES = ["Age", "Fare"]


def setup_chinese_font() -> None:
	plt.rcParams["font.sans-serif"] = [
		"Microsoft YaHei",
		"SimHei",
		"Noto Sans CJK SC",
		"Arial Unicode MS",
		"DejaVu Sans",
	]
	plt.rcParams["axes.unicode_minus"] = False


def report_missing(df: pd.DataFrame, name: str) -> None:
	"""打印缺失值分布，便于对比清洗前后状态。"""
	missing = df.isna().sum()
	missing = missing[missing > 0].sort_values(ascending=False)
	print(f"\n[{name}] missing values:")
	if missing.empty:
		print("  none")
	else:
		print(missing)


def clean_train_test_data(
	train_df: pd.DataFrame,
	test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
	"""
	清洗
	"""
	params: dict[str, object] = {}

	# ===== 清洗异常值
	if "Age" in train_df.columns:
		age = pd.to_numeric(train_df["Age"], errors="coerce")
		params["age_q01"] = float(age.quantile(0.01))
		params["age_q99"] = float(age.quantile(0.99))
	else:
		params["age_q01"] = None
		params["age_q99"] = None

	if "Fare" in train_df.columns:
		fare = pd.to_numeric(train_df["Fare"], errors="coerce")
		params["fare_q99"] = float(fare.quantile(0.99))
	else:
		params["fare_q99"] = None

	params["numeric_fill"] = train_df.select_dtypes(include=[np.number]).median(numeric_only=True).to_dict()

	cat_fill: dict[str, object] = {}
	cat_cols = train_df.select_dtypes(include=["object", "category", "bool"]).columns
	for col in cat_cols:
		mode_vals = train_df[col].mode(dropna=True)
		cat_fill[col] = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
	params["cat_fill"] = cat_fill


	def _apply(df: pd.DataFrame) -> pd.DataFrame:
		clean_df = df.copy()

		for col in ["Age", "Fare"]:
			if col in clean_df.columns:
				clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

		if "Age" in clean_df.columns and params.get("age_q01") is not None:
			clean_df["Age"] = clean_df["Age"].clip(
				lower=float(params["age_q01"]),
				upper=float(params["age_q99"]),
			)

		if "Fare" in clean_df.columns and params.get("fare_q99") is not None:
			clean_df["Fare"] = clean_df["Fare"].clip(upper=float(params["fare_q99"]))

		numeric_fill = params.get("numeric_fill", {})
		for col, value in numeric_fill.items():
			if col in clean_df.columns:
				clean_df[col] = clean_df[col].fillna(value)

		cat_fill_values = params.get("cat_fill", {})
		for col, value in cat_fill_values.items():
			if col in clean_df.columns:
				clean_df[col] = clean_df[col].fillna(value)

		return clean_df

	train_clean = _apply(train_df)
	test_clean = _apply(test_df)
	return train_clean, test_clean, params


def minmax_scale_from_train(
	x_train: np.ndarray,
	x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""
	基于训练集做 Min-Max 归一化。

	"""
	train_min = x_train.min(axis=0)
	train_max = x_train.max(axis=0)
	span = train_max - train_min
	span[span == 0.0] = 1.0
	x_train_scaled = (x_train - train_min) / span
	x_test_scaled = (x_test - train_min) / span
	return x_train_scaled, x_test_scaled, train_min, span


def pairwise_euclidean_distance(x_test: np.ndarray, x_train: np.ndarray) -> np.ndarray:
	"""
	向量化计算测试集到训练集的两两欧式距离矩阵。   
	 for是串行，向量化矩阵并行

	"""
	# 广播后 diff 的形状是 (n_test, n_train, n_features)。
	diff = x_test[:, None, :] - x_train[None, :, :]
	# 平方距离 so归一化很重要，否则大数值主导
	dist_sq = np.sum(diff * diff, axis=2)
	return np.sqrt(np.maximum(dist_sq, 0.0))


def knn_predict_with_distance_matrix(
	distance_matrix: np.ndarray,
	y_train: np.ndarray,
	k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""
	根据距离矩阵执行 KNN 预测。

	"""
	#找最近的k个
	k_idx_unsorted = np.argpartition(distance_matrix, kth=k - 1, axis=1)[:, :k]
	k_dist_unsorted = np.take_along_axis(distance_matrix, k_idx_unsorted, axis=1)

    # 对每行的 k 个距离进行排序，得到最终的 k_idx 和 k_dist。
	order = np.argsort(k_dist_unsorted, axis=1)
	k_idx = np.take_along_axis(k_idx_unsorted, order, axis=1)
	k_dist = np.take_along_axis(k_dist_unsorted, order, axis=1)

    #进行投票。
	neighbor_labels = y_train[k_idx]
	vote_sum = neighbor_labels.sum(axis=1)

	pred = (vote_sum > (k / 2.0)).astype(int)
	tie_mask = vote_sum == (k / 2.0)
	if np.any(tie_mask):
		pred[tie_mask] = neighbor_labels[tie_mask, 0]

	return pred, k_idx, k_dist


def manual_build_kdtree(
	points: np.ndarray,
	labels: np.ndarray,
	passenger_ids: np.ndarray,
) -> tuple[dict[str, object] | None, list[dict[str, object]]]:
	"""
	手写 KD-tree 构造过程。
	"""
	records: list[dict[str, object]] = []
	step_counter = [0]

	def _build(indices: np.ndarray, depth: int) -> dict[str, object] | None:
		# 递归终止：当前子集为空。
		if indices.size == 0:
			return None

		# 切分轴交替。
		axis = depth % points.shape[1]
		# 排序
		ordered = indices[np.argsort(points[indices, axis], kind="mergesort")]
		mid = ordered.size // 2
		node_idx = int(ordered[mid])

		step_counter[0] += 1
		records.append(
			{
				"step": step_counter[0],
				"depth": depth,
				"axis": axis,
				"axis_name": KD_FEATURES[axis],
				"train_index": node_idx,
				"passenger_id": int(passenger_ids[node_idx]),
				"age_scaled": float(points[node_idx, 0]),
				"fare_scaled": float(points[node_idx, 1]),
				"label": int(labels[node_idx]),
			}
		)

		# 递归构造左右子树：
		# 左子树使用中位点左侧样本，右子树使用中位点右侧样本。
		left = _build(ordered[:mid], depth + 1)
		right = _build(ordered[mid + 1 :], depth + 1)
		return {
			"train_index": node_idx,
			"axis": axis,
			"left": left,
			"right": right,
		}

	root = _build(np.arange(points.shape[0]), depth=0)
	return root, records


def prepare_datasets(
	train_df: pd.DataFrame,
	test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""
数据处理，独热
	"""
	if LABEL_COL not in train_df.columns or LABEL_COL not in test_df.columns:
		raise ValueError(f"Both train/test must contain label column: {LABEL_COL}")

	train_ids = (
		pd.to_numeric(train_df[ID_COL], errors="coerce").fillna(-1).astype(int).to_numpy()
		if ID_COL in train_df.columns
		else np.arange(train_df.shape[0], dtype=int)
	)
	test_ids = (
		pd.to_numeric(test_df[ID_COL], errors="coerce").fillna(-1).astype(int).to_numpy()
		if ID_COL in test_df.columns
		else np.arange(test_df.shape[0], dtype=int)
	)

	y_train = pd.to_numeric(train_df[LABEL_COL], errors="coerce").fillna(0).astype(int).to_numpy()
	y_test = pd.to_numeric(test_df[LABEL_COL], errors="coerce").fillna(0).astype(int).to_numpy()

	x_train_df = train_df.drop(columns=[LABEL_COL], errors="ignore").copy()
	x_test_df = test_df.drop(columns=[LABEL_COL], errors="ignore").copy()

	cat_cols = [col for col in ["Sex", "Pclass", "Embarked"] if col in x_train_df.columns]
	x_train_df = pd.get_dummies(x_train_df, columns=cat_cols, drop_first=True)
	x_test_df = pd.get_dummies(x_test_df, columns=cat_cols, drop_first=True)

	x_train_df = x_train_df.drop(columns=[ID_COL], errors="ignore")
	x_test_df = x_test_df.drop(columns=[ID_COL], errors="ignore")

	x_test_df = x_test_df.reindex(columns=x_train_df.columns, fill_value=0)

	for col in x_train_df.columns:
		x_train_df[col] = pd.to_numeric(x_train_df[col], errors="coerce")
		x_test_df[col] = pd.to_numeric(x_test_df[col], errors="coerce")

	x_train_df = x_train_df.fillna(0.0)
	x_test_df = x_test_df.fillna(0.0)

	return x_train_df, x_test_df, y_train, y_test, train_ids, test_ids

#-------------可视化###
def build_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
	"""构建二分类混淆矩阵，返回 [[TN, FP], [FN, TP]]。"""
	tn = int(np.sum((y_pred == 0) & (y_true == 0)))
	fp = int(np.sum((y_pred == 1) & (y_true == 0)))
	fn = int(np.sum((y_pred == 0) & (y_true == 1)))
	tp = int(np.sum((y_pred == 1) & (y_true == 1)))
	return np.array([[tn, fp], [fn, tp]], dtype=int)


def plot_knn_accuracy(knn_acc_df: pd.DataFrame, best_k: int, out_path: Path) -> None:
	"""绘制 k-准确率曲线，对比“归一化”和“不归一化”两种情况。"""
	fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
	k_vals = knn_acc_df["k"].to_numpy()
	acc_norm = knn_acc_df["test_accuracy_normalized"].to_numpy()
	acc_raw = knn_acc_df["test_accuracy_without_normalization"].to_numpy()

	ax.plot(k_vals, acc_norm, marker="o", linewidth=2.2, label="归一化后准确率")
	ax.plot(k_vals, acc_raw, marker="s", linewidth=2.2, label="未归一化准确率")

	best_row = knn_acc_df.loc[knn_acc_df["k"] == best_k].iloc[0]
	best_acc = float(best_row["test_accuracy_normalized"])
	ax.scatter([best_k], [best_acc], s=95, zorder=4, label=f"最优 k={best_k}")
	ax.annotate(
		f"k={best_k}\nacc={best_acc:.4f}",
		xy=(best_k, best_acc),
		xytext=(best_k + 0.25, best_acc - 0.025),
		arrowprops={"arrowstyle": "->", "linewidth": 1.1},
	)

	ax.set_title("手写 KNN：k 值与测试准确率")
	ax.set_xlabel("k")
	ax.set_ylabel("测试准确率")
	ax.grid(alpha=0.25)
	ax.set_xticks(k_vals)
	ax.legend()
	fig.tight_layout()
	fig.savefig(out_path)
	plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
	"""绘制二分类混淆矩阵热力图。"""
	fig, ax = plt.subplots(figsize=(5.4, 4.8), dpi=130)
	im = ax.imshow(cm, cmap="Blues")

	labels = ["预测:未存活", "预测:存活"]
	true_labels = ["真实:未存活", "真实:存活"]
	ax.set_xticks([0, 1], labels=labels)
	ax.set_yticks([0, 1], labels=true_labels)
	ax.set_title(title)

	for i in range(2):
		for j in range(2):
			ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11)

	fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
	fig.tight_layout()
	fig.savefig(out_path)
	plt.close(fig)


def main() -> None:
	# 初始化中文字体，保证图表中中文标题/标签可读。
	setup_chinese_font()
	OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

	# ------------------------------
	# 1) 读取原始数据
	# ------------------------------
	train_df = pd.read_csv(TRAIN_PATH)
	test_df = pd.read_csv(TEST_PATH)

	print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

	# ------------------------------
	# 2) 删除训练集全 0 列（同样作用到测试集）
	# ------------------------------
	zero_cols = [
		col
		for col in train_df.columns
		if col != LABEL_COL
		and pd.api.types.is_numeric_dtype(train_df[col])
		and (train_df[col].fillna(0) == 0).all()
	]
	if zero_cols:
		print(f"Drop all-zero columns: {zero_cols}")
		train_df = train_df.drop(columns=zero_cols)
		test_df = test_df.drop(columns=zero_cols, errors="ignore")

	# ------------------------------
	# 3) 缺失检查 + 数据清洗
	# ------------------------------
	report_missing(train_df, "raw train")
	report_missing(test_df, "raw test")

	train_df, test_df, _cleaning_params = clean_train_test_data(train_df, test_df)

	report_missing(train_df, "clean train")
	report_missing(test_df, "clean test")

	# ------------------------------
	# 4) 特征工程（编码、对齐）与数组化
	# ------------------------------
	x_train_df, x_test_df, y_train, y_test, train_ids, test_ids = prepare_datasets(train_df, test_df)

	x_train_raw = x_train_df.to_numpy(dtype=float)
	x_test_raw = x_test_df.to_numpy(dtype=float)

	# ------------------------------
	# 5) KNN：归一化与距离矩阵
	# ------------------------------
	x_train_norm, x_test_norm, _, _ = minmax_scale_from_train(x_train_raw, x_test_raw)

	dist_norm = pairwise_euclidean_distance(x_test_norm, x_train_norm)
	dist_raw = pairwise_euclidean_distance(x_test_raw, x_train_raw)

	knn_rows: list[dict[str, float | int]] = []
	best_k = None
	best_acc = -1.0

	# ------------------------------
	# 6) 遍历 k=3..10，比较归一化前后准确率
	# ------------------------------
	for k in K_RANGE:
		pred_norm, _, _ = knn_predict_with_distance_matrix(dist_norm, y_train, k)
		pred_raw, _, _ = knn_predict_with_distance_matrix(dist_raw, y_train, k)

		acc_norm = float(np.mean(pred_norm == y_test))
		acc_raw = float(np.mean(pred_raw == y_test))

		knn_rows.append(
			{
				"k": k,
				"test_accuracy_normalized": acc_norm,
				"test_accuracy_without_normalization": acc_raw,
			}
		)

		if acc_norm > best_acc:
			best_acc = acc_norm
			best_k = k

	if best_k is None:
		raise RuntimeError("Cannot determine best k from range.")

	# 用最优 k 重新预测。
	best_pred, _, _ = knn_predict_with_distance_matrix(dist_norm, y_train, best_k)

	knn_acc_df = pd.DataFrame(knn_rows)
	knn_acc_df.to_csv(OUTPUT_DIR / "knn_k_accuracy.csv", index=False)

	# 计算 KNN 混淆矩阵并可视化。
	knn_cm = build_confusion(y_test, best_pred)
	plot_knn_accuracy(knn_acc_df, best_k, OUTPUT_DIR / "knn_accuracy_curve.png")
	plot_confusion_matrix(knn_cm, f"手写 KNN（k={best_k}）混淆矩阵", OUTPUT_DIR / "knn_best_k_confusion_matrix.png")

	best_k_row = knn_acc_df.loc[knn_acc_df["k"] == best_k].iloc[0]
	print("\n[KNN] k=3..10 accuracy summary:")
	print(knn_acc_df)
	print(f"[KNN] best k = {best_k}, normalized test accuracy = {best_acc:.6f}")
	print(
		"[KNN] normalization note: KNN depends on Euclidean distance, "
		"so very large-scale features (for example Fare outliers) can dominate distance and "
		"hide signal from other features."
	)
	print(
		"[KNN] same best k without normalization accuracy = "
		f"{best_k_row['test_accuracy_without_normalization']:.6f}"
	)
	print("[KNN] Visualizations saved: knn_accuracy_curve.png, knn_best_k_confusion_matrix.png")

	# ------------------------------
	# 7) KD-tree：仅保留 Age 和 Fare
	# ------------------------------
	for feat in KD_FEATURES:
		if feat not in train_df.columns or feat not in test_df.columns:
			raise ValueError(f"KD-tree requires column: {feat}")

	x_kd_train_raw = train_df[KD_FEATURES].to_numpy(dtype=float)
	x_kd_test_raw = test_df[KD_FEATURES].to_numpy(dtype=float)
	x_kd_train, x_kd_test, _, _ = minmax_scale_from_train(x_kd_train_raw, x_kd_test_raw)

	_, kd_build_records = manual_build_kdtree(x_kd_train, y_train, train_ids)

    #查询
	kd_query = KDTree(x_kd_train, leaf_size=20)
	kd_dist, kd_ind = kd_query.query(x_kd_test, k=5)

	kd_neighbor_labels = y_train[kd_ind]
	kd_vote_pred = (kd_neighbor_labels.sum(axis=1) >= 3).astype(int)
	kd_correct = (kd_vote_pred == y_test).astype(int)

	for i in range(x_kd_test.shape[0]):
		print(
			f"[KDTree] test_idx={i:03d}, passenger_id={int(test_ids[i])}, "
			f"neighbor_labels={kd_neighbor_labels[i].tolist()}, "
			f"vote_pred={int(kd_vote_pred[i])}, y_true={int(y_test[i])}"
		)

	kd_votes_df = pd.DataFrame(
		{
			"test_idx": np.arange(x_kd_test.shape[0], dtype=int),
			ID_COL: test_ids,
			"n1_label": kd_neighbor_labels[:, 0],
			"n2_label": kd_neighbor_labels[:, 1],
			"n3_label": kd_neighbor_labels[:, 2],
			"n4_label": kd_neighbor_labels[:, 3],
			"n5_label": kd_neighbor_labels[:, 4],
			"n1_dist": kd_dist[:, 0],
			"n2_dist": kd_dist[:, 1],
			"n3_dist": kd_dist[:, 2],
			"n4_dist": kd_dist[:, 3],
			"n5_dist": kd_dist[:, 4],
			"vote_pred": kd_vote_pred,
			"y_true": y_test,
			"correct": kd_correct,
		}
	)
	kd_votes_df.to_csv(OUTPUT_DIR / "kdtree_test_neighbor_votes.csv", index=False)

	kd_cm = build_confusion(y_test, kd_vote_pred)
	tn, fp = int(kd_cm[0, 0]), int(kd_cm[0, 1])
	fn, tp = int(kd_cm[1, 0]), int(kd_cm[1, 1])
	kd_acc = float(np.mean(kd_vote_pred == y_test))

	# 输出 KD-tree 可视化结果。
	plot_confusion_matrix(kd_cm, "KD-tree（Age + Fare, k=5）混淆矩阵", OUTPUT_DIR / "kdtree_confusion_matrix.png")

	print(
		"\n[KDTree] finished with Age/Fare only. "
		f"Train={x_kd_train.shape[0]}, Test={x_kd_test.shape[0]}, Accuracy={kd_acc:.6f}"
	)
	print("[KDTree] Visualizations saved: kdtree_confusion_matrix.png")
	print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
	main()
