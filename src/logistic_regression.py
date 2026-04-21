import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

# =========================
# 1. 读取数据
# =========================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = PROJECT_ROOT / 'data' / 'titanic'
RESULTS_DIR = PROJECT_ROOT / 'results'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / 'train.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')

# =========================
# 2. 删除全0列（以训练集为准）
# =========================
zero_cols = [col for col in train_df.columns if (train_df[col] == 0).all()]

train_df = train_df.drop(columns=zero_cols)
test_df = test_df.drop(columns=zero_cols, errors='ignore')

# =========================
# 3. 数据清洗函数（统一处理）
# =========================
# 年龄有缺失值和异常值，票价也有异常值
def report_missing(df, name):
	missing = df.isnull().sum()
	missing = missing[missing > 0].sort_values(ascending=False)
	print(f"\n{name} 缺失值统计：")
	if missing.empty:
		print("无缺失值")
	else:
		print(missing)
		sample_rows = df[df.isnull().any(axis=1)].head(3)
		print(f"{name} 含缺失值样例（前3行）：")
		print(sample_rows)


def fit_cleaning_params(df):
	params = {}
	if 'Age' in df.columns:
		age_series = pd.to_numeric(df['Age'], errors='coerce')
		params['age_q01'] = age_series.quantile(0.01)
		params['age_q99'] = age_series.quantile(0.99)
	else:
		params['age_q01'] = None
		params['age_q99'] = None
	params['fare_q99'] = df['Fare'].quantile(0.99)
	params['numeric_fill'] = df.select_dtypes(include=[np.number]).median(numeric_only=True).to_dict()

	cat_fill = {}
	cat_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns
	for col in cat_cols:
		mode_vals = df[col].mode(dropna=True)
		cat_fill[col] = mode_vals.iloc[0] if not mode_vals.empty else 'Unknown'
	params['cat_fill'] = cat_fill
	return params


def data_clean(df, params):
	clean_df = df.copy()

	# 关键字段先转数值，无法转换的设为NaN，后续统一填补。
	for col in ['Age', 'Fare']:
		if col in clean_df.columns:
			clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce')

	# 年龄异常值裁剪（按训练集1%~99%分位截断）。
	if 'Age' in clean_df.columns and params.get('age_q01') is not None:
		clean_df['Age'] = clean_df['Age'].clip(lower=params['age_q01'], upper=params['age_q99'])

	# 票价异常值裁剪。
	if 'Fare' in clean_df.columns:
		clean_df.loc[clean_df['Fare'] > params['fare_q99'], 'Fare'] = params['fare_q99']

	# 用训练集统计量填补数值缺失。
	for col, value in params['numeric_fill'].items():
		if col in clean_df.columns:
			clean_df[col] = clean_df[col].fillna(value)

	# 用众数填补类别缺失。
	for col, value in params['cat_fill'].items():
		if col in clean_df.columns:
			clean_df[col] = clean_df[col].fillna(value)

	return clean_df


report_missing(train_df, '原始训练集')
report_missing(test_df, '原始测试集')

cleaning_params = fit_cleaning_params(train_df)
train_df = data_clean(train_df, cleaning_params)
test_df = data_clean(test_df, cleaning_params)

report_missing(train_df, '清洗后训练集')
report_missing(test_df, '清洗后测试集')


# =========================
# 4. One-Hot 编码（含 pclass）
# =========================
# 部分特征是类别特征，需要转换成onehot编码
label_col = '2urvived'
cat_cols = [col for col in ['Sex', 'Pclass', 'Embarked'] if col in train_df.columns]

train_df = pd.get_dummies(train_df, columns=cat_cols, drop_first=True)
test_df = pd.get_dummies(test_df, columns=cat_cols, drop_first=True)

# 按训练集特征对齐测试集，缺失列补0，多余列删除。
feature_cols = [col for col in train_df.columns if col != label_col]
test_df = test_df.reindex(columns=feature_cols + [label_col], fill_value=0)

# =========================
# 5. 划分特征和标签
# =========================
X_train = train_df.drop(columns=[label_col])
y_train = train_df[label_col].astype(int).to_numpy()

X_test = test_df.drop(columns=[label_col])
y_test = test_df[label_col].astype(int).to_numpy()


# =========================
# 6. 归一化（测试集和训练集都需要归一化）
# =========================
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\n归一化后训练集空值数量:", np.isnan(X_train).sum())
print("归一化后测试集空值数量:", np.isnan(X_test).sum())


# =========================
# 7. 训练逻辑回归模型（利用sklearn的LogisticRegression方法直接计算）
# =========================
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)


# =========================
# 8. 训练逻辑回归模型（手写逻辑回归，用mini-batch，带L2正则，记录loss，画出loss曲线）
# =========================
class MyLogisticRegression:
	def __init__(self, learning_rate=0.1, n_epochs=300, batch_size=64, l2_penalty=0.01):
		self.lr = learning_rate
		self.n_epochs = n_epochs
		self.batch_size = batch_size
		self.l2 = l2_penalty
		self.losses = []
		self.weights = None
		self.bias = 0.0

	def sigmoid(self, z):
		z = np.clip(z, -500, 500)
		return 1.0 / (1.0 + np.exp(-z))

	def fit(self, X, y):
		n_samples, n_features = X.shape
		self.weights = np.zeros(n_features)
		self.bias = 0.0

		y = y.astype(float)

		for _ in range(self.n_epochs):
			indices = np.random.permutation(n_samples)
			X_shuffled = X[indices]
			y_shuffled = y[indices]

			for i in range(0, n_samples, self.batch_size):
				X_batch = X_shuffled[i:i + self.batch_size]
				y_batch = y_shuffled[i:i + self.batch_size]

				pred = self.sigmoid(np.dot(X_batch, self.weights) + self.bias)

				dw = (np.dot(X_batch.T, (pred - y_batch)) / len(X_batch)) + self.l2 * self.weights
				db = np.sum(pred - y_batch) / len(X_batch)

				self.weights -= self.lr * dw
				self.bias -= self.lr * db

			pred_all = self.sigmoid(np.dot(X, self.weights) + self.bias)
			loss = -np.mean(y * np.log(pred_all + 1e-12) + (1 - y) * np.log(1 - pred_all + 1e-12))
			loss += 0.5 * self.l2 * np.sum(self.weights ** 2)
			self.losses.append(loss)

	def predict_proba(self, X):
		return self.sigmoid(np.dot(X, self.weights) + self.bias)

	def predict(self, X):
		return (self.predict_proba(X) >= 0.5).astype(int)


my_model = MyLogisticRegression()
my_model.fit(X_train, y_train)

my_train_pred = my_model.predict(X_train)
my_test_pred = my_model.predict(X_test)
print("\n手写逻辑回归训练集准确率:", accuracy_score(y_train, my_train_pred))
print("手写逻辑回归测试集准确率:", accuracy_score(y_test, my_test_pred))
y_pred = model.predict(X_test)

plt.figure(figsize=(8, 4))
plt.plot(my_model.losses)
plt.title('My Logistic Regression Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'logistic_titanic_loss.jpg', dpi=160)
plt.close()

# 测试集分类效果图：混淆矩阵
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
	y_test,
	y_pred,
	cmap='Blues',
	colorbar=False,
	ax=ax
)
ax.set_title('Test Set Confusion Matrix (Sklearn Logistic Regression)')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'logistic_titanic_confusion_matrix.jpg', dpi=160)
plt.close()


# =========================
# 9. 在训练集和测试集上评估分别评估，为了看是否有过拟合
# =========================
y_pred_train = model.predict(X_train)

accuracy_train = accuracy_score(y_train, y_pred_train)

accuracy = accuracy_score(y_test, y_pred)

print("训练集预测准确率:", accuracy_train)
print("测试集预测准确率:", accuracy)

accuracy_path = RESULTS_DIR / 'accuracy.txt'
with open(accuracy_path, 'w', encoding='utf-8') as f:
	f.write(f"train_accuracy={accuracy_train:.6f}\n")
	f.write(f"test_accuracy={accuracy:.6f}\n")
print(f"准确率结果已保存: {accuracy_path}")


