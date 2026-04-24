import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# =========================
# 1. 读取数据
# =========================
train_df = pd.read_csv('titanic_train.csv')
test_df  = pd.read_csv('titanic_test.csv')

# =========================
# 2. 删除全0列（以训练集为准）
# =========================
zero_cols = [col for col in train_df.columns if (train_df[col] == 0).all()]
train_df  = train_df.drop(columns=zero_cols)
test_df   = test_df.drop(columns=zero_cols, errors='ignore')

# =========================
# 3. 数据清洗
# =========================
# ── 3.1 只保留有效的 7 个特征列 + 标签列
FEATURE_COLS = ['Pclass', 'Sex', 'Age', 'sibsp', 'Parch', 'Fare', 'Embarked']
LABEL_COL    = '2urvived'

train_df = train_df[FEATURE_COLS + [LABEL_COL]].copy()  # .copy() 避免后续警告
test_df  = test_df[FEATURE_COLS  + [LABEL_COL]].copy()

# ── 3.2 异常值处理：Fare 列存在极端离群值，用 IQR 方法替换为中位数
def replace_fare_outliers(df, col='Fare'):
    Q1     = df[col].quantile(0.25)
    Q3     = df[col].quantile(0.75)
    IQR    = Q3 - Q1
    lower  = Q1 - 1.5 * IQR
    upper  = Q3 + 1.5 * IQR
    median = df[col].median()
    df[col] = df[col].apply(lambda x: median if (x < lower or x > upper) else x)
    return df

train_df = replace_fare_outliers(train_df)
test_df  = replace_fare_outliers(test_df)

# ── 3.3 缺失值处理：Age 用训练集均值填充（✅ 直接赋值，不用 inplace）
age_mean = train_df['Age'].mean()
train_df['Age'] = train_df['Age'].fillna(age_mean)
test_df['Age']  = test_df['Age'].fillna(age_mean)

# ── 3.4 Embarked 缺失值处理：用众数填充（✅ 直接赋值）
embarked_mode = train_df['Embarked'].mode()[0]
train_df['Embarked'] = train_df['Embarked'].fillna(embarked_mode)
test_df['Embarked']  = test_df['Embarked'].fillna(embarked_mode)

# =========================
# 4. One-Hot 编码
# =========================
CAT_COLS = ['Sex', 'Pclass', 'Embarked']

train_df = pd.get_dummies(train_df, columns=CAT_COLS, drop_first=False)
test_df  = pd.get_dummies(test_df,  columns=CAT_COLS, drop_first=False)

# 对齐列（防止测试集缺少某些哑变量列）
train_df, test_df = train_df.align(test_df, join='left', axis=1, fill_value=0)

# =========================
# 5. 划分特征和标签
# =========================
feature_cols = [c for c in train_df.columns if c != LABEL_COL]

X_train = train_df[feature_cols].values.astype(float)
y_train = train_df[LABEL_COL].values.astype(int)
X_test  = test_df[feature_cols].values.astype(float)
y_test  = test_df[LABEL_COL].values.astype(int)

# ── 兜底检查：确认没有 NaN 残留
assert not np.isnan(X_train).any(), "X_train 仍含 NaN，请检查清洗步骤！"
assert not np.isnan(X_test).any(),  "X_test  仍含 NaN，请检查清洗步骤！"
print("✅ NaN 检查通过，数据干净")

# =========================
# 6. 归一化
# =========================
scaler  = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# =========================
# 7. sklearn 逻辑回归
# =========================
sk_model = LogisticRegression(max_iter=1000, random_state=42)
sk_model.fit(X_train, y_train)

y_pred_sk   = sk_model.predict(X_test)
acc_sklearn = accuracy_score(y_test, y_pred_sk)
print(f"[sklearn] 测试集准确率: {acc_sklearn:.4f}")

# =========================
# 8. 手写逻辑回归（Mini-Batch + L2 正则）
# =========================
def sigmoid(z):
    return np.where(z >= 0,
                    1 / (1 + np.exp(-z)),
                    np.exp(z) / (1 + np.exp(z)))

def compute_loss(X, y, w, b, lam):
    m   = X.shape[0]
    p   = sigmoid(X @ w + b)
    eps = 1e-9
    ce  = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    l2  = (lam / (2 * m)) * np.sum(w ** 2)
    return ce + l2

class ManualLogisticRegression:
    def __init__(self, lr=0.1, epochs=300, batch_size=32, lam=0.01, random_state=42):
        self.lr           = lr
        self.epochs       = epochs
        self.batch_size   = batch_size
        self.lam          = lam
        self.random_state = random_state
        self.loss_history = []

    def fit(self, X, y):
        np.random.seed(self.random_state)
        m, n   = X.shape
        self.w = np.zeros(n)
        self.b = 0.0

        for epoch in range(self.epochs):
            idx  = np.random.permutation(m)
            X_s, y_s = X[idx], y[idx]

            for start in range(0, m, self.batch_size):
                Xb  = X_s[start: start + self.batch_size]
                yb  = y_s[start: start + self.batch_size]
                mb  = Xb.shape[0]
                p   = sigmoid(Xb @ self.w + self.b)
                err = p - yb
                dw  = (Xb.T @ err) / mb + (self.lam / mb) * self.w
                db  = np.mean(err)
                self.w -= self.lr * dw
                self.b -= self.lr * db

            loss = compute_loss(X, y, self.w, self.b, self.lam)
            self.loss_history.append(loss)

    def predict(self, X, threshold=0.5):
        return (sigmoid(X @ self.w + self.b) >= threshold).astype(int)

manual_model = ManualLogisticRegression(lr=0.1, epochs=300, batch_size=32, lam=0.01)
manual_model.fit(X_train, y_train)

y_pred_manual = manual_model.predict(X_test)
acc_manual    = accuracy_score(y_test, y_pred_manual)
print(f"[手写LR] 测试集准确率: {acc_manual:.4f}")

# =========================
# 9. 绘制 Loss 曲线
# =========================
# ✅ 修复中文乱码：指定支持中文的字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 微软雅黑（Windows 自带）
plt.rcParams['axes.unicode_minus'] = False              # 修复负号显示问题

plt.figure(figsize=(8, 4))
plt.plot(manual_model.loss_history, color='steelblue', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss (BCE + L2)')
plt.title('手写逻辑回归 — 训练 Loss 曲线')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
plt.show()
print("Loss 曲线已保存为 loss_curve.png")

