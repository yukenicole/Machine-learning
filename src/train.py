# train.py
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

# ============================================================
# 1. 加载数据
# ============================================================
df = pd.read_csv('titanic_train.csv')

# 先看一下实际的列名，避免大小写问题
print("原始列名：", df.columns.tolist())

# ============================================================
# 2. 数据清洗
# ============================================================

# 2.1 重命名目标列（原始列名有 typo：'2urvived'）
df.columns = [col if 'urvived' not in col else 'Survived' for col in df.columns]

# 2.2 删除全为 0 的无效列（zero, zero.1 ... zero.18）
zero_cols = [col for col in df.columns if col.startswith('zero')]
df.drop(columns=zero_cols, inplace=True)

# 2.3 删除 PassengerId
df.drop(columns=['Passengerid'], inplace=True, errors='ignore')

# 2.4 统一列名为小写，彻底解决大小写问题
df.columns = df.columns.str.lower()
print("清洗后列名：", df.columns.tolist())

# 2.5 处理 Age 缺失值：用中位数填充
# 注意：pandas 2.0+ 用赋值写法代替 inplace=True
age_median = df['age'].median()
df['age'] = df['age'].fillna(age_median)

# 2.6 处理 Embarked 缺失值：用众数填充
embarked_mode = df['embarked'].mode()[0]
df['embarked'] = df['embarked'].fillna(embarked_mode)

# 2.7 处理 Fare 异常值（IQR 法裁剪）
Q1 = df['fare'].quantile(0.25)
Q3 = df['fare'].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 3 * IQR
df['fare'] = df['fare'].clip(upper=upper_bound)

# 2.8 确认没有剩余缺失值
print("\n清洗后缺失值统计：")
print(df.isnull().sum())
print(f"\n训练集样本数：{len(df)}")

# ============================================================
# 3. 特征与标签分离
# ============================================================
# 列名全部小写后，特征列也用小写
feature_cols = ['age', 'fare', 'sex', 'sibsp', 'parch', 'pclass', 'embarked']

print(f"特征列：{feature_cols}")

X = df[feature_cols]
y = df['survived']

# ============================================================
# 4. 构建 SVM Pipeline
# ============================================================
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=42
    ))
])

# ============================================================
# 5. 训练模型
# ============================================================
pipeline.fit(X, y)
print("\n✅ 模型训练完成！")

train_acc = pipeline.score(X, y)
print(f"训练集准确率：{train_acc:.4f}")

# ============================================================
# 6. 保存模型和清洗参数
# ============================================================
model_info = {
    'pipeline': pipeline,
    'age_median': age_median,
    'embarked_mode': embarked_mode,
    'fare_upper_bound': upper_bound,
    'feature_cols': feature_cols
}
joblib.dump(model_info, 'svm_model.pkl')
print("✅ 模型已保存至 svm_model.pkl")
