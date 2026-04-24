# test.py
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix

# ============================================================
# 1. 加载模型和清洗参数
# ============================================================
model_info = joblib.load('svm_model.pkl')
pipeline      = model_info['pipeline']
age_median    = model_info['age_median']
embarked_mode = model_info['embarked_mode']
fare_upper    = model_info['fare_upper_bound']
feature_cols  = model_info['feature_cols']

print("✅ 模型加载成功！")

# ============================================================
# 2. 加载测试数据
# ============================================================
df_test = pd.read_csv('titanic_test.csv')

# ============================================================
# 3. 数据清洗（与 train.py 完全一致）
# ============================================================

# 3.1 重命名目标列
df_test.columns = [col if 'urvived' not in col else 'Survived' for col in df_test.columns]

# 3.2 删除 zero 列
zero_cols = [col for col in df_test.columns if col.startswith('zero')]
df_test.drop(columns=zero_cols, inplace=True)

# 3.3 删除 PassengerId
df_test.drop(columns=['Passengerid'], inplace=True, errors='ignore')

# 3.4 统一列名小写
df_test.columns = df_test.columns.str.lower()

# 3.5 填充缺失值（用训练集的统计量）
df_test['age'] = df_test['age'].fillna(age_median)
df_test['embarked'] = df_test['embarked'].fillna(embarked_mode)

# 3.6 裁剪 Fare 异常值（用训练集的上界）
df_test['fare'] = df_test['fare'].clip(upper=fare_upper)

# 3.7 确认清洗结果
print("清洗后缺失值统计：")
print(df_test[feature_cols].isnull().sum())
print(f"\n测试集样本数：{len(df_test)}")

# ============================================================
# 4. 预测
# ============================================================
X_test = df_test[feature_cols]
y_test = df_test['survived']

y_pred = pipeline.predict(X_test)

# ============================================================
# 5. 输出结果
# ============================================================
accuracy = (y_pred == y_test).mean()
print(f"\n🎯 测试集准确率：{accuracy:.4f}  ({accuracy*100:.2f}%)")

print("\n📊 分类报告：")
print(classification_report(y_test, y_pred, target_names=['未存活', '存活']))

print("📊 混淆矩阵：")
cm = confusion_matrix(y_test, y_pred)
print(f"              预测未存活  预测存活")
print(f"实际未存活      {cm[0][0]:>6}    {cm[0][1]:>6}")
print(f"实际存活        {cm[1][0]:>6}    {cm[1][1]:>6}")
