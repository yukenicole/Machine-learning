# ============================================================
# ANN Titanic 分类 - 测试文件
# 加载 titanic_model.pth，对测试集进行预测并输出结果
# ============================================================

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import json
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_curve, auc)

# ── 中文字体支持 ──────────────────────────────────────────────
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 定义模型结构（必须与训练时完全一致）
# ============================================================
class TitanicANN(nn.Module):
    def __init__(self):
        super(TitanicANN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(7, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

# ============================================================
# 2. 加载模型与 scaler 参数
# ============================================================
model = TitanicANN()
model.load_state_dict(torch.load('titanic_model.pth', weights_only=True))
model.eval()   # ⚠️ 测试时必须切换到 eval 模式
print("✅ 模型加载成功：titanic_model.pth")

# 加载训练时保存的 scaler 参数
with open('scaler_params.json', 'r') as f:
    scaler_params = json.load(f)

feature_cols = scaler_params['feature_cols']
scaler_mean  = np.array(scaler_params['mean'])
scaler_scale = np.array(scaler_params['scale'])
print("✅ Scaler 参数加载成功：scaler_params.json")

# ============================================================
# 3. 加载并预处理测试数据
# ============================================================
df_test = pd.read_csv('titanic_test.csv')
print(f"\n测试集原始形状: {df_test.shape}")

# ── 丢弃占位列 ────────────────────────────────────────────────
zero_cols = [c for c in df_test.columns if str(c).startswith('zero')]
df_test.drop(columns=zero_cols, inplace=True)

# ── 缺失值处理（与训练时策略一致）────────────────────────────
df_test['Age']      = df_test['Age'].fillna(df_test['Age'].median())
df_test['Embarked'] = df_test['Embarked'].fillna(df_test['Embarked'].mode()[0])
df_test['Fare']     = df_test['Fare'].fillna(df_test['Fare'].median())

# ── Fare 异常值截断（与训练时保持一致：截断到合理范围）────────
df_test['Fare'] = df_test['Fare'].clip(upper=512.3292)

# ── 提取特征与标签 ────────────────────────────────────────────
target_col = '2urvived'
X_test = df_test[feature_cols].values.astype(np.float32)
y_test = df_test[target_col].values.astype(np.float32)

# ── 用训练集的 scaler 参数做标准化（不能重新 fit！）──────────
X_test = (X_test - scaler_mean) / scaler_scale

print(f"测试样本数: {len(X_test)}")
print(f"测试集存活率: {y_test.mean():.2%}")

# ── 转换为 Tensor ─────────────────────────────────────────────
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.FloatTensor(y_test).unsqueeze(1)

# ============================================================
# 4. 推理预测
# ============================================================
criterion = nn.BCELoss()

with torch.no_grad():
    y_prob  = model(X_test_t)              # 生存概率，shape: (N, 1)
    test_loss = criterion(y_prob, y_test_t).item()
    y_pred  = (y_prob > 0.5).float()      # 二值化预测结果

y_prob_np  = y_prob.numpy().flatten()
y_pred_np  = y_pred.numpy().flatten()
y_true_np  = y_test

# ============================================================
# 5. 评估指标输出
# ============================================================
acc = accuracy_score(y_true_np, y_pred_np)

print("\n" + "="*55)
print("📊 测试集评估结果")
print("="*55)
print(f"  BCE Loss:   {test_loss:.4f}")
print(f"  Accuracy:   {acc:.4f}  ({acc:.2%})  "
      f"{'✅ 优秀' if acc > 0.80 else '⚠️ 一般'}")
print("="*55)

print("\n📋 分类报告:")
print(classification_report(
    y_true_np, y_pred_np,
    target_names=['未存活 (0)', '存活 (1)']
))

# 混淆矩阵
cm = confusion_matrix(y_true_np, y_pred_np)
print(f"混淆矩阵:\n{cm}")
print(f"  真负例(TN): {cm[0,0]}  误报(FP): {cm[0,1]}")
print(f"  漏报(FN):   {cm[1,0]}  真正例(TP): {cm[1,1]}")

# ============================================================
# 6. 绘制测试结果图表
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('ANN Titanic 分类 - 测试结果', fontsize=15, fontweight='bold')

# ── 图1：预测概率分布 ─────────────────────────────────────────
ax1 = axes[0]
survived_probs     = y_prob_np[y_true_np == 1]
not_survived_probs = y_prob_np[y_true_np == 0]
ax1.hist(not_survived_probs, bins=25, alpha=0.7,
         color='#F44336', label='真实：未存活', density=True)
ax1.hist(survived_probs,     bins=25, alpha=0.7,
         color='#4CAF50', label='真实：存活',   density=True)
ax1.axvline(x=0.5, color='black', linestyle='--',
            linewidth=1.5, label='决策边界 (0.5)')
ax1.set_xlabel('预测生存概率', fontsize=12)
ax1.set_ylabel('密度', fontsize=12)
ax1.set_title('预测概率分布', fontsize=13)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# ── 图2：混淆矩阵热力图 ───────────────────────────────────────
ax2 = axes[1]
im = ax2.imshow(cm, interpolation='nearest', cmap='Blues')
plt.colorbar(im, ax=ax2)
classes = ['未存活', '存活']
tick_marks = np.arange(len(classes))
ax2.set_xticks(tick_marks)
ax2.set_yticks(tick_marks)
ax2.set_xticklabels(classes, fontsize=11)
ax2.set_yticklabels(classes, fontsize=11)
ax2.set_xlabel('预测标签', fontsize=12)
ax2.set_ylabel('真实标签', fontsize=12)
ax2.set_title(f'混淆矩阵\n准确率: {acc:.2%}', fontsize=13)
# 在格子里写数字
thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax2.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center", fontsize=14, fontweight='bold',
                 color="white" if cm[i, j] > thresh else "black")

# ── 图3：ROC 曲线 ─────────────────────────────────────────────
ax3 = axes[2]
fpr, tpr, _ = roc_curve(y_true_np, y_prob_np)
roc_auc     = auc(fpr, tpr)
ax3.plot(fpr, tpr, color='#2196F3', linewidth=2,
         label=f'ROC 曲线 (AUC = {roc_auc:.4f})')
ax3.plot([0, 1], [0, 1], color='gray', linestyle='--',
         linewidth=1.5, label='随机猜测基线')
ax3.fill_between(fpr, tpr, alpha=0.1, color='#2196F3')
ax3.set_xlabel('假正率 (FPR)', fontsize=12)
ax3.set_ylabel('真正率 (TPR)', fontsize=12)
ax3.set_title(f'ROC 曲线', fontsize=13)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('test_result.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ 测试结果图已保存至 test_result.png")
