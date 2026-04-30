# ============================================================
# ANN Titanic 分类 - 训练文件
# 运行后保存模型至 titanic_model.pth
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import json
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ── 中文字体支持 ──────────────────────────────────────────────
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 固定随机种子 ──────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 1. 数据加载与预处理
# ============================================================
df = pd.read_csv('titanic_train.csv')

print(f"原始数据形状: {df.shape}")
print(f"列名: {list(df.columns)}")

# ── 丢弃全为0的占位列（zero ~ zero.18）────────────────────────
zero_cols = [c for c in df.columns if str(c).startswith('zero')]
df.drop(columns=zero_cols, inplace=True)
print(f"丢弃占位列 {len(zero_cols)} 个，剩余列: {list(df.columns)}")

# ── 选取特征列与目标列 ────────────────────────────────────────
feature_cols = ['Pclass', 'Sex', 'Age', 'sibsp', 'Parch', 'Fare', 'Embarked']
target_col   = '2urvived'   # 注意原始列名

# ── 缺失值处理 ────────────────────────────────────────────────
df['Age']      = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Fare']     = df['Fare'].fillna(df['Fare'].median())

# ── Fare 异常值处理：截断到99分位数 ──────────────────────────
fare_cap = df['Fare'].quantile(0.99)
df['Fare'] = df['Fare'].clip(upper=fare_cap)

X = df[feature_cols].values.astype(np.float32)
y = df[target_col].values.astype(np.float32)

print(f"\n训练样本数: {len(X)}")
print(f"存活率: {y.mean():.2%}")

# ── 标准化 ────────────────────────────────────────────────────
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ── 保存 scaler 参数（测试时需要用同一套参数）────────────────
scaler_params = {
    'mean': scaler.mean_.tolist(),
    'scale': scaler.scale_.tolist(),
    'feature_cols': feature_cols
}
with open('scaler_params.json', 'w') as f:
    json.dump(scaler_params, f)
print("✅ scaler 参数已保存至 scaler_params.json")

# ── 转换为 Tensor ─────────────────────────────────────────────
X_t = torch.FloatTensor(X)
y_t = torch.FloatTensor(y).unsqueeze(1)   # shape: (N, 1)

# ── 构建 DataLoader ───────────────────────────────────────────
dataset     = torch.utils.data.TensorDataset(X_t, y_t)
train_size  = int(0.85 * len(dataset))
val_size    = len(dataset) - train_size
train_set, val_set = torch.utils.data.random_split(
    dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = torch.utils.data.DataLoader(train_set, batch_size=32, shuffle=True)
val_loader   = torch.utils.data.DataLoader(val_set,   batch_size=32, shuffle=False)

print(f"训练集: {train_size} | 验证集: {val_size}")

# ============================================================
# 2. 定义 ANN 模型（二分类）
# ============================================================
class TitanicANN(nn.Module):
    """
    网络结构：
      输入层:  7 个特征
      隐藏层1: 64 神经元 + BN + ReLU + Dropout(0.3)
      隐藏层2: 128 神经元 + BN + ReLU + Dropout(0.3)
      隐藏层3: 64 神经元 + BN + ReLU + Dropout(0.2)
      隐藏层4: 32 神经元 + BN + ReLU
      输出层:  1 神经元 + Sigmoid（输出生存概率）
    """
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
            nn.Sigmoid()            # 输出 (0,1) 之间的生存概率
        )

    def forward(self, x):
        return self.network(x)

model = TitanicANN()
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n模型结构:\n{model}")
print(f"可训练参数总量: {total_params:,}")

# ============================================================
# 3. 损失函数与优化器
# ============================================================
# 二分类用 BCELoss（Binary Cross Entropy）
criterion = nn.BCELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4       # L2 正则化
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=15, factor=0.5
)

# ============================================================
# 4. 训练循环
# ============================================================
EPOCHS = 300

train_losses = []
val_losses   = []
train_accs   = []
val_accs     = []

best_val_loss = float('inf')
best_epoch    = 0

print("\n开始训练...")
print("-" * 65)

for epoch in range(1, EPOCHS + 1):

    # ── 训练阶段 ──────────────────────────────────────────────
    model.train()
    batch_losses, batch_preds, batch_labels = [], [], []

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss   = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()

        batch_losses.append(loss.item())
        # 概率 > 0.5 判定为存活
        preds = (y_pred.detach() > 0.5).float()
        batch_preds.extend(preds.numpy().flatten())
        batch_labels.extend(y_batch.numpy().flatten())

    avg_train_loss = np.mean(batch_losses)
    train_acc      = accuracy_score(batch_labels, batch_preds)

    # ── 验证阶段 ──────────────────────────────────────────────
    model.eval()
    v_losses, v_preds, v_labels = [], [], []

    with torch.no_grad():
        for X_val, y_val in val_loader:
            y_val_pred = model(X_val)
            v_loss     = criterion(y_val_pred, y_val)
            v_losses.append(v_loss.item())
            preds = (y_val_pred > 0.5).float()
            v_preds.extend(preds.numpy().flatten())
            v_labels.extend(y_val.numpy().flatten())

    avg_val_loss = np.mean(v_losses)
    val_acc      = accuracy_score(v_labels, v_preds)

    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    scheduler.step(avg_val_loss)

    # ── 保存最优模型 ──────────────────────────────────────────
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_epoch    = epoch
        torch.save(model.state_dict(), 'titanic_model.pth')

    if epoch % 30 == 0:
        print(f"Epoch [{epoch:>3}/{EPOCHS}] "
              f"Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} Acc: {val_acc:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

print("-" * 65)
print(f"\n✅ 最优模型保存于 Epoch {best_epoch}，验证Loss: {best_val_loss:.4f}")
print("✅ 模型已保存至 titanic_model.pth")

# ============================================================
# 5. 绘制训练曲线
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('ANN Titanic 分类 - 训练过程', fontsize=15, fontweight='bold')

# ── 图1：Loss 曲线 ────────────────────────────────────────────
ax1 = axes[0]
ax1.plot(train_losses, label='训练 Loss', color='#2196F3', linewidth=1.5)
ax1.plot(val_losses,   label='验证 Loss', color='#F44336', linewidth=1.5, linestyle='--')
ax1.axvline(x=best_epoch-1, color='green', linestyle=':', linewidth=1.5,
            label=f'最优 Epoch={best_epoch}')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('BCE Loss', fontsize=12)
ax1.set_title('Loss 曲线', fontsize=13)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# ── 图2：准确率曲线 ───────────────────────────────────────────
ax2 = axes[1]
ax2.plot(train_accs, label='训练准确率', color='#2196F3', linewidth=1.5)
ax2.plot(val_accs,   label='验证准确率', color='#F44336', linewidth=1.5, linestyle='--')
ax2.axvline(x=best_epoch-1, color='green', linestyle=':', linewidth=1.5,
            label=f'最优 Epoch={best_epoch}')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.set_title('准确率曲线', fontsize=13)
ax2.set_ylim(0.5, 1.0)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('train_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ 训练曲线已保存至 train_curve.png")
