# ============================================================
# ANN 房价预测 - 完整实现
# 框架：PyTorch | 任务：回归
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

# ── 中文字体支持（Windows 用户）──────────────────────────────
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 固定随机种子，保证结果可复现 ─────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ============================================================
# 1. 数据加载与预处理
# ============================================================
df = pd.read_csv('house_data.csv')

# 分离特征与标签
X = df[['x1', 'x2', 'x3', 'x4']].values   # shape: (N, 4)
y = df['y'].values.reshape(-1, 1)           # shape: (N, 1)

print(f"数据集大小: {X.shape[0]} 条样本，{X.shape[1]} 个特征")
print(f"房价范围: {y.min():.0f} ~ {y.max():.0f}")

# ── 数据集划分：80% 训练 / 20% 测试 ─────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 标准化（Z-score 归一化）──────────────────────────────────
# 关键：scaler 只在训练集上 fit，避免数据泄露
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_test  = scaler_X.transform(X_test)        # 用训练集的均值/方差变换测试集

y_train = scaler_y.fit_transform(y_train)
y_test  = scaler_y.transform(y_test)

# ── 转换为 PyTorch Tensor ────────────────────────────────────
X_train_t = torch.FloatTensor(X_train)
X_test_t  = torch.FloatTensor(X_test)
y_train_t = torch.FloatTensor(y_train)
y_test_t  = torch.FloatTensor(y_test)

# ============================================================
# 2. 定义 ANN 模型
# ============================================================
class HousePriceANN(nn.Module):
    """
    网络结构：
      输入层:  4 个特征
      隐藏层1: 64 个神经元 + ReLU + BatchNorm + Dropout
      隐藏层2: 128 个神经元 + ReLU + BatchNorm + Dropout
      隐藏层3: 64 个神经元 + ReLU + BatchNorm
      输出层:  1 个神经元（回归值）
    """
    def __init__(self):
        super(HousePriceANN, self).__init__()

        self.network = nn.Sequential(
            # ── 第1层 ──────────────────────────────
            nn.Linear(4, 64),
            nn.BatchNorm1d(64),     # 批归一化：稳定训练过程
            nn.ReLU(),
            nn.Dropout(0.2),        # 随机丢弃20%神经元，防止过拟合

            # ── 第2层 ──────────────────────────────
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            # ── 第3层 ──────────────────────────────
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # ── 输出层 ─────────────────────────────
            nn.Linear(64, 1)        # 回归任务：无激活函数
        )

    def forward(self, x):
        return self.network(x)

model = HousePriceANN()
print(f"\n模型结构:\n{model}")

# 统计参数量
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"可训练参数总量: {total_params:,}")

# ============================================================
# 3. 定义损失函数与优化器
# ============================================================
criterion = nn.MSELoss()            # 均方误差损失（回归标准选择）

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,                       # 学习率
    weight_decay=1e-4               # L2 正则化，防止过拟合
)

# ✅ 已修复：移除新版本不支持的 verbose=True 参数
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=20, factor=0.5
)

# ============================================================
# 4. 训练循环
# ============================================================
EPOCHS = 500
BATCH_SIZE = 32

# 记录每轮 loss
train_losses = []
test_losses  = []

# 构建 DataLoader（小批量训练）
train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
train_loader  = torch.utils.data.DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

print("\n开始训练...")
for epoch in range(1, EPOCHS + 1):

    # ── 训练阶段 ─────────────────────────────────────────────
    model.train()                   # 开启 Dropout / BatchNorm 训练模式
    batch_losses = []

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()       # 清空上一步的梯度
        y_pred = model(X_batch)     # 前向传播
        loss = criterion(y_pred, y_batch)   # 计算 MSE Loss
        loss.backward()             # 反向传播，计算梯度
        optimizer.step()            # 梯度下降，更新权重
        batch_losses.append(loss.item())

    avg_train_loss = np.mean(batch_losses)

    # ── 验证阶段 ─────────────────────────────────────────────
    model.eval()                    # 关闭 Dropout，BatchNorm 用全局统计
    with torch.no_grad():           # 不计算梯度，节省内存
        y_test_pred = model(X_test_t)
        test_loss = criterion(y_test_pred, y_test_t).item()

    train_losses.append(avg_train_loss)
    test_losses.append(test_loss)

    # 学习率调度
    scheduler.step(test_loss)

    # 每50轮打印一次（含当前学习率，可观察调度器是否生效）
    if epoch % 50 == 0:
        print(f"Epoch [{epoch:>4}/{EPOCHS}] "
              f"Train Loss: {avg_train_loss:.6f} | "
              f"Test Loss: {test_loss:.6f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

# ============================================================
# 5. 评估模型性能
# ============================================================
model.eval()
with torch.no_grad():
    y_pred_scaled = model(X_test_t).numpy()

# 反归一化，还原到真实房价尺度
y_pred_real = scaler_y.inverse_transform(y_pred_scaled)
y_true_real = scaler_y.inverse_transform(y_test)

# 计算评估指标
r2  = r2_score(y_true_real, y_pred_real)
mae = mean_absolute_error(y_true_real, y_pred_real)
rmse = np.sqrt(np.mean((y_true_real - y_pred_real) ** 2))

print("\n" + "="*50)
print("📊 模型评估结果")
print("="*50)
print(f"  R² Score (决定系数):  {r2:.4f}  {'✅ 优秀' if r2 > 0.95 else '⚠️ 一般'}")
print(f"  MAE  (平均绝对误差):  {mae:.2f}")
print(f"  RMSE (均方根误差):    {rmse:.2f}")
print("="*50)

# ============================================================
# 6. 绘制 Loss 曲线 + 预测对比图
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('ANN 房价预测 - 训练结果', fontsize=15, fontweight='bold')

# ── 图1：Loss 曲线 ───────────────────────────────────────────
ax1 = axes[0]
ax1.plot(train_losses, label='训练 Loss', color='#2196F3', linewidth=1.5)
ax1.plot(test_losses,  label='测试 Loss', color='#F44336', linewidth=1.5, linestyle='--')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('MSE Loss', fontsize=12)
ax1.set_title('训练 / 测试 Loss 曲线', fontsize=13)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_yscale('log')               # 对数坐标，更清晰看收敛过程

# ── 图2：预测值 vs 真实值散点图 ──────────────────────────────
ax2 = axes[1]
ax2.scatter(y_true_real, y_pred_real, alpha=0.6, color='#4CAF50', s=30, label='预测点')

# 绘制理想预测线（y=x）
min_val = min(y_true_real.min(), y_pred_real.min())
max_val = max(y_true_real.max(), y_pred_real.max())
ax2.plot([min_val, max_val], [min_val, max_val],
         'r--', linewidth=2, label='理想预测线 (y=x)')

ax2.set_xlabel('真实房价', fontsize=12)
ax2.set_ylabel('预测房价', fontsize=12)
ax2.set_title(f'预测值 vs 真实值  (R²={r2:.4f})', fontsize=13)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ 图表已保存至 loss_curve.png")
