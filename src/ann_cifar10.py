import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# -------------------------------------------------------------------
# 1. 定义超参数和数据路径
# -------------------------------------------------------------------
# 定义一些超参数
EPOCHS = 20  # 训练的回合数
BATCH_SIZE = 64  # 每批训练的样本数
LEARNING_RATE = 0.001  # 学习率

# 定义数据路径
# 我们假设 MyProject 是根目录
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(project_root, 'data', 'cifar10', 'cifar10_images')
train_dir = os.path.join(data_dir, 'train')
test_dir = os.path.join(data_dir, 'test')
results_dir = os.path.join(project_root, 'results')

# 确保 results 文件夹存在
if not os.path.exists(results_dir):
    os.makedirs(results_dir)


# -------------------------------------------------------------------
# 2. 数据预处理和加载
# -------------------------------------------------------------------
# 定义数据预处理的步骤
# 对于 ANN，我们需要将 32x32x3 的图像展平为 3072 维的向量
# 转换步骤：
# 1. ToTensor(): 将 PIL Image 或 numpy.ndarray 转换为 torch.Tensor，并将像素值从 [0, 255] 缩放到 [0.0, 1.0]
# 2. Normalize(): 用给定的均值和标准差对张量进行归一化。这里使用的值是 CIFAR-10 数据集上计算出的标准值。
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# 使用 ImageFolder 加载数据，它会自动从文件夹结构中推断标签
train_dataset = torchvision.datasets.ImageFolder(root=train_dir, transform=transform)
test_dataset = torchvision.datasets.ImageFolder(root=test_dir, transform=transform)

# 创建 DataLoader
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 获取类别名称
classes = train_dataset.classes
print(f"数据加载完成。检测到类别: {classes}")


# -------------------------------------------------------------------
# 3. 定义神经网络模型 (ANN)
# -------------------------------------------------------------------
class SimpleANN(nn.Module):
    def __init__(self):
        super(SimpleANN, self).__init__()
        # CIFAR-10 图像是 32x32x3，展平后是 3072
        input_size = 32 * 32 * 3
        # 类别数是 10
        num_classes = len(classes)

        # 定义一个简单的三层全连接网络
        self.net = nn.Sequential(
            nn.Flatten(),  # 将输入的图像展平
            nn.Linear(input_size, 512),  # 第一个隐藏层
            nn.ReLU(),  # 激活函数
            nn.Linear(512, 256),  # 第二个隐藏层
            nn.ReLU(),  # 激活函数
            nn.Linear(256, num_classes)  # 输出层
        )

    def forward(self, x):
        return self.net(x)

# 实例化模型
model = SimpleANN()

# 检查是否有可用的 GPU，如果有就使用 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(f"模型已创建，并移动到设备: {device}")


# -------------------------------------------------------------------
# 4. 定义损失函数和优化器
# -------------------------------------------------------------------
criterion = nn.CrossEntropyLoss()  # 交叉熵损失，适用于多分类问题
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Adam 优化器


# -------------------------------------------------------------------
# 5. 训练模型
# -------------------------------------------------------------------
def train_model():
    print("\n" + "="*30)
    print("开始训练...")
    print("="*30)

    # 用于存储每个 epoch 的 loss 和 accuracy
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    for epoch in range(EPOCHS):
        model.train()  # 设置模型为训练模式
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        # 遍历训练数据
        for i, (images, labels) in enumerate(train_loader):
            # 将数据移动到指定的设备 (CPU or GPU)
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()  # 清空梯度
            loss.backward()  # 计算梯度
            optimizer.step()  # 更新权重

            # 统计损失和准确率
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

        # 计算并记录 epoch 的平均损失和准确率
        epoch_loss = running_loss / total_samples
        epoch_acc = correct_predictions / total_samples
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc)

        # 在测试集上评估模型
        test_loss, test_acc = test_model(model)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"Epoch [{epoch+1}/{EPOCHS}], "
              f"训练损失: {epoch_loss:.4f}, 训练准确率: {epoch_acc:.4f}, "
              f"测试损失: {test_loss:.4f}, 测试准确率: {test_acc:.4f}")

    print("\n" + "="*30)
    print("训练完成!")
    print("="*30)
    return history


# -------------------------------------------------------------------
# 6. 测试模型
# -------------------------------------------------------------------
def test_model(model_to_test):
    model_to_test.eval()  # 设置模型为评估模式
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():  # 在评估模式下，我们不需要计算梯度
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model_to_test(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()

    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples
    return epoch_loss, epoch_acc


# -------------------------------------------------------------------
# 7. 绘制并保存结果图
# -------------------------------------------------------------------
def plot_and_save_history(history):
    print("正在生成并保存结果曲线图...")
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

    # 绘制损失曲线
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['test_loss'], label='Test Loss')
    ax1.set_title('Loss Curve')
    ax1.set_ylabel('Loss')
    ax1.legend()

    # 绘制准确率曲线
    ax2.plot(history['train_acc'], label='Train Accuracy')
    ax2.plot(history['test_acc'], label='Test Accuracy')
    ax2.set_title('Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    # 保存图像
    save_path = os.path.join(results_dir, 'ann_cifar10_training_curves.png')
    plt.savefig(save_path)
    print(f"结果图已保存至: {save_path}")
    plt.close()


# -------------------------------------------------------------------
# 8. 主执行函数
# -------------------------------------------------------------------
if __name__ == '__main__':
    training_history = train_model()
    plot_and_save_history(training_history)
    print("\n任务完成。")
