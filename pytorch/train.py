import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor, Resize, Normalize, RandomHorizontalFlip, RandomCrop
import numpy as np
import time
import GPUtil
from threading import Thread
import pandas as pd
import json
import os
from resnet import resnet18, resnet34, resnet50
from mobilenet import mobilenet_v1_small, mobilenet_v1_large, mobilenet_v2_small, mobilenet_v2_large
from torchviz import make_dot

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

class GPUMonitor:
    def __init__(self, delay=1.0):
        self.delay = delay
        self.running = False
        self.thread = None
        self.gpu_usage = []
        self.memory_usage = []
        self.memory_used = []  # 已使用显存 (MB)
        self.memory_total = []  # 总显存 (MB)
        self.temperature = []  # GPU温度
        self.timestamps = []  # 时间戳

    def start(self):
        self.running = True
        self.thread = Thread(target=self._monitor)
        self.thread.daemon = True
        self.thread.start()

    def _monitor(self):
        while self.running:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]  # 假设使用第一个GPU
                    self.gpu_usage.append(gpu.load * 100)  # GPU利用率百分比
                    self.memory_usage.append(gpu.memoryUtil * 100)  # 显存利用率百分比
                    self.memory_used.append(gpu.memoryUsed)  # 已使用显存 (MB)
                    self.memory_total.append(gpu.memoryTotal)  # 总显存 (MB)
                    self.temperature.append(gpu.temperature)  # GPU温度 (°C)
                    self.timestamps.append(time.time())
                time.sleep(self.delay)
            except Exception as e:
                print(f"GPU监控错误: {e}")
                time.sleep(self.delay)

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()

    def get_stats(self):
        if self.gpu_usage:
            return {
                'gpu_usage_avg': np.mean(self.gpu_usage),
                'gpu_usage_max': np.max(self.gpu_usage),
                'gpu_usage_min': np.min(self.gpu_usage),
                'memory_usage_avg': np.mean(self.memory_usage),
                'memory_usage_max': np.max(self.memory_usage),
                'memory_usage_min': np.min(self.memory_usage),
                'memory_used_avg': np.mean(self.memory_used),
                'memory_used_max': np.max(self.memory_used),
                'memory_total': self.memory_total[0] if self.memory_total else 0,
                'temperature_avg': np.mean(self.temperature),
                'temperature_max': np.max(self.temperature),
                'temperature_min': np.min(self.temperature),
                'monitoring_duration': self.timestamps[-1] - self.timestamps[0] if len(self.timestamps) > 1 else 0
            }
        return {}

    def reset_stats(self):
        """重置统计数据，用于每个epoch开始时"""
        self.gpu_usage = []
        self.memory_usage = []
        self.memory_used = []
        self.memory_total = []
        self.temperature = []
        self.timestamps = []

def get_model(model_choice, num_classes):
    """根据选择创建模型"""
    models = {
        '1': (resnet18, "ResNet18"),
        '2': (resnet34, "ResNet34"),
        '3': (resnet50, "ResNet50"),
        '4': (mobilenet_v1_small, "MobileNetV1_Small"),
        '5': (mobilenet_v1_large, "MobileNetV1_Large"),
        '6': (mobilenet_v2_small, "MobileNetV2_Small"),
        '7': (mobilenet_v2_large, "MobileNetV2_Large")
    }
    
    if model_choice in models:
        model_func, model_name = models[model_choice]
        model = model_func(num_classes)
        return model, model_name
    else:
        print("无效选择，默认使用ResNet18")
        return resnet18(num_classes), "ResNet18"

def get_optimizer_config(model_name):
    """根据模型类型返回优化器配置"""
    if 'mobilenet' in model_name.lower():
        return {
            'lr': 0.001,
            'momentum': 0.9,
            'weight_decay': 4e-5
        }
    else:  # ResNet
        return {
            'lr': 0.001,
            'momentum': 0.9,
            'weight_decay': 5e-4
        }

# 数据预处理和增强
transform_train = transforms.Compose([
    Resize((224, 224)),
    RandomCrop(224, padding=4),
    RandomHorizontalFlip(),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 加载数据集
data_dir = '../data'
train_dataset = datasets.ImageFolder(data_dir, transform=transform_train)
val_dataset = datasets.ImageFolder(data_dir, transform=transform_val)

# 分割训练和验证集
train_size = int(0.8 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_dataset, _ = torch.utils.data.random_split(train_dataset, [train_size, val_size])
val_dataset, _ = torch.utils.data.random_split(val_dataset, [val_size, train_size])

# 更新验证集的transform
val_dataset.dataset.transform = transform_val

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

num_classes = len(train_dataset.dataset.classes)
class_names = train_dataset.dataset.classes
print(f"类别数量: {num_classes}")
print(f"类别名称: {class_names}")

# 模型选择
print("\n请选择要训练的模型:")
print("=== ResNet 系列 ===")
print("1. ResNet18")
print("2. ResNet34")
print("3. ResNet50")
print("\n=== MobileNet 系列 ===")
print("4. MobileNet V1 Small")
print("5. MobileNet V1 Large")
print("6. MobileNet V2 Small")
print("7. MobileNet V2 Large")

choice = input("\n请输入选择 (1-7): ")
model, model_name = get_model(choice, num_classes)
model = model.to(device)

# 获取优化器配置
opt_config = get_optimizer_config(model_name)
print(f"\n选择的模型: {model_name}")
print(f"优化器配置: {opt_config}")

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), **opt_config)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# 训练函数（增加吞吐量计算）
def train(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    batch_times = []

    for inputs, targets in train_loader:
        batch_start_time = time.time()

        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        batch_time = time.time() - batch_start_time
        batch_times.append(batch_time)

    train_loss = running_loss / len(train_loader)
    train_acc = 100. * correct / total

    # 计算吞吐量（样本/秒）
    if batch_times:
        avg_batch_time = np.mean(batch_times)
        throughput = batch_size / avg_batch_time
    else:
        throughput = 0

    return train_loss, train_acc, throughput

# 验证函数
def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    val_loss = running_loss / len(val_loader)
    val_acc = 100. * correct / total
    return val_loss, val_acc

# 创建结果目录
os.makedirs('training_results', exist_ok=True)

# 训练模型
num_epochs = 30
best_val_acc = 0.0
train_losses, train_accs = [], []
val_losses, val_accs = [], []
throughputs = []
epoch_gpu_stats = []

# 初始化GPU监控
gpu_monitor = GPUMonitor(delay=0.5)  # 每0.5秒采样一次
if device.type == 'cuda':
    try:
        gpu_monitor.start()
    except Exception as e:
        print(f"无法启动GPU监控: {e}")

print(f"\n开始训练 {model_name}，共 {num_epochs} 轮")
for epoch in range(num_epochs):
    print(f"\n第 {epoch+1}/{num_epochs} 轮")
    start_time = time.time()
    
    # 重置GPU监控统计（每个epoch开始时）
    if device.type == 'cuda':
        gpu_monitor.reset_stats()

    train_loss, train_acc, throughput = train(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = validate(model, val_loader, criterion, device)

    # 更新学习率
    scheduler.step()

    # 记录指标
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    throughputs.append(throughput)

    # 获取GPU统计信息
    if device.type == 'cuda':
        try:
            gpu_stats = gpu_monitor.get_stats()
            epoch_gpu_stats.append(gpu_stats)
        except Exception as e:
            print(f"获取GPU统计信息失败: {e}")
            epoch_gpu_stats.append({})
    else:
        epoch_gpu_stats.append({})

    # 保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), f'training_results/best_{model_name.lower()}_dishes.pth')
        print(f"保存最佳模型，验证准确率: {best_val_acc:.2f}%")

    epoch_time = time.time() - start_time

    # 打印详细统计信息
    print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
    print(f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%")
    print(f"训练吞吐量: {throughput:.2f} 样本/秒")
    print(f"本轮耗时: {epoch_time:.2f}秒")

    if device.type == 'cuda' and epoch_gpu_stats[-1]:
        gpu_stats = epoch_gpu_stats[-1]
        print(f"GPU利用率: 平均 {gpu_stats.get('gpu_usage_avg', 0):.1f}%, 峰值 {gpu_stats.get('gpu_usage_max', 0):.1f}%, 最低 {gpu_stats.get('gpu_usage_min', 0):.1f}%")
        print(f"显存利用率: 平均 {gpu_stats.get('memory_usage_avg', 0):.1f}%, 峰值 {gpu_stats.get('memory_usage_max', 0):.1f}%, 最低 {gpu_stats.get('memory_usage_min', 0):.1f}%")
        print(f"显存使用: 平均 {gpu_stats.get('memory_used_avg', 0):.0f}MB, 峰值 {gpu_stats.get('memory_used_max', 0):.0f}MB, 总计 {gpu_stats.get('memory_total', 0):.0f}MB")
        print(f"GPU温度: 平均 {gpu_stats.get('temperature_avg', 0):.1f}°C, 最高 {gpu_stats.get('temperature_max', 0):.1f}°C, 最低 {gpu_stats.get('temperature_min', 0):.1f}°C")

# 停止GPU监控
if device.type == 'cuda':
    try:
        gpu_monitor.stop()
    except:
        pass

# 保存训练结果到CSV文件
results_df = pd.DataFrame({
    'epoch': range(1, num_epochs + 1),
    'train_loss': train_losses,
    'train_accuracy': train_accs,
    'val_loss': val_losses,
    'val_accuracy': val_accs,
    'throughput': throughputs,
    'gpu_usage_avg': [stats.get('gpu_usage_avg', 0) for stats in epoch_gpu_stats],
    'gpu_usage_max': [stats.get('gpu_usage_max', 0) for stats in epoch_gpu_stats],
    'gpu_usage_min': [stats.get('gpu_usage_min', 0) for stats in epoch_gpu_stats],
    'memory_usage_avg': [stats.get('memory_usage_avg', 0) for stats in epoch_gpu_stats],
    'memory_usage_max': [stats.get('memory_usage_max', 0) for stats in epoch_gpu_stats],
    'memory_usage_min': [stats.get('memory_usage_min', 0) for stats in epoch_gpu_stats],
    'memory_used_avg': [stats.get('memory_used_avg', 0) for stats in epoch_gpu_stats],
    'memory_used_max': [stats.get('memory_used_max', 0) for stats in epoch_gpu_stats],
    'memory_total': [stats.get('memory_total', 0) for stats in epoch_gpu_stats],
    'temperature_avg': [stats.get('temperature_avg', 0) for stats in epoch_gpu_stats],
    'temperature_max': [stats.get('temperature_max', 0) for stats in epoch_gpu_stats],
    'temperature_min': [stats.get('temperature_min', 0) for stats in epoch_gpu_stats]
})

results_df.to_csv('training_results/training_metrics.csv', index=False)

# 保存训练配置
config = {
    'model_name': model_name,
    'num_classes': num_classes,
    'class_names': class_names,
    'batch_size': batch_size,
    'num_epochs': num_epochs,
    'best_val_accuracy': best_val_acc,
    'device': str(device),
    'optimizer': 'SGD',
    'learning_rate': opt_config['lr'],
    'momentum': opt_config['momentum'],
    'weight_decay': opt_config['weight_decay']
}

with open('training_results/training_config.json', 'w') as f:
    json.dump(config, f, indent=4)


print(f"\n===========================训练完成!===========================")
print(f"模型: {model_name}")
print(f"最佳验证准确率: {best_val_acc:.2f}%")
print(f"平均训练吞吐量: {np.mean(throughputs):.2f} 样本/秒")
if device.type == 'cuda' and any(epoch_gpu_stats):
    avg_gpu_usage = np.mean([stats.get('gpu_usage_avg', 0) for stats in epoch_gpu_stats])
    max_gpu_usage = np.max([stats.get('gpu_usage_max', 0) for stats in epoch_gpu_stats])
    avg_memory_usage = np.mean([stats.get('memory_usage_avg', 0) for stats in epoch_gpu_stats])
    max_memory_usage = np.max([stats.get('memory_used_max', 0) for stats in epoch_gpu_stats])
    avg_temperature = np.mean([stats.get('temperature_avg', 0) for stats in epoch_gpu_stats])
    max_temperature = np.max([stats.get('temperature_max', 0) for stats in epoch_gpu_stats])
    
    print(f"GPU利用率: 平均 {avg_gpu_usage:.1f}%, 峰值 {max_gpu_usage:.1f}%")
    print(f"显存利用率: 平均 {avg_memory_usage:.1f}%, 峰值使用 {max_memory_usage:.0f}MB")
    print(f"GPU温度: 平均 {avg_temperature:.1f}°C, 最高 {max_temperature:.1f}°C")
    
    # 计算总体监控时长
    total_monitoring_time = sum([stats.get('monitoring_duration', 0) for stats in epoch_gpu_stats])
    print(f"GPU监控总时长: {total_monitoring_time:.1f}秒")

print(f"训练结果已保存至 training_results/ 目录")
print(f"最佳模型已保存为: training_results/best_{model_name.lower()}_dishes.pth")
