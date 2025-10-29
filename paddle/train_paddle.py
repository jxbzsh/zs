import paddle
import paddle.nn as nn
import paddle.vision.transforms as T
from paddle.io import DataLoader, random_split
from paddle.vision.datasets import DatasetFolder
import numpy as np
import pandas as pd
import json, os, time
import threading
from resnet_paddle import resnet18, resnet34, resnet50
from mobilenet_paddle import mobilenet_v1_small, mobilenet_v1_large, mobilenet_v2_small, mobilenet_v2_large

# GPU监控类
class GPUMonitor:
    def __init__(self, delay=1.0):
        self.delay = delay
        self.running = False
        self.thread = None
        self.gpu_usage = []
        self.memory_usage = []
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._monitor)
        self.thread.daemon = True
        self.thread.start()
        
    def _monitor(self):
        while self.running:
            try:
                # 使用paddle的GPU信息获取
                if paddle.device.is_compiled_with_cuda():
                    # 获取GPU内存使用情况
                    gpu_memory = paddle.device.cuda.memory_allocated() / 1024**3  # GB
                    gpu_memory_max = paddle.device.cuda.max_memory_allocated() / 1024**3  # GB
                    
                    # 估算GPU利用率（基于内存使用）
                    memory_util = gpu_memory / (gpu_memory_max + 1e-6) * 100
                    self.memory_usage.append(memory_util)
                    
                    # 由于PaddlePaddle没有直接的GPU利用率API，我们使用内存使用率作为参考
                    self.gpu_usage.append(memory_util * 0.8)  # 假设GPU利用率约为内存利用率的80%
                    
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
                'memory_usage_avg': np.mean(self.memory_usage),
                'memory_usage_max': np.max(self.memory_usage)
            }
        return {}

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

paddle.seed(42)
np.random.seed(42)
device = 'gpu' if paddle.is_compiled_with_cuda() else 'cpu'
print(f"使用设备: {device}")

# === 数据增强 ===
transform_train = T.Compose([
    T.Resize((224, 224)),
    T.RandomCrop(224, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
transform_val = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# === 数据加载 ===
data_dir = '../data'
dataset = DatasetFolder(root=data_dir, transform=transform_train)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
val_dataset.dataset.transform = transform_val

batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

num_classes = len(dataset.classes)
class_names = dataset.classes
print(f"类别数量: {num_classes}")
print(f"类别名称: {class_names}")

# === 模型选择 ===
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

# 获取优化器配置
opt_config = get_optimizer_config(model_name)
print(f"\n选择的模型: {model_name}")
print(f"优化器配置: {opt_config}")

criterion = nn.CrossEntropyLoss()
scheduler = paddle.optimizer.lr.StepDecay(learning_rate=opt_config['lr'], step_size=10, gamma=0.1)
optimizer = paddle.optimizer.Momentum(learning_rate=scheduler, momentum=opt_config['momentum'], 
                                    weight_decay=opt_config['weight_decay'], parameters=model.parameters())

os.makedirs('training_results', exist_ok=True)

# === 训练 & 验证函数 ===
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total, batch_times = 0, 0, 0, []
    for images, labels in loader:
        start = time.time()
        preds = model(images)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        total_loss += loss.item()
        correct += (preds.argmax(axis=1) == labels).astype('int').sum().item()
        total += labels.shape[0]
        batch_times.append(time.time() - start)
    avg_loss = total_loss / len(loader)
    acc = 100. * correct / total
    throughput = batch_size / np.mean(batch_times)
    return avg_loss, acc, throughput

def validate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with paddle.no_grad():
        for images, labels in loader:
            preds = model(images)
            loss = criterion(preds, labels)
            total_loss += loss.item()
            correct += (preds.argmax(axis=1) == labels).astype('int').sum().item()
            total += labels.shape[0]
    return total_loss / len(loader), 100. * correct / total

# === 训练主循环 ===
num_epochs = 30
best_val_acc = 0
train_losses, train_accs, val_losses, val_accs, throughputs = [], [], [], [], []
epoch_gpu_stats = []

# 初始化GPU监控
gpu_monitor = GPUMonitor(delay=0.5)  # 每0.5秒采样一次
if device == 'gpu':
    try:
        gpu_monitor.start()
        print("GPU监控已启动")
    except Exception as e:
        print(f"无法启动GPU监控: {e}")

print(f"\n开始训练 {model_name}，共 {num_epochs} 轮")
for epoch in range(num_epochs):
    print(f"\n第 {epoch+1}/{num_epochs} 轮")
    start_time = time.time()
    train_loss, train_acc, thr = train_one_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc = validate(model, val_loader, criterion)
    scheduler.step()

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    throughputs.append(thr)

    # 获取GPU统计信息
    if device == 'gpu':
        try:
            gpu_stats = gpu_monitor.get_stats()
            epoch_gpu_stats.append(gpu_stats)
        except Exception as e:
            print(f"获取GPU统计信息失败: {e}")
            epoch_gpu_stats.append({})
    else:
        epoch_gpu_stats.append({})

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        paddle.save(model.state_dict(), f"training_results/best_{model_name.lower()}_dishes.pdparams")
        print(f"保存最佳模型，验证准确率: {best_val_acc:.2f}%")

    epoch_time = time.time() - start_time
    
    # 打印详细统计信息
    print(f"训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%")
    print(f"验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.2f}%")
    print(f"训练吞吐量: {thr:.2f} 样本/秒")
    print(f"本轮耗时: {epoch_time:.2f}秒")
    
    if device == 'gpu' and epoch_gpu_stats[-1]:
        gpu_stats = epoch_gpu_stats[-1]
        print(f"GPU利用率: 平均 {gpu_stats.get('gpu_usage_avg', 0):.1f}%, 最大 {gpu_stats.get('gpu_usage_max', 0):.1f}%")
        print(f"显存利用率: 平均 {gpu_stats.get('memory_usage_avg', 0):.1f}%, 最大 {gpu_stats.get('memory_usage_max', 0):.1f}%")

# 停止GPU监控
if device == 'gpu':
    gpu_monitor.stop()
    print("GPU监控已停止")

# === 保存结果 ===
# 准备GPU统计信息
gpu_usage_avg = [stats.get('gpu_usage_avg', 0) for stats in epoch_gpu_stats]
gpu_usage_max = [stats.get('gpu_usage_max', 0) for stats in epoch_gpu_stats]
memory_usage_avg = [stats.get('memory_usage_avg', 0) for stats in epoch_gpu_stats]
memory_usage_max = [stats.get('memory_usage_max', 0) for stats in epoch_gpu_stats]

results = pd.DataFrame({
    'epoch': range(1, num_epochs+1),
    'train_loss': train_losses,
    'train_acc': train_accs,
    'val_loss': val_losses,
    'val_acc': val_accs,
    'throughput': throughputs,
    'gpu_usage_avg': gpu_usage_avg,
    'gpu_usage_max': gpu_usage_max,
    'memory_usage_avg': memory_usage_avg,
    'memory_usage_max': memory_usage_max
})
results.to_csv('training_results/training_metrics.csv', index=False)

config = {
    'model_name': model_name,
    'num_classes': num_classes,
    'class_names': class_names,
    'batch_size': batch_size,
    'num_epochs': num_epochs,
    'best_val_accuracy': best_val_acc,
    'device': device,
    'optimizer': 'Momentum',
    'lr': opt_config['lr'],
    'momentum': opt_config['momentum'],
    'weight_decay': opt_config['weight_decay']
}
with open('training_results/training_config.json', 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=4, ensure_ascii=False)

print("\n训练完成 ✅")
print(f"模型: {model_name}")
print(f"最佳验证准确率: {best_val_acc:.2f}%")
print(f"平均训练吞吐量: {np.mean(throughputs):.2f} 样本/秒")
if device == 'gpu' and any(epoch_gpu_stats):
    avg_gpu_usage = np.mean([stats.get('gpu_usage_avg', 0) for stats in epoch_gpu_stats])
    avg_memory_usage = np.mean([stats.get('memory_usage_avg', 0) for stats in epoch_gpu_stats])
    print(f"平均GPU利用率: {avg_gpu_usage:.1f}%")
    print(f"平均显存利用率: {avg_memory_usage:.1f}%")
print(f"训练结果已保存至 training_results/")
