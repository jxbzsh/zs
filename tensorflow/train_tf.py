import tensorflow as tf
import os, json, time
import numpy as np
import pandas as pd
import threading
from resnet_tf import resnet18, resnet34, resnet50
from mobilenet_tf import mobilenet_v1_small, mobilenet_v1_large, mobilenet_v2_small, mobilenet_v2_large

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
                # 使用TensorFlow的GPU信息获取
                if tf.config.list_physical_devices('GPU'):
                    # 获取GPU内存使用情况
                    gpu_memory = tf.config.experimental.get_memory_info('GPU:0')
                    current_memory = gpu_memory['current'] / 1024**3  # GB
                    peak_memory = gpu_memory['peak'] / 1024**3  # GB
                    
                    # 估算GPU利用率（基于内存使用）
                    memory_util = current_memory / (peak_memory + 1e-6) * 100
                    self.memory_usage.append(memory_util)
                    
                    # 由于TensorFlow没有直接的GPU利用率API，我们使用内存使用率作为参考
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
        model = model_func(num_classes=num_classes)
        return model, model_name
    else:
        print("无效选择，默认使用ResNet18")
        return resnet18(num_classes=num_classes), "ResNet18"

def get_optimizer_config(model_name):
    """根据模型类型返回优化器配置"""
    if 'mobilenet' in model_name.lower():
        return {
            'lr': 1e-3,
            'momentum': 0.9
        }
    else:  # ResNet
        return {
            'lr': 1e-3,
            'momentum': 0.9
        }

tf.random.set_seed(42)
np.random.seed(42)
device_name = tf.test.gpu_device_name() or 'CPU'
print(f"使用设备: {device_name}")

# === 数据加载与增强 ===
data_dir = '../data'
img_size = (224, 224)
batch_size = 32

train_ds_raw = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset='training', seed=42,
    image_size=img_size, batch_size=batch_size)

val_ds_raw = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir, validation_split=0.2, subset='validation', seed=42,
    image_size=img_size, batch_size=batch_size)

# ✅ 保存类别名称
class_names = train_ds_raw.class_names
num_classes = len(class_names)
print(f"类别数量: {num_classes}, 类别名称: {class_names}")

# === 性能优化 ===
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds_raw.shuffle(512).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds_raw.prefetch(buffer_size=AUTOTUNE)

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

# === 编译模型 ===
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(opt_config['lr'], decay_steps=10000, decay_rate=0.1)
optimizer = tf.keras.optimizers.SGD(learning_rate=lr_schedule, momentum=opt_config['momentum'])
model.compile(optimizer=optimizer,
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# 自定义回调函数用于监控吞吐量和GPU使用情况
class TrainingMonitorCallback(tf.keras.callbacks.Callback):
    def __init__(self, gpu_monitor, batch_size):
        super().__init__()
        self.gpu_monitor = gpu_monitor
        self.batch_size = batch_size
        self.epoch_times = []
        self.throughputs = []
        self.gpu_stats = []
        
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()
        
    def on_epoch_end(self, epoch, logs=None):
        epoch_time = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_time)
        
        # 计算吞吐量（样本/秒）
        total_samples = len(self.model.train_ds) * self.batch_size
        throughput = total_samples / epoch_time
        self.throughputs.append(throughput)
        
        # 获取GPU统计信息
        if self.gpu_monitor:
            gpu_stats = self.gpu_monitor.get_stats()
            self.gpu_stats.append(gpu_stats)
        else:
            self.gpu_stats.append({})
            
        # 打印详细统计信息
        print(f"\n第 {epoch+1} 轮训练完成:")
        print(f"训练损失: {logs.get('loss', 0):.4f}, 训练准确率: {logs.get('accuracy', 0)*100:.2f}%")
        print(f"验证损失: {logs.get('val_loss', 0):.4f}, 验证准确率: {logs.get('val_accuracy', 0)*100:.2f}%")
        print(f"训练吞吐量: {throughput:.2f} 样本/秒")
        print(f"本轮耗时: {epoch_time:.2f}秒")
        
        if self.gpu_monitor and self.gpu_stats[-1]:
            gpu_stats = self.gpu_stats[-1]
            print(f"GPU利用率: 平均 {gpu_stats.get('gpu_usage_avg', 0):.1f}%, 最大 {gpu_stats.get('gpu_usage_max', 0):.1f}%")
            print(f"显存利用率: 平均 {gpu_stats.get('memory_usage_avg', 0):.1f}%, 最大 {gpu_stats.get('memory_usage_max', 0):.1f}%")

# === 训练 ===
os.makedirs('training_results', exist_ok=True)

# 初始化GPU监控
gpu_monitor = GPUMonitor(delay=0.5)  # 每0.5秒采样一次
if 'GPU' in device_name:
    try:
        gpu_monitor.start()
        print("GPU监控已启动")
    except Exception as e:
        print(f"无法启动GPU监控: {e}")
        gpu_monitor = None
else:
    gpu_monitor = None

# 创建训练监控回调
training_monitor = TrainingMonitorCallback(gpu_monitor, batch_size)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(f"training_results/best_{model_name.lower()}_dishes.h5",
                                       save_best_only=True, monitor='val_accuracy', mode='max'),
    tf.keras.callbacks.CSVLogger('training_results/training_log.csv'),
    training_monitor
]

epochs = 30
start_time = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=0)
print(f"总训练时间: {time.time() - start_time:.2f}s")

# 停止GPU监控
if gpu_monitor:
    gpu_monitor.stop()
    print("GPU监控已停止")

# === 保存配置 ===
best_acc = max(history.history['val_accuracy'])
config = {
    'model_name': model_name,
    'num_classes': num_classes,
    'class_names': train_ds.class_names,
    'batch_size': batch_size,
    'num_epochs': epochs,
    'best_val_accuracy': float(best_acc),
    'device': device_name,
    'optimizer': 'SGD',
    'learning_rate': opt_config['lr'],
    'momentum': opt_config['momentum']
}
with open('training_results/training_config.json', 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=4, ensure_ascii=False)

# 准备GPU统计信息
gpu_usage_avg = [stats.get('gpu_usage_avg', 0) for stats in training_monitor.gpu_stats]
gpu_usage_max = [stats.get('gpu_usage_max', 0) for stats in training_monitor.gpu_stats]
memory_usage_avg = [stats.get('memory_usage_avg', 0) for stats in training_monitor.gpu_stats]
memory_usage_max = [stats.get('memory_usage_max', 0) for stats in training_monitor.gpu_stats]

# 创建包含所有指标的DataFrame
df = pd.DataFrame(history.history)
df['epoch'] = range(1, epochs + 1)
df['throughput'] = training_monitor.throughputs
df['epoch_time'] = training_monitor.epoch_times
df['gpu_usage_avg'] = gpu_usage_avg
df['gpu_usage_max'] = gpu_usage_max
df['memory_usage_avg'] = memory_usage_avg
df['memory_usage_max'] = memory_usage_max

df.to_csv('training_results/training_metrics.csv', index=False)
print(f"训练完成 ✅ 模型: {model_name}")
print(f"最佳验证准确率: {best_acc:.2%}")
print(f"平均训练吞吐量: {np.mean(training_monitor.throughputs):.2f} 样本/秒")
if gpu_monitor and any(training_monitor.gpu_stats):
    avg_gpu_usage = np.mean([stats.get('gpu_usage_avg', 0) for stats in training_monitor.gpu_stats])
    avg_memory_usage = np.mean([stats.get('memory_usage_avg', 0) for stats in training_monitor.gpu_stats])
    print(f"平均GPU利用率: {avg_gpu_usage:.1f}%")
    print(f"平均显存利用率: {avg_memory_usage:.1f}%")
print(f"训练结果已保存至 training_results/")
