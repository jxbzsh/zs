import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
from resnet_tf import resnet18, resnet34, resnet50
from mobilenet_tf import mobilenet_v1_small, mobilenet_v1_large, mobilenet_v2_small, mobilenet_v2_large

def load_model(model_path, model_name, num_classes):
    """加载训练好的模型"""
    models = {
        'resnet18': resnet18,
        'resnet34': resnet34,
        'resnet50': resnet50,
        'mobilenetv1_small': mobilenet_v1_small,
        'mobilenetv1_large': mobilenet_v1_large,
        'mobilenetv2_small': mobilenet_v2_small,
        'mobilenetv2_large': mobilenet_v2_large
    }
    
    # 查找匹配的模型
    model_func = None
    for key, func in models.items():
        if key in model_name.lower():
            model_func = func
            break
    
    if model_func is None:
        print(f"未找到匹配的模型: {model_name}")
        return None
    
    model = model_func(num_classes=num_classes)
    model.load_weights(model_path)
    return model

def predict_image(image_path, model, class_names):
    """预测单张图片"""
    # 加载和预处理图片
    image = Image.open(image_path).convert('RGB')
    image = image.resize((224, 224))
    image_array = np.array(image) / 255.0
    
    # 标准化
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_array = (image_array - mean) / std
    
    # 添加batch维度
    input_tensor = np.expand_dims(image_array, axis=0)
    
    # 预测
    predictions = model(input_tensor)
    probabilities = tf.nn.softmax(predictions[0])
    predicted_class_idx = tf.argmax(probabilities).numpy()
    confidence = probabilities[predicted_class_idx].numpy()
    
    predicted_class = class_names[predicted_class_idx]
    return predicted_class, confidence

def list_available_models():
    """列出可用的训练好的模型"""
    results_dir = 'training_results'
    if not os.path.exists(results_dir):
        print("未找到训练结果目录")
        return []
    
    models = []
    for file in os.listdir(results_dir):
        if file.endswith('.h5') and file.startswith('best_'):
            model_name = file.replace('best_', '').replace('_dishes.h5', '')
            models.append((file, model_name))
    
    return models

def main():
    # 列出可用的模型
    available_models = list_available_models()
    
    if not available_models:
        print("未找到任何训练好的模型，请先运行训练脚本")
        return
    
    print("可用的训练好的模型:")
    for i, (filename, model_name) in enumerate(available_models, 1):
        print(f"{i}. {model_name}")
    
    # 选择模型
    try:
        choice = int(input(f"\n请选择模型 (1-{len(available_models)}): ")) - 1
        if choice < 0 or choice >= len(available_models):
            print("无效选择")
            return
        
        selected_file, model_name = available_models[choice]
        model_path = os.path.join('training_results', selected_file)
    except ValueError:
        print("请输入有效数字")
        return
    
    # 加载配置
    config_path = 'training_results/training_config.json'
    if not os.path.exists(config_path):
        print("未找到训练配置文件")
        return
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    num_classes = config['num_classes']
    class_names = config['class_names']
    
    # 加载模型
    model = load_model(model_path, model_name, num_classes)
    
    if model is None:
        return
    
    print(f"\n已加载模型: {model_name}")
    print(f"类别: {class_names}")
    
    # 交互式预测
    while True:
        image_path = input("\n请输入图片路径 (输入 'quit' 退出): ")
        if image_path.lower() == 'quit':
            break
        
        if not os.path.exists(image_path):
            print("文件不存在，请重新输入")
            continue
        
        try:
            predicted_class, confidence = predict_image(image_path, model, class_names)
            print(f"预测结果: {predicted_class}")
            print(f"置信度: {confidence:.4f} ({confidence*100:.2f}%)")
        except Exception as e:
            print(f"预测失败: {e}")

if __name__ == "__main__":
    main()
