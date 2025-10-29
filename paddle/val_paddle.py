import paddle
import paddle.nn as nn
import numpy as np
from PIL import Image
import json
import os
from resnet_paddle import resnet18, resnet34, resnet50
from mobilenet_paddle import mobilenet_v1_small, mobilenet_v1_large, mobilenet_v2_small, mobilenet_v2_large
import paddle.vision.transforms as T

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
    
    model = model_func(num_classes)
    model.set_state_dict(paddle.load(model_path))
    model.eval()
    return model

def predict_image(image_path, model, class_names):
    """预测单张图片"""
    # 数据预处理
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    # 加载和预处理图片
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    # 预测
    with paddle.no_grad():
        outputs = model(input_tensor)
        probabilities = paddle.nn.functional.softmax(outputs[0], axis=0)
        predicted_class_idx = paddle.argmax(probabilities).item()
        confidence = probabilities[predicted_class_idx].item()
    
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
        if file.endswith('.pdparams') and file.startswith('best_'):
            model_name = file.replace('best_', '').replace('_dishes.pdparams', '')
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
