import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv2d(nn.Module):
    """深度可分离卷积"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(DepthwiseSeparableConv2d, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class MobileNetBlock(nn.Module):
    """MobileNet基本块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(MobileNetBlock, self).__init__()
        self.conv1 = DepthwiseSeparableConv2d(in_channels, out_channels, 3, stride, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = DepthwiseSeparableConv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 如果输入输出通道数不同或stride不为1，需要下采样
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        out = F.relu(out)
        return out


class MobileNet(nn.Module):
    """MobileNet模型"""
    def __init__(self, num_classes=1000, width_multiplier=1.0):
        super(MobileNet, self).__init__()
        
        # 根据宽度乘数调整通道数
        def make_divisible(v, divisor, min_value=None):
            if min_value is None:
                min_value = divisor
            new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        # 第一层
        self.conv1 = nn.Conv2d(3, make_divisible(32 * width_multiplier, 8), 3, 2, 1)
        self.bn1 = nn.BatchNorm2d(make_divisible(32 * width_multiplier, 8))
        
        # MobileNet块
        self.layers = nn.ModuleList([
            MobileNetBlock(make_divisible(32 * width_multiplier, 8), make_divisible(64 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(64 * width_multiplier, 8), make_divisible(128 * width_multiplier, 8), 2),
            MobileNetBlock(make_divisible(128 * width_multiplier, 8), make_divisible(128 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(128 * width_multiplier, 8), make_divisible(256 * width_multiplier, 8), 2),
            MobileNetBlock(make_divisible(256 * width_multiplier, 8), make_divisible(256 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(256 * width_multiplier, 8), make_divisible(512 * width_multiplier, 8), 2),
            MobileNetBlock(make_divisible(512 * width_multiplier, 8), make_divisible(512 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(512 * width_multiplier, 8), make_divisible(512 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(512 * width_multiplier, 8), make_divisible(512 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(512 * width_multiplier, 8), make_divisible(512 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(512 * width_multiplier, 8), make_divisible(512 * width_multiplier, 8), 1),
            MobileNetBlock(make_divisible(512 * width_multiplier, 8), make_divisible(1024 * width_multiplier, 8), 2),
            MobileNetBlock(make_divisible(1024 * width_multiplier, 8), make_divisible(1024 * width_multiplier, 8), 1),
        ])
        
        # 全局平均池化和分类器
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(make_divisible(1024 * width_multiplier, 8), num_classes)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        
        for layer in self.layers:
            x = layer(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def mobilenet_v1(num_classes=1000, width_multiplier=1.0):
    """MobileNet V1"""
    return MobileNet(num_classes, width_multiplier)


def mobilenet_v1_small(num_classes=1000):
    """MobileNet V1 Small (width_multiplier=0.5)"""
    return MobileNet(num_classes, 0.5)


def mobilenet_v1_large(num_classes=1000):
    """MobileNet V1 Large (width_multiplier=1.0)"""
    return MobileNet(num_classes, 1.0)


# MobileNet V2实现
class InvertedResidual(nn.Module):
    """倒残差块"""
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        
        layers = []
        if expand_ratio != 1:
            # pw
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):
    """MobileNet V2"""
    def __init__(self, num_classes=1000, width_multiplier=1.0):
        super(MobileNetV2, self).__init__()
        
        def make_divisible(v, divisor, min_value=None):
            if min_value is None:
                min_value = divisor
            new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v
        
        # 构建网络
        input_channel = make_divisible(32 * width_multiplier, 8)
        last_channel = make_divisible(1280 * width_multiplier, 8)
        
        # 第一层
        self.features = [nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
                        nn.BatchNorm2d(input_channel),
                        nn.ReLU6(inplace=True)]
        
        # 倒残差块
        inverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        
        for t, c, n, s in inverted_residual_setting:
            output_channel = make_divisible(c * width_multiplier, 8)
            for i in range(n):
                stride = s if i == 0 else 1
                self.features.append(InvertedResidual(input_channel, output_channel, stride, t))
                input_channel = output_channel
        
        # 最后一层
        self.features.append(nn.Conv2d(input_channel, last_channel, 1, 1, 0, bias=False))
        self.features.append(nn.BatchNorm2d(last_channel))
        self.features.append(nn.ReLU6(inplace=True))
        
        self.features = nn.Sequential(*self.features)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(last_channel, num_classes),
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.mean([2, 3])
        x = self.classifier(x)
        return x


def mobilenet_v2(num_classes=1000, width_multiplier=1.0):
    """MobileNet V2"""
    return MobileNetV2(num_classes, width_multiplier)


def mobilenet_v2_small(num_classes=1000):
    """MobileNet V2 Small (width_multiplier=0.5)"""
    return MobileNetV2(num_classes, 0.5)


def mobilenet_v2_large(num_classes=1000):
    """MobileNet V2 Large (width_multiplier=1.0)"""
    return MobileNetV2(num_classes, 1.0)
