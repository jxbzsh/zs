import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def depthwise_separable_conv(x, filters, kernel_size, strides=1, padding='same'):
    """深度可分离卷积"""
    # Depthwise convolution
    x = layers.DepthwiseConv2D(kernel_size, strides=strides, padding=padding, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # Pointwise convolution
    x = layers.Conv2D(filters, 1, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    return x


def mobilenet_block(x, filters, strides=1):
    """MobileNet基本块"""
    residual = x
    
    # 第一个深度可分离卷积
    x = depthwise_separable_conv(x, filters, 3, strides)
    
    # 第二个深度可分离卷积
    x = depthwise_separable_conv(x, filters, 3, 1)
    
    # 如果需要下采样或通道数变化
    if strides != 1 or residual.shape[-1] != filters:
        residual = layers.Conv2D(filters, 1, strides=strides, use_bias=False)(residual)
        residual = layers.BatchNormalization()(residual)
    
    # 残差连接
    x = layers.Add()([x, residual])
    x = layers.ReLU()(x)
    
    return x


def mobilenet_v1(input_shape=(224, 224, 3), num_classes=1000, width_multiplier=1.0):
    """MobileNet V1"""
    def make_divisible(v, divisor, min_value=None):
        if min_value is None:
            min_value = divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v
    
    inputs = keras.Input(shape=input_shape)
    
    # 第一层
    x = layers.Conv2D(make_divisible(32 * width_multiplier, 8), 3, strides=2, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    # MobileNet块
    x = mobilenet_block(x, make_divisible(64 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(128 * width_multiplier, 8), 2)
    x = mobilenet_block(x, make_divisible(128 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(256 * width_multiplier, 8), 2)
    x = mobilenet_block(x, make_divisible(256 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(512 * width_multiplier, 8), 2)
    x = mobilenet_block(x, make_divisible(512 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(512 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(512 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(512 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(512 * width_multiplier, 8), 1)
    x = mobilenet_block(x, make_divisible(1024 * width_multiplier, 8), 2)
    x = mobilenet_block(x, make_divisible(1024 * width_multiplier, 8), 1)
    
    # 全局平均池化和分类器
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(num_classes)(x)
    
    return keras.Model(inputs, x)


def mobilenet_v1_small(input_shape=(224, 224, 3), num_classes=1000):
    """MobileNet V1 Small (width_multiplier=0.5)"""
    return mobilenet_v1(input_shape, num_classes, 0.5)


def mobilenet_v1_large(input_shape=(224, 224, 3), num_classes=1000):
    """MobileNet V1 Large (width_multiplier=1.0)"""
    return mobilenet_v1(input_shape, num_classes, 1.0)


# MobileNet V2实现
def inverted_residual_block(x, filters, strides, expand_ratio):
    """倒残差块"""
    input_channels = x.shape[-1]
    hidden_dim = int(input_channels * expand_ratio)
    
    # Expansion phase
    if expand_ratio != 1:
        x = layers.Conv2D(hidden_dim, 1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU6()(x)
    
    # Depthwise convolution
    x = layers.DepthwiseConv2D(3, strides=strides, padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU6()(x)
    
    # Projection phase
    x = layers.Conv2D(filters, 1, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    
    # 残差连接
    if strides == 1 and input_channels == filters:
        x = layers.Add()([x, tf.keras.backend.stop_gradient(x)])
    
    return x


def mobilenet_v2(input_shape=(224, 224, 3), num_classes=1000, width_multiplier=1.0):
    """MobileNet V2"""
    def make_divisible(v, divisor, min_value=None):
        if min_value is None:
            min_value = divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v
    
    inputs = keras.Input(shape=input_shape)
    
    # 第一层
    input_channel = make_divisible(32 * width_multiplier, 8)
    x = layers.Conv2D(input_channel, 3, strides=2, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU6()(x)
    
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
            x = inverted_residual_block(x, output_channel, stride, t)
            input_channel = output_channel
    
    # 最后一层
    last_channel = make_divisible(1280 * width_multiplier, 8)
    x = layers.Conv2D(last_channel, 1, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU6()(x)
    
    # 分类器
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(num_classes)(x)
    
    return keras.Model(inputs, x)


def mobilenet_v2_small(input_shape=(224, 224, 3), num_classes=1000):
    """MobileNet V2 Small (width_multiplier=0.5)"""
    return mobilenet_v2(input_shape, num_classes, 0.5)


def mobilenet_v2_large(input_shape=(224, 224, 3), num_classes=1000):
    """MobileNet V2 Large (width_multiplier=1.0)"""
    return mobilenet_v2(input_shape, num_classes, 1.0)
