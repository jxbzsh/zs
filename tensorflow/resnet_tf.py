import tensorflow as tf
from tensorflow.keras import layers, models

class BasicBlock(tf.keras.Model):
    expansion = 1
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = layers.Conv2D(out_channels, 3, strides=stride, padding='same', use_bias=False)
        self.bn1 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.conv2 = layers.Conv2D(out_channels, 3, padding='same', use_bias=False)
        self.bn2 = layers.BatchNormalization()

        self.shortcut = None
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = models.Sequential([
                layers.Conv2D(out_channels * self.expansion, 1, strides=stride, use_bias=False),
                layers.BatchNormalization()
            ])

    def call(self, x, training=False):
        out = self.conv1(x)
        out = self.bn1(out, training=training)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out, training=training)
        shortcut = x if self.shortcut is None else self.shortcut(x, training=training)
        out = self.relu(out + shortcut)
        return out


class Bottleneck(tf.keras.Model):
    expansion = 4
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = layers.Conv2D(out_channels, 1, use_bias=False)
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(out_channels, 3, strides=stride, padding='same', use_bias=False)
        self.bn2 = layers.BatchNormalization()
        self.conv3 = layers.Conv2D(out_channels * self.expansion, 1, use_bias=False)
        self.bn3 = layers.BatchNormalization()
        self.relu = layers.ReLU()

        self.shortcut = None
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = models.Sequential([
                layers.Conv2D(out_channels * self.expansion, 1, strides=stride, use_bias=False),
                layers.BatchNormalization()
            ])

    def call(self, x, training=False):
        out = self.conv1(x)
        out = self.bn1(out, training=training)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out, training=training)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out, training=training)
        shortcut = x if self.shortcut is None else self.shortcut(x, training=training)
        out = self.relu(out + shortcut)
        return out


class ResNet(tf.keras.Model):
    def __init__(self, block, layers_cfg, num_classes=10):
        super().__init__()
        self.in_channels = 64
        self.conv1 = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False)
        self.bn1 = layers.BatchNormalization()
        self.relu = layers.ReLU()
        self.maxpool = layers.MaxPool2D(3, strides=2, padding='same')

        self.layer1 = self._make_layer(block, 64, layers_cfg[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers_cfg[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers_cfg[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers_cfg[3], stride=2)

        self.avgpool = layers.GlobalAveragePooling2D()
        self.fc = layers.Dense(num_classes)

    def _make_layer(self, block, out_channels, blocks, stride):
        res_layers = [block(self.in_channels, out_channels, stride)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            res_layers.append(block(self.in_channels, out_channels))
        return models.Sequential(res_layers)

    def call(self, x, training=False):
        x = self.conv1(x)
        x = self.bn1(x, training=training)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x, training=training)
        x = self.layer2(x, training=training)
        x = self.layer3(x, training=training)
        x = self.layer4(x, training=training)
        x = self.avgpool(x)
        x = self.fc(x)
        return x


def resnet18(num_classes):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)

def resnet34(num_classes):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)

def resnet50(num_classes):
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes)
