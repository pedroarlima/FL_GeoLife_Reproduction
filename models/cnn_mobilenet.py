# models/cnn_mobilenet.py

import torch.nn as nn

def conv_bn_relu6(inp, oup, stride):
    """
    Bloco de convolução padrão seguido por Batch Normalization e ReLU6.
    """
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True)
    )

def conv_dw_relu6(inp, oup, stride):
    """
    Bloco de convolução profunda separável (depthwise separable convolution).
    Consiste em uma convolução Depthwise e uma Pointwise.
    """
    return nn.Sequential(
        # Convolução Depthwise: aplica um filtro por canal de entrada
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.ReLU6(inplace=True),
        
        # Convolução Pointwise: convolução 1x1 para combinar os canais
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )

class MobileNet(nn.Module):
    """
    Implementação de uma arquitetura inspirada na MobileNetV1[cite: 2169],
    adaptada para as nossas imagens de 1x32x32.
    """
    def __init__(self, num_classes=11):
        super(MobileNet, self).__init__()
        
        self.features = nn.Sequential(
            # Camada inicial: Entrada 32x32 -> Saída 16x16
            conv_bn_relu6(1, 32, 2), 
            
            # Blocos Depthwise-Separable
            # Entrada 16x16 -> Saída 16x16
            conv_dw_relu6(32, 64, 1),
            
            # Entrada 16x16 -> Saída 8x8
            conv_dw_relu6(64, 128, 2),
            conv_dw_relu6(128, 128, 1),
            
            # Entrada 8x8 -> Saída 4x4
            conv_dw_relu6(128, 256, 2),
            conv_dw_relu6(256, 256, 1),
        )
        
        # Camada de Average Pooling e Classificador
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.classifier(x)
        return x