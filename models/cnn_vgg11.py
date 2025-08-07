# models/cnn_vgg11.py

import torch
import torch.nn as nn

class VGG11(nn.Module):
    """
    Implementação da arquitetura CNN baseada na VGG, conforme descrito
    no artigo de Yu et al. (2022).
    A estrutura é [64, M, 128, M, 256, M, 256, M, 256, M, FC].
    """
    def __init__(self, num_classes=10):
        super(VGG11, self).__init__()
        
        # Bloco de extração de características (convoluções e pooling)
        self.features = nn.Sequential(
            # Bloco 1: Entrada 1x32x32 -> Saída 64x16x16
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Bloco 2: Entrada 64x16x16 -> Saída 128x8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Bloco 3: Entrada 128x8x8 -> Saída 256x4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Bloco 4: Entrada 256x4x4 -> Saída 256x2x2
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Bloco 5: Entrada 256x2x2 -> Saída 256x1x1
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Bloco de classificação (camada totalmente conectada)
        self.classifier = nn.Sequential(
            # A imagem 32x32 se torna 1x1 após 5 camadas de MaxPool (32 -> 16 -> 8 -> 4 -> 2 -> 1)
            # A entrada para a camada linear é 256 (canais) * 1 * 1
            nn.Linear(256 * 1 * 1, num_classes),
        )

    def forward(self, x):
        # Passa pela extração de características
        x = self.features(x)
        
        # Achata o tensor para a camada de classificação
        # O argumento '1' em flatten preserva a dimensão do lote (batch)
        x = torch.flatten(x, 1)
        
        # Passa pelo classificador
        logits = self.classifier(x)
        return logits