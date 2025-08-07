# models/cnn_lenet.py

import torch.nn as nn

class LeNet5(nn.Module):
    """
    Implementação da arquitetura clássica LeNet-5 para imagens de 32x32.
    É um modelo muito mais leve que a VGG11.
    """
    def __init__(self, num_classes=11): # Nosso dataset tem 11 classes
        super(LeNet5, self).__init__()
        
        # O primeiro bloco convolucional
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.AvgPool2d(kernel_size=2)
        
        # O segundo bloco convolucional
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.AvgPool2d(kernel_size=2)
        
        # Bloco de classificação totalmente conectado
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=16*5*5, out_features=120),
            nn.ReLU(),
            nn.Linear(in_features=120, out_features=84),
            nn.ReLU(),
            nn.Linear(in_features=84, out_features=num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        logits = self.classifier(x)
        return logits