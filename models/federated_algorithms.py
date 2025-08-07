# models/federated_algorithms.py

import torch
import torch.nn as nn
import copy

def train_client_fedavg(model, data_loader, optimizer, criterion, local_epochs, device):
    """Função de treinamento local para o algoritmo FedAvg padrão."""
    model.train()
    for _ in range(local_epochs):
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    return model

def train_client_fedprox(model, global_model, data_loader, optimizer, criterion, local_epochs, mu, device):
    """Função de treinamento local para o algoritmo FedProx."""
    model.train()
    
    # Armazena os pesos do modelo global para o cálculo do termo de proximidade
    global_model_weights = list(global_model.parameters())

    for _ in range(local_epochs):
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # --- Lógica do FedProx ---
            # 1. Calcula a perda de classificação padrão
            loss = criterion(outputs, labels)
            
            # 2. Calcula o termo de proximidade
            prox_term = 0.0
            # Itera sobre os pesos do modelo local e global
            for local_param, global_param in zip(model.parameters(), global_model_weights):
                # Calcula a norma L2 ao quadrado da diferença entre os pesos
                prox_term += torch.pow(torch.norm(local_param - global_param), 2)
            
            # 3. Adiciona o termo de proximidade à perda principal
            loss += (mu / 2) * prox_term
            
            loss.backward()
            optimizer.step()
            
    return model