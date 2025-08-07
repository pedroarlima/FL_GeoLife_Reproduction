# notebooks/3_federated_training.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import copy
from tqdm import tqdm
from pathlib import Path
import sys
import pandas as pd # Importamos o pandas para salvar o CSV

# Adiciona o diretório raiz ao path para que possamos importar nossos módulos
try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    ROOT_DIR = Path.cwd().parent
sys.path.append(str(ROOT_DIR))

from models.cnn_vgg11 import VGG11
from models.utils import load_data

# =================================================================================
# Bloco 1: Definição dos Hiperparâmetros
# =================================================================================
LEARNING_RATE = 0.001
BATCH_SIZE = 64
NUM_ROUNDS = 20
LOCAL_EPOCHS = 5
NUM_CLIENTS = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Dispositivo de treinamento: {DEVICE}")

# =================================================================================
# Bloco 2: Funções de Treinamento e Avaliação
# =================================================================================

def train_client(model, data_loader, optimizer, criterion, local_epochs):
    model.train()
    for epoch in range(local_epochs):
        for images, labels in data_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

def evaluate_model(model, data_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    avg_loss = test_loss / len(data_loader)
    return avg_loss, accuracy

# =================================================================================
# Bloco 3: Loop Principal da Aprendizagem Federada
# =================================================================================

def federated_training_loop():
    # Prepara o diretório para salvar os logs
    LOGS_DIR = ROOT_DIR / "results" / "logs"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    NPY_FILE = ROOT_DIR / "data" / "processed" / "trajectory_images_32x32.npy"
    train_loader, test_loader, num_classes = load_data(NPY_FILE, BATCH_SIZE)
    
    full_train_dataset = train_loader.dataset
    subset_size = len(full_train_dataset) // NUM_CLIENTS
    lengths = [subset_size] * (NUM_CLIENTS - 1)
    lengths.append(len(full_train_dataset) - sum(lengths))
    client_datasets = random_split(full_train_dataset, lengths)
    client_loaders = [DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True) for ds in client_datasets]
    print(f"\nDados de treino divididos para {NUM_CLIENTS} clientes. Cada um com aprox. {subset_size} amostras.")

    global_model = VGG11(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # NOVO: Dicionário para guardar o histórico de resultados
    history = {'round': [], 'loss': [], 'accuracy': []}

    print("\n--- Iniciando Treinamento Federado ---")
    
    for round_idx in range(NUM_ROUNDS):
        local_models = []
        for i in range(NUM_CLIENTS):
            local_model = copy.deepcopy(global_model)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
            train_client(local_model, client_loaders[i], optimizer, criterion, LOCAL_EPOCHS)
            local_models.append(local_model)
            
        global_weights = global_model.state_dict()
        for key in global_weights:
            global_weights[key] = torch.zeros_like(global_weights[key])
        for model in local_models:
            local_weights = model.state_dict()
            for key in global_weights:
                global_weights[key] += local_weights[key]
        for key in global_weights:
            global_weights[key] = torch.div(global_weights[key], NUM_CLIENTS)
        global_model.load_state_dict(global_weights)
        
        loss, accuracy = evaluate_model(global_model, test_loader, criterion)
        
        print(f"Rodada {round_idx+1}/{NUM_ROUNDS} | "
              f"Loss de Teste: {loss:.4f} | "
              f"Acurácia de Teste: {accuracy:.2f}%")
        
        # NOVO: Adiciona os resultados da rodada ao histórico
        history['round'].append(round_idx + 1)
        history['loss'].append(loss)
        history['accuracy'].append(accuracy)

    # NOVO: Salva o histórico em um arquivo CSV
    results_df = pd.DataFrame(history)
    output_path = LOGS_DIR / f"fl_results_{NUM_CLIENTS}_clients.csv"
    results_df.to_csv(output_path, index=False)
    
    print(f"\n✅ Treinamento concluído! Resultados salvos em: {output_path}")


# =================================================================================
# Bloco 4: Execução
# =================================================================================
if __name__ == '__main__':
    federated_training_loop()