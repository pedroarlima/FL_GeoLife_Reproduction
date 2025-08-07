# notebooks/6_fl_non_iid.py (Versão com análise de distribuição integrada)

import torch
import torch.nn as nn
from pathlib import Path
import sys
import pandas as pd
import json
from datetime import datetime
import copy

try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    ROOT_DIR = Path.cwd().parent
sys.path.append(str(ROOT_DIR))

from models.cnn_vgg11 import VGG11
from models.utils import load_data
# Importa ambas as nossas funções aprimoradas
from models.utils_extended import evaluate_model_extended, plot_class_distribution, get_non_iid_client_loaders
from sklearn.preprocessing import LabelEncoder
import numpy as np

# --- Hiperparâmetros ---
# ATENÇÃO: Reduzi o número de rodadas para um teste rápido da nova funcionalidade.
# Mude de volta para 20 quando for rodar o experimento completo.
NUM_ROUNDS = 1 # Apenas 1 rodada para um teste rápido!

LEARNING_RATE = 0.001
BATCH_SIZE = 64
LOCAL_EPOCHS = 5
NUM_CLIENTS = 4
CLASSES_PER_CLIENT = 2
MODEL_NAME = "VGG11"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def federated_training_non_iid():
    # --- Configuração da execução (com salvamento estruturado) ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{timestamp}_federated_NonIID_{MODEL_NAME}_c{NUM_CLIENTS}_r{NUM_ROUNDS}"
    
    RUN_DIR = ROOT_DIR / "results" / "logs" / run_name
    REPORTS_DIR = RUN_DIR / "reports"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "type": "federated_non_iid", "classes_per_client": CLASSES_PER_CLIENT,
        "model": MODEL_NAME, "num_clients": NUM_CLIENTS, "num_rounds": NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS, "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE
    }
    with open(RUN_DIR / "config.json", 'w') as f: json.dump(config, f, indent=4)
    
    print(f"--- Iniciando Execução: {run_name} ---")

    # --- Carregamento e Preparação dos Dados ---
    NPY_FILE = ROOT_DIR / "data" / "processed" / "trajectory_images_32x32.npy"
    train_loader, test_loader, num_classes = load_data(NPY_FILE, BATCH_SIZE)
    
    le = LabelEncoder().fit([item['label'] for item in np.load(NPY_FILE, allow_pickle=True)])
    class_names = list(le.classes_)
    
    print("\n--- Distribuindo dados em modo Não-IID ---")
    client_loaders = get_non_iid_client_loaders(train_loader.dataset, NUM_CLIENTS, CLASSES_PER_CLIENT, BATCH_SIZE)
    
    # --- NOVO: Análise Estatística da Distribuição dos Dados ---
    print("\n--- Validando a Distribuição dos Dados ---")
    # 1. Analisa o dataset de treino completo (deve ser IID)
    plot_class_distribution(train_loader, output_dir=RUN_DIR, title="Global Training Set Distribution (IID)")
    # 2. Analisa o dataset de cada cliente (deve ser Não-IID)
    for i, client_loader in enumerate(client_loaders):
        plot_class_distribution(client_loader, output_dir=RUN_DIR, title=f"Distribution for Client {i}")
    
    # --- Loop de Treinamento Federado ---
    global_model = VGG11(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    history = {'round': [], 'test_loss': [], 'test_accuracy': []}

    for round_idx in range(NUM_ROUNDS):
        local_models = []
        for client_loader in client_loaders:
            local_model = copy.deepcopy(global_model)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
            
            local_model.train()
            for _ in range(LOCAL_EPOCHS):
                for images, labels in client_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    optimizer.zero_grad()
                    outputs = local_model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
            local_models.append(local_model)
        
        # Agregação (FedAvg)
        global_weights = global_model.state_dict()
        for key in global_weights: global_weights[key] = torch.zeros_like(global_weights[key])
        for model in local_models:
            for key in global_weights: global_weights[key] += model.state_dict()[key]
        for key in global_weights: global_weights[key] = torch.div(global_weights[key], len(local_models))
        global_model.load_state_dict(global_weights)
        
        # Avaliação
        print(f"\n--- Resultados da Rodada {round_idx+1}/{NUM_ROUNDS} ---")
        avg_loss, accuracy, report_dict = evaluate_model_extended(global_model, test_loader, criterion, DEVICE, class_names)
        
        history['round'].append(round_idx + 1)
        history['test_loss'].append(avg_loss)
        history['test_accuracy'].append(accuracy)

        with open(REPORTS_DIR / f"round_{round_idx+1}_report.json", 'w') as f: json.dump(report_dict, f, indent=4)
        print(f"Resumo da Rodada: Loss de Teste: {avg_loss:.4f} | Acurácia de Teste: {accuracy:.2f}%")

    pd.DataFrame(history).to_csv(RUN_DIR / "summary.csv", index=False)
    print(f"\n✅ Treinamento concluído! Resultados salvos em: {RUN_DIR}")

if __name__ == '__main__':
    federated_training_non_iid()