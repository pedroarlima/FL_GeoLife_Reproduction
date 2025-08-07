# notebooks/7_federated_training_master.py

import torch
import torch.nn as nn
from torch.utils.data import random_split
from pathlib import Path
import sys
import pandas as pd
import json
from datetime import datetime
import copy
import numpy as np
from sklearn.preprocessing import LabelEncoder

try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    ROOT_DIR = Path.cwd().parent
sys.path.append(str(ROOT_DIR))

# Importa os modelos e utilitários
from models.cnn_vgg11 import VGG11
from models.cnn_lenet import LeNet5
from models.utils import load_data
from models.cnn_mobilenet import MobileNet
from models.utils_extended import evaluate_model_extended, plot_class_distribution, get_non_iid_client_loaders, perform_chi_squared_test
# NOVO: Importa os algoritmos do novo arquivo
from models.federated_algorithms import train_client_fedavg, train_client_fedprox

# =================================================================================
# --- Bloco de Configuração do Experimento ---
# =================================================================================
ALGORITHM = "FedProx"          # Opções: "FedAvg", "FedProx"
MODEL_NAME = "MobileNet"           # Opções: "VGG11", "LeNet5"
DATA_DISTRIBUTION = "NonIID"   # Opções: "IID", "NonIID"
NUM_CLIENTS = 8                # Número de clientes para a simulação
CLASSES_PER_CLIENT = 2         # Apenas relevante se DATA_DISTRIBUTION = "NonIID"

# Hiperparâmetros de Treinamento
NUM_ROUNDS = 20
LOCAL_EPOCHS = 5
LEARNING_RATE = 0.001
BATCH_SIZE = 64
MU = 0.01                      # NOVO: Parâmetro do FedProx (a "força" da coleira)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =================================================================================

def federated_training_master():
    # --- Configuração da execução ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{timestamp}_{ALGORITHM}_{DATA_DISTRIBUTION}_{MODEL_NAME}_c{NUM_CLIENTS}_r{NUM_ROUNDS}"
    
    RUN_DIR = ROOT_DIR / "results" / "logs" / run_name
    REPORTS_DIR = RUN_DIR / "reports"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    config = { 
        "type": "federated",   
        "device": DEVICE,
        "algorithm": ALGORITHM, 
        "model": MODEL_NAME,
        "num_rounds": NUM_ROUNDS,
        "num_clients": NUM_CLIENTS,
        "data_distribution": DATA_DISTRIBUTION, 
        "classes_per_client": CLASSES_PER_CLIENT if DATA_DISTRIBUTION == "NonIID" else "N/A",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "local_epochs": LOCAL_EPOCHS,
        "mu": MU if ALGORITHM == "FedProx" else "N/A"}
    with open(RUN_DIR / "config.json", 'w') as f: json.dump({k: v for k, v in config.items() if isinstance(v, (str, int, float))}, f, indent=4)
    
    print(f"--- Iniciando Execução: {run_name} ---")

    # --- Carregamento de Dados e Seleção de Modelo (sem alterações) ---
    NPY_FILE = ROOT_DIR / "data" / "processed" / "trajectory_images_32x32.npy"
    train_loader, test_loader, num_classes = load_data(NPY_FILE, BATCH_SIZE)
    le = LabelEncoder().fit([item['label'] for item in np.load(NPY_FILE, allow_pickle=True)])
    class_names = list(le.classes_)
    
    if MODEL_NAME == "VGG11": global_model = VGG11(num_classes=num_classes).to(DEVICE)
    elif MODEL_NAME == "LeNet5": global_model = LeNet5(num_classes=num_classes).to(DEVICE)
    elif MODEL_NAME == "MobileNet": global_model = MobileNet(num_classes=num_classes).to(DEVICE)
    else: raise ValueError(f"Modelo '{MODEL_NAME}' não reconhecido.")

    # --- Distribuição de Dados para os Clientes (sem alterações) ---
    full_train_dataset = train_loader.dataset
    if DATA_DISTRIBUTION == "IID":
        print("\n--- Distribuindo dados em modo IID ---")
        subset_size = len(full_train_dataset) // NUM_CLIENTS; 
        lengths = [subset_size] * (NUM_CLIENTS - 1); 
        lengths.append(len(full_train_dataset) - sum(lengths)); 
        client_datasets = random_split(full_train_dataset, lengths); 
        client_loaders = [torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True) for ds in client_datasets]
    elif DATA_DISTRIBUTION == "NonIID":
        print("\n--- Distribuindo dados em modo Não-IID ---")
        client_loaders = get_non_iid_client_loaders(full_train_dataset, NUM_CLIENTS, CLASSES_PER_CLIENT, BATCH_SIZE)
    else:
        raise ValueError(f"Distribuição de dados '{DATA_DISTRIBUTION}' não reconhecida.")


    # --- Validação Estatística (opcional, pode comentar para acelerar) ---
    plot_class_distribution(train_loader, output_dir=RUN_DIR, title=f"Global Training Set Distribution")
    for i, client_loader in enumerate(client_loaders): 
        plot_class_distribution(client_loader, output_dir=RUN_DIR, title=f"Distribution for Client {i}")
    
    print("\n--- Validando a Distribuição dos Dados (Teste Estatístico Qui-Quadrado) ---")
    statistical_results = {}
    # Cria um loader com o dataset de treino completo para a comparação estatística
    full_train_loader_for_stats = torch.utils.data.DataLoader(full_train_dataset, batch_size=len(full_train_dataset))
    
    for i, client_loader in enumerate(client_loaders):
        p_value = perform_chi_squared_test(full_train_loader_for_stats, client_loader)
        statistical_results[f'client_{i}_vs_global_p_value'] = p_value
        print(f"Comparação Global vs. Cliente {i}: p-valor = {p_value:.5f}")
        if p_value < 0.05:
            print("  -> Conclusão: As distribuições são estatisticamente DIFERENTES (Não-IID).")
        else:
            print("  -> Conclusão: Não há evidência para rejeitar que as distribuições são semelhantes (IID).")
            
    # Salva os p-valores no config.json para registro
    config['statistical_validation_p_values'] = statistical_results
    with open(RUN_DIR / "config.json", 'w') as f:
        json.dump(config, f, indent=4)

    # --- Loop de Treinamento Federado ---
    criterion = nn.CrossEntropyLoss()
    history = {'round': [], 'test_loss': [], 'test_accuracy': []}

    for round_idx in range(NUM_ROUNDS):
        local_models = []
        for client_loader in client_loaders:
            local_model = copy.deepcopy(global_model)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
            
            # --- NOVO: Lógica para selecionar o algoritmo ---
            if ALGORITHM == "FedAvg":
                local_model = train_client_fedavg(local_model, client_loader, optimizer, criterion, LOCAL_EPOCHS, DEVICE)
            elif ALGORITHM == "FedProx":
                local_model = train_client_fedprox(local_model, global_model, client_loader, optimizer, criterion, LOCAL_EPOCHS, MU, DEVICE)
            
            local_models.append(local_model)
        
        # Agregação (sem alterações)
        global_weights = global_model.state_dict()
        for key in global_weights: global_weights[key] = torch.zeros_like(global_weights[key])
        for model in local_models:
            for key in global_weights: global_weights[key] += model.state_dict()[key]
        for key in global_weights: global_weights[key] = torch.div(global_weights[key], len(local_models))
        global_model.load_state_dict(global_weights)
        
        # Avaliação (sem alterações)
        print(f"\n--- Resultados da Rodada {round_idx+1}/{NUM_ROUNDS} ---")
        avg_loss, accuracy, report_dict = evaluate_model_extended(global_model, test_loader, criterion, DEVICE, class_names)
        history['round'].append(round_idx + 1); history['test_loss'].append(avg_loss); history['test_accuracy'].append(accuracy)
        with open(REPORTS_DIR / f"round_{round_idx+1}_report.json", 'w') as f: json.dump(report_dict, f, indent=4)
        print(f"Resumo da Rodada: Loss de Teste: {avg_loss:.4f} | Acurácia de Teste: {accuracy:.2f}%")

    pd.DataFrame(history).to_csv(RUN_DIR / "summary.csv", index=False)
    print(f"\n✅ Treinamento concluído! Resultados salvos em: {RUN_DIR}")

if __name__ == '__main__':
    federated_training_master()