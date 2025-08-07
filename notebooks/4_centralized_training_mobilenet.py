# notebooks/4_centralized_training_mobilenet.py

import torch
import torch.nn as nn
from pathlib import Path
import sys
import pandas as pd
import json
from datetime import datetime
import numpy as np
from sklearn.preprocessing import LabelEncoder

try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    ROOT_DIR = Path.cwd().parent
sys.path.append(str(ROOT_DIR))

# --- MUDANÇA 1: Importa o modelo MobileNet ---
from models.cnn_mobilenet import MobileNet
from models.utils import load_data
from models.utils_extended import evaluate_model_extended

# --- Hiperparâmetros ---
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 50
# --- MUDANÇA 2: Define o nome do modelo para o log ---
MODEL_NAME = "MobileNet"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def centralized_training_loop():
    # --- Configuração da execução (sem alterações) ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{timestamp}_centralized_{MODEL_NAME}_e{EPOCHS}"
    
    LOGS_DIR = ROOT_DIR / "results" / "logs"
    RUN_DIR = LOGS_DIR / run_name
    REPORTS_DIR = RUN_DIR / "reports"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "type": "centralized",
        "device": DEVICE,
        "algorithm": "Centralized",
        "model": MODEL_NAME,
        "num_rounds": EPOCHS, # Mantido como num_rounds para consistência
        "num_clients": 0,
        "data_distribution": "Centralized", # Alterado para maior clareza
        "classes_per_client": "N/A",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "local_epochs": "N/A",
        "mu": "N/A"
        }
    with open(RUN_DIR / "config.json", 'w') as f: json.dump(config, f, indent=4)
    
    print(f"--- Iniciando Execução: {run_name} ---")
    print(f"Resultados serão salvos em: {RUN_DIR}")

    # --- Carregamento de dados (sem alterações) ---
    NPY_FILE = ROOT_DIR / "data" / "processed" / "trajectory_images_32x32.npy"
    data_loaded = np.load(NPY_FILE, allow_pickle=True)
    all_labels_str = [item['label'] for item in data_loaded]
    le = LabelEncoder()
    le.fit(all_labels_str)
    class_names = list(le.classes_)
    train_loader, test_loader, num_classes = load_data(NPY_FILE, BATCH_SIZE)
    
    # --- MUDANÇA 3: Instancia o modelo MobileNet ---
    model = MobileNet(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    history = {'epoch': [], 'train_loss': [], 'test_loss': [], 'test_accuracy': []}
    
    for epoch in range(EPOCHS):
        model.train()
        running_train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item()
        
        avg_train_loss = running_train_loss / len(train_loader)
        
        avg_test_loss, test_accuracy, report_dict = evaluate_model_extended(model, test_loader, criterion, DEVICE, class_names)
        
        print(f"Época {epoch+1}/{EPOCHS} | Acurácia: {test_accuracy:.2f}%")
        
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['test_loss'].append(avg_test_loss)
        history['test_accuracy'].append(test_accuracy)

        report_path = REPORTS_DIR / f"epoch_{epoch+1}_report.json"
        with open(report_path, 'w') as f: json.dump(report_dict, f, indent=4)

    results_df = pd.DataFrame(history)
    output_path = RUN_DIR / "summary.csv"
    results_df.to_csv(output_path, index=False)
    
    print(f"\n✅ Treinamento concluído! Resumo salvo em: {output_path}")

if __name__ == '__main__':
    centralized_training_loop()