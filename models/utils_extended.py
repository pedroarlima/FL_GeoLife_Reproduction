# models/utils_extended.py

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def evaluate_model_extended(model, data_loader, criterion, device, class_names):
    model.eval()
    test_loss = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
    accuracy = 100 * (torch.tensor(all_predictions) == torch.tensor(all_labels)).sum().item() / len(all_labels)
    avg_loss = test_loss / len(data_loader)
    
    # CORREÇÃO: Pede o relatório como um dicionário para poder retorná-lo e salvá-lo
    report_dict = classification_report(all_labels, all_predictions, target_names=class_names, zero_division=0, output_dict=True)
    
    # Imprime a versão em texto para visualização rápida
    print("\n--- Relatório de Classificação Detalhado ---")
    print(classification_report(all_labels, all_predictions, target_names=class_names, zero_division=0))
    
    # Retorna as métricas principais e o relatório detalhado
    return avg_loss, accuracy, report_dict

# Em models/utils_extended.py, substitua a função get_non_iid_client_loaders

import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset

def get_non_iid_client_loaders(train_dataset, num_clients, classes_per_client, batch_size):
    """
    Cria DataLoaders para um cenário Não-IID (versão robusta).
    Esta versão garante que apenas classes presentes no dataset de treino sejam distribuídas.
    """
    # 1. Mapear cada classe para os índices das amostras que pertencem a ela
    labels = np.array([label for _, label in train_dataset])
    unique_labels_in_train = np.unique(labels)
    
    class_indices = {i: np.where(labels == i)[0] for i in unique_labels_in_train}
    
    # --- LÓGICA DE DISTRIBUIÇÃO CORRIGIDA ---
    # Garante que não tentaremos dar mais classes por cliente do que as disponíveis no total
    num_available_classes = len(unique_labels_in_train)
    if classes_per_client > num_available_classes:
        raise ValueError(f"Cannot assign {classes_per_client} classes per client when only {num_available_classes} are available in the training set.")

    client_loaders = []
    
    for i in range(num_clients):
        # Sorteia as classes para este cliente A PARTIR DA LISTA DE CLASSES DISPONÍVEIS
        client_classes = np.random.choice(unique_labels_in_train, classes_per_client, replace=False)
        
        # Coleta todos os índices de amostra para as classes atribuídas
        client_indices = np.array([], dtype=int)
        for cls in client_classes:
            client_indices = np.concatenate((client_indices, class_indices[cls]))
        
        # Cria um Subset e um DataLoader para o cliente
        client_subset = Subset(train_dataset, client_indices)
        
        # Verificação de segurança para evitar clientes vazios (embora a lógica acima deva impedir isso)
        if len(client_subset) == 0:
            print(f"Aviso: Cliente {i} ficou com 0 amostras para as classes {client_classes}. Pulando este cliente.")
            continue

        client_loader = DataLoader(client_subset, batch_size=batch_size, shuffle=True)
        client_loaders.append(client_loader)
        
        print(f"Cliente {i}: {len(client_indices)} amostras, Classes: {client_classes}")
        
    return client_loaders



import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path # Certifique-se de que pathlib está importado no arquivo

# Substitua a versão anterior desta função em models/utils_extended.py
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def plot_class_distribution(data_loader, output_dir: Path, title="Class Distribution"):
    """
    Analisa, PLOTA e SALVA a distribuição de classes de um DataLoader,
    sem pausar a execução do script.
    """
    labels = []
    for _, batch_labels in data_loader:
        labels.extend(batch_labels.numpy())
    
    label_series = pd.Series(labels)
    distribution = label_series.value_counts().sort_index()
    
    print(f"\n--- Análise Estatística: {title} ---")
    print(f"Total de Amostras: {len(labels)}")
    print("Distribuição por Classe:")
    print(distribution)
    
    # --- Plotar o gráfico ---
    plt.figure(figsize=(10, 5))
    distribution.plot(kind='bar')
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Number of Samples")
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # --- Salvar o gráfico em um arquivo ---
    filename = title.replace(' ', '_').replace(':', '').lower() + ".png"
    figure_path = output_dir / filename
    plt.savefig(figure_path, dpi=300, bbox_inches='tight')
    print(f"Gráfico da distribuição salvo em: {figure_path}")
    
    # --- MUDANÇA PRINCIPAL ---
    # plt.show() # Removemos esta linha para não pausar o script
    plt.close()  # Adicionamos esta linha para fechar a figura e liberar memória


from scipy.stats import chi2_contingency
import numpy as np
import pandas as pd # Certifique-se que pandas está importado no topo do arquivo

def perform_chi_squared_test(global_loader, client_loader):
    """
    Realiza um teste Qui-Quadrado para comparar a distribuição de classes 
    de um cliente com a distribuição global. Retorna o p-valor.
    """
    # Extrai as contagens de classe do loader global
    global_labels = []
    # Acessa o dataset completo a partir do loader para ter a contagem total
    for _, batch_labels in global_loader:
        global_labels.extend(batch_labels.numpy())
    dist_global = pd.Series(global_labels).value_counts().sort_index()

    # Extrai as contagens de classe do loader do cliente
    client_labels = []
    for _, batch_labels in client_loader:
        client_labels.extend(batch_labels.numpy())
    dist_client = pd.Series(client_labels).value_counts().sort_index()

    # Cria uma tabela de contingência alinhando os índices das classes
    contingency_table = pd.DataFrame({'global': dist_global, 'client': dist_client}).fillna(0)
    
    # Realiza o teste Qui-Quadrado
    # Adicionamos uma pequena constante para evitar erro com colunas de soma zero (clientes sem nenhuma amostra)
    if contingency_table.sum().sum() == 0:
        return 1.0 # Retorna um p-valor não significativo se não há dados

    chi2, p_value, _, _ = chi2_contingency(contingency_table + 1e-9)
    
    return p_value