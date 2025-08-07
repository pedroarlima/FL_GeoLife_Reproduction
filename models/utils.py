# models/utils.py

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import LabelEncoder

class GeoLifeDataset(Dataset):
    """Classe de Dataset customizada para os dados do GeoLife."""
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Pega a imagem e o rótulo no índice especificado
        image = self.images[idx]
        label = self.labels[idx]
        
        # Converte para tensores do PyTorch.
        # Adiciona uma dimensão de canal à imagem (de [32, 32] para [1, 32, 32]).
        # O modelo espera essa dimensão de canal.
        image_tensor = torch.from_numpy(image).float().unsqueeze(0)
        label_tensor = torch.tensor(label).long()
        
        return image_tensor, label_tensor

# Substitua a função original em models/utils.py por esta

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.preprocessing import LabelEncoder
# NOVO: Importa a função de divisão estratificada
from sklearn.model_selection import train_test_split

class GeoLifeDataset(Dataset):
    """Classe de Dataset customizada para os dados do GeoLife."""
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        image_tensor = torch.from_numpy(image).float().unsqueeze(0)
        label_tensor = torch.tensor(label).long()
        return image_tensor, label_tensor

def load_data(npy_path: Path, batch_size: int = 64):
    """
    Carrega o arquivo .npy e cria os DataLoaders de treino e teste
    usando Amostragem Estratificada para garantir a representação das classes.
    """
    # Carrega os dados brutos
    all_data = np.load(npy_path, allow_pickle=True)
    images = np.array([item['image'] for item in all_data])
    labels_str = np.array([item['label'] for item in all_data])
    
    # Converte os rótulos para inteiros
    label_encoder = LabelEncoder()
    labels_int = label_encoder.fit_transform(labels_str)
    num_classes = len(label_encoder.classes_)
    
    # --- LÓGICA DE DIVISÃO ESTRATIFICADA ---
    # Define o tamanho do conjunto de treino e cria um array de índices
    train_size = 2000
    indices = np.arange(len(all_data))
    
    # Usa train_test_split do scikit-learn para dividir os ÍNDICES de forma estratificada
    train_indices, test_indices = train_test_split(
        indices,
        train_size=train_size,
        stratify=labels_int, # Garante a proporção das classes
        random_state=42      # Para reprodutibilidade
    )
    
    # Cria o dataset completo
    full_dataset = GeoLifeDataset(images=images, labels=labels_int)
    
    # Cria os Subsets de treino e teste usando os índices estratificados
    train_dataset = Subset(full_dataset, train_indices)
    test_dataset = Subset(full_dataset, test_indices)
    
    print(f"\nDados divididos (Estratificado): {len(train_dataset)} para treino, {len(test_dataset)} para teste.")
    
    # Cria os DataLoaders a partir dos Subsets
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, num_classes


# --- Bloco de verificação (Sanity Check) ---
# Se executarmos este arquivo diretamente, este bloco será rodado.
# É uma ótima forma de verificar se o carregamento de dados funciona
# antes de partirmos para o script de treinamento.
if __name__ == '__main__':
    try:
        ROOT_DIR = Path(__file__).resolve().parent.parent
    except NameError:
        ROOT_DIR = Path.cwd().parent
        
    NPY_FILE = ROOT_DIR / "data" / "processed" / "trajectory_images_32x32.npy"
    
    if not NPY_FILE.exists():
        print(f"❌ Arquivo não encontrado: {NPY_FILE}")
        print("Certifique-se de executar o script `2_trajectory_to_image.py` primeiro.")
    else:
        train_loader, test_loader, num_classes = load_data(NPY_FILE)
        
        print(f"\nVerificação bem-sucedida! {num_classes} classes encontradas.")
        
        # Pega um lote (batch) de dados de treino para inspecionar.
        images, labels = next(iter(train_loader))
        
        print(f"Formato do lote de imagens: {images.shape}") # Esperado: [batch_size, 1, 32, 32]
        print(f"Formato do lote de rótulos: {labels.shape}") # Esperado: [batch_size]
        print(f"Exemplo de rótulos no lote: {labels[:5]}")