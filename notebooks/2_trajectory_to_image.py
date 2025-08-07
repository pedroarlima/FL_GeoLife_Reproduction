# %% [markdown]
# # 2. Transformação de Trajetórias CSV para Imagens
#
# Este script converte as trajetórias limpas (arquivos .csv) em imagens
# de 32x32 pixels, seguindo a metodologia de Yu et al. (2022).
#
# Passos:
# 1. Ler todos os arquivos .csv da pasta `processed`.
# 2. Calcular um fator de escala global baseado na extensão espacial mediana de todas as trajetórias.
# 3. Para cada trajetória:
#    a. Re-centralizar as coordenadas (subtrair a média).
#    b. Escalonar as coordenadas usando o fator global.
#    c. Rasterizar (desenhar) os pontos em uma matriz 32x32.
# 4. Salvar todas as imagens e seus respectivos rótulos em um único arquivo `.npy`.

# %%
# =================================================================================
# Bloco 1: Importações e Definição de Caminhos
# =================================================================================
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm  # Para uma barra de progresso amigável

# %%
# Define os caminhos a partir do diretório raiz do projeto.
try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    ROOT_DIR = Path.cwd().parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

print(f"Diretório Raiz do Projeto: {ROOT_DIR}")
print(f"Diretório de Dados Processados (Entrada/Saída): {PROCESSED_DIR}")

# Parâmetros Globais
IMAGE_SIZE = 32 # O artigo usa 32x32 [cite: 217]

# %%
# =================================================================================
# Bloco 2: Lógica de Conversão
# =================================================================================

def trajectory_to_image(df: pd.DataFrame, scale_factor: float) -> np.ndarray:
    """Converte um único DataFrame de trajetória em uma imagem 32x32."""
    
    # 1. Re-centralização [cite: 173]
    mean_lat = df['lat'].mean()
    mean_lon = df['lon'].mean()
    centered_df = df.copy()
    centered_df['x'] = centered_df['lon'] - mean_lon
    centered_df['y'] = centered_df['lat'] - mean_lat

    # 2. Escalonamento
    # Aplica o fator de escala e move as coordenadas para o centro da imagem.
    coords = centered_df[['x', 'y']].values * scale_factor
    coords += (IMAGE_SIZE / 2)
    
    # Arredonda para os índices de pixel mais próximos.
    coords = np.floor(coords).astype(int)
    
    # Garante que as coordenadas estejam dentro dos limites da imagem.
    coords = np.clip(coords, 0, IMAGE_SIZE - 1)
    
    # 3. Rasterização [cite: 182]
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    
    # "Acende" os pixels. A indexação do numpy é (linha, coluna), que corresponde a (y, x).
    image[coords[:, 1], coords[:, 0]] = 1
    
    return image

def process_all_trajectories():
    """
    Orquestra todo o processo de conversão de CSVs para imagens.
    """
    csv_files = list(PROCESSED_DIR.glob("traj_*.csv"))
    if not csv_files:
        print("❌ Nenhum arquivo .csv encontrado em `data/processed`. Execute o script 1 primeiro.")
        return

    print(f"Encontrados {len(csv_files)} arquivos de trajetória .csv.")
    
    # --- Etapa 1: Calcular o fator de escala global ---
    print("Calculando a extensão espacial das trajetórias para normalização...")
    extents = []
    for file_path in tqdm(csv_files, desc="Analisando extensões"):
        df = pd.read_csv(file_path)
        mean_lat = df['lat'].mean()
        mean_lon = df['lon'].mean()
        
        # Calcula a distância máxima do centro para qualquer ponto na trajetória.
        max_extent = np.sqrt(
            ((df['lat'] - mean_lat)**2) + ((df['lon'] - mean_lon)**2)
        ).max()
        extents.append(max_extent)

    # A lógica do artigo é usar a mediana para evitar outliers.
    # Nós escalonamos para que a trajetória de extensão mediana ocupe metade da imagem.
    median_extent = np.median([e for e in extents if e > 0])
    scale_factor = (IMAGE_SIZE / 2) / median_extent
    print(f"Cálculo concluído. Extensão mediana: {median_extent:.5f}, Fator de escala: {scale_factor:.2f}")

    # --- Etapa 2: Converter todas as trajetórias em imagens ---
    all_data = []
    for file_path in tqdm(csv_files, desc="Gerando imagens"):
        df = pd.read_csv(file_path)
        
        # Extrai o rótulo da última coluna do CSV.
        transport_mode = df['transport_mode'].iloc[0]
        
        # Converte a trajetória para imagem usando o fator de escala.
        image = trajectory_to_image(df, scale_factor)
        
        # Adiciona a imagem e o rótulo à nossa lista de dados.
        all_data.append({
            "image": image,
            "label": transport_mode
        })

    # --- Etapa 3: Salvar o resultado ---
    output_file = PROCESSED_DIR / f"trajectory_images_{IMAGE_SIZE}x{IMAGE_SIZE}.npy"
    np.save(output_file, all_data)
    
    print("\n✅ Processamento concluído!")
    print(f"{len(all_data)} imagens e rótulos foram salvos em:")
    print(output_file)

# %%
# =================================================================================
# Bloco 3: Execução
# =================================================================================
if __name__ == '__main__':
    process_all_trajectories()