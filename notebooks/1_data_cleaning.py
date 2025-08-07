# %% [markdown]
# # 1. Parsing e Limpeza de Trajetórias Rotuladas (GeoLife)
#
# Este script realiza o pré-processamento dos dados brutos do GeoLife,
# conforme descrito no artigo de Yu et al. (2022). As etapas são:
# 1. Encontrar todos os arquivos `labels.txt` disponíveis.
# 2. Para cada usuário com rótulos, ler seus arquivos de trajetória (`.plt`).
# 3. Extrair os segmentos de trajetória que correspondem a um rótulo de transporte.
# 4. Filtrar trajetórias muito curtas (menos de 20 pontos).
# 5. Salvar cada trajetória rotulada como um arquivo `.csv` individual na pasta `processed`.

# %%
# =================================================================================
# Bloco 1: Importações e Definição de Caminhos
# =================================================================================
# Importamos as bibliotecas necessárias. `pathlib` para manipulação de caminhos
# de forma robusta e `pandas` para manipulação de dados.
from pathlib import Path
import pandas as pd
import sys

# %%
# Define o diretório raiz do projeto de forma dinâmica.
# `Path(__file__)` pega o caminho do script atual. `.resolve()` torna o caminho absoluto.
# `.parent.parent` sobe dois níveis de diretório (de `notebooks/` para `FL_GeoLife_Reproduction/`).
try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    # Se estiver executando em um ambiente interativo como Jupyter, __file__ não existe.
    # Usamos o diretório de trabalho atual e subimos um nível.
    ROOT_DIR = Path.cwd().parent

# Define os caminhos para os dados brutos e processados.
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Cria o diretório de destino se ele não existir.
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Adiciona o diretório raiz ao path do sistema para facilitar importações futuras.
sys.path.append(str(ROOT_DIR))

print(f"Diretório Raiz do Projeto: {ROOT_DIR}")
print(f"Diretório de Dados Brutos: {RAW_DIR}")
print(f"Diretório de Dados Processados: {PROCESSED_DIR}")

# %%
# =================================================================================
# Bloco 2: Funções de Parsing e Leitura
# =================================================================================

def parse_plt_file(filepath: Path) -> pd.DataFrame:
    """
    Converte um arquivo de trajetória .plt em um DataFrame do pandas.

    O arquivo .plt do GeoLife tem um cabeçalho de 6 linhas que é ignorado.
    **Correção v2**: O formato padrão do .plt possui 7 colunas. Esta função
    agora reflete isso e adiciona tratamento de erros para dados malformados.
    """
    # Lê o arquivo, pulando as 6 primeiras linhas do cabeçalho.
    lines = filepath.read_text(encoding='utf-8', errors='ignore').strip().split('\n')[6:]
    
    # Processa cada linha, ignorando linhas vazias que possam existir no final do arquivo.
    # Filtra apenas as linhas que têm exatamente 7 colunas após o split.
    data = [line.strip().split(',') for line in lines if line.strip()]
    valid_data = [row for row in data if len(row) == 7]
    
    # Se o arquivo não tiver dados válidos, retorna um DataFrame vazio.
    if not valid_data:
        return pd.DataFrame(columns=['lat', 'lon', 'timestamp'])

    # Cria um DataFrame com os 7 nomes de colunas correspondentes.
    df = pd.DataFrame(valid_data, columns=[
        'lat', 'lon', 'ignored_field', 'altitude', 'date_days', 'date', 'time'
    ])
    
    # Seleciona e converte os tipos das colunas de interesse.
    # `pd.to_numeric` com `errors='coerce'` transforma valores inválidos em NaN (Not a Number).
    df = df[['lat', 'lon', 'date', 'time']].copy()
    df['lat'] = pd.to_numeric(df['lat'], errors='coerce')
    df['lon'] = pd.to_numeric(df['lon'], errors='coerce')
    
    # Combina data e hora em uma única coluna 'timestamp'.
    # `errors='coerce'` também trata datas/horas malformadas.
    df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'], errors='coerce')

    # Remove quaisquer linhas que tenham falhado na conversão (valores NaN).
    df.dropna(subset=['lat', 'lon', 'timestamp'], inplace=True)
    
    return df[['lat', 'lon', 'timestamp']]

def load_labels(filepath: Path) -> pd.DataFrame:
    """
    Carrega um arquivo `labels.txt` em um DataFrame do pandas.
    
    O arquivo de rótulos contém o tempo de início, fim e o modo de transporte.
    **Correção Importante**: Os dados são separados por tabulação (\t), não por vírgula.
    """
    if not filepath.exists():
        return pd.DataFrame() # Retorna um DataFrame vazio se o arquivo não existir.

    # Lê o arquivo, pulando o cabeçalho e especificando o separador como tabulação.
    df = pd.read_csv(filepath, skiprows=1, header=None, sep='\t')
    df.columns = ['start_time', 'end_time', 'transport_mode']
    
    # Converte as colunas de tempo para o formato datetime.
    df['start_time'] = pd.to_datetime(df['start_time'], format='%Y/%m/%d %H:%M:%S')
    df['end_time'] = pd.to_datetime(df['end_time'], format='%Y/%m/%d %H:%M:%S')
    
    return df

# %%
# =================================================================================
# Bloco 3: Função Principal de Extração
# =================================================================================
def extract_labeled_trajectories():
    """
    Função principal que orquestra a limpeza e extração das trajetórias.
    
    Esta função foi modificada para primeiro encontrar todos os arquivos `labels.txt`
    e depois processar os dados de cada usuário correspondente.
    """
    print("Iniciando a busca por arquivos de rótulos (`labels.txt`)...")
    
    # `RAW_DIR.glob("**/labels.txt")` busca recursivamente por `labels.txt`
    # em todas as subpastas de `data/raw`.
    all_label_files = list(RAW_DIR.glob("**/labels.txt"))
    
    if not all_label_files:
        print("❌ Nenhum arquivo `labels.txt` encontrado.")
        print("Verifique se o dataset foi extraído corretamente na pasta `data/raw`.")
        print("A estrutura esperada é: `data/raw/000/labels.txt`, `data/raw/000/Trajectory/...`")
        return

    print(f"✅ Encontrados {len(all_label_files)} arquivos de rótulos. Iniciando processamento.")
    
    traj_counter = 0
    
    # Itera sobre cada arquivo de rótulo encontrado.
    for label_file in all_label_files:
        user_dir = label_file.parent # A pasta do usuário (ex: `data/raw/000`)
        user_id = user_dir.name
        
        # Carrega os rótulos para este usuário.
        label_df = load_labels(label_file)
        if label_df.empty:
            continue

        # Lista todos os arquivos de trajetória (.plt) para este usuário.
        traj_path = user_dir / "Trajectory"
        if not traj_path.exists():
            continue
            
        traj_files = list(traj_path.glob("*.plt"))
        
        # Processa cada arquivo de trajetória.
        for traj_file in traj_files:
            df = parse_plt_file(traj_file)
            
            # Para cada trajetória, verifica se ela se encaixa em algum intervalo de tempo rotulado.
            for _, label_row in label_df.iterrows():
                # Cria uma máscara booleana para filtrar os pontos no intervalo de tempo.
                mask = (df['timestamp'] >= label_row['start_time']) & (df['timestamp'] <= label_row['end_time'])
                sub_traj = df[mask].copy()
                
                # O artigo remove trajetórias com menos de 20 pontos.
                if len(sub_traj) >= 20:
                    # Adiciona a coluna com o modo de transporte.
                    sub_traj['transport_mode'] = label_row['transport_mode'].strip()
                    
                    # Define o nome do arquivo de saída e salva como CSV.
                    out_file = PROCESSED_DIR / f"traj_{user_id}_{traj_counter}.csv"
                    sub_traj.to_csv(out_file, index=False)
                    traj_counter += 1

    if traj_counter > 0:
        print(f"✅ Processamento concluído! {traj_counter} trajetórias rotuladas foram salvas em `{PROCESSED_DIR}`.")
    else:
        print("⚠️ Processamento concluído, mas nenhuma trajetória com mais de 20 pontos foi extraída.")

# %%
# =================================================================================
# Bloco 4: Execução
# =================================================================================
if __name__ == '__main__':
    extract_labeled_trajectories()