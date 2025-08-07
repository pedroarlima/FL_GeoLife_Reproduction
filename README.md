# Robustez e Estabilidade em Aprendizagem Federada: Uma Análise Comparativa para Dados de Mobilidade Não-IID

Este repositório contém o código e os resultados do projeto de pesquisa que reproduz e expande o artigo "Privacy-preserving federated learning for transportation mode prediction" (Yu et al., 2022). O trabalho investiga a robustez de algoritmos de Aprendizagem Federada (FL) para a classificação de modos de transporte a partir de dados de GPS, com foco especial no impacto da distribuição de dados heterogênea (Não-IID).

## Estrutura do Projeto

O projeto está organizado da seguinte forma:

FL_GeoLife_Reproduction/
├── data/
│   ├── raw/          # Arquivos .plt brutos do dataset GeoLife
│   └── processed/    # Arquivos .csv e .npy processados
├── models/           # Definições das arquiteturas de modelo e algoritmos
├── notebooks/        # Scripts para execução dos experimentos e análises
├── results/          # Logs, figuras e relatórios gerados
├── .gitignore        # (Opcional, para ignorar arquivos)
├── requirements.txt  # Dependências do projeto
└── README.md         # Este arquivo

## Setup e Instalação

1.  **Clone o repositório:**
    ```bash
    git clone [URL_DO_SEU_REPOSITORIO]
    cd FL_GeoLife_Reproduction
    ```

2.  **Crie um ambiente virtual (recomendado):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # No Windows: venv\Scripts\activate
    ```

3.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Dataset:** Baixe o dataset [GeoLife](https://www.microsoft.com/en-us/download/details.aspx?id=52367) e extraia os dados para a pasta `data/raw/`.

## Fluxo de Execução dos Scripts

A execução do projeto segue uma ordem lógica para processar os dados, treinar os modelos e analisar os resultados.

**Passo 1: Pré-processamento dos Dados**
Execute os scripts na ordem para converter os dados brutos em imagens.

1.  `python notebooks/1_data_cleaning.py`: Converte os arquivos `.plt` em trajetórias `.csv` limpas e rotuladas.
2.  `python notebooks/2_trajectory_to_image.py`: Transforma as trajetórias `.csv` em imagens `.npy` de 32x32.

**Passo 2: Treinamento das Baselines Centralizadas**
Estes scripts treinam cada modelo com todos os dados, estabelecendo um teto de desempenho.

* `python notebooks/4_centralized_baseline.py` (para VGG11)
* `python notebooks/4_centralized_training_lenet.py` (para LeNet-5)
* `python notebooks/4_centralized_training_mobilenet.py` (para MobileNet)

**Passo 3: Execução dos Experimentos Federados**
O script mestre é usado para rodar todos os experimentos federados. Configure o bloco de parâmetros no topo do arquivo antes de executar.

* `python notebooks/7_federated_training_master.py`

**Passo 4: Análise e Visualização dos Resultados**
Após a conclusão de todos os experimentos, este script consolida os resultados e gera a tabela de resumo e os gráficos comparativos.

* `python notebooks/5_analysis_and_plotting.py`



## Citações e Agradecimentos

Este trabalho se baseia fundamentalmente nos seguintes artigos:
* **Artigo Base:** Yu et al. (2022), *Privacy-preserving federated learning for transportation mode prediction...*
* **FedProx:** Li et al. (2020), *Federated Optimization in Heterogeneous Networks.*
* **Dataset:** Zheng et al. (2010), *Geolife: A collaborative social networking service...*