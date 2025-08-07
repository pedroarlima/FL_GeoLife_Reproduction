# notebooks/5_analysis_and_plotting.py (Versão Final e Definitiva)

from pathlib import Path
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configurações ---
ROOT_DIR = Path.cwd()
LOGS_DIR = ROOT_DIR / "results" / "logs"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# --- Passo 1: Carregamento Inteligente e Definitivo de Todos os Dados ---
all_runs_data = []
print("--- Lendo todos os diretórios de resultados ---")
for run_dir in LOGS_DIR.iterdir():
    if not run_dir.is_dir():
        continue

    summary_path = run_dir / "summary.csv"
    config_path = run_dir / "config.json"

    if summary_path.exists() and config_path.exists():
        try:
            print(f"Processando: {run_dir.name}")
            with open(config_path, 'r') as f:
                config = json.load(f)
            summary_df = pd.read_csv(summary_path)

            # --- Lógica de Parsing via config.json ---
            # Extrai todas as informações diretamente do arquivo de configuração.
            
            run_type = config.get('type')

            if run_type == 'centralized':
                summary_df['algorithm'] = config.get('algorithm', 'Centralized')
                summary_df['model'] = config.get('model', 'Unknown')
                summary_df['distribution'] = 'Centralized'
                summary_df['num_clients'] = config.get('num_clients', 0)
                summary_df['classes_per_client'] = config.get('classes_per_client', 'N/A')
                # Renomeia a coluna 'epoch' para 'round' para consistência
                if 'epoch' in summary_df.columns:
                    summary_df.rename(columns={'epoch': 'round'}, inplace=True)
            else: # Para todos os casos federados
                summary_df['algorithm'] = config.get('algorithm', 'FedAvg')
                summary_df['model'] = config.get('model', 'Unknown')
                summary_df['distribution'] = config.get('data_distribution', 'IID')
                summary_df['num_clients'] = config.get('num_clients', 0)
                summary_df['classes_per_client'] = config.get('classes_per_client', 'N/A')
            
            all_runs_data.append(summary_df)
        except Exception as e:
            print(f"Erro ao processar o diretório {run_dir.name}: {e}")

if not all_runs_data:
    print("Nenhum resultado válido encontrado.")
else:
    master_df = pd.concat(all_runs_data, ignore_index=True)

    # --- Passo 2: Gerar Tabela de Acurácia Final ---
    print("\n" + "="*80)
    print("--- Tabela de Acurácia Final (Considerando Acurácia MÁXIMA de cada execução) ---")
    print("="*80)
    group_cols = ['algorithm', 'model', 'distribution', 'num_clients', 'classes_per_client']
    idx = master_df.loc[master_df.groupby(group_cols)['test_accuracy'].idxmax()]
    summary_table = idx[group_cols + ['test_accuracy']]
    print(summary_table.sort_values(by=group_cols).to_string(index=False))
    print("="*80 + "\n")

    # --- Passo 3: Geração dos Gráficos Finais ---
    plt.style.use('seaborn-v0_8-whitegrid')

    # Gráfico 1: VGG11 vs LeNet5 em Cenário IID
    print("Gerando Gráfico 1: Comparativo de Modelos em IID...")
    fig, ax = plt.subplots(figsize=(14, 7))
    df_plot1 = master_df[(master_df['distribution'] == 'IID')]
    if not df_plot1.empty:
        sns.lineplot(data=df_plot1, x='round', y='test_accuracy', hue='model', style='num_clients', marker='o', errorbar=None, ax=ax)
        ax.set_title('Comparativo de Modelos (VGG vs LeNet) em Cenário IID', fontsize=16)
        ax.set_xlabel('Rodada de Comunicação', fontsize=12); ax.set_ylabel('Acurácia de Teste (%)', fontsize=12)
        ax.legend(title='Configuração', bbox_to_anchor=(1.01, 1), loc='upper left'); ax.grid(True)
        plt.savefig(FIGURES_DIR / "1_comparison_models_iid.png", dpi=300)
        plt.show()
        plt.close()

    # Gráfico 2: FedAvg em IID vs Não-IID
    print("Gerando Gráfico 2: Impacto da Distribuição de Dados no FedAvg...")
    fig, ax = plt.subplots(figsize=(14, 7))
    df_plot2 = master_df[(master_df['model'] == 'VGG11') & (master_df['algorithm'] == 'FedAvg')]
    if not df_plot2.empty:
        sns.lineplot(data=df_plot2, x='round', y='test_accuracy', hue='distribution', style='num_clients', marker='o', errorbar=None, ax=ax)
        ax.set_title('Comparativo VGG11 com FedAvg: Cenário IID vs. Não-IID', fontsize=16)
        ax.set_xlabel('Rodada de Comunicação', fontsize=12); ax.set_ylabel('Acurácia de Teste (%)', fontsize=12)
        ax.legend(title='Configuração', bbox_to_anchor=(1.01, 1), loc='upper left'); ax.grid(True)
        plt.savefig(FIGURES_DIR / "2_comparison_vgg_iid_vs_noniid_fedavg.png", dpi=300); plt.show(); plt.close()


    # Gráfico 3: FedAvg vs. FedProx no cenário Não-IID
    print("Gerando Gráfico 3: Comparativo de Algoritmos em Não-IID...")
    fig, axes = plt.subplots(1, 2, figsize=(22, 8), sharey=True)
    fig.suptitle('Comparativo de Desempenho: FedAvg vs. FedProx em Cenário Não-IID', fontsize=20)
    
    # Subplot para VGG11
    df_plot3_vgg = master_df[(master_df['model'] == 'VGG11') & (master_df['distribution'] == 'NonIID') & (master_df['num_clients'].isin([2, 4, 8]))]
    sns.lineplot(data=df_plot3_vgg, x='round', y='test_accuracy', hue='algorithm', style='num_clients', marker='o', errorbar=None, ax=axes[0])
    axes[0].get_legend().remove()
    axes[0].set_title('Modelo: VGG11', fontsize=16)
    axes[0].set_xlabel('Rodada de Comunicação', fontsize=12); axes[0].set_ylabel('Acurácia de Teste (%)', fontsize=12) 
    axes[0].grid(True)

    # Subplot para LeNet5
    df_plot3_lenet = master_df[(master_df['model'] == 'LeNet5') & (master_df['distribution'] == 'NonIID') & (master_df['num_clients'].isin([2, 4, 8]))]
    sns.lineplot(data=df_plot3_lenet, x='round', y='test_accuracy', hue='algorithm', style='num_clients', marker='o', errorbar=None, ax=axes[1])
    axes[1].set_title('Modelo: LeNet-5', fontsize=16)
    axes[1].set_xlabel('Rodada de Comunicação', fontsize=12); axes[1].set_ylabel('')
    axes[1].legend(title='Configuração', bbox_to_anchor=(1.02, 1), loc='upper left'); axes[1].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_fig_path = FIGURES_DIR / "3_final_comparison_fedavg_vs_fedprox.png"
    plt.savefig(output_fig_path, dpi=300)
    print(f"Gráfico final salvo em: {output_fig_path}")
    plt.show()
    plt.close()
    
    # Gráfico 4: Análise de Escalabilidade com FedProx + VGG11
    print("Gerando Gráfico 4: Análise de Escalabilidade...")
    df_plot4 = master_df[(master_df['algorithm'] == 'FedProx') & (master_df['model'].isin(['VGG11', 'LeNet5'])) & (master_df['distribution'] == 'NonIID') & (master_df['classes_per_client'] == 2)& (master_df['num_clients'].isin([8, 16, 32]))]
    if not df_plot4.empty:
        fig, ax = plt.subplots(figsize=(12, 7))
        
        # MUDANÇA 1: Altera a paleta de cores para uma com maior contraste
        sns.lineplot(data=df_plot4, x='round', y='test_accuracy', hue='model', style='num_clients', palette='tab10', marker='o', errorbar=None, ax=ax)
        
        ax.set_title('Análise de Escalabilidade do FedProx (Não-IID, 8, 16 e 32 Clientes)', fontsize=16)
        ax.set_xlabel('Rodada de Comunicação', fontsize=12); ax.set_ylabel('Acurácia de Teste (%)', fontsize=12)
        
        # MUDANÇA 2: Move a legenda para fora da área de plotagem
        ax.legend(title='Nº de Clientes', bbox_to_anchor=(1.02, 1), loc='upper left')
        
        ax.grid(True)
        # Garante que o layout se ajuste para incluir a legenda externa
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "4_scalability_analysis_fedprox_vgg.png", dpi=300); plt.show(); plt.close()


    # Gráfico 5 (Sensibilidade): FedProx, VGG11, 8 Clientes
    print("Gerando Gráfico de Sensibilidade...")
    df_plot_sens = master_df[(master_df['algorithm'] == 'FedProx') & (master_df['model'] == 'VGG11') & (master_df['distribution'] == 'NonIID') & (master_df['num_clients'] == 8)]
    if not df_plot_sens.empty:
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.lineplot(data=df_plot_sens, x='round', y='test_accuracy', hue='classes_per_client', palette='tab10', marker='o', errorbar=None, ax=ax)
        ax.set_title('Sensibilidade do FedProx ao Grau de Heterogeneidade (VGG11, 8 Clientes)', fontsize=16)
        ax.set_xlabel('Rodada de Comunicação', fontsize=12); ax.set_ylabel('Acurácia de Teste (%)', fontsize=12)
        ax.legend(title='Classes por Cliente', bbox_to_anchor=(1.001, 1), loc='upper left'); ax.grid(True)
        plt.savefig(FIGURES_DIR / "5_sensitivity_analysis_fedprox_vgg.png", dpi=300); plt.show(); plt.close()

# Gráfico 6: Comparativo Final de Todas as Arquiteturas com FedProx (Não-IID)
    print("Gerando Gráfico 6: Comparativo Final de Arquiteturas com FedProx...")
    df_plot6 = master_df[(master_df['algorithm'] == 'FedProx') & (master_df['distribution'] == 'NonIID') & (master_df['classes_per_client'] == 2) & (master_df['num_clients'].isin([2, 4, 8]))]
    if not df_plot6.empty:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        sns.lineplot(data=df_plot6, x='round', y='test_accuracy', hue='model', style='num_clients', marker='o', errorbar=None, ax=ax)
        
        ax.set_title('Comparativo Final de Arquiteturas com FedProx em Cenário Não-IID', fontsize=16)
        ax.set_xlabel('Rodada de Comunicação', fontsize=12); ax.set_ylabel('Acurácia de Teste (%)', fontsize=12)
        
        ax.legend(title='Configuração', bbox_to_anchor=(1.02, 1), loc='upper left')
        
        ax.grid(True)
        plt.tight_layout()
        output_path = FIGURES_DIR / "6_final_architecture_comparison_fedprox_noniid.png"
        plt.savefig(output_path, dpi=300)
        print(f"Gráfico final de arquiteturas salvo em: {output_path}")
        plt.show(); plt.close()        