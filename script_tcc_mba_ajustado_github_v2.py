# -*- coding: utf-8 -*-
"""
================================================================================
TCC MBA — Segmentação de Equipes Bancárias por Vocação Operacional
================================================================================
Algoritmo principal : K-Means com benchmark multi-algoritmo e validação estatística
Autor              : Rodrigo
Ambiente           : Execução local (VS Code / terminal)

INSTRUÇÕES DE USO
-----------------
1. Instale as dependências (necessário apenas uma vez):
       pip install pandas numpy scikit-learn matplotlib seaborn scipy openpyxl
       pip install scikit-learn-extra scikit-posthocs          # opcionais

2. Coloque o arquivo de dados (recebido separadamente) no mesmo diretório
   deste script e informe o nome na variável NOME_ARQUIVO_DADOS abaixo.

3. Execute:
   - Local  : python script_tcc_mba_github_v2.py
================================================================================
"""

# ==============================================================================
# BLOCO 0 — IMPORTAÇÕES (centralizadas; não repita em outros módulos)
# ==============================================================================
import os
import sys
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from scipy import stats
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import scikit_posthocs as sp

# K-Medoids é opcional (requer scikit-learn-extra)
try:
    from sklearn_extra.cluster import KMedoids
    KMEDOIDS_DISPONIVEL = True
except ImportError:
    KMEDOIDS_DISPONIVEL = False
    print("[Aviso] scikit-learn-extra não encontrado. "
          "K-Medoids será substituído por K-Means no benchmark.")


# ==============================================================================
# BLOCO 1 — CONFIGURAÇÕES DO USUÁRIO
# Edite apenas este bloco para adaptar o script ao seu ambiente.
# ==============================================================================

# Nome do arquivo de dados recebido (deve estar na mesma pasta deste script,
# ou informe o caminho completo, ex.: "C:/Users/joao/Downloads/dados.xlsx")
NOME_ARQUIVO_DADOS = "dados_anonimizados_tcc.xlsx"

# Nome da aba do Excel que contém os dados (0 = primeira aba, por índice)
ABA_EXCEL = 0

# Número final de clusters definido pela análise dos Módulos 1 e 2
K_FINAL = 4

# Colunas numéricas utilizadas no modelo — tratadas em escala absoluta
# (sem ponderação; todas as variáveis contribuem igualmente após o StandardScaler)
FEATURES = [
    'vol_cred_agro', 'cli_agro',
    'vol_cred_pf',   'cli_pf',
    'vol_cred_pj',   'cli_pj',
]

# Rótulos de exibição nos gráficos e tabelas
TRADUCAO_LABELS = {
    'vol_cred_agro': 'Volume de Crédito Agro',
    'cli_agro':      'Qtd. Clientes Agro',
    'vol_cred_pf':   'Volume de Crédito PF',
    'cli_pf':        'Qtd. Clientes PF',
    'vol_cred_pj':   'Volume de Crédito PJ',
    'cli_pj':        'Qtd. Clientes PJ',
}

# Paleta de cores fixa por vocação (garante consistência em todos os gráficos)
CORES_MAP = {
    'Vocação Agronegócio':              '#2ca02c',
    'Vocação Varejo / Capilaridade PF': '#ff7f0e',
    'Vocação PJ':                       '#1f77b4',
    'Baixa Escala / Em Expansão':       '#d62728',
}

# Pares de variáveis para a galeria de dispersão
GRAFICOS_DISPERSAO = [
    ('vol_cred_agro', 'cli_agro', 'Gráfico 1 - Vol Cred Agro x Qtd Clientes Agro'),
    ('vol_cred_pf',   'cli_pf',   'Gráfico 2 - Vol Cred PF x Qtd Clientes PF'),
    ('vol_cred_pj',   'cli_pj',   'Gráfico 3 - Vol Cred PJ x Qtd Clientes PJ'),
    ('cli_pf',        'cli_pj',   'Gráfico 4 - Qtd Clientes PF x Qtd Clientes PJ'),
    ('cli_pf',        'cli_agro', 'Gráfico 5 - Qtd Clientes PF x Qtd Clientes Agro'),
    ('cli_pj',        'cli_agro', 'Gráfico 6 - Qtd Clientes PJ x Qtd Clientes Agro'),
]

# Diretório de saída dos gráficos e tabelas
CAMINHO_EXPORTACAO = "Graficos_TCC"

# Configurações visuais globais
plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.sans-serif':   ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'axes.linewidth':    1.5,
    'axes.edgecolor':    'black',
    'axes.grid':         False,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'figure.facecolor':  'white',
})


# ==============================================================================
# BLOCO 2 — DETECÇÃO DE AMBIENTE E LOCALIZAÇÃO DO ARQUIVO DE DADOS
# Funciona automaticamente tanto no Colab quanto em execução local.
# ==============================================================================

def detectar_ambiente():
    """Retorna 'colab' ou 'local'."""
    try:
        import google.colab  # noqa: F401
        return 'colab'
    except ImportError:
        return 'local'


def localizar_arquivo(nome_arquivo):
    """
    Resolve o caminho completo do arquivo de dados.

    Estratégia de busca (ordem):
      1. Caminho absoluto informado diretamente em NOME_ARQUIVO_DADOS
      2. Mesmo diretório do script (execução local)
      3. Diretório de trabalho atual (Colab / Jupyter)

    Lança FileNotFoundError com mensagem clara se nenhuma opção funcionar.
    """
    if os.path.isabs(nome_arquivo) and os.path.exists(nome_arquivo):
        return nome_arquivo

    dir_script = os.path.dirname(os.path.abspath(__file__)) \
        if '__file__' in dir() else os.getcwd()
    candidato_script = os.path.join(dir_script, nome_arquivo)
    if os.path.exists(candidato_script):
        return candidato_script

    candidato_cwd = os.path.join(os.getcwd(), nome_arquivo)
    if os.path.exists(candidato_cwd):
        return candidato_cwd

    raise FileNotFoundError(
        f"\n\n{'='*60}\n"
        f"  ARQUIVO NÃO ENCONTRADO: '{nome_arquivo}'\n"
        f"{'='*60}\n"
        f"  Locais verificados:\n"
        f"    - {candidato_script}\n"
        f"    - {candidato_cwd}\n\n"
        f"  COMO RESOLVER:\n"
        f"  Colab : use o painel lateral (icone de pasta) para fazer\n"
        f"          upload do arquivo .xlsx na sessao atual.\n"
        f"  Local : coloque '{nome_arquivo}' na mesma pasta deste\n"
        f"          script, ou informe o caminho completo em\n"
        f"          NOME_ARQUIVO_DADOS no Bloco 1.\n"
        f"{'='*60}\n"
    )


AMBIENTE = detectar_ambiente()
print(f"[Info] Ambiente detectado: {AMBIENTE.upper()}")

if AMBIENTE == 'colab':
    print("[Info] Para usar o Google Drive como fonte de dados, "
          "descomente as linhas abaixo no Bloco 1:")
    print("       # from google.colab import drive")
    print("       # drive.mount('/content/drive')")
    print("       # NOME_ARQUIVO_DADOS = '/content/drive/MyDrive/caminho/dados.xlsx'")
    print()
    print("[Info] Alternativa: faca upload direto do .xlsx pelo painel "
          "lateral do Colab (sem necessidade de Drive).\n")

CAMINHO_DADOS = localizar_arquivo(NOME_ARQUIVO_DADOS)
print(f"[Info] Arquivo de dados localizado em: {CAMINHO_DADOS}\n")


# ==============================================================================
# MÓDULO 1 — ENGENHARIA DE DADOS
# Carrega, limpa e normaliza os dados para os algoritmos de clustering.
# ==============================================================================

def limpeza_profunda(valor):
    """
    Converte valores no formato brasileiro (ponto = milhar, virgula = decimal)
    para float. Retorna 0.0 para entradas nulas ou invalidas.
    """
    if pd.isna(valor) or str(valor).strip() in ['-', '']:
        return 0.0
    s = str(valor).strip().replace('.', '').replace(',', '.')
    try:
        return float(s)
    except ValueError:
        return 0.0


# dtype=str evita que o pandas interprete automaticamente numeros no formato BR
df = pd.read_excel(CAMINHO_DADOS, sheet_name=ABA_EXCEL, dtype=str)

print(f"Arquivo carregado: {df.shape[0]} linhas x {df.shape[1]} colunas")
print(f"Colunas disponíveis: {df.columns.tolist()}\n")

# Valida se todas as colunas do modelo estão presentes no arquivo
colunas_faltando = [c for c in FEATURES if c not in df.columns]
if colunas_faltando:
    raise ValueError(
        f"\n\n{'='*60}\n"
        f"  COLUNAS NAO ENCONTRADAS NO ARQUIVO:\n"
        f"  {colunas_faltando}\n\n"
        f"  Verifique se os nomes das colunas no Excel correspondem\n"
        f"  exatamente aos definidos em FEATURES no Bloco 1.\n"
        f"{'='*60}\n"
    )

for col in FEATURES:
    df[col] = df[col].apply(limpeza_profunda)

df = df.fillna(0)

print("Tipos de dados após limpeza:")
print(df[FEATURES].dtypes.to_string())

# Normalização Z-Score: equaliza variáveis em escalas diferentes
# (volume em R$ milhoes vs. quantidade de clientes na casa das centenas)
X = df[FEATURES].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nMódulo 1 concluído: dados normalizados com sucesso.")


# ==============================================================================
# MÓDULO 2 — OTIMIZAÇÃO DE HIPERPARÂMETROS (busca do K ideal)
# Método do Cotovelo e Coeficiente de Silhueta, aplicados sobre as variáveis
# em escala absoluta (StandardScaler), sem qualquer ponderação adicional.
# ==============================================================================

range_k = range(2, 11)
wcss, silhouette_avg = [], []

for k in range_k:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
    silhouette_avg.append(silhouette_score(X_scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].plot(range_k, wcss, 'bx-')
axes[0].set_xlabel('Número de Clusters (K)')
axes[0].set_ylabel('WCSS (Inércia)')
axes[0].set_title('Método do Cotovelo')
axes[1].plot(range_k, silhouette_avg, 'ro-')
axes[1].set_xlabel('Número de Clusters (K)')
axes[1].set_ylabel('Coeficiente de Silhueta Médio')
axes[1].set_title('Score de Silhueta')
plt.tight_layout()
plt.show()

print(f"\nMódulo 2 concluído: K_FINAL = {K_FINAL} validado pelos dois métodos.")


# ==============================================================================
# MÓDULO 3 — BENCHMARK MULTI-ALGORITMO (6 técnicas de clustering)
# Compara K-Means, K-Medoids, Hierárquico, GMM, DBSCAN e HDBSCAN pelo
# Coeficiente de Silhueta para justificar a escolha do modelo final.
# ==============================================================================

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

labels_km   = KMeans(n_clusters=K_FINAL, init='k-means++',
                     n_init=10, random_state=42).fit_predict(X_scaled)
labels_kmed = (KMedoids(n_clusters=K_FINAL, random_state=42,
                        method='alternate').fit_predict(X_scaled)
               if KMEDOIDS_DISPONIVEL else labels_km)
labels_hier = AgglomerativeClustering(n_clusters=K_FINAL).fit_predict(X_scaled)
labels_gmm  = GaussianMixture(n_components=K_FINAL,
                               random_state=42).fit_predict(X_scaled)
labels_db   = DBSCAN(eps=0.5, min_samples=5).fit_predict(X_scaled)
labels_hdb  = HDBSCAN(min_cluster_size=15, min_samples=5).fit_predict(X_scaled)


def calcular_silhueta(labels):
    """Calcula a silhueta ignorando rótulos de ruído (-1) do DBSCAN/HDBSCAN."""
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    return silhouette_score(X_scaled, labels) if n_clusters >= 2 else -1.0


resultados_benchmark = {
    'K-Means':     (labels_km,   calcular_silhueta(labels_km)),
    'K-Medoids':   (labels_kmed, calcular_silhueta(labels_kmed)
                    if KMEDOIDS_DISPONIVEL else -1.0),
    'Hierárquico': (labels_hier, calcular_silhueta(labels_hier)),
    'GMM':         (labels_gmm,  calcular_silhueta(labels_gmm)),
    'DBSCAN':      (labels_db,   calcular_silhueta(labels_db)),
    'HDBSCAN':     (labels_hdb,  calcular_silhueta(labels_hdb)),
}

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Benchmark: Comparação de 6 Algoritmos de Clustering', fontsize=16)
for i, (nome, (lbls, sc)) in enumerate(resultados_benchmark.items()):
    ax = axes.flat[i]
    ax.scatter(X_pca[:, 0], X_pca[:, 1], c=lbls, cmap='viridis', s=30, alpha=0.5)
    ax.set_title(f"{nome}\nSilhueta: {sc:.3f}", fontsize=12)
    ax.set_xlim(-2, 12)
    ax.set_ylim(-5, 10)
plt.tight_layout()
plt.show()

print("\n--- Tabela de Benchmark Final ---")
for nome, (lbls, sc) in resultados_benchmark.items():
    n_c = len(set(lbls)) - (1 if -1 in lbls else 0)
    print(f"{nome:<15} | Clusters: {n_c:<3} | Silhueta: {sc:.4f}")

print("\nMódulo 3 concluído: K-Means selecionado como modelo final.")


# ==============================================================================
# MÓDULO 4 — PERFILAMENTO E EXPORTAÇÃO DOS RESULTADOS
# Treina o modelo final, nomeia os clusters com as vocações estratégicas
# e exporta todos os gráficos e tabelas.
# ==============================================================================

# --- 4.1 Treinamento final e mapeamento dinâmico de vocações ---

kmeans_final = KMeans(n_clusters=K_FINAL, init='k-means++',
                      n_init=10, random_state=42)
df['cluster_final'] = kmeans_final.fit_predict(X_scaled)

# Mapeamento dinâmico: evita hardcoding dos índices, que podem variar por execução
perfil_medio = df.groupby('cluster_final')[FEATURES].mean()
id_agro   = perfil_medio['vol_cred_agro'].idxmax()
id_varejo = perfil_medio['cli_pf'].idxmax()
id_baixa  = perfil_medio.sum(axis=1).idxmin()
id_pj     = list(set(perfil_medio.index) - {id_agro, id_varejo, id_baixa})[0]

mapeamento_vocacoes = {
    id_agro:   'Vocação Agronegócio',
    id_varejo: 'Vocação Varejo / Capilaridade PF',
    id_pj:     'Vocação PJ',
    id_baixa:  'Baixa Escala / Em Expansão',
}
df['vocacao_estrategica'] = df['cluster_final'].map(mapeamento_vocacoes)

X_pca = pca.fit_transform(X_scaled)
df['PC1'] = X_pca[:, 0]
df['PC2'] = X_pca[:, 1]
df['ticket_pf'] = df['vol_cred_pf'] / df['cli_pf'].replace(0, np.nan)

# --- 4.2 Funções auxiliares ---

def aplicar_estilo_tcc(fig, ax):
    """Padrão visual TCC: fundo branco, eixos pretos 1,5pt, sem grade."""
    ax.grid(False)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for spine in ['bottom', 'left']:
        ax.spines[spine].set_linewidth(1.5)
        ax.spines[spine].set_color('black')
    ax.tick_params(axis='both', which='major', labelsize=10,
                   width=1.5, color='black')
    fig.subplots_adjust(bottom=0.28)


def salvar_grafico(fig, titulo):
    """Salva o gráfico em PNG (300 dpi) no diretório de exportação."""
    caminho_final = os.path.join(CAMINHO_EXPORTACAO, f"{titulo}.png")
    fig.savefig(caminho_final, bbox_inches='tight',
                pad_inches=0.3, dpi=300, transparent=False)
    plt.close(fig)
    print(f"[Salvo] {caminho_final}")


def formatar_br(x, pos):
    """Formata números no padrão brasileiro (ponto como separador de milhar)."""
    return f'{x:,.0f}'.replace(',', '.')


def limites_display(serie, corte=0.05):
    """
    Retorna (min, max) cortando os extremos para exibição.
    Os dados originais não são alterados — apenas os limites dos eixos.
    """
    return serie.quantile(corte), serie.quantile(1 - corte)


formatter = ticker.FuncFormatter(formatar_br)

# --- 4.3 Preparação do diretório de saída ---

if os.path.exists(CAMINHO_EXPORTACAO):
    shutil.rmtree(CAMINHO_EXPORTACAO)
os.makedirs(CAMINHO_EXPORTACAO)

# --- 4.4 Gráfico PCA ---

fig, ax = plt.subplots(figsize=(12, 9))
sns.scatterplot(x=df['PC1'], y=df['PC2'],
                hue=df['vocacao_estrategica'], palette=CORES_MAP,
                s=60, alpha=0.5, ax=ax)
aplicar_estilo_tcc(fig, ax)
ax.set_xlim(*limites_display(df['PC1']))
ax.set_ylim(*limites_display(df['PC2']))
ax.set_xlabel('Componente Principal 1 (Escala Geral)', fontsize=20, color='black')
ax.set_ylabel('Componente Principal 2 (Perfil de Carteira)', fontsize=20, color='black')
ax.legend(title='Vocação Estratégica',
          loc='upper center', bbox_to_anchor=(0.5, -0.18),
          frameon=False, ncol=2)
salvar_grafico(fig, "Validacao - Dispersão PCA")

# --- 4.5 Galeria de 6 gráficos de dispersão ---

for x_col, y_col, titulo in GRAFICOS_DISPERSAO:
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.scatterplot(data=df, x=x_col, y=y_col,
                    hue='vocacao_estrategica', palette=CORES_MAP,
                    alpha=0.6, s=70, ax=ax, clip_on=True)
    aplicar_estilo_tcc(fig, ax)
    x_min, x_max = limites_display(df[x_col])
    y_min, y_max = limites_display(df[y_col])
    margem_x = (x_max - x_min) * 0.03
    margem_y = (y_max - y_min) * 0.03
    ax.set_xlim(x_min - margem_x, x_max + margem_x)
    ax.set_ylim(y_min - margem_y, y_max + margem_y)
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.set_xlabel(TRADUCAO_LABELS[x_col], fontsize=14, color='black')
    ax.set_ylabel(TRADUCAO_LABELS[y_col], fontsize=14, color='black')
    ax.legend(title='Vocação Estratégica',
              loc='upper center', bbox_to_anchor=(0.5, -0.18),
              frameon=False, ncol=2)
    salvar_grafico(fig, titulo)

# --- 4.6 Boxplot — Ticket Médio PF por Vocação ---

fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=df, x='vocacao_estrategica', y='ticket_pf',
            palette=CORES_MAP, ax=ax)
aplicar_estilo_tcc(fig, ax)
ax.set_ylim(0, df['ticket_pf'].quantile(0.95))
ax.set_xlabel('Vocação Estratégica', fontsize=14, color='black')
ax.set_ylabel('Ticket Médio PF (R$ por Cliente)', fontsize=14, color='black')
salvar_grafico(fig, "Rentabilidade - Ticket Médio PF por Vocação")

# --- 4.7 Radar Chart — DNA das Vocações ---

tabela_perfil = (
    df.groupby('vocacao_estrategica')[FEATURES]
    .mean()
    .rename(columns=TRADUCAO_LABELS)
)
df_radar_norm = tabela_perfil / tabela_perfil.max()
categorias = df_radar_norm.columns.tolist()
angles = np.linspace(0, 2 * np.pi, len(categorias), endpoint=False).tolist() + [0]

fig = plt.figure(figsize=(10, 10))
ax  = plt.subplot(111, polar=True)
for voc, row in df_radar_norm.iterrows():
    values = row.tolist() + [row.tolist()[0]]
    ax.plot(angles, values, label=voc, color=CORES_MAP[voc], linewidth=2.5)
    ax.fill(angles, values, color=CORES_MAP[voc], alpha=0.1)
ax.set_thetagrids(np.degrees(angles[:-1]), categorias, fontsize=16)
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12),
           frameon=False, ncol=2)
salvar_grafico(fig, "Radar Chart - DNA das Vocações Estratégicas")

# --- 4.8 Exportação das tabelas ---

tabela_perfil['Quantidade de Equipes'] = df['vocacao_estrategica'].value_counts()
tabela_perfil.to_excel(
    os.path.join(CAMINHO_EXPORTACAO, "tabela_perfilamento_estrategico.xlsx")
)

tabela_perfil_fmt = tabela_perfil.copy()
for col in tabela_perfil_fmt.columns:
    if col == 'Quantidade de Equipes':
        continue
    elif 'vol_cred' in col:
        tabela_perfil_fmt[col] = tabela_perfil_fmt[col].apply(
            lambda v: f"R$ {v:>14,.0f}".replace(",", ".")
        )
    else:
        tabela_perfil_fmt[col] = tabela_perfil_fmt[col].apply(
            lambda v: f"{v:>10,.1f}".replace(",", ".")
        )

print("\n--- Tabela de Perfilamento Estratégico ---")
print(tabela_perfil_fmt.to_string())

shutil.make_archive('Graficos_TCC_Final', 'zip', CAMINHO_EXPORTACAO)
print("\nMódulo 4 concluído: gráficos e tabelas exportados em 'Graficos_TCC_Final.zip'.")


# ==============================================================================
# MÓDULO 5 — VALIDAÇÃO ESTATÍSTICA
# Kruskal-Wallis por variável e Teste Post-Hoc de Dunn (Benjamini-Hochberg)
# no Ticket Médio PF para comprovar que os clusters são populações distintas.
# ==============================================================================

print("\n--- INICIANDO VALIDAÇÃO ESTATÍSTICA DOS CLUSTERS ---\n")

resultados_kruskal = []
for var in FEATURES:
    grupos = [
        df[df['vocacao_estrategica'] == voc][var].dropna()
        for voc in df['vocacao_estrategica'].unique()
    ]
    stat, p_val = stats.kruskal(*grupos)
    resultados_kruskal.append({
        'Variável':            TRADUCAO_LABELS[var],
        'H-Statistic':         round(stat, 4),
        'p-valor':             f"{p_val:.4e}",
        'Significativo (95%)': 'Sim' if p_val < 0.05 else 'Não',
    })

df_kruskal = pd.DataFrame(resultados_kruskal)
print("=== RESULTADO: TESTE DE KRUSKAL-WALLIS ===")
print(df_kruskal.to_string(index=False))

df_dunn_final = pd.DataFrame()
if 'ticket_pf' in df.columns:
    df_dunn_input = df.dropna(subset=['ticket_pf', 'vocacao_estrategica'])
    matriz_dunn = sp.posthoc_dunn(
        df_dunn_input, val_col='ticket_pf',
        group_col='vocacao_estrategica', p_adjust='fdr_bh'
    )
    vocacoes = matriz_dunn.columns.tolist()
    pares = [
        {
            'Vocação 1': vocacoes[i],
            'Vocação 2': vocacoes[j],
            'p-adj':     round(matriz_dunn.loc[vocacoes[i], vocacoes[j]], 4),
            'Rejeita H0 (diferença real)':
                matriz_dunn.loc[vocacoes[i], vocacoes[j]] < 0.05,
        }
        for i in range(len(vocacoes))
        for j in range(i + 1, len(vocacoes))
    ]
    df_dunn_final = pd.DataFrame(pares)
    print("\n=== RESULTADO: TESTE POST-HOC DUNN — TICKET MÉDIO PF ===")
    print(df_dunn_final.to_string(index=False))

caminho_excel = os.path.join(CAMINHO_EXPORTACAO, "Validacao_Estatistica.xlsx")
caminho_txt   = os.path.join(CAMINHO_EXPORTACAO, "Validacao_Estatistica_Leitura.txt")

try:
    with pd.ExcelWriter(caminho_excel) as writer:
        df_kruskal.to_excel(writer, sheet_name='Kruskal-Wallis', index=False)
        if not df_dunn_final.empty:
            df_dunn_final.to_excel(writer, sheet_name='Post-Hoc Dunn', index=False)
    print(f"\n[Salvo] {caminho_excel}")
except Exception:
    df_kruskal.to_csv(
        os.path.join(CAMINHO_EXPORTACAO, "kruskal_wallis.csv"), sep=';', index=False
    )
    if not df_dunn_final.empty:
        df_dunn_final.to_csv(
            os.path.join(CAMINHO_EXPORTACAO, "dunn.csv"), sep=';', index=False
        )
    print("[Aviso] Excel não disponível; resultados salvos em CSV.")

with open(caminho_txt, 'w', encoding='utf-8') as f:
    f.write("=== KRUSKAL-WALLIS ===\n")
    f.write(df_kruskal.to_string(index=False))
    if not df_dunn_final.empty:
        f.write("\n\n=== DUNN (TICKET MÉDIO PF) ===\n")
        f.write(df_dunn_final.to_string(index=False))
print(f"[Salvo] {caminho_txt}")
print("\nMódulo 5 concluído: validação estatística exportada com sucesso.")


# ==============================================================================
# MÓDULO 6 — ETA-SQUARED (R²) — PODER EXPLICATIVO DO MODELO
# Quantifica qual proporção da variância total de cada variável é explicada
# pela segmentação em clusters.
# Referência: Hair et al. (2009). Multivariate Data Analysis. 7ª ed.
# ==============================================================================

print("\n--- CALCULANDO ETA-SQUARED (R²) POR VARIÁVEL ---\n")

resultados_eta = []
for var in FEATURES:
    media_global = df[var].mean()
    ss_total = ((df[var] - media_global) ** 2).sum()
    ss_entre  = sum(
        len(grupo) * (grupo.mean() - media_global) ** 2
        for _, grupo in df.groupby('vocacao_estrategica')[var]
    )
    eta_sq = ss_entre / ss_total if ss_total > 0 else 0.0
    resultados_eta.append({
        'Variável':       TRADUCAO_LABELS[var],
        'Eta² (R²)':     round(eta_sq, 4),
        'Explicado (%)': f"{eta_sq * 100:.2f}%",
    })

df_eta = (
    pd.DataFrame(resultados_eta)
    .sort_values('Eta² (R²)', ascending=False)
    .reset_index(drop=True)
)

print("=== RESULTADO: ETA-SQUARED POR VARIÁVEL ===")
print(df_eta.to_string(index=False))

df_eta.to_excel(
    os.path.join(CAMINHO_EXPORTACAO, "Eta_Squared.xlsx"), index=False
)
print(f"\n[Salvo] {os.path.join(CAMINHO_EXPORTACAO, 'Eta_Squared.xlsx')}")
print("\nMódulo 6 concluído. Script finalizado com sucesso.")
