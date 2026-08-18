TCC MBA — Segmentação de Equipes Bancárias por Vocação Operacional
---
Projeto de conclusão de curso (TCC) do MBA com aplicação de técnicas de Machine Learning não supervisionado para segmentação estratégica de equipes de uma instituição financeira brasileira. O modelo identifica automaticamente perfis operacionais distintos a partir de dados de crédito e base de clientes, sem depender de critérios subjetivos de classificação.
---
Objetivo
Agrupar equipes bancárias em perfis de vocação estratégica — Agronegócio, Varejo/PF, PJ e Baixa Escala — utilizando K-Means com benchmark multi-algoritmo e validação estatística rigorosa, fornecendo subsídios para decisões de alocação de recursos e direcionamento comercial.
---
Estrutura do projeto
```
├── script_tcc_mba_ajustado.py   # Script principal (também disponível em .ipynb)
├── dados_anonimizados_tcc.csv   # Dataset de entrada (não incluído — ver seção Dados)
├── Graficos_TCC/                # Saída gerada automaticamente pela execução
│   ├── Validacao - Dispersão PCA.png
│   ├── Gráfico 1 - Vol Cred Agro x Qtd Clientes Agro.png
│   ├── ... (6 gráficos de dispersão)
│   ├── Rentabilidade - Ticket Médio PF por Vocação.png
│   ├── Radar Chart - DNA das Vocações Estratégicas.png
│   ├── tabela_perfilamento_estrategico.xlsx
│   ├── Validacao_Estatistica.xlsx
│   └── Eta_Squared.xlsx
└── README.md
```
---
Pipeline analítico
O script é dividido em 6 módulos executados sequencialmente:
Módulo	Descrição
Bloco 0	Importações centralizadas
Bloco 1	Constantes e configurações globais (K, features, paleta de cores)
Módulo 1	Engenharia de dados: limpeza, conversão do formato BR e normalização Z-Score
Módulo 2	Otimização de K: Método do Cotovelo e Coeficiente de Silhueta (com e sem ponderação)
Módulo 3	Benchmark de 6 algoritmos: K-Means, K-Medoids, Hierárquico, GMM, DBSCAN e HDBSCAN
Módulo 4	Treinamento final, mapeamento dinâmico de vocações e exportação de gráficos
Módulo 5	Validação estatística: Kruskal-Wallis e Teste Post-Hoc de Dunn (Benjamini-Hochberg)
Módulo 6	Eta-Squared (R²) — poder explicativo do modelo por variável
---
Vocações identificadas
Vocação	Cor	Perfil
Vocação Agronegócio	🟢 Verde	Alto volume e base de clientes rurais
Vocação Varejo / Capilaridade PF	🟠 Laranja	Grande base de clientes pessoa física
Vocação PJ	🔵 Azul	Carteira concentrada em pessoa jurídica
Baixa Escala / Em Expansão	🔴 Vermelho	Volume e base ainda em desenvolvimento
---
Requisitos
Python 3.9 ou superior. Instale as dependências com:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy scikit-learn-extra scikit-posthocs openpyxl
```
> O pacote `scikit-learn-extra` é opcional. Se não estiver disponível, o K-Medoids no benchmark será substituído automaticamente pelo K-Means.
---
Como executar
Google Colab (recomendado)
O script foi desenvolvido e testado no Google Colab. Para executar:
Faça upload do arquivo `script_tcc_mba_ajustado.ipynb` no Google Colab
Monte o Google Drive quando solicitado (o script monta automaticamente)
Coloque o arquivo `dados_anonimizados_tcc.csv` no caminho:
```
   /MyDrive/TCC/Projeto TCC/dados_anonimizados_tcc.csv
   ```
Execute todas as células em ordem (`Runtime > Run all`)
Os gráficos e tabelas serão exportados para a pasta `Graficos_TCC/` e compactados em `Graficos_TCC_Final.zip`
Execução local
Clone o repositório:
```bash
   git clone https://github.com/seu-usuario/tcc-mba-clustering.git
   cd tcc-mba-clustering
   ```
Instale as dependências:
```bash
   pip install -r requirements.txt
   ```
Ajuste o caminho do arquivo CSV no Módulo 1:
```python
   # Substitua esta linha:
   CAMINHO_ARQUIVO = '/content/drive/MyDrive/TCC/Projeto TCC/dados_anonimizados_tcc.csv'
   # Por:
   CAMINHO_ARQUIVO = 'dados_anonimizados_tcc.csv'
   ```
Execute o script:
```bash
   python script_tcc_mba_ajustado.py
   ```
---
Dados
O dataset original contém informações de crédito e base de clientes de equipes bancárias. Em que pese todos os dados estarem anonimizados, por razões de sigilo institucional, o arquivo de dados não está incluído neste repositório.
O script espera um arquivo `.csv` com separador `;` e as seguintes colunas:
Coluna	Descrição
`vol_cred_agro`	Volume de crédito Agronegócio (R$)
`cli_agro`	Quantidade de clientes Agro
`vol_cred_pf`	Volume de crédito Pessoa Física (R$)
`cli_pf`	Quantidade de clientes PF
`vol_cred_pj`	Volume de crédito Pessoa Jurídica (R$)
`cli_pj`	Quantidade de clientes PJ
> Os valores devem estar no **formato brasileiro** (ponto como separador de milhar, vírgula como decimal). A função `limpeza_profunda()` faz a conversão automaticamente.
---
Principais decisões metodológicas
K-Means com K=4: selecionado após análise do Cotovelo e Silhueta, com e sem ponderação de variáveis
Feature Weighting: variáveis de quantidade de clientes recebem peso 2.0 para valorizar capilaridade sobre volume bruto
Normalização Z-Score: necessária para equalizar variáveis em escalas diferentes (R$ milhões vs. centenas de clientes)
Mapeamento dinâmico de clusters: os rótulos de vocação são atribuídos por `idxmax`/`idxmin` sobre o perfil médio, evitando hardcoding que quebraria com diferentes execuções
Kruskal-Wallis: escolhido sobre ANOVA pela assimetria característica de dados bancários, que viola a premissa de normalidade
Correção Benjamini-Hochberg: aplicada no Teste de Dunn para controlar a taxa de falsos positivos em comparações múltiplas
