# Projeto final - Analise de diabetes

Entrega final do projeto de parceria com visualizacao de dados, modelagem estatistica e documentacao.

## Entregaveis

- `docs/visualizacao_resultados.html`: dashboard interativo com comparacao dos modelos, curva ROC, matriz de confusao, PCA, K-means, importancia de variaveis, distribuicoes e inferencia.
- `docs/relatorio_projeto.md`: documentacao em Markdown com os topicos exigidos: coleta de dados, modelagem e conclusoes.
- `src/analisar_diabetes.py`: script reprodutivel que gera os resultados a partir de `diabetes.csv`.
- `docs/*.csv` e `docs/resumo_resultados.json`: tabelas de apoio usadas na visualizacao e no relatorio.

## Resultado principal

O melhor modelo pelo criterio de ROC-AUC no conjunto de teste foi o **Gradient boosting**, com:

| Metrica | Valor |
| --- | --- |
| Acuracia | 0.760 |
| Precisao | 0.689 |
| Recall | 0.574 |
| F1 | 0.626 |
| ROC-AUC | 0.831 |

O ensemble por soft voting tambem teve desempenho competitivo, com ROC-AUC de 0.830 e F1 de 0.636.

## Como reproduzir

Instale as dependencias e execute o script:

```bash
pip install -r requirements.txt
python src/analisar_diabetes.py
```

Depois abra `docs/visualizacao_resultados.html` no navegador. O relatorio final esta em `docs/relatorio_projeto.md`.

## Estrutura

```text
.
├── diabetes.csv
├── README.md
├── requirements.txt
├── docs/
│   ├── visualizacao_resultados.html
│   ├── relatorio_projeto.md
│   ├── metricas_modelos.csv
│   ├── importancia_variaveis.csv
│   ├── inferencia_testes.csv
│   ├── regressao_logistica_odds.csv
│   ├── clusters.csv
│   ├── pca_clusters.csv
│   └── resumo_resultados.json
└── src/
    └── analisar_diabetes.py
```

## Conclusao resumida

A glicose foi a variavel mais forte para separar os grupos com e sem diabetes. BMI, idade, insulina e DiabetesPedigreeFunction tambem aparecem como sinais relevantes. A PCA mostrou sobreposicao entre classes, mas o K-means encontrou grupos com taxas de diabetes distintas, indicando que a combinacao das variaveis ajuda a segmentar risco.
