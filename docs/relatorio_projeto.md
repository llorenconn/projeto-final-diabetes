# Projeto final - Diabetes

Este projeto analisa o arquivo `diabetes.csv` e entrega uma visualizacao interativa em `docs/visualizacao_resultados.html`. O objetivo e identificar padroes associados ao desfecho de diabetes e comparar modelos estatisticos/de aprendizado de maquina.

## Coleta de dados

A base possui 768 registros e 8 variaveis preditoras numericas. O alvo e `Outcome`, em que `1` representa caso positivo para diabetes e `0` representa caso negativo.

A taxa observada de diabetes na amostra e 34.9%. Durante a preparacao, valores zero em `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` e `BMI` foram tratados como ausentes por serem fisiologicamente improvaveis. Esses campos foram imputados pela mediana dentro do pipeline de modelagem.

## Modelagem

O conjunto foi dividido em treino e teste com estratificacao, mantendo 20% dos dados para teste. Foram avaliados regressao logistica, arvore de decisao, random forest, gradient boosting, KNN e um ensemble por soft voting combinando regressao logistica, random forest e gradient boosting. A validacao cruzada usou 5 folds no conjunto de treino.

| Modelo | Acuracia | Precisao | Recall | F1 | ROC_AUC | CV_ROC_AUC_media | CV_ROC_AUC_desvio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gradient boosting | 0.760 | 0.689 | 0.574 | 0.626 | 0.831 | 0.821 | 0.015 |
| Ensemble soft voting | 0.740 | 0.625 | 0.648 | 0.636 | 0.830 | 0.841 | 0.017 |
| Random forest | 0.727 | 0.588 | 0.741 | 0.656 | 0.820 | 0.837 | 0.021 |
| Regressao logistica | 0.734 | 0.603 | 0.704 | 0.650 | 0.813 | 0.844 | 0.016 |
| KNN | 0.747 | 0.667 | 0.556 | 0.606 | 0.807 | 0.833 | 0.036 |
| Arvore de decisao | 0.714 | 0.561 | 0.852 | 0.676 | 0.807 | 0.784 | 0.032 |

O melhor modelo pelo criterio principal de ROC-AUC foi **Gradient boosting**, com ROC-AUC de 0.831, F1 de 0.626 e recall de 57.4% no conjunto de teste.

Tambem foram aplicados PCA e K-means para visualizar a estrutura dos dados sem usar o rotulo como entrada. O melhor numero de clusters pelo indice de silhueta entre k=2 e k=6 foi k=3 (silhueta=0.197). As duas primeiras componentes principais explicaram 47.2% da variancia total.

| Cluster | registros | taxa_diabetes | glicose_media | bmi_medio | idade_media |
| --- | --- | --- | --- | --- | --- |
| Cluster 1 | 180 | 53.3% | 137.4 | 39.3 | 29.4 |
| Cluster 0 | 248 | 51.6% | 130.8 | 32.8 | 46.0 |
| Cluster 2 | 340 | 12.9% | 106.7 | 28.6 | 25.9 |

Principais variaveis pelo Random Forest:

| variavel | importancia |
| --- | --- |
| Glucose | 0.355 |
| BMI | 0.183 |
| Age | 0.131 |
| Insulin | 0.108 |
| DiabetesPedigreeFunction | 0.077 |
| Pregnancies | 0.052 |

Para apoiar a inferencia, foram comparadas medias entre os grupos com e sem diabetes usando teste t de Welch:

| variavel | media_sem_diabetes | media_diabetes | diferenca_media | p_valor |
| --- | --- | --- | --- | --- |
| Glucose | 110.64 | 142.32 | 31.68 | 2.84e-41 |
| BMI | 30.86 | 35.41 | 4.55 | 2.48e-18 |
| Age | 31.19 | 37.07 | 5.88 | 1.2e-11 |
| SkinThickness | 27.24 | 33.00 | 5.76 | 1.83e-09 |
| Pregnancies | 3.30 | 4.87 | 1.57 | 6.82e-09 |
| Insulin | 130.29 | 206.85 | 76.56 | 2.67e-08 |

A regressao logistica inferencial indicou os seguintes sinais em odds ratio:

| variavel | odds_ratio | p_valor |
| --- | --- | --- |
| Glucose | 1.039 | 2.94e-22 |
| BMI | 1.099 | 1.38e-07 |
| Pregnancies | 1.133 | 0.000119 |
| DiabetesPedigreeFunction | 2.401 | 0.00316 |
| Age | 1.013 | 0.171 |
| BloodPressure | 0.991 | 0.275 |

## Conclusoes

A glicose aparece como o fator mais forte de separacao entre os grupos, seguida por variaveis associadas a composicao corporal e historico familiar, como BMI e DiabetesPedigreeFunction. A diferenca media de glicose entre pessoas com e sem diabetes e estatisticamente relevante na amostra.

O ensemble e os modelos baseados em arvores apresentaram bom desempenho geral, mas a escolha final deve considerar o objetivo operacional. Se a prioridade for triagem, recall alto e curva ROC sao mais importantes para reduzir falsos negativos. Se a prioridade for confirmacao, precisao passa a ter maior peso.

A visualizacao por PCA mostra que existe sobreposicao entre classes, o que explica por que o problema nao e perfeitamente separavel. Mesmo assim, os clusters revelam grupos com taxas de diabetes distintas, reforcando que combinacoes de glicose, BMI, idade e insulina ajudam a segmentar risco.

Como proximos passos, recomenda-se validar o modelo em uma base externa, revisar possiveis vieses da amostra e calibrar o limiar de decisao conforme o custo pratico de falsos positivos e falsos negativos.
