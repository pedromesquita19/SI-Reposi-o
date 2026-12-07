# Problema 1 — Regressão Linear para Previsão da Carga de Resfriamento de Edificações

**Disciplina:** Sistemas Inteligentes — UFERSA (2026.2)

## 1. Correlação com a variável dependente

O dataset UCI Energy Efficiency contém 768 amostras. A correlação de Pearson foi calculada nos dados disponíveis para cada par, antes da imputação. Y1 não participa das entradas nem da matriz de correlação.

| Variável | Descrição | Pearson com Y2 |
| --- | --- | --- |
| X1 | Compacidade relativa | 0.6343 |
| X2 | Área superficial | -0.6730 |
| X3 | Área de paredes | 0.4271 |
| X4 | Área de cobertura | -0.8625 |
| X5 | Altura total | 0.8958 |
| X6 | Orientação | 0.0143 |
| X7 | Área envidraçada | 0.2075 |
| X8 | Distribuição da área envidraçada | 0.0505 |

As maiores correlações em módulo são de X5, X4. As variáveis com |r| < 0,1 são X6, X8. Correlação não implica causalidade; X6 e X8 são códigos categóricos, para os quais Pearson não mede toda forma de associação.

## 2. Correlação entre as variáveis independentes e multicolinearidade

| Variável | X1 | X2 | X3 | X4 | X5 | X6 | X7 | X8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X1 | 1.0000 | -0.9919 | -0.2038 | -0.8688 | 0.8277 | 0.0000 | -0.0000 | -0.0000 |
| X2 | -0.9919 | 1.0000 | 0.1955 | 0.8807 | -0.8581 | -0.0000 | 0.0000 | 0.0000 |
| X3 | -0.2038 | 0.1955 | 1.0000 | -0.2923 | 0.2810 | -0.0000 | -0.0000 | 0.0000 |
| X4 | -0.8688 | 0.8807 | -0.2923 | 1.0000 | -0.9725 | -0.0000 | -0.0000 | -0.0000 |
| X5 | 0.8277 | -0.8581 | 0.2810 | -0.9725 | 1.0000 | 0.0000 | 0.0000 | -0.0000 |
| X6 | 0.0000 | -0.0000 | -0.0000 | -0.0000 | 0.0000 | 1.0000 | -0.0000 | -0.0000 |
| X7 | -0.0000 | 0.0000 | -0.0000 | -0.0000 | 0.0000 | -0.0000 | 1.0000 | 0.2130 |
| X8 | -0.0000 | 0.0000 | 0.0000 | -0.0000 | -0.0000 | -0.0000 | 0.2130 | 1.0000 |

Pares com |r| ≥ 0,8:

- X1 e X2: -0.9919.
- X4 e X5: -0.9725.
- X2 e X4: 0.8807.
- X1 e X4: -0.8688.
- X2 e X5: -0.8581.
- X1 e X5: 0.8277.

A identidade X2 = X3 + 2 × X4 foi **confirmada** em 768 linhas completas. O maior desvio absoluto foi 0 m². Quando a identidade vale, os coeficientes não são únicos: adicionar t(1, −1, −2) aos coeficientes originais de X2, X3 e X4 não muda as previsões. A padronização não elimina a dependência linear. Por isso, não se deve interpretar os coeficientes isoladamente como efeitos causais. A solução de mínimos quadrados via SVD seleciona uma solução de norma mínima na escala padronizada.

## 3. Pré-processamento e treinamento

Valores ausentes por coluna:

| Variável | Ausentes |
| --- | --- |
| X1 | 0 |
| X2 | 0 |
| X3 | 0 |
| X4 | 0 |
| X5 | 0 |
| X6 | 0 |
| X7 | 0 |
| X8 | 0 |
| Y1 | 0 |
| Y2 | 0 |

- Entradas: X1 a X8; alvo: Y2. Y1 foi excluída do treinamento.
- Linhas sem Y2 são descartadas, pois o alvo não deve ser imputado.
- Treinamento: 614 amostras; teste: 154 amostras (80/20, semente 42).
- Valores ausentes das entradas: imputação pela mediana ajustada somente no treino.
- Padronização Z-score: z = (x − média) / desvio padrão, com parâmetros ajustados somente no treino.
- Regressão linear múltipla por mínimos quadrados (`numpy.linalg.lstsq`), com intercepto e as oito variáveis. Posto da matriz de treino com intercepto: 8 de 9. Tolerância relativa SVD: 10⁻¹².

Modelo: Ŷ2 = β0 + β1z1 + ... + β8z8.

| Termo | Coeficiente padronizado |
| --- | --- |
| Intercepto | 24.4108 |
| X1 | -7.4879 |
| X2 | -4.1385 |
| X3 | 0.1379 |
| X4 | -4.1240 |
| X5 | 7.0798 |
| X6 | 0.0612 |
| X7 | 1.9822 |
| X8 | 0.0523 |

## 4. Avaliação no conjunto de teste

| Métrica | Regressão linear | Referência (média de Y2 no treino) |
| --- | ---: | ---: |
| R² | 0.8932 | -0.0084 |
| RMSE (kWh/m²) | 3.1454 | 9.6662 |
| MAE (kWh/m²) | 2.1953 | 8.7419 |

R² mede a proporção de variabilidade explicada em relação à média do teste. RMSE penaliza erros maiores; MAE mede o erro absoluto médio. Neste teste, o erro absoluto médio é 2.1953 kWh/m².

O modelo supera a previsão constante em RMSE e MAE, sendo um candidato para estimativas preliminares. Não há tolerância de erro definida no enunciado; portanto, não se pode certificar adequação para dimensionamento definitivo de equipamentos. O conjunto contém edifícios simulados de apenas 12 formas básicas; a divisão aleatória pode colocar geometrias semelhantes nos dois conjuntos. A aplicação a novas geometrias, climas e edifícios reais precisa de validação adicional. Relações não lineares e interações também podem limitar o modelo.

## Referência

Tsanas, A.; Xifara, A. (2012). Energy Efficiency. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/242/energy+efficiency — DOI: https://doi.org/10.24432/C51307.
