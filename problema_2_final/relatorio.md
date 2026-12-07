# Problema 2 — Regressão Logística para Previsão de Diabetes

**Disciplina:** Sistemas Inteligentes — UFERSA (2026.2)

## 1. Preparação dos dados

Fonte: OpenML diabetes, versão 1 (ID 37). Total: 768 amostras; 500 sem diabetes e 268 com diabetes. O alvo é Outcome (0 = negativo; 1 = positivo). As oito variáveis clínicas são utilizadas como entradas.

Zeros em glicose, pressão arterial, espessura da dobra cutânea, insulina e IMC foram tratados como medições ausentes. Zero em número de gestações foi preservado.

| Variável | Ausentes originais | Zeros convertidos | Ausentes após conversão |
| --- | ---: | ---: | ---: |
| Pregnancies | 0 | 0 | 0 |
| Glucose | 0 | 5 | 5 |
| BloodPressure | 0 | 35 | 35 |
| SkinThickness | 0 | 227 | 227 |
| Insulin | 0 | 374 | 374 |
| BMI | 0 | 11 | 11 |
| DiabetesPedigreeFunction | 0 | 0 | 0 |
| Age | 0 | 0 | 0 |

Divisão estratificada 80/20 (random_state=42), escolhida para preservar as proporções das classes:

| Conjunto | Total | Classe 0 | Classe 1 |
| --- | ---: | ---: | ---: |
| Treino | 614 | 400 | 214 |
| Teste | 154 | 100 | 54 |

Imputação pela mediana e padronização Z-score (z = (x − média) / desvio padrão), ajustadas apenas no treino por meio de um Pipeline, para prevenir vazamento de dados. A mediana reduz a sensibilidade a valores extremos. A padronização coloca os atributos em escalas comparáveis e favorece a otimização e a regularização.

Medianas calculadas no treino:

| Variável | Mediana |
| --- | ---: |
| Pregnancies | 3.0000 |
| Glucose | 117.0000 |
| BloodPressure | 72.0000 |
| SkinThickness | 29.0000 |
| Insulin | 125.0000 |
| BMI | 32.4000 |
| DiabetesPedigreeFunction | 0.3825 |
| Age | 29.0000 |

## 2. Treinamento e convergência (questão 1)

Modelo LogisticRegression do scikit-learn, com solver='lbfgs', C=1.0, random_state=42, max_iter=1000 e demais parâmetros padrão. Versão scikit-learn: 1.6.1.

A regressão logística usa a função sigmoide para estimar a probabilidade da classe 1. A classificação usa o limiar padrão de 0,5 (empates seguem a implementação do estimador).

**Número de iterações registrado em n_iter_: 8.** O otimizador terminou antes do limite de 1000 iterações.

## 3. Avaliação no teste (questão 2)

| Métrica | Resultado |
| --- | ---: |
| Acurácia | 0.7078 (70.78%) |
| Precisão (classe 1) | 0.6000 |
| Recall (classe 1) | 0.5000 |
| F1-score (classe 1) | 0.5455 |
| AUC-ROC | 0.8130 |
| Acurácia de referência (sempre classe 0) | 0.6494 |

Acurácia: proporção de classificações corretas. Precisão: proporção de verdadeiros positivos entre os positivos previstos. Recall: proporção de positivos reais detectados. F1: média harmônica de precisão e recall. AUC: capacidade de distinguir as classes considerando diferentes limiares. A AUC foi calculada com probabilidades, não com rótulos previstos.

### Matriz de confusão (complementar)

| Classe real / prevista | Sem diabetes | Com diabetes |
| --- | ---: | ---: |
| Sem diabetes | 82 | 18 |
| Com diabetes | 27 | 27 |

Foram detectados 27 de 54 casos positivos; 27 positivos reais foram classificados como negativos (falsos negativos) e 18 negativos reais foram classificados como positivos (falsos positivos).

![Matriz de confusão](matriz_confusao.png)

### Curva ROC

![Curva ROC](curva_roc.png)

A curva relaciona a taxa de verdadeiros positivos e a taxa de falsos positivos para diferentes limiares. AUC de 0,5 representa discriminação equivalente ao acaso e 1,0 representa discriminação perfeita.

## 4. Conclusão

O modelo obteve acurácia de 70.78% e recall de 50.00% no conjunto de teste. A acurácia supera a referência que prevê sempre a classe majoritária. O desbalanceamento torna insuficiente a análise isolada da acurácia. Em um contexto de triagem, falsos negativos são importantes porque podem deixar casos sem investigação. A redução do limiar pode elevar o recall ao custo de mais falsos positivos; a escolha deve ser feita em validação, não no teste. Os dados representam uma população específica, e os resultados não comprovam adequação clínica nem generalização a outras populações.

## Referências

- Pima Indians Diabetes: https://www.openml.org/search?type=data&id=37
- Dataset indicado no enunciado: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
