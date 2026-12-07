"""Problema 2 — Sistemas Inteligentes / UFERSA."""
from pathlib import Path
import argparse
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_curve, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)

COLUNAS = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI',
           'DiabetesPedigreeFunction','Age']
ZEROS = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
MAPA = dict(zip(['preg','plas','pres','skin','insu','mass','pedi','age'], COLUNAS))
MAPA.update({c.lower(): c for c in COLUNAS})
MAPA.update({'test':'Insulin','class':'Outcome','outcome':'Outcome'})


def carregar(csv=None):
    if csv:
        df = pd.read_csv(csv)
        fonte = f'CSV local: {Path(csv).name}'
    else:
        base = fetch_openml(name='diabetes', version=1, as_frame=True)
        df = base.data.copy()
        df['Outcome'] = base.target
        fonte = 'OpenML diabetes, versão 1 (ID 37)'
    df = df.rename(columns=lambda c: MAPA.get(str(c).strip().lower(), c))
    if not df.columns.is_unique:
        raise ValueError('Colunas duplicadas após a conversão dos nomes.')
    if not set(COLUNAS + ['Outcome']).issubset(df.columns):
        raise ValueError(f'Colunas inesperadas: {list(df.columns)}')
    X = df[COLUNAS].apply(pd.to_numeric, errors='raise')
    y = df['Outcome'].astype(str).str.strip().str.lower().map(
        {'tested_negative':0,'tested_positive':1,'0':0,'1':1,'0.0':0,'1.0':1})
    if y.isna().any():
        raise ValueError('Rótulos ausentes ou desconhecidos; confira a coluna Outcome.')
    y = y.astype(int)
    if len(X) != 768 or y.value_counts().to_dict() != {0:500,1:268}:
        raise ValueError('O dataset não possui as 768 amostras e distribuição 500/268 esperadas.')
    return X, y, fonte


def executar(X, y, fonte, pasta='resultados_problema_2'):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    X = X.copy()
    ausentes_antes = X.isna().sum()
    zeros = (X[ZEROS] == 0).sum()
    X[ZEROS] = X[ZEROS].replace(0, np.nan)
    ausentes_depois = X.isna().sum()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    modelo = Pipeline([
        ('imputacao', SimpleImputer(strategy='median')),
        ('padronizacao', StandardScaler()),
        ('regressao', LogisticRegression(solver='lbfgs', C=1.0, random_state=42, max_iter=1000))
    ])
    modelo.fit(Xtr, ytr)
    pred = modelo.predict(Xte)
    pos = list(modelo.classes_).index(1)
    prob = modelo.predict_proba(Xte)[:,pos]
    reg = modelo.named_steps['regressao']
    iteracoes = int(reg.n_iter_[0])
    ac = accuracy_score(yte,pred)
    pr = precision_score(yte,pred,zero_division=0)
    re = recall_score(yte,pred,zero_division=0)
    f1 = f1_score(yte,pred,zero_division=0)
    auc = roc_auc_score(yte,prob)
    fpr,tpr,_ = roc_curve(yte,prob)
    cm = confusion_matrix(yte,pred,labels=[0,1])
    vn,fp,fn,vp = cm.ravel()
    baseline = (yte == 0).mean()
    fig,ax = plt.subplots(figsize=(6,5))
    ax.plot(fpr,tpr,label=f'Regressão logística (AUC = {auc:.4f})')
    ax.plot([0,1],[0,1],'--',color='gray',label='Aleatório')
    ax.set(xlabel='Taxa de falsos positivos', ylabel='Taxa de verdadeiros positivos',title='Curva ROC — diabetes')
    ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(pasta/'curva_roc.png',dpi=160); plt.show(); plt.close(fig)
    fig,ax = plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay(cm,display_labels=['Sem diabetes','Com diabetes']).plot(ax=ax,cmap='Blues',colorbar=False)
    ax.set(xlabel='Classe prevista',ylabel='Classe real',title='Matriz de confusão')
    fig.tight_layout(); fig.savefig(pasta/'matriz_confusao.png',dpi=160); plt.show(); plt.close(fig)
    linhas = '\n'.join(f'| {c} | {ausentes_antes[c]} | {zeros.get(c,0)} | {ausentes_depois[c]} |' for c in COLUNAS)
    medianas = '\n'.join(f'| {c} | {v:.4f} |' for c,v in zip(COLUNAS,modelo.named_steps['imputacao'].statistics_))
    texto = f'''# Problema 2 — Regressão Logística para Previsão de Diabetes

**Disciplina:** Sistemas Inteligentes — UFERSA (2026.2)

## 1. Preparação dos dados

Fonte: {fonte}. Total: {len(X)} amostras; {int((y==0).sum())} sem diabetes e {int((y==1).sum())} com diabetes. O alvo é Outcome (0 = negativo; 1 = positivo). As oito variáveis clínicas são utilizadas como entradas.

Zeros em glicose, pressão arterial, espessura da dobra cutânea, insulina e IMC foram tratados como medições ausentes. Zero em número de gestações foi preservado.

| Variável | Ausentes originais | Zeros convertidos | Ausentes após conversão |
| --- | ---: | ---: | ---: |
{linhas}

Divisão estratificada 80/20 (random_state=42), escolhida para preservar as proporções das classes:

| Conjunto | Total | Classe 0 | Classe 1 |
| --- | ---: | ---: | ---: |
| Treino | {len(ytr)} | {int((ytr==0).sum())} | {int((ytr==1).sum())} |
| Teste | {len(yte)} | {int((yte==0).sum())} | {int((yte==1).sum())} |

Imputação pela mediana e padronização Z-score (z = (x − média) / desvio padrão), ajustadas apenas no treino por meio de um Pipeline, para prevenir vazamento de dados. A mediana reduz a sensibilidade a valores extremos. A padronização coloca os atributos em escalas comparáveis e favorece a otimização e a regularização.

Medianas calculadas no treino:

| Variável | Mediana |
| --- | ---: |
{medianas}

## 2. Treinamento e convergência (questão 1)

Modelo LogisticRegression do scikit-learn, com solver='lbfgs', C=1.0, random_state=42, max_iter=1000 e demais parâmetros padrão. Versão scikit-learn: {sklearn.__version__}.

A regressão logística usa a função sigmoide para estimar a probabilidade da classe 1. A classificação usa o limiar padrão de 0,5 (empates seguem a implementação do estimador).

**Número de iterações registrado em n_iter_: {iteracoes}.** {'O otimizador terminou antes do limite de 1000 iterações.' if iteracoes < 1000 else 'O limite de 1000 iterações foi atingido; a convergência deve ser investigada.'}

## 3. Avaliação no teste (questão 2)

| Métrica | Resultado |
| --- | ---: |
| Acurácia | {ac:.4f} ({ac:.2%}) |
| Precisão (classe 1) | {pr:.4f} |
| Recall (classe 1) | {re:.4f} |
| F1-score (classe 1) | {f1:.4f} |
| AUC-ROC | {auc:.4f} |
| Acurácia de referência (sempre classe 0) | {baseline:.4f} |

Acurácia: proporção de classificações corretas. Precisão: proporção de verdadeiros positivos entre os positivos previstos. Recall: proporção de positivos reais detectados. F1: média harmônica de precisão e recall. AUC: capacidade de distinguir as classes considerando diferentes limiares. A AUC foi calculada com probabilidades, não com rótulos previstos.

### Matriz de confusão (complementar)

| Classe real / prevista | Sem diabetes | Com diabetes |
| --- | ---: | ---: |
| Sem diabetes | {vn} | {fp} |
| Com diabetes | {fn} | {vp} |

Foram detectados {vp} de {vp+fn} casos positivos; {fn} positivos reais foram classificados como negativos (falsos negativos) e {fp} negativos reais foram classificados como positivos (falsos positivos).

![Matriz de confusão](matriz_confusao.png)

### Curva ROC

![Curva ROC](curva_roc.png)

A curva relaciona a taxa de verdadeiros positivos e a taxa de falsos positivos para diferentes limiares. AUC de 0,5 representa discriminação equivalente ao acaso e 1,0 representa discriminação perfeita.

## 4. Conclusão

O modelo obteve acurácia de {ac:.2%} e recall de {re:.2%} no conjunto de teste. {'A acurácia supera a referência que prevê sempre a classe majoritária.' if ac>baseline else 'A acurácia não supera a referência que prevê sempre a classe majoritária.'} O desbalanceamento torna insuficiente a análise isolada da acurácia. Em um contexto de triagem, falsos negativos são importantes porque podem deixar casos sem investigação. A redução do limiar pode elevar o recall ao custo de mais falsos positivos; a escolha deve ser feita em validação, não no teste. Os dados representam uma população específica, e os resultados não comprovam adequação clínica nem generalização a outras populações.

## Referências

- Pima Indians Diabetes: https://www.openml.org/search?type=data&id=37
- Dataset indicado no enunciado: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
'''
    (pasta/'relatorio.md').write_text(texto,encoding='utf-8')
    print(texto)
    arquivo = pasta.with_suffix('.zip')
    with zipfile.ZipFile(arquivo,'w',zipfile.ZIP_DEFLATED) as z:
        for nome in ['relatorio.md','curva_roc.png','matriz_confusao.png']:
            z.write(pasta/nome,nome)
    return {'iteracoes':iteracoes,'acuracia':ac,'precisao':pr,'recall':re,'f1':f1,'auc':auc,'zip':str(arquivo)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', help='Arquivo diabetes.csv opcional; padrão: OpenML')
    args = parser.parse_args()
    executar(*carregar(args.csv))
