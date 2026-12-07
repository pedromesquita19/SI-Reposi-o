"""Problema 3 — classificação Dry Bean por K-NN (UFERSA)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

KS = [1, 3, 5, 9, 15, 25]
CLASSES = ['BARBUNYA', 'BOMBAY', 'CALI', 'DERMASON', 'HOROZ', 'SEKER', 'SIRA']

def carregar(arquivo=None):
    if arquivo:
        p = Path(arquivo)
        df = pd.read_excel(p) if p.suffix.lower() == '.xlsx' else pd.read_csv(p)
        df.columns = df.columns.str.strip()
        alvo = next(c for c in df.columns if c.lower() == 'class')
        return df.drop(columns=alvo), df[alvo]
    from ucimlrepo import fetch_ucirepo
    dados = fetch_ucirepo(id=602)
    return dados.data.features.copy(), dados.data.targets.iloc[:, 0].copy()

def tabela(df):
    # Sem dependência de tabulate.
    def fmt(v):
        return f'{v:.6g}' if isinstance(v, (float, np.floating)) else str(v)
    return '\n'.join(['| ' + ' | '.join(map(str, df.columns)) + ' |',
                       '| ' + ' | '.join(['---'] * len(df.columns)) + ' |'] +
                      ['| ' + ' | '.join(fmt(v) for v in linha) + ' |' for linha in df.itertuples(index=False, name=None)])

def executar(X, y, destino='resultados_problema_3', mostrar=False):
    out = Path(destino); out.mkdir(parents=True, exist_ok=True)
    X = X.copy().reset_index(drop=True).apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    y = pd.Series(y).reset_index(drop=True).astype('string').str.strip().str.upper()
    if len(X) != len(y) or X.shape[1] != 16 or set(y.dropna()) != set(CLASSES):
        raise ValueError('Esperados 16 atributos e as sete classes do Dry Bean.')
    validos = y.notna(); descartados = int((~validos).sum()); X = X.loc[validos]; y = y.loc[validos]
    if X.isna().all().any(): raise ValueError('Atributo totalmente ausente.')
    classes = sorted(y.unique())
    dist = y.value_counts().reindex(classes)
    faixas = X.agg(['min', 'max']).T.rename_axis('Atributo').reset_index()
    faixas['Amplitude'] = faixas['max'] - faixas['min']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    distrib = pd.DataFrame({'Classe':classes, 'Total':dist.values, 'Percentual (%)':(100*dist/len(y)).values,
                            'Treino':ytr.value_counts().reindex(classes).values, 'Teste':yte.value_counts().reindex(classes).values})
    print(distrib.to_string(index=False)); print(faixas.to_string(index=False))
    def salvar(fig, nome):
        fig.tight_layout(); fig.savefig(out/nome, dpi=160, bbox_inches='tight')
        if mostrar: plt.show()
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,4)); ax.bar(classes, dist.values); ax.set(ylabel='Amostras', title='Distribuição das classes'); ax.tick_params(axis='x', rotation=25); salvar(fig,'distribuicao_classes.png')
    pipe = Pipeline([('imputacao',SimpleImputer(strategy='median')), ('padronizacao',StandardScaler()),
                     ('knn',KNeighborsClassifier(metric='euclidean', weights='uniform', n_jobs=1))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    busca = GridSearchCV(pipe, {'knn__n_neighbors':KS}, cv=cv, scoring='accuracy', n_jobs=2, refit=True, return_train_score=True, error_score='raise')
    busca.fit(Xtr, ytr)
    res = busca.cv_results_; melhor = busca.best_params_['knn__n_neighbors']; modelo = busca.best_estimator_
    tabela_cv = pd.DataFrame({'K':KS,'Acurácia média':res['mean_test_score'], 'Desvio padrão':res['std_test_score'], 'Acurácia treino':res['mean_train_score']})
    print(tabela_cv.to_string(index=False)); print('Melhor K:', melhor)
    fig, ax = plt.subplots(figsize=(8,5)); ax.errorbar(KS,res['mean_test_score'],yerr=res['std_test_score'],marker='o',capsize=4,label='Validação (± 1 DP)'); ax.plot(KS,res['mean_train_score'],marker='s',label='Treino'); ax.set(xlabel='K',ylabel='Acurácia',title='Validação cruzada de 5 folds',xticks=KS); ax.legend(); ax.grid(alpha=.2); salvar(fig,'acuracia_por_k.png')
    pred = modelo.predict(Xte); acc = accuracy_score(yte,pred)
    cm = confusion_matrix(yte,pred,labels=classes)
    rel = classification_report(yte,pred,labels=classes,output_dict=True,zero_division=0)
    metricas = pd.DataFrame(rel).T.loc[classes+['macro avg','weighted avg'], ['precision','recall','f1-score','support']].rename_axis('Classe').reset_index()
    metricas['support'] = metricas['support'].astype(int)
    # Acurácia por classe no esquema um-contra-todos; não confundir com recall.
    acc_ovr = 1 - (cm.sum(axis=1) + cm.sum(axis=0) - 2*cm.diagonal()) / cm.sum()
    metricas['accuracy (OvR)'] = [f'{v:.6f}' for v in acc_ovr] + ['—', '—']
    print('Acurácia teste:',acc); print(metricas.to_string(index=False)); print(cm)
    fig, ax = plt.subplots(figsize=(9,8)); ConfusionMatrixDisplay(cm,display_labels=classes).plot(ax=ax, cmap='Blues',xticks_rotation=35,colorbar=False); ax.set(xlabel='Classe prevista',ylabel='Classe real',title=f'Matriz de confusão — K={melhor}'); salvar(fig,'matriz_confusao.png')
    pares = sorted([(int(cm[i,j]+cm[j,i]),i,j) for i in range(len(classes)) for j in range(i+1,len(classes))],reverse=True)
    total,i,j = pares[0]; a,b = classes[i],classes[j]
    # Características de treino na escala usada pelo modelo; comparação descritiva, não causal.
    pre = modelo[:-1]; ztr = pd.DataFrame(pre.transform(Xtr),columns=X.columns,index=Xtr.index)
    medias = ztr.groupby(ytr).mean(); dif = (medias.loc[a]-medias.loc[b]).abs().sort_values()
    perfil = pd.DataFrame({'Atributo':dif.index,'Média Z '+a:medias.loc[a,dif.index].values,'Média Z '+b:medias.loc[b,dif.index].values,'Diferença absoluta':dif.values})
    mais_proximos = ', '.join(map(str,dif.index[:5])); mais_distantes = ', '.join(map(str,dif.index[-3:][::-1]))
    empatados = [(classes[ii],classes[jj]) for n,ii,jj in pares if n==total]
    texto_pares = '; '.join(f'{aa}–{bb}' for aa,bb in empatados)
    analise = (f'Os pares com maior confusão bidirecional foram {texto_pares}, com {total} erros por par. Para {a}–{b}, {cm[i,j]} amostras de {a} foram previstas como {b} e {cm[j,i]} no sentido inverso. '
               f'No treino, os atributos com médias padronizadas mais próximas para esse par foram {mais_proximos}; os mais distantes foram {mais_distantes}. A proximidade morfológica nesses atributos pode contribuir para a confusão, pois o K-NN utiliza distâncias. Médias semelhantes não comprovam sobreposição das distribuições nem causalidade.') if total else 'Não houve confusões no teste; não existe um par de classes com erro a analisar. A tabela de perfis abaixo é apenas ilustrativa.'
    cv1=float(res['mean_test_score'][0]); cv25=float(res['mean_test_score'][-1]); cvbest=float(busca.best_score_)
    gap1=float(res['mean_train_score'][0]-cv1); gap25=float(res['mean_train_score'][-1]-cv25)
    linhas = [f'# Problema 3 — Classificação de variedades de feijão por K-NN\n\n**Disciplina:** Sistemas Inteligentes — UFERSA (2026.2)',
    f'## 1. Preparação dos dados\n\nAmostras válidas: {len(y)}. Atributos: {X.shape[1]}. Rótulos ausentes descartados: {descartados}. Valores ausentes nas entradas: {int(X.isna().sum().sum())}. A imputação por mediana, quando necessária, e o Z-score são ajustados apenas no treino de cada fold. A normalização é essencial porque o K-NN usa distância euclidiana e atributos em escalas maiores dominariam a distância. Os atributos de tamanho e os fatores de forma têm amplitudes distintas, como mostra a tabela.\n\n'+tabela(faixas)+'\n\n'+tabela(distrib)+'\n\n![Distribuição](distribuicao_classes.png)',
    f'## 2. Divisão treino/teste\n\nTreino: {len(ytr)}; teste: {len(yte)}. Divisão 80/20 estratificada (random_state=42), preservando aproximadamente a proporção de cada classe. O teste não participa da seleção de K.',
    f'## 3. Treinamento e escolha de K\n\nValidação cruzada estratificada de 5 folds, com embaralhamento e semente 42. Distância euclidiana e votos uniformes. Critério: maior acurácia média de validação (em empate, primeiro K na lista).\n\n'+tabela(tabela_cv)+f'\n\nMelhor K: **{melhor}**, com acurácia média {cvbest:.4%}. Para K=1, validação {cv1:.4%} e diferença treino–validação {gap1:.4%}; para K=25, validação {cv25:.4%} e diferença {gap25:.4%}. K pequeno pode memorizar ruídos (overfitting); K grande suaviza a fronteira e pode gerar underfitting, especialmente se as acurácias de treino e validação caírem. Esses efeitos são tendências, não garantias para os valores testados.\n\n![Acurácia por K](acuracia_por_k.png)',
    f'## 4. Avaliação no teste\n\nAcurácia global: **{acc:.4%}**. Precisão, recall e F1-score são calculados por classe; support é o número de amostras reais. A acurácia por classe usa o esquema um-contra-todos (VP + VN dividido pelo total), que pode ser alta para classes raras.\n\n'+tabela(metricas)+'\n\nMatriz de confusão (linhas reais, colunas previstas):\n\n'+tabela(pd.DataFrame(cm,index=classes,columns=classes).rename_axis('Real / Prevista').reset_index())+'\n\n![Matriz de confusão](matriz_confusao.png)\n\n'+analise+'\n\nComparação das médias padronizadas de treino do par analisado:\n\n'+tabela(perfil),
    '## Referência\n\nKoklu, M.; Ozkan, I. A. (2020). Dry Bean. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/602/dry+bean+dataset']
    (out/'relatorio.md').write_text('\n\n'.join(linhas)+'\n',encoding='utf-8')
    return {'melhor_k':melhor,'acuracia':acc,'matriz':cm,'relatorio':out/'relatorio.md'}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--arquivo',help='CSV ou XLSX local opcional'); parser.add_argument('--saida',default='resultados_problema_3'); args=parser.parse_args()
    executar(*carregar(args.arquivo), destino=args.saida)

if __name__=='__main__': main()
