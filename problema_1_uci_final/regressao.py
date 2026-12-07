"""Problema 1 - Sistemas Inteligentes. Regressão linear múltipla (OLS/SVD)."""
from pathlib import Path
from ucimlrepo import fetch_ucirepo
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

FEATURES = [f'X{i}' for i in range(1, 9)]
COLS = FEATURES + ['Y1', 'Y2']
NAMES = dict(zip(FEATURES, ['Compacidade relativa', 'Área superficial', 'Área de paredes', 'Área de cobertura', 'Altura total', 'Orientação', 'Área envidraçada', 'Distribuição da área envidraçada']))


def carregar():
    # Dataset oficial UCI Energy Efficiency (ID 242).
    dataset = fetch_ucirepo(id=242)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    X.columns = X.columns.astype(str).str.strip().str.upper()
    y.columns = y.columns.astype(str).str.strip().str.upper()
    if not X.index.equals(y.index):
        raise ValueError('Os índices das entradas e dos alvos não coincidem.')
    df = pd.concat([X[FEATURES], y[['Y1', 'Y2']]], axis=1)
    df = df.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna(how='all')
    if len(df) != 768:
        raise ValueError(f'Esperadas 768 amostras; encontradas {len(df)}.')
    return df


def tabela(df, index=True):
    df = df.copy()
    if index:
        df = df.reset_index()
    rows = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '| ' + ' | '.join(['---'] * len(df.columns)) + ' |']
    for row in df.itertuples(index=False, name=None):
        rows.append('| ' + ' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in row) + ' |')
    return '\n'.join(rows)


def executar(df, destino='.'):
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    ausentes = df[COLS].isna().sum()
    dados = df.dropna(subset=['Y2']).copy()
    corr = dados[FEATURES + ['Y2']].corr(method='pearson')
    alvo = corr.loc[FEATURES, 'Y2']
    matriz = corr.loc[FEATURES, FEATURES]
    fortes = [(a,b,matriz.loc[a,b]) for i,a in enumerate(FEATURES) for b in FEATURES[i+1:] if abs(matriz.loc[a,b]) >= .8]
    fortes.sort(key=lambda x: abs(x[2]), reverse=True)
    geo = dados[['X2','X3','X4']].dropna()
    desvios = geo.X2 - geo.X3 - 2*geo.X4
    erro_geo = float(desvios.abs().max())
    identidade = bool(len(geo) and np.allclose(desvios, 0, atol=1e-9, rtol=0))
    Xtr, Xte, ytr, yte = train_test_split(dados[FEATURES], dados.Y2, test_size=.2, random_state=42)
    imputador = SimpleImputer(strategy='median')
    escala = StandardScaler()
    A = escala.fit_transform(imputador.fit_transform(Xtr))
    B = escala.transform(imputador.transform(Xte))
    A = np.column_stack([np.ones(len(A)), A])
    B = np.column_stack([np.ones(len(B)), B])
    # Mínimos quadrados via SVD: mantém todas as entradas e evita instabilidade
    # numérica associada à dependência linear exata.
    beta, _, posto, singulares = np.linalg.lstsq(A, ytr.to_numpy(), rcond=1e-12)
    previsto = B @ beta
    r2 = r2_score(yte, previsto)
    rmse = np.sqrt(mean_squared_error(yte, previsto))
    mae = mean_absolute_error(yte, previsto)
    base = np.full(len(yte), ytr.mean())
    base_rmse = np.sqrt(mean_squared_error(yte, base))
    base_mae = mean_absolute_error(yte, base)
    maiores = ', '.join(alvo.abs().nlargest(2).index)
    nulas = ', '.join(alvo[alvo.abs() < .1].index) or 'nenhuma'
    relacoes = '\n'.join(f'- {a} e {b}: {r:.4f}.' for a,b,r in fortes) or '- Nenhum par atingiu |r| ≥ 0,8.'
    avaliacao = ('O modelo supera a previsão constante em RMSE e MAE, sendo um candidato para estimativas preliminares.' if rmse < base_rmse and mae < base_mae else 'O modelo não supera a referência constante nas duas métricas; sua utilidade deve ser reavaliada.')
    status = 'confirmada' if identidade else 'não confirmada'
    relatorio = f'''# Problema 1 — Regressão Linear para Previsão da Carga de Resfriamento de Edificações

**Disciplina:** Sistemas Inteligentes — UFERSA (2026.2)

## 1. Correlação com a variável dependente

O dataset UCI Energy Efficiency contém {len(df)} amostras. A correlação de Pearson foi calculada nos dados disponíveis para cada par, antes da imputação. Y1 não participa das entradas nem da matriz de correlação.

{tabela(pd.DataFrame({'Variável': FEATURES, 'Descrição': [NAMES[x] for x in FEATURES], 'Pearson com Y2': alvo.values}), False)}

As maiores correlações em módulo são de {maiores}. As variáveis com |r| < 0,1 são {nulas}. Correlação não implica causalidade; X6 e X8 são códigos categóricos, para os quais Pearson não mede toda forma de associação.

## 2. Correlação entre as variáveis independentes e multicolinearidade

{tabela(matriz.rename_axis('Variável'))}

Pares com |r| ≥ 0,8:

{relacoes}

A identidade X2 = X3 + 2 × X4 foi **{status}** em {len(geo)} linhas completas. O maior desvio absoluto foi {erro_geo:.10g} m². Quando a identidade vale, os coeficientes não são únicos: adicionar t(1, −1, −2) aos coeficientes originais de X2, X3 e X4 não muda as previsões. A padronização não elimina a dependência linear. Por isso, não se deve interpretar os coeficientes isoladamente como efeitos causais. A solução de mínimos quadrados via SVD seleciona uma solução de norma mínima na escala padronizada.

## 3. Pré-processamento e treinamento

Valores ausentes por coluna:

{tabela(ausentes.rename('Ausentes').to_frame().rename_axis('Variável'))}

- Entradas: X1 a X8; alvo: Y2. Y1 foi excluída do treinamento.
- Linhas sem Y2 são descartadas, pois o alvo não deve ser imputado.
- Treinamento: {len(Xtr)} amostras; teste: {len(Xte)} amostras (80/20, semente 42).
- Valores ausentes das entradas: imputação pela mediana ajustada somente no treino.
- Padronização Z-score: z = (x − média) / desvio padrão, com parâmetros ajustados somente no treino.
- Regressão linear múltipla por mínimos quadrados (`numpy.linalg.lstsq`), com intercepto e as oito variáveis. Posto da matriz de treino com intercepto: {posto} de {A.shape[1]}. Tolerância relativa SVD: 10⁻¹².

Modelo: Ŷ2 = β0 + β1z1 + ... + β8z8.

{tabela(pd.DataFrame({'Termo': ['Intercepto'] + FEATURES, 'Coeficiente padronizado': beta}), False)}

## 4. Avaliação no conjunto de teste

| Métrica | Regressão linear | Referência (média de Y2 no treino) |
| --- | ---: | ---: |
| R² | {r2:.4f} | {r2_score(yte,base):.4f} |
| RMSE (kWh/m²) | {rmse:.4f} | {base_rmse:.4f} |
| MAE (kWh/m²) | {mae:.4f} | {base_mae:.4f} |

R² mede a proporção de variabilidade explicada em relação à média do teste. RMSE penaliza erros maiores; MAE mede o erro absoluto médio. Neste teste, o erro absoluto médio é {mae:.4f} kWh/m².

{avaliacao} Não há tolerância de erro definida no enunciado; portanto, não se pode certificar adequação para dimensionamento definitivo de equipamentos. O conjunto contém edifícios simulados de apenas 12 formas básicas; a divisão aleatória pode colocar geometrias semelhantes nos dois conjuntos. A aplicação a novas geometrias, climas e edifícios reais precisa de validação adicional. Relações não lineares e interações também podem limitar o modelo.

## Referência

Tsanas, A.; Xifara, A. (2012). Energy Efficiency. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/242/energy+efficiency — DOI: https://doi.org/10.24432/C51307.
'''
    (destino / 'relatorio.md').write_text(relatorio, encoding='utf-8')
    print(relatorio)
    return {'r2': r2, 'rmse': rmse, 'mae': mae, 'posto': int(posto), 'identidade': identidade}

if __name__ == "__main__":
    df = carregar()
    print("Dataset carregado:", df.shape)
    executar(df)
