# Problema 3 — Classificação de variedades de feijão por K-NN

**Disciplina:** Sistemas Inteligentes — UFERSA (2026.2)

## 1. Preparação dos dados

Amostras válidas: 13611. Atributos: 16. Rótulos ausentes descartados: 0. Valores ausentes nas entradas: 0. A imputação por mediana, quando necessária, e o Z-score são ajustados apenas no treino de cada fold. A normalização é essencial porque o K-NN usa distância euclidiana e atributos em escalas maiores dominariam a distância. Os atributos de tamanho e os fatores de forma têm amplitudes distintas, como mostra a tabela.

| Atributo | min | max | Amplitude |
| --- | --- | --- | --- |
| Area | 20420 | 254616 | 234196 |
| Perimeter | 524.736 | 1985.37 | 1460.63 |
| MajorAxisLength | 183.601 | 738.86 | 555.259 |
| MinorAxisLength | 122.513 | 460.198 | 337.686 |
| AspectRatio | 1.02487 | 2.43031 | 1.40544 |
| Eccentricity | 0.218951 | 0.911423 | 0.692472 |
| ConvexArea | 20684 | 263261 | 242577 |
| EquivDiameter | 161.244 | 569.374 | 408.131 |
| Extent | 0.555315 | 0.866195 | 0.31088 |
| Solidity | 0.919246 | 0.994677 | 0.0754313 |
| Roundness | 0.489618 | 0.990685 | 0.501067 |
| Compactness | 0.640577 | 0.987303 | 0.346726 |
| ShapeFactor1 | 0.00277801 | 0.0104512 | 0.00767316 |
| ShapeFactor2 | 0.000564169 | 0.00366497 | 0.0031008 |
| ShapeFactor3 | 0.410339 | 0.974767 | 0.564429 |
| ShapeFactor4 | 0.947687 | 0.999733 | 0.0520451 |

| Classe | Total | Percentual (%) | Treino | Teste |
| --- | --- | --- | --- | --- |
| BARBUNYA | 1322 | 9.71273 | 1057 | 265 |
| BOMBAY | 522 | 3.83513 | 418 | 104 |
| CALI | 1630 | 11.9756 | 1304 | 326 |
| DERMASON | 3546 | 26.0525 | 2837 | 709 |
| HOROZ | 1928 | 14.165 | 1542 | 386 |
| SEKER | 2027 | 14.8924 | 1621 | 406 |
| SIRA | 2636 | 19.3667 | 2109 | 527 |

![Distribuição](distribuicao_classes.png)

## 2. Divisão treino/teste

Treino: 10888; teste: 2723. Divisão 80/20 estratificada (random_state=42), preservando aproximadamente a proporção de cada classe. O teste não participa da seleção de K.

## 3. Treinamento e escolha de K

Validação cruzada estratificada de 5 folds, com embaralhamento e semente 42. Distância euclidiana e votos uniformes. Critério: maior acurácia média de validação (em empate, primeiro K na lista).

| K | Acurácia média | Desvio padrão | Acurácia treino |
| --- | --- | --- | --- |
| 1 | 0.904757 | 0.0011584 | 1 |
| 3 | 0.919269 | 0.00321569 | 0.949738 |
| 5 | 0.923218 | 0.00469143 | 0.942138 |
| 9 | 0.925606 | 0.00422393 | 0.935571 |
| 15 | 0.924228 | 0.00480909 | 0.932931 |
| 25 | 0.923494 | 0.00519581 | 0.929785 |

Melhor K: **9**, com acurácia média 92.5606%. Para K=1, validação 90.4757% e diferença treino–validação 9.5243%; para K=25, validação 92.3494% e diferença 0.6291%. K pequeno pode memorizar ruídos (overfitting); K grande suaviza a fronteira e pode gerar underfitting, especialmente se as acurácias de treino e validação caírem. Esses efeitos são tendências, não garantias para os valores testados.

![Acurácia por K](acuracia_por_k.png)

## 4. Avaliação no teste

Acurácia global: **91.6269%**. Precisão, recall e F1-score são calculados por classe; support é o número de amostras reais. A acurácia por classe usa o esquema um-contra-todos (VP + VN dividido pelo total), que pode ser alta para classes raras.

| Classe | precision | recall | f1-score | support | accuracy (OvR) |
| --- | --- | --- | --- | --- | --- |
| BARBUNYA | 0.954357 | 0.867925 | 0.909091 | 265 | 0.983107 |
| BOMBAY | 1 | 1 | 1 | 104 | 1.000000 |
| CALI | 0.911504 | 0.947853 | 0.929323 | 326 | 0.982740 |
| DERMASON | 0.912181 | 0.908322 | 0.910247 | 709 | 0.953360 |
| HOROZ | 0.958115 | 0.948187 | 0.953125 | 386 | 0.986779 |
| SEKER | 0.945813 | 0.945813 | 0.945813 | 406 | 0.983841 |
| SIRA | 0.840367 | 0.86907 | 0.854478 | 527 | 0.942710 |
| macro avg | 0.931763 | 0.926738 | 0.928868 | 2723 | — |
| weighted avg | 0.917186 | 0.916269 | 0.916434 | 2723 | — |

Matriz de confusão (linhas reais, colunas previstas):

| Real / Prevista | BARBUNYA | BOMBAY | CALI | DERMASON | HOROZ | SEKER | SIRA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BARBUNYA | 230 | 0 | 23 | 0 | 1 | 4 | 7 |
| BOMBAY | 0 | 104 | 0 | 0 | 0 | 0 | 0 |
| CALI | 7 | 0 | 309 | 0 | 5 | 2 | 3 |
| DERMASON | 0 | 0 | 0 | 644 | 0 | 11 | 54 |
| HOROZ | 0 | 0 | 7 | 4 | 366 | 0 | 9 |
| SEKER | 2 | 0 | 0 | 6 | 0 | 384 | 14 |
| SIRA | 2 | 0 | 0 | 52 | 10 | 5 | 458 |

![Matriz de confusão](matriz_confusao.png)

Os pares com maior confusão bidirecional foram DERMASON–SIRA, com 106 erros por par. Para DERMASON–SIRA, 54 amostras de DERMASON foram previstas como SIRA e 52 no sentido inverso. No treino, os atributos com médias padronizadas mais próximas para esse par foram Solidity, Extent, AspectRatio, Eccentricity, ShapeFactor4; os mais distantes foram ShapeFactor1, ShapeFactor2, EquivDiameter. A proximidade morfológica nesses atributos pode contribuir para a confusão, pois o K-NN utiliza distâncias. Médias semelhantes não comprovam sobreposição das distribuições nem causalidade.

Comparação das médias padronizadas de treino do par analisado:

| Atributo | Média Z DERMASON | Média Z SIRA | Diferença absoluta |
| --- | --- | --- | --- |
| Solidity | 0.226664 | 0.184667 | 0.041997 |
| Extent | 0.0744413 | -0.0091073 | 0.0835486 |
| AspectRatio | -0.377464 | -0.0552988 | 0.322165 |
| Eccentricity | -0.157513 | 0.176278 | 0.333791 |
| ShapeFactor4 | 0.419473 | 0.0788156 | 0.340658 |
| Compactness | 0.313689 | -0.0386783 | 0.352367 |
| ShapeFactor3 | 0.285287 | -0.0709351 | 0.356222 |
| Roundness | 0.582335 | 0.19317 | 0.389165 |
| ConvexArea | -0.715341 | -0.283645 | 0.431696 |
| Area | -0.71466 | -0.281941 | 0.432718 |
| MinorAxisLength | -0.814365 | -0.251863 | 0.562502 |
| Perimeter | -0.887813 | -0.272808 | 0.615005 |
| MajorAxisLength | -0.86022 | -0.240801 | 0.619419 |
| EquivDiameter | -0.86922 | -0.246479 | 0.622741 |
| ShapeFactor2 | 0.748604 | -0.0560879 | 0.804691 |
| ShapeFactor1 | 1.05751 | 0.13397 | 0.923539 |

## Referência

Koklu, M.; Ozkan, I. A. (2020). Dry Bean. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
