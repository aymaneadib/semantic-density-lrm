# Partie 2 : résultats sur un modèle de raisonnement (LRM)

> **À lire d'abord.** Les trois extensions sont implémentées dans [`codes/`](../codes/) et évaluées sur un GPU T4. SD calculée sur la réponse finale fait mieux que SD appliquée à la sortie entière sur TriviaQA et SciQ, et la troncature des sorties n'explique pas cet écart. La pondération par la vraisemblance n'apporte rien de mesurable, et face au vote majoritaire le résultat dépend du jeu de données. Avec **50 questions** par jeu, les intervalles de confiance sont larges et beaucoup d'écarts ne sont pas concluants. Le problème, les méthodes et le protocole sont décrits dans le [rapport](../report/main.pdf).

**Run :** DeepSeek-R1-Distill-Qwen-7B en 8-bit, N = 10 échantillons par question, au plus 4096 nouveaux tokens, 50 questions par jeu (TriviaQA et SciQ), réponse juste si ROUGE-L > 0.3. Les tables sont dans [`results/tables/gpu/`](tables/gpu/), les figures dans [`results/figs/gpu/`](figs/gpu/). Les tables contiennent aussi MATH niveau 5, écarté faute de réponses fausses.

| Colonne des tables | Méthode |
|---|---|
| `sd_answer` | (A) SD sur la réponse finale |
| `sd_uniform`, `sd_answer_fullw` | (A) avec des poids uniformes, avec les poids du papier |
| `sd_embedding` | (B) noyau sur des embeddings |
| `sd_output` | SD du papier telle quelle, sur la sortie entière (tronquée à 512 tokens) |
| `sd_output_end` | comme `sd_output`, la NLI lisant la fin des sorties |
| `vote`, `se`, `deg`, `nl_answer`, `nl`, `ne`, `pe` | vote majoritaire, entropie sémantique et autres méthodes de référence |

## Statistiques de génération

| | TriviaQA | SciQ |
|---|---|---|
| Sorties coupées avant `</think>` | 2.4 % | 0.4 % |
| Longueur moyenne d'une sortie (tokens) | 508 | 382 |
| Longueur moyenne d'une trace terminée | 401 | 346 |
| Réponse finale (tokens) | 8.1 | 8.1 |
| « Wait » par trace | 3.5 | 1.8 |
| Réponses distinctes par question | 6.5 | 5.0 |
| Exactitude de la première réponse | 22 % | 46 % |
| Temps de génération par question | environ 7 min | environ 3.5 min |

## AUROC (IC à 95 % par bootstrap)

| Méthode | TriviaQA, 1re réponse | SciQ, 1re réponse | TriviaQA, réponses uniques | SciQ, réponses uniques |
|---|---|---|---|---|
| `sd_answer` (A) | **0.876** [0.74, 0.98] | 0.771 [0.62, 0.89] | 0.794 [0.68, 0.90] | 0.696 [0.60, 0.78] |
| `sd_answer_fullw` | 0.869 [0.73, 0.98] | 0.768 [0.62, 0.89] | 0.794 [0.68, 0.91] | 0.694 [0.60, 0.78] |
| `sd_uniform` | 0.872 [0.74, 0.98] | 0.763 [0.61, 0.88] | 0.789 [0.67, 0.90] | 0.691 [0.60, 0.78] |
| `sd_embedding` (B) | 0.817 [0.64, 0.96] | **0.816** [0.68, 0.91] | 0.740 [0.61, 0.87] | **0.766** [0.69, 0.84] |
| `sd_output` (papier) | 0.692 [0.47, 0.88] | 0.604 [0.44, 0.76] | 0.685 [0.55, 0.81] | 0.586 [0.49, 0.67] |
| `sd_output_end` (contrôle) | 0.753 [0.59, 0.89] | 0.490 [0.33, 0.67] | 0.684 [0.57, 0.79] | 0.519 [0.42, 0.62] |
| `vote` | 0.794 [0.59, 0.96] | 0.813 [0.67, 0.92] | 0.662 [0.56, 0.78] | 0.690 [0.62, 0.78] |
| `se` | 0.843 [0.73, 0.94] | 0.593 [0.45, 0.73] | 0.735 [0.61, 0.85] | 0.550 [0.44, 0.65] |
| `deg` | 0.860 [0.71, 0.97] | 0.762 [0.61, 0.88] | **0.804** [0.68, 0.92] | 0.725 [0.64, 0.80] |
| `nl_answer` | 0.478 [0.27, 0.71] | 0.533 [0.36, 0.70] | 0.487 [0.36, 0.61] | 0.550 [0.47, 0.63] |
| `nl` | 0.688 [0.46, 0.89] | 0.681 [0.53, 0.82] | 0.622 [0.50, 0.75] | 0.662 [0.57, 0.74] |
| `ne` | 0.804 [0.65, 0.93] | 0.723 [0.57, 0.86] | 0.751 [0.62, 0.87] | 0.689 [0.58, 0.77] |
| `pe` | 0.716 [0.52, 0.89] | 0.738 [0.58, 0.87] | 0.638 [0.49, 0.80] | 0.713 [0.62, 0.79] |

« 1re réponse » évalue la réponse du premier échantillon (50 par jeu), celle qu'un utilisateur recevrait. « Réponses uniques » suit le protocole du papier (326 sur TriviaQA, 249 sur SciQ).

![AUROC, première réponse](figs/gpu/lrm_main_first_auroc.png)

## AUPR (moyenne des deux classes positives)

| Méthode | TriviaQA, 1re | SciQ, 1re | TriviaQA, uniques | SciQ, uniques |
|---|---|---|---|---|
| `sd_answer` | 0.789 | 0.782 | 0.687 | 0.662 |
| `sd_uniform` | 0.787 | 0.776 | 0.688 | 0.661 |
| `sd_embedding` | 0.763 | 0.837 | 0.653 | 0.744 |
| `sd_output` | 0.684 | 0.601 | 0.600 | 0.551 |
| `sd_output_end` | 0.695 | 0.505 | 0.588 | 0.515 |
| `vote` | 0.750 | 0.790 | 0.632 | 0.667 |
| `se` | 0.727 | 0.582 | 0.596 | 0.533 |
| `deg` | 0.781 | 0.776 | 0.697 | 0.688 |

L'AUPR conduit aux mêmes conclusions que l'AUROC.

## Écart entre `sd_answer` et les autres méthodes

AUROC de `sd_answer` moins AUROC de la méthode, sur les mêmes rééchantillonnages des questions. Un écart positif est en faveur de `sd_answer`.

| Comparé à | TriviaQA, 1re | SciQ, 1re | TriviaQA, uniques | SciQ, uniques |
|---|---|---|---|---|
| `sd_output` | +0.18 [-0.01, 0.40] | +0.17 [-0.05, 0.36] | +0.11 [-0.01, 0.24] | +0.11 [-0.00, 0.23] |
| `sd_output_end` | +0.12 [-0.03, 0.30] | **+0.28** [0.08, 0.48] | **+0.11** [0.03, 0.21] | **+0.18** [0.08, 0.27] |
| `sd_uniform` | +0.01 [-0.01, 0.03] | +0.01 [-0.02, 0.03] | +0.01 [-0.01, 0.02] | +0.01 [-0.01, 0.02] |
| `sd_embedding` | +0.06 [-0.08, 0.21] | -0.05 [-0.18, 0.08] | +0.05 [-0.06, 0.18] | -0.07 [-0.15, 0.01] |
| `vote` | +0.08 [-0.03, 0.24] | -0.04 [-0.16, 0.06] | **+0.13** [0.00, 0.23] | +0.01 [-0.09, 0.08] |
| `se` | +0.03 [-0.07, 0.13] | **+0.18** [0.05, 0.31] | +0.06 [-0.01, 0.15] | **+0.15** [0.05, 0.23] |
| `deg` | +0.02 [-0.02, 0.07] | +0.01 [-0.03, 0.05] | -0.01 [-0.06, 0.05] | **-0.03** [-0.06, -0.00] |

En gras : intervalle qui exclut 0. Ces intervalles ne sont pas corrigés pour les comparaisons multiples : avec autant de comparaisons, un écart limite peut être dû au hasard.

## Contrôle de la troncature : lire la fin des sorties

`sd_output` compare des textes dont la NLI ne lit que le début, sans la réponse finale. `sd_output_end` garde la question et la **fin** de chaque sortie, où se trouve la réponse ; les poids et les références sont les mêmes. Sur les 771 sorties trop longues de TriviaQA et SciQ, la version « fin » contient dans tous les cas la question et les derniers caractères de la sortie. La version « début » n'atteint la balise `</think>` que dans 52 cas.

| AUROC de `sd_output_end` moins `sd_output` | TriviaQA | SciQ |
|---|---|---|
| Première réponse | +0.06 [-0.09, 0.22] | -0.11 [-0.31, 0.09] |
| Réponses uniques | -0.00 [-0.10, 0.11] | -0.07 [-0.17, 0.03] |

**La troncature n'est pas la cause.** Lire la fin n'apporte aucun gain établi, et `sd_output_end` tombe au niveau du hasard sur SciQ. L'explication la plus probable est que la NLI juge surtout le texte du raisonnement qui entoure la réponse, et non la réponse elle-même. Nous ne l'avons pas testé.

## Seuil ROUGE-L de correction (réponses uniques)

| Seuil | 0.1 | 0.3 | 0.5 | 0.9 |
|---|---|---|---|---|
| **TriviaQA**, réponses comptées justes | 21 % | 10 % | 7 % | 4 % |
| `sd_answer` | 0.75 | 0.79 | 0.81 | 0.79 |
| `sd_output` | 0.61 | 0.69 | 0.73 | 0.65 |
| `sd_output_end` | 0.62 | 0.68 | 0.70 | 0.65 |
| `sd_embedding` | 0.55 | 0.74 | 0.74 | 0.82 |
| `vote` | 0.56 | 0.66 | 0.77 | 0.91 |
| `se` | 0.77 | 0.74 | 0.71 | 0.67 |
| `deg` | 0.71 | 0.80 | 0.86 | 0.84 |
| **SciQ**, réponses comptées justes | 47 % | 28 % | 19 % | 11 % |
| `sd_answer` | 0.75 | 0.70 | 0.76 | 0.71 |
| `sd_output` | 0.60 | 0.59 | 0.62 | 0.62 |
| `sd_output_end` | 0.56 | 0.52 | 0.53 | 0.47 |
| `sd_embedding` | 0.66 | 0.77 | 0.82 | 0.81 |
| `vote` | 0.56 | 0.69 | 0.80 | 0.88 |
| `se` | 0.62 | 0.55 | 0.58 | 0.55 |
| `deg` | 0.74 | 0.72 | 0.78 | 0.74 |

![Seuil de correction, SciQ](figs/gpu/lrm_threshold_sciq.png)

**Moins robuste que dans le papier.** `sd_answer` reste au-dessus de `sd_output` et de `sd_output_end` à tous les seuils, mais le classement des autres méthodes change avec le seuil, alors que SD reste en tête dans le papier. `vote` et `sd_embedding` montent nettement quand la règle devient stricte. Une explication probable : une règle stricte ne garde que les réponses courtes et exactes, qui sont aussi celles qui se répètent à l'identique. Aux seuils élevés, les réponses justes sont très peu nombreuses et les valeurs bruitées.

## Nombre d'échantillons M (Figure 1 du papier, 1re réponse)

| M | 2 | 4 | 7 | 10 |
|---|---|---|---|---|
| TriviaQA, `sd_answer` | 0.825 | 0.851 | 0.874 | 0.876 |
| TriviaQA, `vote` | 0.696 | 0.797 | 0.824 | 0.794 |
| TriviaQA, `sd_output` | 0.678 | 0.627 | 0.702 | 0.692 |
| TriviaQA, `sd_output_end` | 0.795 | 0.709 | 0.706 | 0.753 |
| SciQ, `sd_answer` | 0.594 | 0.680 | 0.775 | 0.771 |
| SciQ, `vote` | 0.656 | 0.762 | 0.824 | 0.813 |
| SciQ, `sd_output` | 0.647 | 0.662 | 0.601 | 0.604 |
| SciQ, `sd_output_end` | 0.593 | 0.509 | 0.456 | 0.490 |

**Quelques échantillons suffisent sur TriviaQA, pas sur SciQ.** Sur TriviaQA, `sd_answer` gagne au plus 0.03 au-delà de M = 4. Sur SciQ, elle progresse jusqu'à M ≈ 7, alors que le papier observe une stabilité à partir de 4 références.

![Nombre d'échantillons, SciQ](figs/gpu/lrm_samples_sciq.png)

## Budget adaptatif (C)

| tol | N fixe | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 |
|---|---|---|---|---|---|---|
| TriviaQA, échantillons en moyenne | 9.7 | 4.0 | 5.1 | 6.4 | 7.8 | 8.0 |
| TriviaQA, AUROC | 0.876 | 0.834 | 0.855 | 0.867 | 0.860 | 0.865 |
| SciQ, échantillons en moyenne | 10.0 | 3.5 | 3.9 | 4.8 | 6.0 | 6.4 |
| SciQ, AUROC | 0.771 | 0.686 | 0.696 | 0.696 | 0.712 | 0.713 |

**Un gain sur TriviaQA, un coût sur SciQ.** Sur TriviaQA, `tol = 0.05` économise un tiers des échantillons pour 0.01 d'AUROC. Sur SciQ, l'arrêt anticipé coûte 0.06 à 0.09. Ces valeurs sont sans intervalles. L'économie de temps suppose aussi de générer les échantillons l'un après l'autre : ici les 10 sont générés en un lot, dont la durée est celle de la sortie la plus longue.

## Poids, température et largeur de bande

| Dispersion des poids dans une question | TriviaQA | SciQ |
|---|---|---|
| Poids du papier : min / max | 0.60 | 0.59 |
| Poids de (A) : min / max | 0.46 | 0.29 |

- **Poids.** Les poids de (A) varient plus que ceux du papier sur TriviaQA et SciQ, mais `sd_answer`, `sd_answer_fullw` et `sd_uniform` donnent presque les mêmes AUROC. La variation n'est pas informative ici.
- **Température des poids** (0.1 à 1.0) : aucun effet, `sd_answer` varie d'au plus 0.004.
- **Largeur de bande h** de (B) : sur TriviaQA, h = 0.25 donne 0.776 contre 0.740 à partir de h = 0.5. Sur SciQ, la courbe est plate (0.764 à 0.766).

## Lecture

- **Appliquer le papier tel quel à un LRM fonctionne moins bien.** `sd_answer` dépasse `sd_output` sur les deux jeux, pour les deux cibles, de 0.11 à 0.18. Pris un par un, ces intervalles contiennent encore 0. Face à `sd_output_end`, l'écart exclut 0 dans trois cas sur quatre.
- **La troncature n'explique pas cet échec** : lire la fin des sorties ne l'améliore pas. C'est bien l'application de SD à la réponse finale (A) qui fait la différence.
- **La pondération de SD n'apporte rien de mesurable.** Un noyau NLI sur les réponses avec des poids uniformes fait aussi bien.
- **SD contre le vote majoritaire : pas de réponse nette.** `sd_answer` est devant sur TriviaQA, à égalité ou un peu derrière sur SciQ, et l'ordre s'inverse avec le seuil de correction.
- **`se` est nettement derrière sur SciQ**, mais pas sur TriviaQA. `deg`, qui partage la NLI de SD, fait à peu près jeu égal avec `sd_answer`.
- **(B) est une alternative crédible** : au seuil du papier, meilleure sur SciQ et un peu moins bonne sur TriviaQA, sans écart établi, pour un coût bien plus faible.

À titre de repère, le papier rapporte pour SD avec Mistral-7B une AUROC de 0.866 sur TriviaQA et 0.771 sur SciQ (SE : 0.690 et 0.618). Le modèle, le mode de génération et le nombre de questions diffèrent : ces chiffres ne sont pas comparables directement aux nôtres.

## Limites

- **50 questions par jeu**, un seul modèle, en 8-bit.
- **Correction par ROUGE-L.** Certaines réponses justes rédigées en phrase sont comptées fausses : « Heat is released into the atmosphere » est refusée pour « heat ». Au total, 2 % des réponses sur TriviaQA et 8 % sur SciQ contiennent la réponse attendue mais sont notées fausses (toutes ne sont pas pour autant justes).
- **La NLI ne lit qu'environ 250 tokens par texte.** Une NLI à contexte long, qui lirait les sorties entières, n'a pas été testée.
- **P(True) n'est pas évalué.**
