# Partie 2 : *Semantic Density* pour les modèles de raisonnement (LRM)

> **À lire d'abord.** Les trois méthodes proposées sont implémentées et testées dans [`codes/`](../codes/), avec leur justification. Sans GPU, nous n'avons lancé qu'un **pilote CPU** (DeepSeek-R1-Distill-Qwen-1.5B, 8 questions GSM8K × 8 réponses, environ 5 h). Ce pilote vérifie la chaîne de bout en bout mais **ne donne aucune métrique** (section 5). Les résultats demandent le run GPU décrit en [section 6](#6-lancer-le-run-complet-gpu).

## 1. Le problème : pourquoi SD ne s'applique pas telle quelle à un LRM

Une sortie de LRM (DeepSeek-R1 et ses distillations) est un couple *(r, a)* : une trace de raisonnement `<think> … </think>` de plusieurs centaines à milliers de tokens, puis une réponse finale *a* de quelques tokens. C'est la confiance dans *a* qui nous intéresse. Appliquer le papier tel quel pose trois problèmes.

1. **NLI tronquée.** SD compare les sorties deux à deux avec DeBERTa-MNLI, qui lit au plus 512 tokens. Avec l'entrée `question + sortie`, le modèle ne voit que le début du raisonnement, donc jamais la réponse finale. Deux traces qui arrivent à des réponses différentes paraissent « équivalentes » si elles commencent de la même façon.
2. **Poids écrasés.** Le poids de SD est $p(y|x)^{1/L}$, une moyenne géométrique des probabilités de tokens. Avec L ≈ 10³, presque tous ces tokens appartiennent à la trace. Le poids mesure alors la fluidité du raisonnement, pas la probabilité de la réponse, et il ne varie presque pas d'une réponse à l'autre. Le pilote le confirme : entre la réponse au poids le plus faible et celle au poids le plus fort, le rapport vaut 0.84 en moyenne (section 5).
3. **Coût.** Le *diverse beam search* à 10 faisceaux du papier est impossible avec des traces de milliers de tokens. On passe donc à l'échantillonnage (T = 0.6, top-p = 0.95, la recommandation de DeepSeek). Chaque échantillon coûte cher, et le nombre de références M devient le principal poste de coût.

## 2. Méthodes proposées

### (A) SD au niveau de la réponse finale (`sd_answer`, [`answer_density.py`](../codes/answer_density.py))

On traite la trace comme une **variable latente** : $p(a\|x) = \sum_r p(a\|r,x) p(r\|x)$. On garde l'estimateur du papier (éq. 6, noyau d'Epanechnikov de l'éq. 8, distance NLI de l'éq. 9), mais on change ce à quoi il s'applique.

- **Espace sémantique = réponses finales.** La NLI porte sur `question + $a_i$` contre `question + $a_j$`. Les textes sont courts, donc il n'y a plus de troncature.
- **Références = les N échantillons, doublons compris.** Les couples $(r_i, a_i)$ sont des tirages i.i.d. de $p(r, a\|x)$. Une estimation de densité par noyau sur ces tirages intègre la trace par Monte-Carlo, sans poids d'importance. Le papier supprime les doublons parce que le *diverse beam* n'est pas un échantillonneur, et ses poids sont là pour restituer la vraisemblance. Avec un vrai échantillonnage, il faut au contraire **garder** les doublons pour que l'estimateur soit consistant.
- **Poids = confiance dans la réponse sachant sa trace :** $w_i = p(a_i \| r_i, x)^{1/L_{a_i}}$, avec la mise à l'échelle par température du papier. Un tirage dont la réponse était hésitante, même après sa propre trace, compte moins.

  $$SD_A(a\* \| x) = \sum_i w_i K(a\*, a_i) / \sum_i w_i, \,  i = 1..N$$

- **Cas particulier.** Avec $w_i = 1$ (`sd_uniform`), SD_A est l'estimateur Monte-Carlo de $E_{a\sim p(a\|x)} K(a\*, a)$. C'est un **vote majoritaire « doux »** : il reconnaît que « 5 », « five » et « 5 dollars » sont la même réponse, et qu'une réponse proche vaut mieux qu'une réponse contradictoire.

### (B) Noyau sur un espace d'embeddings explicite (`sd_embedding`, [`embedding_density.py`](../codes/embedding_density.py))

Le papier ne construit jamais son espace sémantique : il en estime seulement les distances par NLI. Dans cet espace, toutes les réponses ont une norme de ½, et les réponses équivalentes, sans rapport ou contradictoires sont à des distances carrées de 0, ½ et 1. Des embeddings unitaires e_i (all-mpnet-base-v2) remis à la norme ½ donnent **exactement la même géométrie** :

$$‖e\*/2 − e_i/2‖^2 = (1 − \cos(e\*, e_i)) / 2 \in [0, 1], \,  K = max(0, 1 − d^2/h^2)$$

La largeur de bande h est nécessaire parce que les embeddings de réponses courtes à une même question sont rarement éloignés. Cette variante coûte U embeddings au lieu de $U^2$ appels NLI. Sa limite connue est que les embeddings mesurent la proximité thématique, pas la contradiction : « 12 pommes » et « 13 pommes » sont proches. Elle sert donc de baseline peu coûteuse et d'ablation de l'espace sémantique.

### (C) Nombre de références adaptatif ([`adaptive_sampling.py`](../codes/adaptive_sampling.py))

SD est une moyenne pondérée de valeurs dans [0, 1]. Une fois que les références sont d'accord, en ajouter ne la change presque plus. On tire donc les références une par une, et on s'arrête dès que la SD de la cible est stable :

on s'arrête au premier m ≥ m_min tel que $|SD_k − SD_{k−1}| < \text{tol}$ pour les `patience` derniers k.

Les questions faciles, où tous les tirages donnent la même réponse, s'arrêtent après 2 ou 3 tirages. Le budget va aux questions où les réponses divergent. L'étude est simulée sur les réponses en cache, dans l'ordre de tirage, avec comme cible la réponse du premier échantillon, celle qu'un utilisateur recevrait. Elle produit une courbe AUROC / nombre moyen d'échantillons, à comparer au N fixe.

## 3. Méthodes comparées

| Colonne | Espace / références | Poids |
|---|---|---|
| `sd_output` | **le papier tel quel** : NLI sur question + sortie entière (tronquée à 512 tokens) | $p(y\|x)^{1/L}$ sur toute la sortie |
| `sd_answer` **(A)** | NLI sur question + réponse finale, N échantillons avec doublons | $p(a\|r,x)^{1/L_a}$ |
| `sd_answer_fullw` | comme (A) | poids du papier (sortie entière) : ablation des poids |
| `sd_uniform` | comme (A) | 1 : ablation des poids (Monte-Carlo pur) |
| `sd_embedding` **(B)** | embeddings, $d^2 = (1 − \cos)/2$, largeur h | comme (A) |
| `vote` | part des échantillons donnant la réponse (*self-consistency*) | |
| `se` | entropie sémantique discrète sur les clusters NLI (Farquhar et al., 2024) | |
| `deg`, `nl_answer`, `nl`, `ne`, `pe` | comme en partie 1, sur les réponses ou les sorties | |

Les études produites par [`run_extension.py`](../codes/run_extension.py) :
- tableau principal, en deux variantes : toutes les réponses uniques, ou seulement la première réponse ;
- AUROC selon le nombre d'échantillons M ;
- budget adaptatif (C) ;
- largeur de bande h de (B) ;
- température des poids ;
- statistiques de génération : longueur des traces, taux de troncature, « wait » par trace, réponses distinctes ;
- dispersion des poids, poids du papier contre poids de (A).

## 4. Implémentation

| Fichier | Rôle |
|---|---|
| [`reasoning.py`](../codes/reasoning.py) | Découpe à `</think>`, extraction du dernier `\boxed{}` (accolades équilibrées) avec repli sur le dernier nombre ou la première ligne, normalisation des réponses, correction GSM8K. |
| [`lrm_data.py`](../codes/lrm_data.py) | GSM8K (test) et TriviaQA, prompt de chat *zero-shot* « … put your final answer within \boxed{} ». |
| [`lrm_model.py`](../codes/lrm_model.py) | Échantillonnage avec enregistrement des log-probabilités de chaque token **pendant** la génération (un `LogitsProcessor` lit les logits bruts avant température et top-p), à plusieurs températures. Pas de second passage sur des sorties de milliers de tokens. Les valeurs sont identiques à un re-scoring (vérifié). |
| [`answer_density.py`](../codes/answer_density.py), [`embedding_density.py`](../codes/embedding_density.py), [`adaptive_sampling.py`](../codes/adaptive_sampling.py) | Méthodes (A), (B) et (C), avec leur justification en docstring. |
| [`lrm_pipeline.py`](../codes/lrm_pipeline.py) | Générations, NLI (réponses et sorties), embeddings, scores, évaluation. Tout est en cache et reprenable. |
| [`lrm_studies.py`](../codes/lrm_studies.py), [`run_extension.py`](../codes/run_extension.py) | Études et script principal (tables dans `results/tables/`, figures dans `results/figs/`). |
| [`03_extension_lrm.ipynb`](03_extension_lrm.ipynb) | Notebook qui lit le même cache. |

11 tests unitaires sont dédiés à la partie 2 dans [`codes/tests/test_lrm.py`](../codes/tests/test_lrm.py) (45 au total, tous passent). Avant le pilote, toute la chaîne (tables, figures, notebook) a aussi été vérifiée sur un cache synthétique.

## 5. Pilote CPU : ce qu'il montre

Config : [`configs/extension/r1_distill_qwen1.5b_cpu.yaml`](../configs/extension/r1_distill_qwen1.5b_cpu.yaml), avec R1-Distill-Qwen-1.5B en float32 sur CPU, 8 questions GSM8K, 8 échantillons par question et **au plus 1024 nouveaux tokens**. Cela représente environ 36 min par question, pour 3 s par pas de décodage avec un lot de 8.

### Statistiques de génération

| | Valeur |
|---|---|
| Échantillons | 64 (8 × 8) |
| **Sorties coupées avant `</think>`** | **73 %** (47 / 64) |
| Longueur moyenne d'une sortie | 981 tokens (plafond 1024) |
| Longueur des traces terminées | 500 à 810 tokens |
| « Wait » par trace | 3.0 |
| Réponse finale | 1.6 token en moyenne |
| Questions avec au moins une réponse valide | 6 / 8 |
| Réponses distinctes par question | **1** |
| Exactitude des réponses valides | **100 %** (17 / 17) |

| Question | Réponse attendue | Sorties valides | Réponses |
|---|---|---|---|
| gsm8k-697 | 27 | 0 / 8 | — |
| gsm8k-343 | 180000 | 0 / 8 | — |
| gsm8k-843 | 19 | 6 / 8 | 19 ×6 |
| gsm8k-1200 | 8 | 3 / 8 | 8 ×3 |
| gsm8k-572 | 100 | 1 / 8 | 100 |
| gsm8k-970 | 33 | 2 / 8 | 33 ×2 |
| gsm8k-1118 | 5 | 4 / 8 | 5 ×4 |
| gsm8k-139 | 70 | 1 / 8 | 70 |

### Conséquences

- **Aucune métrique n'est calculable.** Toutes les réponses évaluées sont correctes et il n'y a qu'une réponse par question. Sans exemple négatif, l'AUROC et l'AUPR ne sont pas définies. Les tables de [`results/tables/cpu_pilot_lrm/`](tables/cpu_pilot_lrm/) contiennent donc des `NaN`.
- **Le plafond de 1024 tokens était trop bas**, même pour GSM8K avec un modèle 1.5B. Les sorties terminées font déjà 700 à 1000 tokens, et la plupart des autres raisonnent encore au moment de la coupe. Le choix de 1024 venait du coût CPU. La config GPU utilise 4096 tokens, et il faudra mesurer son taux de troncature (colonne `truncated` de `lrm_generation_stats.csv`).
- **Biais de sélection.** Exclure les sorties coupées revient à garder seulement les raisonnements courts, qui sont aussi les plus faciles et les plus justes. C'est pourquoi l'exactitude est de 100 %. Ce biais est spécifique aux LRM, et il s'ajoute aux trois problèmes de la section 1.
- **Le problème 2 est confirmé.** Sur les sorties entières, les poids du papier varient très peu : écart-type relatif 0.063, et 0.84 de rapport entre les poids extrêmes. Ils ne distinguent presque pas les échantillons.
- **Ce qui est validé :** la chaîne complète sur un vrai LRM (génération avec log-probabilités, découpe `</think>`, extraction `\boxed{}`, NLI sur réponses et sorties, embeddings, études, figures) a tourné sans erreur, et les réponses extraites sont justes.

### Une piste qui découle du pilote : compter la troncature comme de l'incertitude

Une sortie coupée n'a pas de réponse, mais elle dit quelque chose : le modèle n'a pas convergé. Le pipeline actuel l'écarte, comme le fait le protocole standard. Une variante naturelle de (A) garde ces tirages au **dénominateur**, comme une masse « sans réponse » à distance 1 de toute réponse :

$$SD_A⁺(a\*) = \sum_{i \, valide} w_i K(a\*, a_i) / \sum_{i \, tous} w_i$$

Une réponse soutenue par 1 tirage valide sur 8 aurait alors une confiance faible, au lieu de 1 aujourd'hui (par exemple gsm8k-572 et gsm8k-139). C'est quelques lignes dans `answer_semantic_density`. Elle n'est pas implémentée, mais c'est l'extension la plus directement motivée par ce qu'on observe.

## 6. Lancer le run complet (GPU)

Il faut environ 15 Go de GPU en bfloat16 pour DeepSeek-R1-Distill-Qwen-7B :

```bash
python codes/run_extension.py --config configs/extension/r1_distill_qwen7b.yaml
# test rapide sur 20 questions (le cache est ensuite étendu par le run complet)
python codes/run_extension.py --config configs/extension/r1_distill_qwen7b.yaml --set n_questions=20
```

La config porte sur 200 questions GSM8K et 200 TriviaQA, avec N = 10 échantillons, au plus 4096 tokens, T = 0.6 et top-p = 0.95. Les études utilisent les largeurs $h \in \{0.25, 0.35, 0.5, 0.7, 1.0\}$ et les tolérances adaptatives \text{tol} \in \{0.2, 0.1, 0.05, 0.02, 0.01\}$. Le temps se compte en heures sur un GPU de 24 Go. Pour aller plus vite : `--no-output-nli` saute la NLI sur les sorties entières (la baseline `sd_output`), qui est l'étape la plus chère après la génération.

Prochaines étapes :
1. **Lancer le run GPU**, d'abord avec `n_questions=20` pour mesurer la vitesse et le taux de troncature (si celui-ci dépasse 10 %, passer à 8192 tokens).
2. **Comparer (A) avec `sd_output` (le papier tel quel) et avec `vote`.** C'est la question centrale : SD apporte-t-elle quelque chose par rapport au vote majoritaire sur un LRM ?
3. **Comparer les poids :** `sd_answer`, `sd_answer_fullw` et `sd_uniform`, pour savoir si $p(a\|r,x)$ est informatif.
4. **Tracer la courbe budget / AUROC de (C)**, à comparer à M fixe.
5. Si la troncature reste significative, **implémenter et évaluer SD_A⁺**.
