# Partie 1 : réimplémentation de *Semantic Density* (Qiu & Miikkulainen, NeurIPS 2024)

> **À lire d'abord.** Le protocole du papier est entièrement implémenté dans [`codes/`](../codes/). La machine n'a pas de GPU, donc les résultats ci-dessous viennent d'un **proxy CPU** : Qwen2.5-0.5B-Instruct au lieu de Llama-3-8B / Mistral-7B, et 30 questions par jeu de données au lieu de 990 à 1800. Ils valident la chaîne de calcul et donnent des tendances, mais **ne sont pas comparables** aux chiffres du papier. Les commandes pour les vrais runs GPU sont dans la [section 6](#6-lancer-les-runs-complets-gpu).

## 1. Ce qui a été implémenté

| Étape (Algorithme 1 du papier) | Fichier | Contenu |
|---|---|---|
| Données | [`data.py`](../codes/data.py) | TriviaQA (rc.nocontext, 1705 questions de validation tirées avec seed 10), SciQ et NQ-open (fichiers de test de LitCab), prompt 10-shot de Kuhn et al. |
| 1. Réponses de référence | [`model.py`](../codes/model.py) | *Diverse beam search* : 10 groupes de 1 faisceau, pénalité de diversité 1.0, 32 nouveaux tokens. Coupe aux chaînes d'arrêt du code original, puis dédoublonnage. |
| Probabilités des tokens | [`model.py`](../codes/model.py) | Log-vraisemblances recalculées sur les réponses coupées, à plusieurs températures (0.1 pour les poids de SD, 1 pour les baselines). |
| 2. Relations sémantiques | [`nli.py`](../codes/nli.py) | `microsoft/deberta-large-mnli`, question en préfixe, toutes les paires ordonnées (auto-paires incluses), moyenne des deux directions. |
| 3. Densité sémantique | [`semantic_density.py`](../codes/semantic_density.py) | Distance attendue $E‖v*−v_i‖^2 = p_c  + \frac{1}{2} p_n$ (éq. 9), noyau d'Epanechnikov $K = 1 − d^2$ (éq. 8), somme pondérée sur les réponses uniques, cible incluse (éq. 6), poids $p(y_i\|²x)^{1/L}$ à $T = 0.1$ |
| Baselines | [`baselines.py`](../codes/baselines.py) | SE (règle *no-contradiction* du code de Kuhn et al.), PE, NE, NL, Degree, P(True). |
| Correction et métriques | [`correctness.py`](../codes/correctness.py), [`metrics.py`](../codes/metrics.py) | Réponse correcte si ROUGE-L > 0.3. AUROC, AUPR moyennée sur les deux classes positives, IC par bootstrap sur les questions, t-tests appariés. |
| Orchestration et cache | [`pipeline.py`](../codes/pipeline.py), [`config.py`](../codes/config.py) | Cache reprenable (générations, P(True), NLI, scores) et configs YAML. |
| Études de sensibilité | [`sensitivity.py`](../codes/sensitivity.py), [`run_sensitivity.py`](../codes/run_sensitivity.py) | Nombre de références, rang de la cible, seuil ROUGE, température des poids, modèle NLI, méthode d'échantillonnage. |
| Sorties | [`tables.py`](../codes/tables.py), [`plotting.py`](../codes/plotting.py), [`paper_results.py`](../codes/paper_results.py) | Tables CSV/LaTeX, figures, comparaison avec les Tables 1 et A2 du papier. |

Il y a 45 tests unitaires dans [`codes/tests/`](../codes/tests/) (`python -m pytest codes/tests`), et ils passent tous. Les notebooks [`01_reimplementation.ipynb`](01_reimplementation.ipynb) et [`02_sensitivity.ipynb`](02_sensitivity.ipynb) appellent les mêmes fonctions et lisent le même cache.

### Écarts volontaires avec le papier

Ils sont détaillés dans [`codes/README.md`](../codes/README.md#deliberate-differences). En résumé :

- **Modèles.** Les configs par défaut utilisent les modèles *instruct* du projet. Les modèles *base* du papier sont disponibles via `llama3_8b_base.yaml` et `mistral_7b_base.yaml`.
- **Idées de P(True).** Ce sont les réponses du *diverse beam*. Le papier dit utiliser les mêmes réponses pour toutes les méthodes, alors que le code original ré-échantillonne 10 réponses.
- **Coupe à « 000 ».** Le code original tronque les nombres sur SciQ et NQ (« 10,000 km » devient « 10, »). Cette coupe n'est pas reproduite.
- **Entrée NLI.** On garde le texte `premise [SEP] hypothesis` du code original. Avec transformers $\ge 5$, l'encodage en paires de DeBERTa-v1 insère `[SEP] [SEP]`, ce qui change environ 4 % des labels.
- **« Group index » de la Figure 2.** `generate()` trie ses sorties par score de faisceau, donc l'indice est en réalité le *rang* de la sortie, et non le groupe.

## 2. Configuration du proxy CPU

| | Papier | Proxy CPU (ce document) |
|---|---|---|
| LLM | Llama-3-8B, Mistral-7B (base) | Qwen2.5-0.5B-Instruct, float32, CPU |
| Questions | TriviaQA 1705, SciQ 990, NQ 1800 | 30 par jeu de données |
| Réponses cibles évaluées | toutes les réponses uniques | 241 (TriviaQA), 249 (SciQ), 281 (NQ) |
| Taux de réponses correctes (ROUGE-L > 0.3) | — | **10 %, 20 %, 7 %** |
| Bootstrap | 1000 | 200 |
| Le reste du protocole | — | identique (`configs/reimplementation/cpu_qwen05b.yaml`) |

Le point clé est le taux de réponses correctes. Le modèle 0.5B se trompe beaucoup, si bien qu'il n'y a que 19 à 51 cibles correctes par jeu de données. Les intervalles de confiance font donc ±0.1 à ±0.2 d'AUROC, et la plupart des écarts entre méthodes ne sont pas significatifs.

Coût mesuré sur le CPU (4 cœurs) : environ 70 s par question pour la génération, 40 à 120 s pour P(True) et 20 s pour la NLI avec deberta-large. Un run complet du papier prendrait plus d'une semaine sur cette machine.

## 3. Résultats principaux (Table 1 du papier)

### AUROC (IC à 95 % par bootstrap)

| Méthode | TriviaQA | SciQ | NQ-open | Moyenne |
|---|---|---|---|---|
| **SD** | 0.757 [0.63, 0.86] | **0.643** [0.49, 0.81] | 0.708 [0.50, 0.86] | 0.703 |
| SE | 0.785 [0.64, 0.87] | 0.500 [0.39, 0.62] | 0.686 [0.43, 0.87] | 0.657 |
| P(True) | 0.683 [0.52, 0.80] | 0.554 [0.48, 0.64] | 0.630 [0.49, 0.72] | 0.622 |
| Deg | **0.819** [0.72, 0.89] | 0.640 [0.51, 0.76] | **0.792** [0.60, 0.91] | **0.750** |
| NL | 0.626 [0.49, 0.77] | 0.617 [0.52, 0.72] | 0.565 [0.37, 0.72] | 0.603 |
| NE | 0.715 [0.54, 0.83] | 0.521 [0.37, 0.65] | 0.733 [0.49, 0.91] | 0.656 |
| PE | 0.732 [0.60, 0.86] | 0.565 [0.45, 0.68] | 0.460 [0.27, 0.69] | 0.586 |

### AUPR (moyenne des deux classes positives, Table A2)

| Méthode | TriviaQA | SciQ | NQ-open |
|---|---|---|---|
| **SD** | 0.627 | 0.607 | 0.582 |
| SE | **0.634** | 0.508 | 0.549 |
| P(True) | 0.571 | 0.528 | 0.528 |
| Deg | 0.631 | **0.614** | **0.603** |
| NL | 0.596 | 0.587 | 0.571 |
| NE | 0.605 | 0.547 | 0.575 |
| PE | 0.578 | 0.539 | 0.505 |

### Gain moyen d'AUROC de SD sur chaque baseline (t-test apparié sur les 3 jeux de données)

| Baseline | Gain de SD | p-value |
|---|---|---|
| P(True) | +0.080 | **0.003** |
| PE | +0.117 | 0.22 |
| NL | +0.100 | 0.12 |
| SE | +0.046 | 0.47 |
| NE | +0.046 | 0.39 |
| Deg | −0.048 | 0.21 |

![AUROC du proxy CPU](figs/cpu_proxy/main_auroc.png)

### Comparaison avec le papier (AUROC)

| | SD | SE | P(True) | Deg | NL | NE | PE |
|---|---|---|---|---|---|---|---|
| Papier, Llama-3-8B, moyenne des 3 jeux | **0.785** | 0.619 | 0.576 | 0.744 | 0.707 | 0.612 | 0.629 |
| Papier, Mistral-7B, moyenne des 3 jeux | **0.772** | 0.635 | 0.560 | 0.747 | 0.685 | 0.605 | 0.565 |
| Proxy Qwen-0.5B, moyenne des 3 jeux | 0.703 | 0.657 | 0.622 | **0.750** | 0.603 | 0.656 | 0.586 |

### Lecture

- **SD reste parmi les meilleures méthodes, sans être toujours en tête.** Ici, SD arrive 1re sur SciQ (à égalité avec Deg), 3e sur TriviaQA et 3e sur NQ. Elle bat nettement P(True), NL et PE, comme dans le papier. P(True) est le seul écart significatif, ce qui s'explique par un modèle 0.5B incapable de s'auto-évaluer.
- **La différence majeure est Degree, qui passe devant SD** (0.750 contre 0.703, écart non significatif, $p = 0.21$). Dans le papier, SD bat Deg de 2 à 7 points. Deg et SD utilisent les mêmes probabilités NLI. La différence est la pondération de SD par $p(y\|x)^{1/L}$. Avec un modèle de 0.5B dont 80 à 90 % des réponses sont fausses, la probabilité du modèle est peu informative, et la pondération ajoute du bruit au lieu de l'information. L'étude de la température des poids (section 4.4) le confirme : SD se dégrade quand les poids deviennent plus « plats » mais plus fidèles aux probabilités. Ce résultat est à revérifier sur 8B, où les vraisemblances sont mieux calibrées.
- **Les méthodes « par question » (SE, NE, PE) sont désavantagées sur SciQ.** Elles donnent le même score à toutes les réponses d'une question, alors que l'évaluation porte sur chaque réponse unique. Sur SciQ, où 20 % des réponses sont correctes mais réparties dans beaucoup de questions, SE tombe au hasard (0.500). C'est précisément l'argument du papier en faveur d'une confiance *par réponse*.
- Les AUROC sont plus basses que dans le papier sur TriviaQA et SciQ, ce qui est attendu avec un modèle 16 fois plus petit et seulement 20 à 50 positifs. Sur NQ, SD (0.708) est proche du papier (0.710 / 0.680), mais c'est une coïncidence vu l'IC [0.50, 0.86].

## 4. Études de sensibilité (SciQ, proxy CPU)

### 4.1 Nombre de réponses de référence M (Figure 1 du papier)

| M | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| SD | 0.544 | 0.582 | 0.622 | 0.628 | 0.628 | 0.632 | 0.632 | 0.634 | 0.634 | **0.643** |
| SE | 0.607 | 0.505 | 0.484 | 0.430 | 0.471 | 0.476 | 0.486 | 0.505 | 0.503 | 0.500 |
| Deg | 0.550 | 0.555 | 0.589 | 0.632 | 0.629 | 0.644 | 0.645 | 0.631 | 0.627 | 0.640 |

![Sensibilité au nombre de références](figs/cpu_proxy/sensitivity_references_qwen2.5-0.5b_sciq_diverse_beam.png)

**Même tendance que dans le papier.** SD augmente de façon monotone avec M : elle croît vite jusqu'à $M \approx 3$, puis lentement jusqu'à un plateau. SD est déjà la meilleure méthode dès $M = 2$. SE, au contraire, n'en profite pas.

### 4.2 Rang de la réponse cible (Figure 2 du papier)

AUROC de SD selon le rang de la sortie du *diverse beam* (1 = meilleur score de faisceau) :

| Rang | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| SD | 0.653 | 0.634 | 0.656 | 0.509 | 0.483 | 0.869 | 0.808 | 0.841 | 0.681 | 0.506 |
| Deg | 0.619 | 0.602 | 0.709 | 0.453 | 0.614 | 0.756 | 0.827 | 0.889 | 0.542 | 0.636 |
| SE | 0.688 | 0.422 | 0.577 | 0.447 | 0.381 | 0.494 | 0.490 | 0.519 | 0.396 | 0.443 |

Avec 30 questions, chaque rang ne compte que 30 cibles dont 3 à 8 correctes, donc la courbe est très bruitée (0.48 à 0.87). La seule conclusion robuste est que SD reste au-dessus de 0.5 à tous les rangs, alors que SE descend sous le hasard à 7 rangs sur 10. Le papier conclut que SD est stable selon le rang de la cible, mais ce résultat ne peut pas être vérifié ici.

### 4.3 Seuil ROUGE-L de correction

| Seuil | 0.1 | 0.3 (papier) | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|
| % de réponses correctes | 26 % | 20 % | 10 % | 7 % | 6 % |
| SD | 0.653 | 0.643 | 0.689 | 0.675 | 0.655 |
| Deg | 0.626 | 0.640 | 0.731 | 0.722 | 0.706 |
| SE | 0.501 | 0.500 | 0.433 | 0.453 | 0.422 |

**Robuste, comme dans le papier.** SD varie de moins de 0.05 entre les seuils 0.1 et 0.9. Les seuils 0.9 et 1.0 donnent les mêmes résultats, car sur des réponses courtes, un ROUGE-L supérieur à 0.9 signifie une correspondance exacte.

### 4.4 Température des poids T

| T | 0.1 (papier) | 0.25 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| SD AUROC | **0.643** | 0.641 | 0.620 | 0.585 | 0.552 |
| SD AUPR | 0.607 | **0.609** | 0.592 | 0.576 | 0.562 |

Le choix T = 0.1 du papier est confirmé : plus T est bas, mieux c'est. À $T = 0.1$, softmax($z/T$) est presque un argmax, et le poids $p(y\|x)^{1/L}$ vaut environ 1 pour les réponses « gloutonnes » et presque 0 pour les autres. C'est une pondération qui garde surtout la structure, pas la valeur exacte des probabilités. Cela concorde avec la remarque de la section 3 : sur un petit modèle, les probabilités brutes ($T = 1$) sont peu informatives.

### 4.5 Modèle NLI

| Modèle NLI | SD AUROC | SD AUPR | Deg AUROC | SE AUROC |
|---|---|---|---|---|
| deberta-large-mnli (papier) | 0.643 | 0.607 | **0.640** | 0.500 |
| deberta-base-mnli | **0.644** | 0.596 | 0.606 | 0.436 |
| roberta-large-mnli | 0.633 | **0.612** | 0.579 | **0.531** |

P(True), NL, NE et PE n'utilisent pas la NLI, donc leurs valeurs ne changent pas : 0.554, 0.617, 0.521 et 0.565.

**SD est la méthode la plus stable vis-à-vis du modèle NLI** : son AUROC varie de 0.011 seulement. Deg perd jusqu'à 0.06 et SE varie de 0.10. Sur ce point, la pondération de SD aide : avec un NLI moins bon, SD repasse devant Deg (0.644 contre 0.606 avec deberta-base, 0.633 contre 0.579 avec roberta-large).

### 4.6 Méthode d'échantillonnage (diverse beam vs échantillonnage multinomial)

Références tirées par échantillonnage (top-p = 1) au lieu du *diverse beam*, avec le même nombre $M = 10$ :

| Génération | Réponses uniques par question | SD | Deg | NL | SE | NE | PE |
|---|---|---|---|---|---|---|---|
| Diverse beam (papier) | 8.3 | 0.643 | 0.640 | 0.617 | 0.500 | 0.521 | 0.565 |
| Échantillonnage T = 0.5 | 5.5 | **0.722** | 0.716 | 0.602 | 0.432 | 0.493 | 0.647 |
| Échantillonnage T = 1.0 | 9.3 | 0.750 | 0.756 | **0.762** | 0.588 | 0.683 | 0.565 |

(AUROC. AUPR de SD : 0.607, 0.667 et 0.677.)

SD fonctionne aussi avec l'échantillonnage, et y obtient même de meilleures AUROC. **Mais ces lignes ne sont pas directement comparables**, car chaque méthode de génération produit d'autres réponses cibles, avec un autre taux de réponses correctes. Il n'y a pas de gagnant net : SD et Deg sont à égalité, et à $T = 1$, NL passe devant. Une hypothèse : à $T = 1$, les tirages contiennent beaucoup de réponses peu probables et fausses, faciles à repérer pour toutes les méthodes fondées sur la vraisemblance. L'échantillonnage est le régime de la partie 2 (LRM), et ce résultat confirme que l'estimateur de SD s'y transpose.

## 5. Bilan

1. **L'implémentation est complète et vérifiée.** Les tests couvrent les équations, les baselines, les métriques et le pipeline, et la chaîne a tourné de bout en bout sur 3 jeux de données.
2. **Plusieurs constats qualitatifs du papier sont reproduits**, même sur un modèle 16 fois plus petit :
   - SD est en moyenne meilleure que les méthodes « par question » (SE, NE, PE) et que P(True) ;
   - SD croît avec le nombre de références ;
   - SD est robuste au seuil de correction ;
   - une température de poids basse ($T = 0.1$) est la meilleure.

   Deux observations en plus : SD est la méthode la moins sensible au choix du modèle NLI, et elle fonctionne aussi avec des références échantillonnées, ce qui prépare la partie 2.
3. **Un constat n'est pas reproduit à cette échelle : SD > Degree.** Notre hypothèse est que les vraisemblances d'un modèle de 0.5B, faux à 80–90 %, sont trop peu informatives pour que la pondération de SD apporte quelque chose. SD ne passe devant Deg que lorsque le modèle NLI est moins bon (section 4.5). C'est le premier point à vérifier sur GPU.
4. **Limites.** Il n'y a que 30 questions par jeu de données et peu de réponses correctes, donc des IC larges. Le modèle est un proxy, et il n'y a pas de comparaison chiffrée possible avec le papier.

## 6. Lancer les runs complets (GPU)

Il faut un GPU d'au moins 24 Go pour un modèle 8B en float16. Les modèles Llama sont soumis à licence : `huggingface-cli login` d'abord.

```bash
# Résultats principaux, modèles du projet (instruct)
python codes/run_experiments.py --config configs/reimplementation/llama3_8b.yaml configs/reimplementation/mistral_7b.yaml

# Modèles base du papier (comparaison directe avec sa Table 1)
python codes/run_experiments.py --config configs/reimplementation/llama3_8b_base.yaml configs/reimplementation/mistral_7b_base.yaml

# Test de vitesse sur 100 questions (le cache est ensuite étendu par le run complet)
python codes/run_experiments.py --config configs/reimplementation/llama3_8b.yaml --set n_questions=100

# Études de sensibilité
python codes/run_sensitivity.py --config configs/reimplementation/llama3_8b.yaml --dataset sciq
```

Pour reproduire ce document sur CPU (environ 10 h) :

```bash
SET="n_questions=30 tables_dir=results/tables/cpu_proxy figs_dir=results/figs/cpu_proxy"
python codes/run_experiments.py --config configs/reimplementation/cpu_qwen05b.yaml --set $SET
python codes/run_sensitivity.py --config configs/reimplementation/cpu_qwen05b.yaml --dataset sciq --set $SET
```

Toutes les tables sont dans [`results/tables/cpu_proxy/`](tables/cpu_proxy/) (CSV et LaTeX), et les figures dans [`results/figs/cpu_proxy/`](figs/cpu_proxy/).
