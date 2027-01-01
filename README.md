# semantic-density-lrm

Réimplémentation de **Semantic Density** (SD ; Qiu & Miikkulainen, 2024,
[arXiv:2405.13845](https://arxiv.org/abs/2405.13845)), une mesure de l'incertitude des LLM, et son extension aux
modèles de raisonnement (*Large Reasoning Models*, LRM).
Projet du cours *Foundations of Deep Learning* du master MVA.

La réimplémentation est indépendante : le code des auteurs n'est pas utilisé.

## Objectifs

1. **Partie 1, réimplémentation**
   - Comprendre et réimplémenter SD.
   - Reproduire une partie des expériences sur 2 LLM et 3 jeux de questions-réponses (TriviaQA, SciQ, NQ-open).
   - Comparer SD à l'entropie sémantique et aux autres méthodes (PE, NE, NL, Deg, P(True)).
   - Étudier la sensibilité au modèle NLI, au nombre de réponses générées et à la température.
2. **Partie 2, extension**
   - Appliquer SD à un LRM (DeepSeek-R1-Distill-Qwen-7B).
   - Proposer et évaluer des adaptations : (A) densité sur la réponse finale, (B) noyau sur des embeddings,
     (C) nombre d'échantillons adaptatif.

## Résultats

| Partie | Document | Conditions |
|---|---|---|
| 1 | [`results/results-Part1.md`](results/results-Part1.md) | essai sur CPU avec un petit modèle (Qwen2.5-0.5B), 30 questions par jeu |
| 2 | [`results/Results-Part2.md`](results/Results-Part2.md) | GPU T4, DeepSeek-R1-Distill-Qwen-7B en 8 bits, TriviaQA et SciQ, 50 questions par jeu |

Le rapport est dans [`report/main.pdf`](report/main.pdf).

## Installation

```bash
pip install -r requirements.txt
python -m pytest codes/tests
```

## Organisation du dépôt

```
codes/              tout le code Python (détails dans codes/README.md)
  run_experiments.py    partie 1 : résultats principaux
  run_sensitivity.py    partie 1 : études de sensibilité
  run_extension.py      partie 2 en entier
  report_part1.py       tables du rapport pour la partie 1
  make_figures.py       figures du rapport
  tests/                tests unitaires
configs/
  base.yaml             réglages communs (graine, M, modèle NLI, chemins...)
  reimplementation/     modèles de la partie 1
  extension/            modèles de la partie 2
results/
  01_reimplementation.ipynb   résultats principaux de la partie 1
  02_sensitivity.ipynb        études de sensibilité
  03_extension_lrm.ipynb      SD sur un LRM et extensions
  tables/, figs/              tableaux et figures produits par les scripts
report/             rapport LaTeX au format JMLR (main.tex, jmlr2e.sty, sections/, figures/, references.bib)
cache/              générations et matrices NLI (créé à l'exécution, non versionné)
```

## Lancer les expériences

Les modèles 7B se chargent en 8 bits sur un GPU de 16 Go (`load_in_8bit: true` dans leur config). Les modèles
Llama sont soumis à licence sur le Hugging Face Hub : il faut l'accepter puis se connecter (`huggingface-cli login`).

```bash
# Partie 1 : résultats principaux
python codes/run_experiments.py --config configs/reimplementation/qwen_7b_base.yaml \
                                         configs/reimplementation/mistral_7b.yaml

# Partie 1 : études de sensibilité
python codes/run_sensitivity.py --config configs/reimplementation/mistral_7b.yaml --dataset sciq

# Partie 2 : les conditions des résultats versionnés
python codes/run_extension.py --config configs/extension/r1_distill_qwen7b.yaml \
       --set n_questions=50 tables_dir=results/tables/gpu figs_dir=results/figs/gpu
```

Pour vérifier sur CPU que toute la chaîne de la partie 1 tourne, avec de très petits modèles (les chiffres obtenus
n'ont pas de sens) :

```bash
python codes/run_experiments.py --config configs/reimplementation/debug_tiny.yaml --datasets sciq --set n_questions=6
```

## Fonctionnement

Les calculs sont dans `codes/` ; les notebooks de `results/` appellent ces fonctions et affichent les tableaux et
les figures.

Les générations et les matrices NLI sont coûteuses : elles sont mises en cache dans `cache/`. Une exécution
interrompue reprend là où elle s'est arrêtée.

## Rapport

```bash
python codes/report_part1.py                     # tables des sections 4 et 5 (lit cache/, environ 2 min)
python codes/make_figures.py                     # figures, à partir de results/tables/
cd report && latexmk -pdf main.tex
```

## Reproductibilité

Les graines et les hyperparamètres sont dans `configs/`. Toute valeur peut être remplacée au lancement avec
`--set clé=valeur`, ou dans un notebook avec `load_config(chemin, temperature=0.5)`.
