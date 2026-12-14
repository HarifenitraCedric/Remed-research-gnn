# REMED-RESEARCH

Pipeline de recherche du mémoire : reconstruction de l'exposition réelle,
raisonnement symbolique et prédiction de relations médicamenteuses par GNN.

## Chaîne de référence

```text
01_mapping_atc/export_remed_avec_atc.csv
        |
        v
03_pipeline_symbolique/run_pipeline_reel.py
        |
        +--> data_prete_pour_graphe_reel.csv
        +--> nodes_reel.csv / edges_reel.csv
        +--> nodes_connaissances.csv / edges_connaissances.csv
        +--> patient_risk_summary.csv
        |
        v
graphe_heterogene_complet_avec_negatifs.pt
        |
        v
enrichir_graphe_features.py
        |
        +--> experiments/gnn_v3/ (évaluation et poids candidats)
        |
        v
installer_artefacts_gnn.py (vérification + sauvegarde des anciens artefacts)
        |
        +--> 05_api_deploiement/graphe_gnn_deploiement.pt
        +--> 05_api_deploiement/remed_gnn_weights.pt
        +--> 05_api_deploiement/mappings_remed.json
        +--> 05_api_deploiement/evaluation_gnn.json
```

Le graphe compact reste utilisé pour la compatibilité avec le prototype GNN.
Le graphe `*_connaissances.csv` est le livrable riche du mémoire : il conserve
les délivrances, les fenêtres de couverture, les substances, la hiérarchie ATC,
les pharmacies et la provenance ANSM.

## Reproduire le pipeline symbolique

Depuis la racine `remed-research-gnn` :

```bash
source .venv/bin/activate
cd 03_pipeline_symbolique
python run_pipeline_reel.py
```

Les fenêtres de couverture utilisent l'intervalle semi-ouvert
`[date_debut_reel, date_fin_reel[`. Une durée absente ou non positive est
remplacée par 30 jours et marquée `hypothese_faible` dans les données.

## Entraîner et évaluer le GNN

Depuis la racine :

```bash
source .venv/bin/activate
python enrichir_graphe_features.py --seeds 10 --epochs 200
python installer_artefacts_gnn.py --verify-only
# Installation locale du lot validé, avec sauvegarde automatique :
python installer_artefacts_gnn.py
```

L'entraînement écrit par défaut dans `experiments/gnn_v3`, sans remplacer les
poids en service. `--output` permet de conserver plusieurs expériences.
`N_SEEDS` et `REMED_OUTPUT_DIR` restent acceptés pour les anciens appels.

Le nouveau protocole regroupe d'abord `(A, B)` et `(B, A)` en **une paire**.
Il réserve 20 % des paires au test, puis 20 % du reste à la validation : environ
64/16/20, stratifiés par classe. Les paires de validation et de test sont absentes
du message passing, dans les deux sens. Les négatifs ne sont jamais des arêtes
de message passing. Les labels contradictoires sont rejetés.

Deux pondérations de classes (`fréquence^-0,5` et `fréquence^-1`) sont comparées
sur la validation, avec un taux d'apprentissage fixé à `0,003`. Le F1 macro de
validation choisit les meilleurs poids ; la NLL départage les égalités.
L'arrêt anticipé utilise une patience de 30 époques, avec au maximum 200 époques.
Le MLP sans graphe reçoit les mêmes partitions et le même budget de sélection.
Les métriques de test ne servent ni au choix des poids ni aux réglages.

La référence historique est réentraînée avec son architecture à concaténation,
ses 200 époques, son taux `0,01` et les 80 % de paires externes hors test.
Elle dispose donc de davantage de données d'entraînement que le nouveau modèle.
Ce comparatif évalue les **deux procédures**, pas seulement un changement
d'architecture à données d'entraînement identiques.

Le rapport `experiments/gnn_v3/evaluation_gnn.json` conserve les partitions,
graines 42 à 51, paramètres sélectionnés, matrices de confusion, précision et
rappel par classe, AUROC/AUPRC, NLL, Brier et erreur de calibration ECE.
L'unité statistique est la paire unique ; les deux sens restent comptés dans les
métriques de la référence historique pour reproduire sa convention. Cela ne
double pas le nombre d'exemples indépendants.

La classe `aucune_interaction` signifie « paire absente du thésaurus ANSM » et
non « absence médicale prouvée ». Cette limite doit être conservée dans
l'interprétation des résultats.

Le lot installé correspond à la **graine 42 fixée à l'avance**, et non à la
meilleure graine sur le test. Son graphe de message passing reste celui de
l'entraînement. Le thésaurus complet est conservé séparément dans le même
artefact pour les réponses symboliques ANSM. L'installateur recharge les poids
et vérifie que leurs prédictions reproduisent les métriques de cette graine
avant de remplacer les fichiers de déploiement.

## Démarrer l'API GNN

```bash
cd 05_api_deploiement
source ../.venv/bin/activate
python -m uvicorn app_api:app --reload --port 8888
```

`app_api.py` est un point d'entrée de compatibilité qui relaie vers
`app_api_v2.py`. L'API vérifie désormais que le graphe, le mapping et les poids
ont le même nombre de médicaments, de patients, de features et de classes,
ainsi que les mêmes correspondances code ATC → indice. Les nouveaux lots portent
des empreintes SHA-256 pour détecter un mélange de poids et de graphes.

Après une installation de poids, arrêter Uvicorn avec `Ctrl+C` puis relancer la
commande ci-dessus : `--reload` surveille le code Python, pas nécessairement les
fichiers `.pt`. Aucun redémarrage des autres applications n'est nécessaire.

Vérification :

```bash
curl http://127.0.0.1:8888/health
```

Les réponses `/health` et `/predict-batch` exposent aussi la version du modèle,
son architecture, le périmètre transductif de l'évaluation et le sens des labels
négatifs. Le frontend relaie ces métadonnées afin de rappeler qu'une paire
absente du thésaurus n'est pas une absence clinique démontrée.

## Modifications GNN du 8 décembre 2026

Les changements concernent ce dépôt GNN, son entraînement et son API.

- **Architecture partagée** : `gnn_model.py` est utilisé à l'entraînement et à
  l'inférence, ce qui évite deux implémentations divergentes. Les anciens poids
  restent chargeables via `legacy_concat_v1`.
- **Symétrie** : le décodeur utilise `[zA + zB, |zA - zB|, zA × zB]`.
  L'ordre des médicaments ne change plus la prédiction. Dans le comparatif,
  l'ancienne architecture présentait parfois des écarts de probabilité importants
  entre les deux ordres ; cet écart est exactement nul pour la nouvelle.
- **Information ATC conservée** : une connexion résiduelle ajoute la projection
  ATC propre au médicament aux messages du graphe, suivie d'une LayerNorm.
  Dropout et limitation de la norme du gradient stabilisent l'entraînement.
- **Calibration** : une température positive, choisie sur la validation par
  minimisation de la NLL, corrige les probabilités trop confiantes sans changer
  la classe prédite. `gnn_reliable` reste un seuil heuristique à 0,5.
- **Inférence** : les embeddings des médicaments sont calculés au chargement
  puis réutilisés. Les alias/doublons sont dédupliqués ; un code inconnu n'est pas
  compté comme une paire analysée. Les lots sont limités à 256 identifiants.
- **Déploiement vérifiable** : cache invalidé au rechargement, contrôle des
  correspondances ATC, empreintes des artefacts et sauvegarde avant installation.

## Résultats mesurés

Jeu utilisé : **215 médicaments, 27 patients, 307 features ATC et 2 228 paires
uniques**, dont 1 114 paires absentes du thésaurus. Effectifs des cinq classes :
494 / 304 / 32 / 284 / 1 114. Seulement 35 arêtes patient–médicament sont présentes.

Moyenne ± écart-type sur dix partitions, avec les mêmes paires de test pour
les deux procédures :

| Mesure | Architecture précédente réentraînée | Nouveau GNN |
| --- | ---: | ---: |
| Accuracy | 92,40 % ± 0,94 | 92,85 % ± 1,37 |
| F1 macro | 0,8664 ± 0,0262 | 0,8731 ± 0,0255 |
| AUPRC interaction / absence du thésaurus | 0,9667 ± 0,0090 | 0,9755 ± 0,0101 |
| NLL (plus petit = meilleur) | 0,4589 | 0,2493 |
| ECE, 10 intervalles (plus petit = meilleur) | 0,0453 | 0,0302 |
| F1 contre-indication | 0,6413 | 0,6509 |

Le gain moyen de F1 macro est **+0,0067**, avec un écart-type des différences de
0,0188 ; le nouveau GNN est meilleur sur 7 partitions sur 10. Le gain prédictif
est modeste et n'est pas une preuve de supériorité statistique ou clinique.
Les partitions se recouvrent : leur écart-type ne constitue pas un intervalle
de confiance fondé sur dix échantillons indépendants.

Les anciens chiffres `0,837 ± 0,077` figurent dans le rapport sauvegardé de
novembre. Ils ne sont pas utilisés comme référence directe du gain annoncé ici :
la comparaison ci-dessus réentraîne la référence dans l'environnement actuel.

La baseline MLP symétrique, sans graphe, obtient un F1 macro de
**0,7899 ± 0,0427**, avec les mêmes partitions et les deux mêmes pondérations
candidates que le nouveau GNN. Elle constitue une référence sans message passing,
mais n'a pas exactement le même nombre de paramètres que le GNN.

### Vitesse d'inférence

Mesure locale CPU, un thread, 45 paires (10 médicaments), 100 répétitions après
échauffement et ordre alterné : **2,083 ms → 0,162 ms** en médiane, soit environ
**12,9×** pour le calcul neuronal avec le cache. Les sorties avec et sans cache
sont vérifiées identiques. Cette mesure exclut le réseau HTTP, la résolution
des noms, l'OCR et la sérialisation des réponses ; elle varie avec la machine.

```bash
python benchmark_gnn.py --output experiments/gnn_v3/benchmark_inference.json
python -m unittest discover -s tests -v
```

Le fichier `experiments/gnn_v3/benchmark_inference.json` conserve les mesures.
Les sauvegardes avant cette modification sont dans `experiments/before_gnn_v3` ;
l'installateur crée également une sauvegarde datée sous `experiments/backups`.

### Présentation informatique

La contribution à présenter est une chaîne reproductible : contrôle du graphe,
séparation train/validation/test, sélection automatique des poids, comparaison
avec une référence et un MLP, export vérifié, puis service d'inférence avec cache.
La connaissance ANSM garde la priorité ; le GNN suggère des relations pour les
paires non certifiées. Le risque affiché continue de dépendre des relations ANSM.

Le protocole suit la séparation des arêtes documentée par
[PyTorch Geometric](https://pytorch-geometric.readthedocs.io/en/latest/tutorial/dataset_splitting.html)
et la prévention des fuites décrite par
[scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html).

## Limites à présenter dans le mémoire

- La couverture calculée à partir de la posologie suppose une prise conforme.
- Les médicaments non résolus en ATC doivent rester explicitement incertains.
- Le thésaurus ANSM utilisé est une source de référence, pas une vérité
  exhaustive de toutes les interactions.
- Le GNN fournit une suggestion pour les paires non certifiées ; le score
  clinique officiel repose uniquement sur les interactions ANSM certifiées.
- Les résultats ne constituent pas une validation clinique.
- Le test est **transductif** : nouvelles paires entre médicaments déjà présents,
  et non nouveaux médicaments, nouvelles familles ATC ou nouveaux patients.
- La classe contre-indication ne contient que 32 paires, dont environ 6 par test.
- Les négatifs sont échantillonnés et le jeu est équilibré interaction/absence
  du thésaurus ; cela ne représente pas nécessairement la fréquence réelle.
- La calibration est évaluée sur ce jeu, sans garantie sur une autre population.
- Le graphe patient est peu dense ; ces résultats ne démontrent pas une
  personnalisation du risque clinique selon les caractéristiques d'un patient.
- Le GNN compact ne consomme pas encore toutes les relations du graphe de
  connaissances riche. Une évaluation sur médicaments/familles ATC inconnus et
  des annotations externes restent des étapes de recherche futures.
