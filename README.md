## Auteurs 
This project was made by Matthieu Goosse, Ethân Personnaz, Ethan Samson, Pol Guillou & Chloé Le Niniven

## Overview

Ce projet met en place une pipeline NLP complet, structuré et reproductible pour la détection automatique de spam à partir de messages textuels, en s’appuyant sur deux canaux de communication distincts : SMS et Email.

La détection de spam est un enjeu clé pour de nombreux produits numériques (messageries, services clients, plateformes de communication), car un mauvais filtrage entraîne :
- une dégradation de l’expérience utilisateur (spam non filtré),
- une perte de confiance (faux positifs bloquant des messages légitimes),
- et des coûts opérationnels (modération, support, surcharge des systèmes).

Ce projet vise à proposer une baseline NLP robuste, interprétable et facilement déployable, permettant d’analyser précisément l’impact des choix de prétraitement textuel et des scénarios de données (un seul domaine, ou plusieurs domaines).

### Objectif Métier Principal

Fournir un pipeline de classification de spam capable de :
- **Maximiser le F1-score**, afin d’équilibrer précision (éviter les faux négatifs surtout)
- **Mesurer explicitement la robustesse au changement de domaine**, notamment lors d’un déploiement multi-canaux (SMS → Email),
- **Garantir la reproductibilité et la traçabilité** des expériences via MLflow.


## Structure du projet

```text
├── data/                   # Données brutes 
├── mlruns/                 # Logs et artefacts MLflow
├── notebooks/
│   └── spam_todo.ipynb     # Notebook d'exploration et d'analyse initiale
├── scripts/
│   ├── run_pipeline.py     # Point d'entrée principal du pipeline
│   └── run_tests.py        # Lancement des tests techniques
├── src/
│   ├── pipeline/           # Modules principaux du pipeline NLP
│   │   ├── __init__.py
│   │   ├── data_processor.py
│   │   ├── evaluator.py
│   │   ├── feature_engineer.py
│   │   └── model_trainer.py
│   └── utils/              # Configuration, logging et utilitaires
│       ├── config.py
│       ├── logger.py
│       └── utils.py
└── tests/                  # Tests unitaires et d’intégration
    ├── test_data_processor.py
    ├── test_evaluator.py
    ├── test_feature_engineer.py
    └── test_model_trainer.py
```
## Installation 
Cloner le dépôt
```bash
git clone <URL_DU_DEPOT>
cd spamdetection_pol
```

Installer uv 
```bash
pip install uv
```
Créer l’environnement virtuel et installer les dépendances
```bash
uv sync
```

 Vérifier l’installation en lançant les tests
 ```bash
uv run python scripts/run_tests.py
```

Lancer l’interface MLflow
```bash
uv run mlflow ui
```
Pour exécuter le pipeline
```bash
uv run python scripts/run_pipeline.py
```
## Tester la pipeline 
Des fichiers de test ont été créés pour vérifier que l'ensemble des fonctions issues des modules de la pipeline `data_processor`, `feature_engineer`, `model_trainer` et `evaluator` soient fonctionnels.

Pour lancer les tests sur tous les fichiers à la fois 
```bash
uv run python scripts/run_tests.py
```

Pour lancer les tests sur le module `feature_engineer`uniquement
```bash
uv run python scripts/run_tests.py --module feature_engineer
```

Options supplémentaires : 
* `--verbose` pour avoir plus de détails sur les tests effectués ;
* `--list` pour connaître la liste des modules qu'il est possible de tester ;


## Usage de base
Lance le scénario SMS par défaut avec la configuration standard.

```bash
uv run python scripts/run_pipeline.py --scenario email
```

Évalue le pipeline uniquement sur la division "email" des données.
### Custom preprocessing

```bash
uv run python scripts/run_pipeline.py --token-pattern "(?u)\\b[A-Za-z]{3,}\\b"
```

Utilise une expression régulière (regex) qui ne conserve que les tokens alphabétiques de longueur ≥ 3.

```bash
uv run python scripts/run_pipeline.py --max-features 2000 --lowercase false
```

Limite le vocabulaire à 2 000 termes tout en préservant la casse d'origine (majuscules/minuscules).

```bash
uv run python scripts/run_pipeline.py --stop-words english
```

Supprime les mots vides (stop words) anglais pendant la vectorisation.
### Comparer différents scénarios

```bash
uv run python scripts/run_pipeline.py --scenario combined
```

Entraîne et teste sur le jeu de données fusionné SMS + Email.

```bash
uv run python scripts/run_pipeline.py --scenario transfer --stop-words english
```

Entraîne sur les SMS, évalue sur les Emails (transfert), en supprimant les mots vides anglais.

### Optimisation de la pipeline

```bash
uv run python scripts/run_pipeline.py --optimize
```

Cherche dans la grille prédéfinie sur le scénario SMS, puis évalue le modèle sélectionné sur la division de test SMS.

```bash
uv run python scripts/run_pipeline.py --scenario email --optimize
```
Exécute le même flux d'optimisation mais en utilisant uniquement la division train/test des emails.

```bash
uv run python scripts/run_pipeline.py --scenario combined --optimize --max-features 4000
```


## Pipeline

1. **Chargement et validation des données**
   - Chargement des jeux de données SMS et Email bruts
   - Validation du schéma et de l’intégrité des labels
   - Suppression des doublons exacts

2. **Stratégies de découpage des données**
   - SMS uniquement
   - Email uniquement
   - Combiné (SMS ∪ Email)
   - Transfert inter-domaine (entraînement sur SMS → évaluation sur Email)

3. **Prétraitement du texte et vectorisation**
    - Prétraitement NLP 
   - Extraction de caractéristiques par Bag-of-Words

4. **Entraînement du modèle**
   - Régression Logistique

5. **Évaluation et traçabilité**
   - Évaluation centrée sur la Précision / le Recall / le F1-score
   - Analyse via matrice de confusion
   - Suivi des expériences avec MLflow pour la reproductibilité



## Choix de prétraitement 

Cette section détaille les principaux choix de prétraitement NLP, et les motivations derrière ces choix

---

### Suppression des doublons

**Ce qui est fait**
- Les lignes strictement identiques sont supprimées séparément dans les jeux de données SMS et Email, avant tout découpage.

**Pourquoi**
- Évite toute fuite de données entre les ensembles d’entraînement et de test.
- Empêche une inflation artificielle des performances due à la répétition de templates de spam.

**Impact**
- **Performance du modèle** : métriques plus réalistes et représentatives.
- **Biais / équité** : réduction de la sur-représentation de campagnes de spam très répétitives.
- **Métier** : évite une fausse confiance lors d’un déploiement sur des flux réels.

---

### Découpage train / test stratifié

**Ce qui est fait**
- Tous les découpages aléatoires utilisent une stratification sur les labels.
- Le ratio spam / ham est conservé entre les ensembles d’entraînement et de test.

**Pourquoi**
- Les jeux de données de spam sont naturellement déséquilibrés.
- Un découpage non stratifié peut produire des métriques instables et trompeuses.

---

### Stratégies de découpage : SMS / Email / Combiné / Transfert

**Ce qui est fait**
- Quatre scénarios expérimentaux explicites :
  - `sms` : classification intra-domaine sur les SMS
  - `email` : classification intra-domaine sur les Emails
  - `combined` : entraînement et test sur un corpus mixte SMS + Email
  - `transfer` : entraînement sur SMS, évaluation sur Email (sans mélange)

**Pourquoi**
- Le langage du spam varie fortement selon le canal de communication.
- Le scénario de transfert permet de mesurer explicitement la **robustesse au changement de domaine**.

---

### Normalisation des valeurs numériques

**Ce qui est fait**
- Toutes les séquences de chiffres sont remplacées par un token unique `<NUM>`.

**Pourquoi**
- Évite une explosion de la taille du vocabulaire (numéros, identifiants, montants).
- Préserve le signal sémantique « présence d’un nombre ».

---

### Tokenisation via expressions régulières

**Ce qui est fait**
- L’extraction des tokens est contrôlée explicitement par des expressions régulières.
- Différents patterns ont été explorés :
  - `\S+` ( tout les caractère non blanc (lettres, chiffres, symboles, ponctuation) et non séparé par un espace )
  - `\b\w+\b` ( mots alphanumériques)
  - Tokens alphabétiques uniquement
  - Contraintes de longueur sur les tokens

**Pourquoi**
- La tokenisation influence fortement le bruit, la taille du vocabulaire et la généralisation.
- Une tokenisation basée sur des regex reste transparente et facilement débogable.

---

### Mise en minuscules

**Ce qui est fait**
- Mise en minuscules optionnelle avant la vectorisation.

**Pourquoi**
- Réduit la taille du vocabulaire.
- Limite les incohérences liées à la casse dans les messages utilisateurs.

---

### Suppression des stop words 

**Ce qui est fait**
- Possibilité d’utiliser une liste intégrée de stop words en anglais.

**Pourquoi**
- Supprime des tokens très fréquents mais peu informatifs.

---

### Taille du vocabulaire (`max_features`)

**Ce qui est fait**
- Limitation explicite de la taille du vocabulaire (par exemple 2k à 10k tokens).

**Pourquoi**
- Contrôle la sparsité des matrices.
- Réduit le temps d’entraînement et le risque de surapprentissage sur des tokens rares ou spécifiques à un domaine.

---

## Performances du modèle

### Les résulats de tout les benchmarks sont dans caputure\preuve.md

### Performances globales par scénario (CountVectorizer, Régression Logistique)

| Scénario               | Accuracy | Precision | Recall | F1-score   | TP   | FP   | FN  | TN   | Dimension des features |
| ---------------------- | -------- | --------- | ------ | ---------- | ---- | ---- | --- | ---- | ---------------------- |
| SMS                    | 0.9826   | 0.9667    | 0.8923 | 0.9280     | 116  | 4    | 14  | 900  | 5000                   |
| Email                  | 0.9716   | 0.9560    | 0.9477 | 0.9518     | 326  | 15   | 18  | 803  | 5000                   |
| Combiné                | 0.9781   | 0.9712    | 0.9262 | **0.9482** | 439  | 13   | 35  | 1709 | 5000                   |
| Transfert (SMS → Email)| 0.6163   | 0.4240    | 0.8300 | **0.5613** | 1426 | 1937 | 292 | 2154 | 5000                   |

**Point clé**  
Le scénario de *transfert* met en évidence une chute marquée de la précision, soulignant les risques d’un déploiement multi-canaux sans adaptation de domaine.

---

### Expériences SMS – comparaison du prétraitement et de l’optimisation

| Run                           | token_pattern | max_features | lowercase | stop_words | Accuracy | Precision | Recall | F1-score   | Temps d’entraînement (min) |
| ----------------------------- | ------------- | ------------ | --------- | ---------- | -------- | --------- | ------ | ---------- | ------------------------- |
| sms_count_5000 (baseline)     | `(\S+)`       | 5000         | True      | none       | 0.9826   | 0.9667    | 0.8923 | **0.9280** | 0.0665                    |
| sms_count_5000 (no lowercase) | `(\S+)`       | 5000         | False     | none       | 0.9807   | 0.9661    | 0.8769 | 0.9194     | 0.0666                    |
| sms_count_5000 + stopwords    | `(\S+)`       | 5000         | True      | english    | 0.9845   | 0.9524    | 0.9231 | **0.9375** | 0.0709                    |
| sms_count_2000 (optimize)     | `\b\w+\b`     | 2000         | True      | none       | 0.9845   | 0.9524    | 0.9231 | **0.9375** | 0.0709                    |

---

### Exécutions optimisées (validation croisée sur l’ensemble d’entraînement)

| Scénario           | token_pattern      | max_features | Accuracy | Precision | Recall | F1-score   | Temps d’entraînement (min) |
| ------------------ | ------------------ | ------------ | -------- | --------- | ------ | ---------- | ------------------------- |
| Email (optimisé)   | `\b[A-Za-z]{2,}\b` | 10000        | 0.9707   | 0.9669    | 0.9331 | **0.9497** | 5.80                      |
| Combiné (optimisé) | `\b[A-Za-z]{2,}\b` | 10000        | 0.9745   | 0.9707    | 0.9093 | **0.9390** | 15.31                     |


## Bilan sur le projet

**Valeur Ajoutée** : Détection de spam multi-canal
Le pipeline permet de détecter efficacement les messages indésirables sur deux canaux de communication (SMS et Email). Les performances globales sont très satisfaisantes en intra-domaine (F1-score ~0.95), ce qui démontre que le modèle capture correctement le signal pertinent du spam. En revanche, la robustesse au transfert inter-domaine (SMS → Email) reste limitée (F1-score ~0.56), indiquant une sensibilité au changement de vocabulaire et de style de message selon le canal.

**Usage recommandé** :

Le modèle est pleinement exploitable pour un filtrage automatique dans un seul canal (SMS ou Email).

Pour un système multi-canal, un ré-entraînement ou une adaptation par domaine est nécessaire avant déploiement pour éviter une multiplication des faux positifs.

**Impact** :

Réduction significative des messages indésirables pour les utilisateurs, améliorant l’expérience et la confiance dans les services numériques.

Réduction des coûts opérationnels liés à la modération manuelle et au support client.