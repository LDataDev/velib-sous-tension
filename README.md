# Vélib' sous tension — Départ impossible

Prédire, à partir d'instantanés successifs de 80 stations Vélib' Métropole,
si une station aura moins de deux vélos disponibles dans 30 minutes.

## Question

- **Cible** : `y_30 = 1` si la station a moins de 2 vélos à `t + 30 min`, `0` sinon.
- **Horizon** : 30 minutes (justifié : à 15 min, l'état est encore très proche de l'état initial).
- **Population** : les 80 stations, modèle commun.
- **Référence obligatoire** : persistance (l'état futur = l'état courant).

## Données

- Source : Vélib' Métropole, Paris Data Open Database License (ODbL).
- Fichier figé distribué le 8 octobre 2026 : `velib-2026-10-08.csv.gz`
- **URL** : https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz
- **Empreinte md5** : `02ab1e3fdac10579e4ce93d1540a5dc7`
- **Non versionné** dans ce dépôt (voir `.gitignore`).

### Récupération du fichier

```bash
python -c "import urllib.request; urllib.request.urlretrieve('https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz', 'velib.csv.gz')"


### Installation 

python -m venv .venv
source .venv/bin/activate  # ou .venv\Scripts\activate sous Windows
pip install -r requirements.txt

### Execution 
python src/audit.py
python src/cible_features.py
python src/references.py
python src/modeles.py
python src/test_lags.py
python src/synthese.py
```

Les figures sont sauvegardées dans figures/. Les résultats sont automatiquement écrits dans resultats.json puis synthétisés dans resultats.md par src/synthese.py.

## Structure du projet 

Projet/
├── README.md
├── requirements.txt
├── .gitignore
├── resultats.md
├── src/
│   ├── audit.py
│   ├── cible_features.py
│   ├── references.py
│   ├── modeles.py
│   ├── test_lags.py
│   ├── synthese.py
│   └── utils.py
└── figures/