"""Étape 1 : téléchargement, vérification md5, audit et nettoyage."""
import hashlib
import urllib.request
import pandas as pd
from utils import reset_resultats

reset_resultats()  # vide resultats.json au début du pipeline

# Téléchargement du fichier et vérification de l'empreinte md5
URL = "https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz"
LOCAL = "velib.csv.gz"
EXPECTED_MD5 = "02ab1e3fdac10579e4ce93d1540a5dc7"

urllib.request.urlretrieve(URL, LOCAL)
md5 = hashlib.md5(open(LOCAL, "rb").read()).hexdigest()
print("md5 OK" if md5 == EXPECTED_MD5 else f"md5 KO: {md5}")

# Chargement du CSV, avec parsing des deux colonnes de dates
velib = pd.read_csv(LOCAL, parse_dates=["collected_at_utc", "source_updated_at"])
print(velib.shape)
print(list(velib.columns))
print(velib.dtypes)
print(velib.head())

# Audit des données 
v = velib
print("période :", v["collected_at_utc"].min(), "->", v["collected_at_utc"].max())
print("stations :", v["station_code"].nunique(), "| communes :", v["commune"].nunique())
print("lignes :", len(v))

# Valeurs manquantes (on n'affiche que les colonnes concernées)
print("\n -- Missing --")
print(v.isna().sum()[lambda s: s > 0])

# Doublons sur le couple (station, instant)
print("\n -- Doublons (station, instant) --")
print(v.duplicated(subset=["station_code", "collected_at_utc"]).sum())

# Cohérence de la capacité déclarée : bikes + docks devrait égaler capacity
print("\n -- Incohérence bikes + docks != capacity --")
print((v["bikes_available"] + v["docks_available"] != v["capacity"]).sum())

# États de fonctionnement des stations
print("\n -- États --")
for c in ["is_installed", "is_renting", "is_returning"]:
    print(c, v[c].value_counts().to_dict())

# Fréquence de collecte : écarts entre instantanés globaux successifs
print("\n -- Fréquence -- ")
ts = v["collected_at_utc"].drop_duplicates().sort_values()
print(ts.diff().dropna().value_counts().head(5))

# Distribution de la variable clé bikes_available (base de la future cible)
print("\n -- Distribution bikes_available --")
print(v["bikes_available"].describe())
print("part stations < 2 vélos :", (v["bikes_available"] < 2).mean().round(3))

# Qualification des incohérences : combien de "moins" vs "plus"
diff = v["bikes_available"] + v["docks_available"] - v["capacity"]
print("diff < 0 :", (diff < 0).sum(), "| diff > 0 :", (diff > 0).sum(), "| diff == 0 :", (diff == 0).sum())

# Trous de collecte par station : chaque station a-t-elle le même nombre d'observations ?
per_station = v.groupby("station_code")["collected_at_utc"].nunique()
print("instantanés globaux :", v["collected_at_utc"].nunique())
print("min/médiane/max par station :", per_station.min(), per_station.median(), per_station.max())

# Les capacity manquantes sont-elles concentrées sur quelques stations ?
print("stations avec capacity NaN :", v.loc[v["capacity"].isna(), "station_code"].nunique())

# Nettoyage : suppression des capacity manquantes et des stations hors service
v_clean = (v
    .dropna(subset=["capacity"])
    .loc[lambda d: d["is_renting"] == 1]
    .reset_index(drop=True)
)
print("avant :", len(v), "| après :", len(v_clean))
print("part < 2 vélos après nettoyage :", (v_clean["bikes_available"] < 2).mean().round(3))

# Sauvegarde pour les étapes suivantes
v_clean.to_pickle("v_clean.pkl")
print("sauvegardé : v_clean.pkl")