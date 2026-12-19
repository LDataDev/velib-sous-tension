"""Étape 2 : cibles y_30/y_60, features, découpage chronologique."""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

Path("figures").mkdir(exist_ok=True)

# Chargement du jeu nettoyé
v_clean = pd.read_pickle("v_clean.pkl")
df = v_clean.sort_values(["station_code", "collected_at_utc"]).reset_index(drop=True)

# Construction des deux cibles : état de la station 2 pas (30 min) et 4 pas (60 min) plus tard
df["bikes_p30"] = df.groupby("station_code")["bikes_available"].shift(-2)
df["bikes_p60"] = df.groupby("station_code")["bikes_available"].shift(-4)
df["y_30"] = (df["bikes_p30"] < 2).astype("Int64")
df["y_60"] = (df["bikes_p60"] < 2).astype("Int64")

# Deux dataframes supervisés séparés : on retire les dernières lignes de chaque station
# (elles n'ont pas de futur à 30 min / 60 min)
df30 = df.dropna(subset=["bikes_p30"]).reset_index(drop=True)
df60 = df.dropna(subset=["bikes_p60"]).reset_index(drop=True)

print("df30 :", len(df30), "| part positifs :", df30["y_30"].mean().round(3))
print("df60 :", len(df60), "| part positifs :", df60["y_60"].mean().round(3))

# Construction des features (on travaille sur df30, l'horizon 30 min)
d = df30.sort_values(["station_code", "collected_at_utc"]).reset_index(drop=True)
d["bikes_ratio"] = d["bikes_available"] / d["capacity"]
t_local = d["collected_at_utc"].dt.tz_convert("Europe/Paris")
d["hour"] = t_local.dt.hour
d["weekday"] = t_local.dt.day_of_week
d["is_weekend"] = (d["weekday"] >= 5).astype(int)

features = ["bikes_available", "docks_available", "capacity", "bikes_ratio", "hour", "weekday", "is_weekend"]
print("NaN par feature :")
print(d[features].isna().sum())

# Découpage chronologique : 70 % apprentissage, 15 % validation, 15 % test
t_min, t_max = d["collected_at_utc"].min(), d["collected_at_utc"].max()
span = t_max - t_min
cut_train = t_min + 0.70 * span
cut_val   = t_min + 0.85 * span

m_train = d["collected_at_utc"] < cut_train
m_val   = (d["collected_at_utc"] >= cut_train) & (d["collected_at_utc"] < cut_val)
m_test  = d["collected_at_utc"] >= cut_val

print("bornes :", t_min, "|", cut_train, "|", cut_val, "|", t_max)
print("tailles :", m_train.sum(), m_val.sum(), m_test.sum())
print("part positifs train :", d.loc[m_train, "y_30"].mean().round(3))
print("part positifs val   :", d.loc[m_val,   "y_30"].mean().round(3))
print("part positifs test  :", d.loc[m_test,  "y_30"].mean().round(3))

# Graphique : part de positifs par jour, avec les bornes du découpage
by_day = d.set_index("collected_at_utc")["y_30"].resample("D").mean()
fig, ax = plt.subplots(figsize=(8, 3))
by_day.plot(ax=ax, color="steelblue")
ax.set_title("Part de stations 'départ impossible' par jour")
ax.set_ylabel("Part de positifs")
ax.axvline(cut_train, color="gray", ls="--", label="train/val")
ax.axvline(cut_val,   color="gray", ls=":",  label="val/test")
ax.legend()
plt.tight_layout()
plt.savefig("figures/derive_cible.png", dpi=120)
plt.close()

# Sauvegarde
d.to_pickle("d.pkl")
df60.to_pickle("df60.pkl")
print("sauvegardé : d.pkl, df60.pkl")