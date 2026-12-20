"""Étape 5 : évaluation finale sur le test, apport des lags, H=60.
Chaque modèle calcule son seuil optimal sur la validation et l'utilise."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

from utils import scores, Chrono, log_resultat

Path("figures").mkdir(exist_ok=True)

# Chargement du jeu avec features et découpage
d = pd.read_pickle("d.pkl")
features = ["bikes_available", "docks_available", "capacity", "bikes_ratio",
            "hour", "weekday", "is_weekend"]

# Fonction de recherche du meilleur seuil (identique à modeles.py) 
def best_seuil(y_true, proba, seuils=np.arange(0.05, 0.95, 0.05)):
    """Cherche le seuil qui maximise le F1 sur la validation."""
    best_s, best_f1 = 0.5, 0.0
    for s in seuils:
        pred = (proba >= s).astype(int)
        f1 = f1_score(y_true, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_s = s
    return float(best_s), float(best_f1)

# Découpage chronologique 
t_min, t_max = d["collected_at_utc"].min(), d["collected_at_utc"].max()
span = t_max - t_min
cut_train = t_min + 0.70 * span
cut_val   = t_min + 0.85 * span
m_train = d["collected_at_utc"] < cut_train
m_val   = (d["collected_at_utc"] >= cut_train) & (d["collected_at_utc"] < cut_val)
m_test  = d["collected_at_utc"] >= cut_val

X_tr, y_tr = d.loc[m_train, features], d.loc[m_train, "y_30"]
X_va, y_va = d.loc[m_val,   features], d.loc[m_val,   "y_30"]
X_te, y_te = d.loc[m_test,  features], d.loc[m_test,  "y_30"]

# Forêt finale : seuil optimal calculé sur la validation, appliqué au test 
# Le seuil n'est PAS réoptimisé sur le test 
with Chrono("Forêt finale") as c:
    rf_final = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=50, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
    
    # Seuil optimal sur la validation
    proba_va = rf_final.predict_proba(X_va)[:, 1]
    seuil_rf, _ = best_seuil(y_va, proba_va)

    # Évaluation sur le test avec ce seuil
    score_te = rf_final.predict_proba(X_te)[:, 1]
    pred_te = (score_te >= seuil_rf).astype(int)
    s_test = scores(y_te, pred_te, score_te)
print(f"forêt TEST (seuil {seuil_rf:.2f}) :", s_test)
log_resultat("Forêt (test)", {**s_test, "seuil_opt": seuil_rf, "temps_s": c.duree})

# Persistance sur le test 
pers_te = (d.loc[m_test, "bikes_available"] < 2).astype(int)
score_pers_te = -d.loc[m_test, "bikes_available"]
s_pers_test = scores(y_te, pers_te, score_pers_te)
print("persistance TEST :", s_pers_test)
log_resultat("Persistance (test)", {**s_pers_test, "temps_s": 0.0})

# Matrice de confusion 
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_te, pred_te, ax=ax, cmap="Blues")
ax.set_title(f"Matrice de confusion — test (forêt, seuil {seuil_rf:.2f})")
plt.tight_layout()
plt.savefig("figures/matrice_confusion_test.png", dpi=120)
plt.close()

# --- Apport des lags ---
# On ajoute l'état de la station 15, 30 et 45 minutes plus tôt
d["bikes_lag1"] = d.groupby("station_code")["bikes_available"].shift(1)
d["bikes_lag2"] = d.groupby("station_code")["bikes_available"].shift(2)
d["bikes_lag3"] = d.groupby("station_code")["bikes_available"].shift(3)

# On exclut les 3 premières lignes par station (NaN sur les lags) -> 240 lignes
d_lag = d.dropna(subset=["bikes_lag1", "bikes_lag2", "bikes_lag3"]).reset_index(drop=True)

from scipy.stats import mannwhitneyu, pointbiserialr, spearmanr

lag_cols = ["bikes_lag1", "bikes_lag2", "bikes_lag3"]
d_tr_l = d_lag.loc[m_train_l]

for target in ["y_30", "y_60"]:
    if target not in d_tr_l.columns:
        continue
    y_t = d_tr_l[target].astype(int)
    rows = []
    for col in lag_cols:
        s = d_tr_l[col]
        mask = s.notna() & y_t.notna()
        rho, p_rho = spearmanr(s[mask], y_t[mask])
        r_pb, p_pb = pointbiserialr(y_t[mask], s[mask])
        _, p_mw = mannwhitneyu(s[mask & (y_t == 1)], s[mask & (y_t == 0)])
        rows.append({
            "cible": target,
            "variable": col,
            "spearman_rho": round(rho, 4),
            "p_spearman": p_rho,
            "point_biserial": round(r_pb, 4),
            "p_mw": p_mw,
        })
    print(f"\n--- Liaison lags vs {target} (train uniquement) ---")
    print(pd.DataFrame(rows))

m_train_l = d_lag["collected_at_utc"] < cut_train
m_val_l   = (d_lag["collected_at_utc"] >= cut_train) & (d_lag["collected_at_utc"] < cut_val)
features_lag = features + ["bikes_lag1", "bikes_lag2", "bikes_lag3"]
X_tr_l, y_tr_l = d_lag.loc[m_train_l, features_lag], d_lag.loc[m_train_l, "y_30"]
X_va_l, y_va_l = d_lag.loc[m_val_l,   features_lag], d_lag.loc[m_val_l,   "y_30"]

# On recalcule le seuil optimal sur la validation pour ce nouveau modèle
with Chrono("Forêt avec lags") as c:
    rf_lag = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=50, n_jobs=-1, random_state=0).fit(X_tr_l, y_tr_l)
    proba_va_l = rf_lag.predict_proba(X_va_l)[:, 1]
    seuil_lag, _ = best_seuil(y_va_l, proba_va_l)
    s_lag = scores(y_va_l, (proba_va_l >= seuil_lag).astype(int), proba_va_l)
print(f"forêt AVEC lags (val, seuil {seuil_lag:.2f}) :", s_lag)
log_resultat("Forêt avec lags (val)", {**s_lag, "seuil_opt": seuil_lag, "temps_s": c.duree})

#  H=60 
m_train_60 = d_lag["collected_at_utc"] < cut_train
m_val_60   = (d_lag["collected_at_utc"] >= cut_train) & (d_lag["collected_at_utc"] < cut_val)
m_test_60  = d_lag["collected_at_utc"] >= cut_val
X_tr_60, y_tr_60 = d_lag.loc[m_train_60, features_lag], d_lag.loc[m_train_60, "y_60"]
X_va_60, y_va_60 = d_lag.loc[m_val_60,   features_lag], d_lag.loc[m_val_60,   "y_60"]
X_te_60, y_te_60 = d_lag.loc[m_test_60,  features_lag], d_lag.loc[m_test_60,  "y_60"]

# Même modèle que pour H=30, mais avec la cible y_60 et le seuil recalculé
with Chrono("Forêt H=60") as c:
    rf_60 = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=50, n_jobs=-1, random_state=0).fit(X_tr_60, y_tr_60)
    
    # Seuil optimal sur la validation
    proba_va_60 = rf_60.predict_proba(X_va_60)[:, 1]
    seuil_60, _ = best_seuil(y_va_60, proba_va_60)
    s_60_val = scores(y_va_60, (proba_va_60 >= seuil_60).astype(int), proba_va_60)
    
    # Application du seuil sur le test
    proba_te_60 = rf_60.predict_proba(X_te_60)[:, 1]
    s_60_test = scores(y_te_60, (proba_te_60 >= seuil_60).astype(int), proba_te_60)
print(f"forêt H=60 val  (seuil {seuil_60:.2f}) :", s_60_val)
print(f"forêt H=60 test (seuil {seuil_60:.2f}) :", s_60_test)
log_resultat("Forêt H=60 (val)", {**s_60_val, "seuil_opt": seuil_60, "temps_s": c.duree})
log_resultat("Forêt H=60 (test)", {**s_60_test, "seuil_opt": seuil_60, "temps_s": 0.0})

# --- Persistance H=60 ---
pers_va_60 = (d_lag.loc[m_val_60, "bikes_available"] < 2).astype(int)
s_pers_60 = scores(y_va_60, pers_va_60, -d_lag.loc[m_val_60, "bikes_available"])
print("persistance H=60 val :", s_pers_60)
log_resultat("Persistance H=60 (val)", {**s_pers_60, "temps_s": 0.0})
