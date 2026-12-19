"""Étape 4 : comparaison des 5 familles de modèles sur la validation,
avec recherche du meilleur seuil pour le F1 sur chaque modèle."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import PrecisionRecallDisplay, f1_score

from utils import scores, Chrono, log_resultat

Path("figures").mkdir(exist_ok=True)

# Chargement du jeu avec features et découpage
d = pd.read_pickle("d.pkl")
features = ["bikes_available", "docks_available", "capacity", "bikes_ratio", "hour", "weekday", "is_weekend"]

t_min, t_max = d["collected_at_utc"].min(), d["collected_at_utc"].max()
span = t_max - t_min
cut_train = t_min + 0.70 * span
cut_val   = t_min + 0.85 * span
m_train = d["collected_at_utc"] < cut_train
m_val   = (d["collected_at_utc"] >= cut_train) & (d["collected_at_utc"] < cut_val)
X_tr, y_tr = d.loc[m_train, features], d.loc[m_train, "y_30"]
X_va, y_va = d.loc[m_val,   features], d.loc[m_val,   "y_30"]


def best_seuil(y_true, proba, seuils=np.arange(0.05, 0.95, 0.05)):
    # Cherche le seuil qui maximise le F1 sur la validation.
    best_s, best_f1 = 0.5, 0.0
    for s in seuils:
        pred = (proba >= s).astype(int)
        f1 = f1_score(y_true, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_s = s
    return float(best_s), float(best_f1)


# --- Bayes naïf ---
# Pas d'hyperparamètre à régler, on cherche juste le meilleur seuil sur la validation
with Chrono("Bayes naïf") as c:
    nb = GaussianNB().fit(X_tr, y_tr)
    proba_nb = nb.predict_proba(X_va)[:, 1]
    seuil_nb, f1_nb = best_seuil(y_va, proba_nb)
    s_nb_opt = scores(y_va, (proba_nb >= seuil_nb).astype(int), proba_nb)
print(f"Bayes naïf val (seuil {seuil_nb:.2f}) :", s_nb_opt)
log_resultat("Bayes naïf", {**s_nb_opt, "seuil_opt": seuil_nb, "temps_s": c.duree})

# --- k-PPV ---
# Standardisation sur le train uniquement (pas de fuite), puis sous-échantillon
# à 20k lignes pour la vitesse. On teste 3 valeurs de k et on garde le meilleur selon l'AUPRC.
with Chrono("k-PPV") as c:
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_va_s = scaler.transform(X_va)
    rng = np.random.RandomState(0)
    idx = rng.choice(len(X_tr_s), size=20000, replace=False)
    k_res = {}
    k_models = {}
    k_probas = {}
    for k in [5, 15, 31]:
        knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(X_tr_s[idx], y_tr.values[idx])
        proba_k = knn.predict_proba(X_va_s)[:, 1]
        k_res[k] = scores(y_va, knn.predict(X_va_s), proba_k)
        k_models[k] = knn
        k_probas[k] = proba_k
        print(f"k={k:2d} ->", k_res[k])
    best_k = max(k_res, key=lambda k: k_res[k]["AUPRC"])
    proba_knn = k_probas[best_k]
    seuil_knn, _ = best_seuil(y_va, proba_knn)
    s_knn_opt = scores(y_va, (proba_knn >= seuil_knn).astype(int), proba_knn)
    print(f"meilleur k (AUPRC) : k={best_k} | seuil opt {seuil_knn:.2f} ->", s_knn_opt)
log_resultat(f"k-PPV (k={best_k})", {**s_knn_opt, "seuil_opt": seuil_knn, "temps_s": c.duree})

# --- Arbre ---
# On teste 4 profondeurs sur la validation, min_samples_leaf=50 pour régulariser
with Chrono("Arbre") as c:
    for depth in [3, 5, 7, 10]:
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=50, random_state=0).fit(X_tr, y_tr)
        print(f"depth={depth:2d} ->", scores(y_va, tree.predict(X_va), tree.predict_proba(X_va)[:, 1]))
    tree_best = DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=0).fit(X_tr, y_tr)
    proba_tree = tree_best.predict_proba(X_va)[:, 1]
    seuil_tree, _ = best_seuil(y_va, proba_tree)
    s_tree_opt = scores(y_va, (proba_tree >= seuil_tree).astype(int), proba_tree)
    print(f"arbre (seuil {seuil_tree:.2f}) :", s_tree_opt)
log_resultat("Arbre (d=10)", {**s_tree_opt, "seuil_opt": seuil_tree, "temps_s": c.duree})

# --- Forêt ---
# Paramètres standard (pas de grille), on cherche juste le meilleur seuil
with Chrono("Forêt") as c:
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_leaf=50, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
    proba_rf = rf.predict_proba(X_va)[:, 1]
    seuil_rf, _ = best_seuil(y_va, proba_rf)
    s_rf_opt = scores(y_va, (proba_rf >= seuil_rf).astype(int), proba_rf)
    print(f"forêt (seuil {seuil_rf:.2f}) :", s_rf_opt)
    imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    print("\nimportances :\n", imp.round(3))
log_resultat("Forêt", {**s_rf_opt, "seuil_opt": seuil_rf, "temps_s": c.duree})

# --- Boosting ---
# Paramètres standard (pas de grille), on cherche juste le meilleur seuil
with Chrono("Boosting") as c:
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=6, random_state=0).fit(X_tr, y_tr)
    proba_gb = gb.predict_proba(X_va)[:, 1]
    seuil_gb, _ = best_seuil(y_va, proba_gb)
    s_gb_opt = scores(y_va, (proba_gb >= seuil_gb).astype(int), proba_gb)
    print(f"boosting (seuil {seuil_gb:.2f}) :", s_gb_opt)
log_resultat("Boosting", {**s_gb_opt, "seuil_opt": seuil_gb, "temps_s": c.duree})

# Récapitulatif visuel (lu depuis resultats.json) 
# On filtre les modèles de validation pour le graphique (pas de test ni H=60 ici)
with open("resultats.json") as f:
    data = json.load(f)

recap = pd.DataFrame(data).T
recap = recap.loc[[m for m in recap.index if not m.startswith("_")]][["F1", "AUPRC"]]
recap = recap.loc[[m for m in recap.index
                   if m in ["Majoritaire", "Persistance", "Bayes naïf", "Arbre (d=10)", "Forêt", "Boosting"]
                   or m.startswith("k-PPV")]]

# Graphique comparatif F1/AUPRC
fig, ax = plt.subplots(figsize=(9, 4))
recap.plot(kind="bar", ax=ax, color=["steelblue", "orange"])
ax.set_title("Comparaison des modèles — validation")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("figures/comparaison_modeles.png", dpi=120)
plt.close()

# Graphique d'importance des variables de la forêt
fig, ax = plt.subplots(figsize=(6, 4))
imp.plot(kind="barh", ax=ax, color="steelblue")
ax.set_title("Importance des variables — forêt aléatoire")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("figures/importances_foret.png", dpi=120)
plt.close()

# Courbe PR de tous les modèles (validation) 
# On superpose les courbes précision-rappel pour comparer visuellement
fig, ax = plt.subplots(figsize=(7, 5))
PrecisionRecallDisplay.from_predictions(y_va, proba_nb, ax=ax, name="Bayes naïf")
PrecisionRecallDisplay.from_predictions(y_va, proba_tree, ax=ax, name="Arbre (d=10)")
PrecisionRecallDisplay.from_predictions(y_va, proba_rf, ax=ax, name="Forêt")
PrecisionRecallDisplay.from_predictions(y_va, proba_gb, ax=ax, name="Boosting")
PrecisionRecallDisplay.from_predictions(y_va, proba_knn, ax=ax, name=f"k-PPV (k={best_k})")
PrecisionRecallDisplay.from_predictions(y_va, -d.loc[m_val, "bikes_available"], ax=ax, name="Persistance")
ax.set_title("Courbes précision-rappel — tous les modèles (validation)")
ax.set_xlabel("Rappel")
ax.set_ylabel("Précision")
plt.tight_layout()
plt.savefig("figures/pr_tous_modeles.png", dpi=120)
plt.close()