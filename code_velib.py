import hashlib
import os
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
np.random.seed(SEED)

URL = "https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz"
EXPECTED_MD5 = "02ab1e3fdac10579e4ce93d1540a5dc7"
LOCAL_FILE = "velib-2026-10-08.csv.gz"

METEO_PATH = "meteo_france_75106001_horaire_2026-08-25_2026-10-08_UTC.csv"
COL_VELOS = "bikes_available"


def verifier_md5(chemin_fichier: str, md5_attendu: str) -> bool:
    """Vérifie l'intégrité du fichier téléchargé."""
    hash_md5 = hashlib.md5()
    with open(chemin_fichier, "rb") as f:
        for bloc in iter(lambda: f.read(8192), b""):
            hash_md5.update(bloc)
    return hash_md5.hexdigest() == md5_attendu


# 1. Téléchargement et vérification d'intégrité
if not os.path.exists(LOCAL_FILE):
    urllib.request.urlretrieve(URL, LOCAL_FILE)

if not verifier_md5(LOCAL_FILE, EXPECTED_MD5):
    raise ValueError(f"Empreinte MD5 invalide pour {LOCAL_FILE}")
print("Vérification MD5 : OK")

df_velib = pd.read_csv(LOCAL_FILE, parse_dates=["collected_at_utc", "source_updated_at"])
df_velib["collected_at_utc"] = pd.to_datetime(df_velib["collected_at_utc"], utc=True)
df_velib["source_updated_at"] = pd.to_datetime(df_velib["source_updated_at"], utc=True)

# 2. Chargement météo horaire et jointure "backward" sans fuite temporelle
if os.path.exists(METEO_PATH):
    meteo = pd.read_csv(METEO_PATH, sep=";", skiprows=[1], dtype=str)
    meteo["time_utc"] = pd.to_datetime(meteo["DATE"], format="%Y%m%d%H", utc=True)
    meteo["meteo_temp_c"] = pd.to_numeric(meteo["T"].str.replace(",", ".", regex=False), errors="coerce")
    meteo["meteo_rr1_mm"] = pd.to_numeric(meteo["RR1"].str.replace(",", ".", regex=False), errors="coerce")

    meteo_propre = (
        meteo[["time_utc", "meteo_temp_c", "meteo_rr1_mm"]]
        .dropna(subset=["time_utc"])
        .sort_values("time_utc")
        .drop_duplicates(subset=["time_utc"])
        .reset_index(drop=True)
    )

    df_trie = df_velib.sort_values("collected_at_utc").reset_index(drop=True)
    df = pd.merge_asof(
        df_trie,
        meteo_propre,
        left_on="collected_at_utc",
        right_on="time_utc",
        direction="backward",
        tolerance=pd.Timedelta("60min"),
    )
    masque_ok = df["time_utc"].notna()
    assert (df.loc[masque_ok, "time_utc"] <= df.loc[masque_ok, "collected_at_utc"]).all()
    print("NaN meteo_temp_c :", df["meteo_temp_c"].isna().sum())
else:
    print(f"Fichier météo introuvable ({METEO_PATH}), poursuite sans variables météo.")
    df = df_velib.copy()

# 3. Ordre par station + temps et heure locale de Paris
df["collected_at_paris"] = df["collected_at_utc"].dt.tz_convert("Europe/Paris")
df["source_updated_paris"] = df["source_updated_at"].dt.tz_convert("Europe/Paris")
df = df.sort_values(["station_code", "collected_at_utc"]).reset_index(drop=True)
print("Dimensions :", df.shape)
print("Colonnes :", list(df.columns))

# 4. Cible courante et variables retardées (strictement passées, par station)
df["depart_impossible"] = (df[COL_VELOS] < 2).astype(int)
groupe = df.groupby("station_code")[COL_VELOS]
df["velos_lag_1"] = groupe.shift(1)
df["velos_lag_2"] = groupe.shift(2)
df["velos_lag_4"] = groupe.shift(4)
df["velos_moy_1h"] = groupe.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())

df["heure"] = df["collected_at_paris"].dt.hour
df["jour_semaine"] = df["collected_at_paris"].dt.dayofweek
df["est_weekend"] = (df["jour_semaine"] >= 5).astype(int)

########################
# Analyse exploratoire #
########################

print("\n=== Résumé de bikes_available ===")
print(df[COL_VELOS].describe())
print("Taux global de départ impossible :", round(df["depart_impossible"].mean() * 100, 2), "%")


def auditer_donnees(data: pd.DataFrame) -> None:
    """Affiche un premier diagnostic simple des données."""
    print("\n--- Doublons (même station, même instant) ---")
    print("Nombre de doublons :", data.duplicated(subset=["station_code", "collected_at_utc"]).sum())
    if "capacity" in data.columns and COL_VELOS in data.columns:
        print("Vélos > capacité :", (data[COL_VELOS] > data["capacity"]).sum())


auditer_donnees(df)

cols_candidats = [
    c for c in [
        "capacity", "docks_available", "mechanical_bikes", "ebikes",
        "is_renting", "is_installed", "meteo_temp_c", "meteo_rr1_mm",
    ]
    if c in df.columns
]
print("\n=== Nombre de NaN sur les colonnes candidates ===")
print(df[[COL_VELOS] + cols_candidats].isna().sum())

y = df["depart_impossible"]


def cramers_v(table: pd.DataFrame) -> float:
    """Taille d'effet entre 0 et 1 pour un tableau de contingence."""
    chi2 = chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    denom = n * (min(r, k) - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else np.nan


# Variables catégorielles / binaires -> Chi2 + V de Cramér
cols_cat = [
    c for c in ["est_weekend", "heure", "jour_semaine", "is_renting", "is_installed", "commune"]
    if c in df.columns
]
lignes_cat = []
for col in cols_cat:
    table = pd.crosstab(df[col].fillna("MANQUANT"), y)
    chi2, p_val, _, _ = chi2_contingency(table)
    lignes_cat.append({
        "Variable": col,
        "Chi2": round(chi2, 1),
        "V_Cramer": round(cramers_v(table), 4),
        "p_value": f"{p_val:.2e}",
    })

print("\n=== Liaisons variables catégorielles ===")
print(pd.DataFrame(lignes_cat).sort_values("V_Cramer", ascending=False).to_string(index=False))

# Variables numériques -> Mann-Whitney U + corrélation de Spearman
cols_num = [
    c for c in [
        COL_VELOS, "velos_lag_1", "velos_lag_2", "velos_lag_4",
        "velos_moy_1h", "capacity", "docks_available", "meteo_temp_c", "meteo_rr1_mm",
    ]
    if c in df.columns
]
lignes_num = []
for col in cols_num:
    masque = df[col].notna() & y.notna()
    s_x = df.loc[masque, col]
    s_y = y.loc[masque]
    _, p_u = mannwhitneyu(s_x[s_y == 1], s_x[s_y == 0], alternative="two-sided")
    rho, p_rho = spearmanr(s_x, s_y)
    lignes_num.append({
        "Variable": col,
        "Spearman_rho": round(float(rho), 4) if pd.notna(rho) else np.nan,
        "Abs_rho": round(abs(float(rho)), 4) if pd.notna(rho) else np.nan,
        "p_value": f"{min(p_u, p_rho):.2e}",
    })

print("\n=== Liaisons variables numériques ===")
print(pd.DataFrame(lignes_num).sort_values("Abs_rho", ascending=False).to_string(index=False))

########################################
# Préparation et découpage chronologique
########################################

cols_meteo = [c for c in ["meteo_temp_c", "meteo_rr1_mm"] if c in df.columns and df[c].notna().any()]

features_num = (
    ["depart_impossible", COL_VELOS, "velos_lag_1", "velos_lag_2", "velos_lag_4", "velos_moy_1h", "est_weekend"]
    + [c for c in ["docks_available"] if c in df.columns]
    + cols_meteo
)
features_cat = [c for c in ["commune", "is_renting", "heure", "jour_semaine"] if c in df.columns]
features = features_num + features_cat

preproc_dense = ColumnTransformer(
    transformers=[
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), features_num),
        (
            "cat",
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            features_cat,
        ),
    ],
    remainder="drop",
)

preproc_arbres = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), features_num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), features_cat),
    ],
    remainder="drop",
)

t_min, t_max = df["collected_at_paris"].min(), df["collected_at_paris"].max()
t1 = t_min + (t_max - t_min) * 0.70
t2 = t_min + (t_max - t_min) * 0.85

print(
    "\nTailles brutes -> Train :", (df["collected_at_paris"] < t1).sum(),
    "| Val :", ((df["collected_at_paris"] >= t1) & (df["collected_at_paris"] < t2)).sum(),
    "| Test :", (df["collected_at_paris"] >= t2).sum(),
)


def preparer_cible(data: pd.DataFrame, horizon_min: int, tolerance_min: int = 2) -> pd.DataFrame:
    """Construit la cible future à horizon exact (gère les trous de collecte)."""
    pas = horizon_min // 15
    d = data.sort_values(["station_code", "collected_at_utc"]).copy()
    grp = d.groupby("station_code")
    d["cible"] = grp["depart_impossible"].shift(-pas)
    d["ts_cible"] = grp["collected_at_utc"].shift(-pas)
    ecart_min = (d["ts_cible"] - d["collected_at_utc"]).dt.total_seconds() / 60.0
    masque_valide = d["cible"].notna() & (ecart_min.sub(horizon_min).abs() <= tolerance_min)
    return d.loc[masque_valide].copy()


def _meilleur_seuil_f1(y_val, probas_val, seuils=None) -> dict:
    if seuils is None:
        seuils = np.linspace(0.1, 0.9, 17)
    resultats = []
    for s in seuils:
        pred_s = (probas_val >= s).astype(int)
        resultats.append({
            "Seuil_opt": round(float(s), 2),
            "Précision_opt": round(precision_score(y_val, pred_s, zero_division=0), 3),
            "Rappel_opt": round(recall_score(y_val, pred_s, zero_division=0), 3),
            "F1_opt": round(f1_score(y_val, pred_s, zero_division=0), 3),
        })
    return max(resultats, key=lambda r: r["F1_opt"])


def _mesurer_modele(nom, horizon_min, y_val, y_pred, y_proba=None, params_txt="défaut", info_seuil=None) -> dict:
    ligne = {
        "Horizon": f"{horizon_min} min",
        "Modèle": nom,
        "Params_opt": params_txt,
        "PR-AUC": round(average_precision_score(y_val, y_proba), 3) if y_proba is not None else np.nan,
        "Précision_0.5": round(precision_score(y_val, y_pred, zero_division=0), 3),
        "Rappel_0.5": round(recall_score(y_val, y_pred, zero_division=0), 3),
        "F1_0.5": round(f1_score(y_val, y_pred, zero_division=0), 3),
    }
    if info_seuil:
        ligne.update(info_seuil)
    return ligne


###################################
# 1. Modèles avec paramètres défaut
###################################

def evaluer_horizon_model_default(data: pd.DataFrame, horizon_min: int) -> pd.DataFrame:
    d = preparer_cible(data, horizon_min)
    y_all = d["cible"].astype(int)

    masque_train = d["collected_at_paris"] < t1
    masque_val = (d["collected_at_paris"] >= t1) & (d["collected_at_paris"] < t2)
    X_train, y_train = d.loc[masque_train, features], y_all.loc[masque_train]
    X_val, y_val = d.loc[masque_val, features], y_all.loc[masque_val]

    modeles = {
        "Classe majoritaire": None,
        "Persistance": None,
        "GaussianNB": Pipeline([("prep", preproc_dense), ("clf", GaussianNB())]),
        "KNeighborsClassifier": Pipeline([("prep", preproc_dense), ("clf", KNeighborsClassifier(n_jobs=-1))]),
        "Arbre (DecisionTree)": Pipeline([("prep", preproc_arbres), ("clf", DecisionTreeClassifier(random_state=42))]),
        "Forêt (RandomForest)": Pipeline([("prep", preproc_arbres), ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))]),
        "HistGradientBoosting": Pipeline([("prep", preproc_arbres), ("clf", HistGradientBoostingClassifier(random_state=42))]),
    }

    lignes = []
    for nom, modele in modeles.items():
        if nom == "Classe majoritaire":
            y_pred = pd.Series(0, index=y_val.index)
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, y_pred))
        elif nom == "Persistance":
            y_pred = d.loc[masque_val, "depart_impossible"]
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, y_pred))
        else:
            modele.fit(X_train, y_train)
            probas_val = modele.predict_proba(X_val)[:, 1]
            info_seuil = _meilleur_seuil_f1(y_val, probas_val)
            y_pred = (probas_val >= 0.5).astype(int)
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, y_pred, probas_val, "défaut", info_seuil))

    return pd.DataFrame(lignes)


comp_default = pd.concat(
    [evaluer_horizon_model_default(df, 30), evaluer_horizon_model_default(df, 60)],
    ignore_index=True,
).sort_values(["Horizon", "PR-AUC"], ascending=[True, False], na_position="last")
print("\n=== Modèles par défaut (validation) ===")
print(comp_default.to_string(index=False))


####################################
# 2. Optimisation KNN et Arbres
####################################

VALEURS_K = [10, 15, 20, 25, 30, 35]
MAX_DEPTHS_ARBRE_PETIT = [2, 4, 6, 8, 10]
CCP_ALPHAS_ARBRE = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]


def _optimiser_knn(weights: str, X_train, y_train, X_val, y_val, horizon_min: int):
    meilleur_score, meilleur_pipe, meilleur_params = -1.0, None, ""
    historique = []
    for k in VALEURS_K:
        pipe = Pipeline([
            ("prep", preproc_dense),
            ("clf", KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=-1)),
        ])
        pipe.fit(X_train, y_train)
        score = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
        historique.append({"Horizon": f"{horizon_min} min", "weights": weights, "n_neighbors": k, "PR_AUC": score})
        if score > meilleur_score:
            meilleur_score, meilleur_pipe = score, pipe
            meilleur_params = f"n_neighbors={k}, weights={weights}"
    return meilleur_pipe, meilleur_params, historique


def _optimiser_arbre(criterion: str, X_train, y_train, X_val, y_val, horizon_min: int):
    meilleur_score, meilleur_pipe, meilleur_params = -1.0, None, ""
    historique = []
    for depth in MAX_DEPTHS_ARBRE_PETIT:
        for alpha in CCP_ALPHAS_ARBRE:
            pipe = Pipeline([
                ("prep", preproc_arbres),
                ("clf", DecisionTreeClassifier(criterion=criterion, max_depth=depth, ccp_alpha=alpha, random_state=42)),
            ])
            pipe.fit(X_train, y_train)
            score = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
            historique.append({
                "Horizon": f"{horizon_min} min", "criterion": criterion,
                "max_depth": depth, "ccp_alpha": alpha, "PR_AUC": score,
            })
            if score > meilleur_score:
                meilleur_score, meilleur_pipe = score, pipe
                meilleur_params = f"criterion={criterion}, max_depth={depth}, ccp_alpha={alpha}"
    return meilleur_pipe, meilleur_params, historique


def evaluer_horizon_kppv_arbre_opti(data: pd.DataFrame, horizon_min: int):
    d = preparer_cible(data, horizon_min)
    y_all = d["cible"].astype(int)
    masque_train = d["collected_at_paris"] < t1
    masque_val = (d["collected_at_paris"] >= t1) & (d["collected_at_paris"] < t2)
    X_train, y_train = d.loc[masque_train, features], y_all.loc[masque_train]
    X_val, y_val = d.loc[masque_val, features], y_all.loc[masque_val]

    knn_u_pipe, knn_u_params, h_knn_u = _optimiser_knn("uniform", X_train, y_train, X_val, y_val, horizon_min)
    knn_d_pipe, knn_d_params, h_knn_d = _optimiser_knn("distance", X_train, y_train, X_val, y_val, horizon_min)
    arb_g_pipe, arb_g_params, h_arb_g = _optimiser_arbre("gini", X_train, y_train, X_val, y_val, horizon_min)
    arb_e_pipe, arb_e_params, h_arb_e = _optimiser_arbre("entropy", X_train, y_train, X_val, y_val, horizon_min)
    arb_l_pipe, arb_l_params, h_arb_l = _optimiser_arbre("log_loss", X_train, y_train, X_val, y_val, horizon_min)

    historiques = {
        "knn": pd.DataFrame(h_knn_u + h_knn_d),
        "arbre": pd.DataFrame(h_arb_g + h_arb_e + h_arb_l),
    }

    nb_pipe = Pipeline([("prep", preproc_dense), ("clf", GaussianNB())])
    nb_pipe.fit(X_train, y_train)

    modeles = {
        "Classe majoritaire": (None, "défaut"),
        "Persistance": (None, "défaut"),
        "GaussianNB": (nb_pipe, "défaut"),
        "KNeighborsClassifier_unif": (knn_u_pipe, knn_u_params),
        "KNeighborsClassifier_dist": (knn_d_pipe, knn_d_params),
        "Arbre_gini (DecisionTree)": (arb_g_pipe, arb_g_params),
        "Arbre_entropy (DecisionTree)": (arb_e_pipe, arb_e_params),
        "Arbre_loss (DecisionTree)": (arb_l_pipe, arb_l_params),
    }

    lignes = []
    for nom, (modele, params_txt) in modeles.items():
        if nom == "Classe majoritaire":
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, pd.Series(0, index=y_val.index)))
        elif nom == "Persistance":
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, d.loc[masque_val, "depart_impossible"]))
        else:
            probas_val = modele.predict_proba(X_val)[:, 1]
            info_seuil = _meilleur_seuil_f1(y_val, probas_val)
            y_pred = (probas_val >= 0.5).astype(int)
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, y_pred, probas_val, params_txt, info_seuil))

    return pd.DataFrame(lignes), historiques


comp_30_ka, hist_30_ka = evaluer_horizon_kppv_arbre_opti(df, 30)
comp_60_ka, hist_60_ka = evaluer_horizon_kppv_arbre_opti(df, 60)

tableau_kppv_arbre = pd.concat([comp_30_ka, comp_60_ka], ignore_index=True).sort_values(
    ["Horizon", "PR-AUC"], ascending=[True, False], na_position="last"
)
print("\n=== Modèles KNN et Arbres optimisés (validation) ===")
print(tableau_kppv_arbre.to_string(index=False))
tableau_kppv_arbre.to_csv("tableau_synthese_kppv_arbre_opti.csv", index=False)


#################################################
# 3. Optimisation RandomForest et HistGradientBoosting
#################################################

MAX_DEPTHS_ENSEMBLE = [10, 12, 14, 16]


def _optimiser_rf(X_train, y_train, X_val, y_val, horizon_min: int):
    meilleur_score, meilleur_pipe, meilleur_params = -1.0, None, ""
    historique = []
    for depth in MAX_DEPTHS_ENSEMBLE:
        for alpha in CCP_ALPHAS_ARBRE:
            pipe = Pipeline([
                ("prep", preproc_arbres),
                ("clf", RandomForestClassifier(
                    n_estimators=300, max_depth=depth, ccp_alpha=alpha, random_state=42, n_jobs=-1
                )),
            ])
            pipe.fit(X_train, y_train)
            score = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
            historique.append({
                "Horizon": f"{horizon_min} min", "Modèle": "Forêt (RandomForest)",
                "max_depth": depth, "reg_param": alpha, "PR_AUC": score,
            })
            if score > meilleur_score:
                meilleur_score, meilleur_pipe = score, pipe
                meilleur_params = f"n_estimators=300, max_depth={depth}, ccp_alpha={alpha}"
    return meilleur_pipe, meilleur_params, historique


def _optimiser_hgb(X_train, y_train, X_val, y_val, horizon_min: int):
    meilleur_score, meilleur_pipe, meilleur_params = -1.0, None, ""
    historique = []
    for depth in MAX_DEPTHS_ENSEMBLE:
        for l2_reg in CCP_ALPHAS_ARBRE:
            pipe = Pipeline([
                ("prep", preproc_arbres),
                ("clf", HistGradientBoostingClassifier(
                    max_depth=depth, l2_regularization=l2_reg, max_iter=300, random_state=42
                )),
            ])
            pipe.fit(X_train, y_train)
            score = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
            historique.append({
                "Horizon": f"{horizon_min} min", "Modèle": "HistGradientBoosting",
                "max_depth": depth, "reg_param": l2_reg, "PR_AUC": score,
            })
            if score > meilleur_score:
                meilleur_score, meilleur_pipe = score, pipe
                meilleur_params = f"max_iter=300, max_depth={depth}, l2_regularization={l2_reg}"
    return meilleur_pipe, meilleur_params, historique


def evaluer_horizon_foret_boost(data: pd.DataFrame, horizon_min: int):
    d = preparer_cible(data, horizon_min)
    y_all = d["cible"].astype(int)
    masque_train = d["collected_at_paris"] < t1
    masque_val = (d["collected_at_paris"] >= t1) & (d["collected_at_paris"] < t2)
    X_train, y_train = d.loc[masque_train, features], y_all.loc[masque_train]
    X_val, y_val = d.loc[masque_val, features], y_all.loc[masque_val]

    rf_pipe, rf_params, hist_rf = _optimiser_rf(X_train, y_train, X_val, y_val, horizon_min)
    hgb_pipe, hgb_params, hist_hgb = _optimiser_hgb(X_train, y_train, X_val, y_val, horizon_min)
    df_hist = pd.DataFrame(hist_rf + hist_hgb)

    modeles = {
        "Classe majoritaire": (None, "défaut"),
        "Persistance": (None, "défaut"),
        "Forêt (RandomForest)": (rf_pipe, rf_params),
        "HistGradientBoosting": (hgb_pipe, hgb_params),
    }

    lignes = []
    for nom, (modele, params_txt) in modeles.items():
        if nom == "Classe majoritaire":
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, pd.Series(0, index=y_val.index)))
        elif nom == "Persistance":
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, d.loc[masque_val, "depart_impossible"]))
        else:
            probas_val = modele.predict_proba(X_val)[:, 1]
            info_seuil = _meilleur_seuil_f1(y_val, probas_val)
            y_pred = (probas_val >= 0.5).astype(int)
            lignes.append(_mesurer_modele(nom, horizon_min, y_val, y_pred, probas_val, params_txt, info_seuil))

    return pd.DataFrame(lignes), df_hist


comp_30_fb, hist_30_fb = evaluer_horizon_foret_boost(df, 30)
comp_60_fb, hist_60_fb = evaluer_horizon_foret_boost(df, 60)

tableau_fb = pd.concat([comp_30_fb, comp_60_fb], ignore_index=True).sort_values(
    ["Horizon", "PR-AUC"], ascending=[True, False], na_position="last"
)

print("\n=== Modèles Forêt et Boosting optimisés (validation) ===")
print(tableau_fb.to_string(index=False))
tableau_fb.to_csv("tableau_validation_30_60_rf_hgb.csv", index=False)



table_30min=pd.DataFrame(
    {
        "Modèle horizon 30 min":pd.Series(["Persistance","K-PVV (uniform)","K-PVV (distance)", "Arbre (gini)", "Arbre (Entropy)", "Arbre (loss)","RandomForest","HistGradientBoosting"],dtype="string"),
        "Params_opti":pd.Series(["NaN","n_neighboors=35, weights=uniform", "n_neighbors=35, weights=distance","criterion=gini, max_depth=6, ccp_alpha=0.0","criterion=entropy, max_depth=8, ccp_alpha=0.0","criterion=log_loss, max_depth=8, ccp_alpha=0.0","n_estimators=300, max_depth=12, ccp_alpha=0.0","max_iter=300, max_depth=10, l2_regularization=0.01"],dtype="string"),
        "seuil_opti":np.array([000,0.35,0.35,0.40,0.40,0.40,0.35,0.35],dtype="float64"),
        "Rappel":np.array([0.752,0.762,0.762,0.779,0.765,0.765,0.802,0.809],dtype="float64"),
        "Précision":np.array([0.752,0.730,0.744,0.740,0.755,0.755,0.729,0.722],dtype="float64"),
        "PR-AUC":np.array([000,0.795,0.787,0.823,0.828,0.828,0.842,0.844],dtype="float64"),
        "F1":np.array([0.752,0.753,0.746,0.759,0.760,0.760,0.764,0.763],dtype="float64")
    }
)


# 1. Repérer la ligne de référence (ex. "Persistance")
est_baseline = table_30min["Modèle horizon 30 min"] == "Persistance"
baseline = table_30min[est_baseline]

# 2. Trier les autres modèles par F1 décroissant
autres = table_30min[~est_baseline].sort_values(
    by="F1",
    ascending=False,
    na_position="last",
)

# 3. Reconstruire le tableau avec un index propre
table_30min_triee = pd.concat([baseline, autres], ignore_index=True)
table_30min_triee

table_60min=pd.DataFrame(
    {
        "Modèle horizon 60 min":pd.Series(["Persistance","K-PVV (uniform)","K-PVV (distance)", "Arbre (gini)", "Arbre (Entropy)", "Arbre (loss)","RandomForest","HistGradientBoosting"],dtype="string"),
        "Params_opti":pd.Series(["NaN","n_neighboors=35, weights=uniform", "n_neighbors=35, weights=distance","criterion=gini, max_depth=6, ccp_alpha=0.0","criterion=entropy, max_depth=8, ccp_alpha=0.0","criterion=log_loss, max_depth=8, ccp_alpha=0.0","n_estimators=300, max_depth=14, ccp_alpha=0.0","max_iter=300, max_depth=14, l2_regularization=0.01"],dtype="string"),
        "seuil_opti":np.array([000,0.30,0.30,0.30,0.35,0.35,0.30,0.35],dtype="float64"),
        "Rappel":np.array([0.687,0.723,0.722,0.736,0.734,0.734,0.756,0.730],dtype="float64"),
        "Précision":np.array([0.687,0.647,0.634,0.656,0.655,0.655,0.651,0.674],dtype="float64"),
        "PR-AUC":np.array([000,0.722,0.709,0.751,0.752,0.752,0.760,0.769],dtype="float64"),
        "F1":np.array([0.687,0.683,0.675,0.694,0.692,0.692,0.700,0.701],dtype="float64")
    }
)

table_60min_trie = pd.concat(
    [
        table_60min.iloc[[0]],
        table_60min.iloc[1:].sort_values(by="F1", ascending=False, na_position="last"),
    ],
    ignore_index=True,
)

table_60min_trie


#################################################
# 4. Évaluation finale sur le jeu de TEST (1 fois)
#################################################

def evaluer_sur_test(data: pd.DataFrame, horizon_min: int, clf, seuil: float, nom_modele: str) -> None:
    """Ré-entraîne le modèle retenu sur train+val et évalue sur test."""
    d = preparer_cible(data, horizon_min)
    y_all = d["cible"].astype(int)
    masque_trainval = d["collected_at_paris"] < t2
    masque_test = d["collected_at_paris"] >= t2

    X_tv, y_tv = d.loc[masque_trainval, features], y_all.loc[masque_trainval]
    X_test, y_test = d.loc[masque_test, features], y_all.loc[masque_test]

    pipe = Pipeline([("prep", preproc_arbres), ("clf", clf)])
    pipe.fit(X_tv, y_tv)
    probas_test = pipe.predict_proba(X_test)[:, 1]
    preds_test = (probas_test >= seuil).astype(int)

    print(f"\n=== TEST FINAL — {nom_modele} (horizon {horizon_min} min, seuil={seuil}) ===")
    print("PR-AUC :", round(average_precision_score(y_test, probas_test), 3))
    print("Matrice de confusion :\n", confusion_matrix(y_test, preds_test))
    print(classification_report(y_test, preds_test, digits=3, zero_division=0))


evaluer_sur_test(
    df,
    horizon_min=30,
    clf=RandomForestClassifier(n_estimators=300, max_depth=12, ccp_alpha=0, random_state=42),
    seuil=0.35,
    nom_modele="RandomForest",
)
evaluer_sur_test(
    df,
    horizon_min=60,
    clf=HistGradientBoostingClassifier(max_iter=300, max_depth=14, l2_regularization=0.01, random_state=42),
    seuil=0.35,
    nom_modele="HistGradientBoosting",
)

def evaluer_baselines_sur_test(data: pd.DataFrame, horizon_min: int) -> pd.DataFrame:
    """Évalue classe majoritaire et persistance sur le même jeu de test que evaluer_sur_test."""
    d = preparer_cible(data, horizon_min)
    y_all = d["cible"].astype(int)
    masque_trainval = d["collected_at_paris"] < t2
    masque_test = d["collected_at_paris"] >= t2

    y_tv = y_all.loc[masque_trainval]
    y_test = y_all.loc[masque_test]

    # Classe majoritaire apprise sur train+val (sans fuite du test)
    classe_maj = int(y_tv.mode().iloc[0])
    preds_maj = pd.Series(classe_maj, index=y_test.index)

    # Persistance : état courant (depart_impossible à t) reconduit à t + horizon_min
    preds_pers = d.loc[masque_test, "depart_impossible"].astype(int)

    lignes = []
    for nom, preds in [
        ("Classe majoritaire", preds_maj),
        ("Persistance", preds_pers),
    ]:
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        vn, fp, fn, vp = cm.ravel()
        lignes.append({
            "Horizon": f"{horizon_min} min",
            "Modèle": nom,
            "Support": len(y_test),
            "Précision_1": round(precision_score(y_test, preds, pos_label=1, zero_division=0), 3),
            "Rappel_1": round(recall_score(y_test, preds, pos_label=1, zero_division=0), 3),
            "F1_1": round(f1_score(y_test, preds, pos_label=1, zero_division=0), 3),
            "VN": int(vn),
            "FP": int(fp),
            "FN": int(fn),
            "VP": int(vp),
        })
        print(f"\n=== TEST BASELINE — {nom} (horizon {horizon_min} min) ===")
        print("Matrice de confusion :\n", cm)
        print(classification_report(y_test, preds, digits=3, zero_division=0))

    return pd.DataFrame(lignes)


df_baselines_test = pd.concat(
    [evaluer_baselines_sur_test(df, 30), evaluer_baselines_sur_test(df, 60)],
    ignore_index=True,
)
print("\n=== Récapitulatif baselines sur TEST ===")
print(df_baselines_test.to_string(index=False))


table_60min_test=pd.DataFrame(
    {
        "Modèle horizon 60 min":pd.Series(["Classe majoritaire","Persistance","HistGradientBoosting"],dtype="string"),
        "F1":np.array([0,0.657,0.678],dtype="float64"),
        "Rappel":np.array([0,0.659,0.710],dtype="float64"),
        "Précision":np.array([0,0.655,0.649],dtype="float64"),
        "PR-AUC":np.array([0,0,0.741],dtype="float64"),
        "VN":np.array([43397,41286,41065],dtype="float64"),
        "FP":np.array([0,2111,2332],dtype="float64"),
        "FN":np.array([6083,2075,1766],dtype="float64"),
        "VP":np.array([0,4008,4317],dtype="float64"),
        "Accuracy":np.array([0.877,0.915,0.917],dtype="float64")
    }
)

table_30min_test=pd.DataFrame(
    {
        "Modèle horizon 30 min test":pd.Series(["Classe majoritaire","Persistance","RandomForest"],dtype="string"),
        "F1":np.array([0,0.728,0.741],dtype="float64"),
        "Rappel":np.array([0,0.729,0.784],dtype="float64"),
        "Précision":np.array([0,0.727,0.703],dtype="float64"),
        "PR-AUC":np.array([0,0,0.813],dtype="float64"),
        "VN":np.array([43908,42222,41867],dtype="float64"),
        "FP":np.array([0,1686,2041],dtype="float64"),
        "FN":np.array([6152,1667,1330],dtype="float64"),
        "VP":np.array([0,4485,4822],dtype="float64"),
        "Accuracy":np.array([0.877,0.933,0.933],dtype="float64")
    }
)

print(table_30min_test)
print(table_60min_test)
