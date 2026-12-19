"""Étape 3 : références (classe majoritaire + persistance)."""
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from utils import scores, log_resultat

Path("figures").mkdir(exist_ok=True)

# Chargement du jeu avec features et découpage
d = pd.read_pickle("d.pkl")
t_min, t_max = d["collected_at_utc"].min(), d["collected_at_utc"].max()
span = t_max - t_min
cut_train = t_min + 0.70 * span
cut_val   = t_min + 0.85 * span
m_train = d["collected_at_utc"] < cut_train
m_val   = (d["collected_at_utc"] >= cut_train) & (d["collected_at_utc"] < cut_val)
y_tr, y_va = d.loc[m_train, "y_30"], d.loc[m_val, "y_30"]

# Référence 1 : classe majoritaire (toujours 0)
pred_maj_va = pd.Series(0, index=y_va.index)
scores_maj = scores(y_va, pred_maj_va)
print("majoritaire val :", scores_maj)

# Référence 2 : persistance (l'état futur = l'état courant) 
# On prédit 1 si bikes_available < 2 maintenant, 0 sinon.
# Le score continu pour l'AUPRC est -bikes_available (plus c'est bas, plus c'est positif)
pers_va = (d.loc[m_val, "bikes_available"] < 2).astype(int)
score_va = -d.loc[m_val, "bikes_available"]
scores_pers = scores(y_va, pers_va, score_va)
print("persistance val :", scores_pers)

# Log des résultats dans resultats.json
log_resultat("Majoritaire", {**scores_maj, "temps_s": 0.0})
log_resultat("Persistance", {**scores_pers, "temps_s": 0.0})

# Graphique comparatif des deux références
refs = {"Majoritaire": {"F1": scores_maj["F1"], "AUPRC": scores_maj.get("AUPRC", 0.0)},
        "Persistance": {"F1": scores_pers["F1"], "AUPRC": scores_pers["AUPRC"]}}
df_refs = pd.DataFrame(refs).T
fig, ax = plt.subplots(figsize=(5, 3))
df_refs.plot(kind="bar", ax=ax, color=["steelblue", "orange"])
ax.set_title("Références — validation")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/references.png", dpi=120)
plt.close()