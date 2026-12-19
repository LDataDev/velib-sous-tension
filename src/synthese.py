"""Étape 6 : génère resultats.md depuis resultats.json."""
import json
import pandas as pd

# Lecture du fichier de résultats
with open("resultats.json") as f:
    data = json.load(f)

# On retire les clés internes (préfixées par _)
data = {k: v for k, v in data.items() if not k.startswith("_")}

df = pd.DataFrame(data).T

# On garde uniquement les colonnes utiles
# (F1 contient le meilleur F1 après recherche de seuil)
cols = ["rappel", "précision", "F1", "AUPRC", "temps_s"]
cols = [c for c in cols if c in df.columns]
df = df[cols]

# Écriture du fichier markdown
with open("resultats.md", "w") as f:
    f.write("# Résultats du projet Vélib' — Départ impossible\n\n")
    f.write(df.round(3).to_markdown())
    f.write("\n")

print("resultats.md généré à partir de resultats.json.")
print(df.round(3).to_markdown())