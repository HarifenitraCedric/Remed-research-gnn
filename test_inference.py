import json
import torch

# Chargement du JSON de mapping
with open("mappings_remed.json", "r", encoding="utf-8") as f:
    mappings = json.load(f)

med_to_idx_json = mappings["med_to_idx"]

# Chargement du graphe
data = torch.load("graphe_heterogene_complet.pt", weights_only=False)
med_to_idx_graph = data["medicament"].mapping_cis_to_idx

# Comparaison stricte
assert med_to_idx_json == med_to_idx_graph, "❌ ERREUR : Le mapping du JSON et celui du graphe divergent encore !"
print("✓ SUCCÈS : Le mapping du JSON est 100% identique à l'attribut interne du graphe.")