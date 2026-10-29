import torch

# Charger le fichier que tu penses être le bon
data = torch.load("graphe_heterogene_complet.pt", weights_only=False)
rel = ("medicament", "interagit_avec", "medicament")
attr = data[rel].edge_attr

print("--- VÉRIFICATION DU FICHIER ---")
print("Forme de edge_attr :", attr.shape)

labels = torch.argmax(attr, dim=-1)
class_0_count = (labels == 0).sum().item()
total_edges = attr.shape[0]

print(f"Total des arêtes : {total_edges}")
print(f"Nombre d'éléments en classe 0 : {class_0_count}")

# Condition de validation stricte
if total_edges == 2228 and class_0_count == 988:
    print(
        "\n✅ SUCCÈS : C'est le BON fichier propre (état d'origine non contaminé)."
    )
else:
    print(
        "\n❌ ATTENTION : Ce n'est pas le bon fichier (il contient des traces de contamination ou d'anciens négatifs)."
    )