import torch
from torch_geometric.data import HeteroData
import random

# 1. Charger ton graphe existant (ajuste le chemin selon ton arborescence, par exemple le dossier ou le fichier .pt)
# Si c'est un dossier PyG sérialisé :
data = torch.load('graphe_heterogene_complet.pt', weights_only=False)
# Ou si tu charges un fichier .pt direct :
# data = torch.load('graphe_heterogene_complet.pt')

# Supposons que ton edge_type d'interaction est ('medicament', 'interagit_avec', 'medicament')
edge_type = ('medicament', 'interagit_avec', 'medicament')
edge_index = data[edge_type].edge_index  # forme [2, num_interactions_positives]
edge_attr = data[edge_type].edge_attr    # les labels de gravité actuels (0, 1, 2, 3)

# 2. Récupérer tous les identifiants de médicaments disponibles dans le graphe
num_meds = data['medicament'].num_nodes

# 3. Créer un ensemble des paires positives existantes pour éviter les doublons
positifs_set = set()
for i in range(edge_index.size(1)):
    u = edge_index[0, i].item()
    v = edge_index[1, i].item()
    positifs_set.add(tuple(sorted((u, v))))

# 4. Échantillonnage Négatif (Ratio 1:1 par défaut)
num_positifs = edge_index.size(1)
negatifs_paires = []

while len(negatifs_paires) < num_positifs:
    u = random.randint(0, num_meds - 1)
    v = random.randint(0, num_meds - 1)
    if u == v:
        continue
    paire = tuple(sorted((u, v)))
    if paire not in positifs_set and paire not in negatifs_paires:
        negatifs_paires.append(paire)

# 5. Construire les nouveaux tenseurs incluant la 5e classe
# Les positifs gardent leurs labels d'origine (0 à 3)
# Les négatifs se voient attribuer la nouvelle classe "4" (Aucune interaction)
new_edge_indices = []
new_edge_attrs = []

# Ajouter les positifs
new_edge_indices.append(edge_index)
new_edge_attrs.append(edge_attr)

# Créer le tenseur pour les négatifs
neg_edge_index = torch.tensor([[p[0], p[1]] for p in negatifs_paires], dtype=torch.long).t()
# Si edge_attr est en 2D (ex: shape [N, 1] ou [N, num_features]), on ajuste la forme des négatifs
if edge_attr.ndim > 1:
    neg_edge_attr = torch.full((len(negatifs_paires), edge_attr.size(1)), 4, dtype=edge_attr.dtype)
else:
    neg_edge_attr = torch.full((len(negatifs_paires),), 4, dtype=edge_attr.dtype)  # 4 = Aucune interaction

new_edge_indices.append(neg_edge_index)
new_edge_attrs.append(neg_edge_attr)

# 6. Mettre à jour le graphe HeteroData
data[edge_type].edge_index = torch.cat(new_edge_indices, dim=1)
data[edge_type].edge_attr = torch.cat(new_edge_attrs, dim=0)

print(f"Graphe mis à jour avec succès ! Nouvelles arêtes totales : {data[edge_type].edge_index.size(1)}")

# 7. Sauvegarder ton nouveau graphe enrichi
torch.save(data, 'graphe_heterogene_complet_avec_negatifs.pt')
