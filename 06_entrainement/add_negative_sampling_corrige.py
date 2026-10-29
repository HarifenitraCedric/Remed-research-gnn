import torch
from torch_geometric.data import HeteroData
import torch.nn.functional as F
import random

# 1. Charger le vrai graphe propre validé (2228 arêtes)
data = torch.load('graphe_heterogene_complet.pt', weights_only=False)

edge_type = ('medicament', 'interagit_avec', 'medicament')
edge_index = data[edge_type].edge_index  # forme [2, 2228]
edge_attr = data[edge_type].edge_attr    # forme [2228, 4] (One-Hot d'origine)

num_meds = data['medicament'].num_nodes

# 2. Créer un ensemble des paires positives existantes pour éviter les doublons
positifs_set = set()
for i in range(edge_index.size(1)):
    u = edge_index[0, i].item()
    v = edge_index[1, i].item()
    positifs_set.add(tuple(sorted((u, v))))

# 3. Échantillonnage Négatif (Ratio 1:1 -> 2228 négatifs)
num_positifs = edge_index.size(1)
negatifs_paires = []

print("Génération des échantillons négatifs...")
while len(negatifs_paires) < num_positifs:
    u = random.randint(0, num_meds - 1)
    v = random.randint(0, num_meds - 1)
    if u == v:
        continue
    paire = tuple(sorted((u, v)))
    if paire not in positifs_set and paire not in negatifs_paires:
        negatifs_paires.append(paire)

# 4. Expansion et formatage propre en 5 dimensions (One-Hot)
# Les positifs passent de 4 à 5 colonnes en ajoutant un 0 à la fin
pos_edge_attr_padded = F.pad(edge_attr, (0, 1), value=0.0) # Forme [2228, 5]

# Construction des index négatifs
neg_edge_index = torch.tensor([[p[0], p[1]] for p in negatifs_paires], dtype=torch.long).t()

# Construction des attributs négatifs (Classe 4 active -> [0, 0, 0, 0, 1])
neg_edge_attr = torch.zeros((len(negatifs_paires), 5), dtype=edge_attr.dtype)
neg_edge_attr[:, 4] = 1.0  # La 5e colonne correspond à "aucune_interaction"

# 5. Concaténation des positifs et des négatifs
new_edge_index = torch.cat([edge_index, neg_edge_index], dim=1)
new_edge_attr = torch.cat([pos_edge_attr_padded, neg_edge_attr], dim=0)

# 6. Mettre à jour le graphe HeteroData
data[edge_type].edge_index = new_edge_index
data[edge_type].edge_attr = new_edge_attr

print(f"Graphe enrichi avec succès !")
print(f"Nouvelle forme de edge_attr : {data[edge_type].edge_attr.shape}")
print(f"Nouvelles arêtes totales : {data[edge_type].edge_index.size(1)} (Attendu : 4456)")

# 7. Sauvegarder le nouveau graphe propre enrichi
torch.save(data, 'graphe_heterogene_complet_avec_negatifs.pt')