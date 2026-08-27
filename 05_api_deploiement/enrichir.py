import requests
import torch
from torch_geometric.data import HeteroData

# 1. Récupération des données depuis l'API Symfony
response = requests.get('http://localhost:8000/api/ordonnances/gnn/co-expositions')
data_json = response.json()

nodes_dict = data_json['nodes']
edges_list = data_json['edges']

# 2. Construction des features d'arêtes (PDC & Co-occurrences)
edge_features = []
edge_indices = []

# Mapping local pour réindexer les med_id de 0 à N-1
med_id_to_idx = {int(med_id): i for i, med_id in enumerate(nodes_dict.keys())}

for edge in edges_list:
    src = med_id_to_idx.get(edge['source_med_id'])
    dst = med_id_to_idx.get(edge['target_med_id'])
    
    if src is not None and dst is not None:
        # Paires bidirectionnelles pour le graphe
        edge_indices.append([src, dst])
        # Poids d'arête : [PDC / overlap_days, cooccurrences]
        edge_features.append([float(edge['overlap_days']), float(edge['cooccurrences'])])

edge_index_tensor = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
edge_attr_tensor = torch.tensor(edge_features, dtype=torch.float)

print(f"Graphe prêt : {len(nodes_dict)} nœuds, {edge_index_tensor.shape[1]} arêtes construites avec caractéristiques PDC.")