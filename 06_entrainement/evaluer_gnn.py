import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero
import numpy as np
from sklearn.metrics import f1_score, classification_report

# 1. Charger le graphe propre enrichi
print("Chargement du graphe...")
data = torch.load('graphe_heterogene_complet_avec_negatifs.pt', weights_only=False)
edge_type = ('medicament', 'interagit_avec', 'medicament')

# Extraire les arêtes et les labels (convertir le one-hot en indices de classes 0 à 4)
edge_index = data[edge_type].edge_index
edge_attr = data[edge_type].edge_attr
labels = torch.argmax(edge_attr, dim=-1)

num_edges = edge_index.size(1)
print(f"Total arêtes à évaluer : {num_edges}")

# 2. Définition d'un modèle GNN simple (GraphSAGE) pour la classification d'arêtes
class GNNEdgeClassifier(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels, num_nodes):
        super().__init__()
        # Embedding initial pour les médicaments
        self.node_emb = torch.nn.Embedding(num_nodes, hidden_channels)
        
        # Couches de convolutions hétérogènes (GraphSAGE)
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), hidden_channels)
        
        # Classifieur d'arêtes (fusionne les embeddings source + destination -> 5 classes)
        self.lin = torch.nn.Linear(hidden_channels * 2, out_channels)

    def forward(self, x_dict, edge_index_dict):
        # Utiliser les embeddings appris comme features initiales
        x = {'medicament': self.node_emb(torch.arange(data['medicament'].num_nodes, device=edge_index.device))}
        
        # Propagation GNN
        x['medicament'] = self.conv1(x['medicament'], edge_index_dict[edge_type])
        x['medicament'] = F.relu(x['medicament'])
        x['medicament'] = self.conv2(x['medicament'], edge_index_dict[edge_type])
        
        return x

    def decode(self, z, edge_index):
        # Concaténer les embeddings des nœuds source et destination pour chaque arête
        src, dst = edge_index
        edge_features = torch.cat([z['medicament'][src], z['medicament'][dst]], dim=-1)
        return self.lin(edge_features)

# 3. Protocole d'évaluation sur 10 seeds (comme demandé par l'encadrant)
num_seeds = 10
f1_macro_scores = []

print(f"\n--- Lancement du protocole d'évaluation sur {num_seeds} seeds ---")

for seed in range(num_seeds):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Split train / test simple (ex: 80% train, 20% test stratifié ou aléatoire)
    perm = torch.randperm(num_edges)
    train_size = int(0.8 * num_edges)
    
    train_idx = perm[:train_size]
    test_idx = perm[train_size:]
    
    # Initialisation du modèle
    model = GNNEdgeClassifier(hidden_channels=64, out_channels=5, num_nodes=data['medicament'].num_nodes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Entraînement rapide sur quelques époques pour la baseline
    model.train()
    for epoch in range(30):
        optimizer.zero_grad()
        z = model(None, {edge_type: edge_index[:, train_idx]})
        out = model.decode(z, edge_index[:, train_idx])
        loss = criterion(out, labels[train_idx])
        loss.backward()
        optimizer.step()
        
    # Évaluation sur le test set
    model.eval()
    with torch.no_grad():
        z = model(None, {edge_type: edge_index}) # Utiliser tout le graphe pour le message passing
        out = model.decode(z, edge_index[:, test_idx])
        preds = out.argmax(dim=-1).cpu().numpy()
        true_labels = labels[test_idx].cpu().numpy()
        
        # Calcul du F1-score macro
        f1 = f1_score(true_labels, preds, average='macro', zero_division=0)
        f1_macro_scores.append(f1)

# Résultats finaux sur les 10 seeds
print("\n--- RÉSULTATS DE L'ÉVALUATION ---")
print(f"F1-Macro moyen sur {num_seeds} seeds : {np.mean(f1_macro_scores):.4f} (± {np.std(f1_macro_scores):.4f})")
print("Scores individuels par seed :", [round(score, 4) for score in f1_macro_scores])