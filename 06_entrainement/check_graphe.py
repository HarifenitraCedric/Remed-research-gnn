import torch

# Charger le graphe propre
data = torch.load('graphe_heterogene_complet.pt', weights_only=False)
rel = ('medicament', 'interagit_avec', 'medicament')
attr = data[rel].edge_attr

print('edge_attr shape:', attr.shape)

# Calculer les labels et les comptes
labels = torch.argmax(attr, dim=-1)
comptes = torch.bincount(labels, minlength=5)
noms = [
    'a_prendre_en_compte',
    'association_deconseillee',
    'contre_indication',
    'precaution_emploi',
    'aucune_interaction'
]

for i, (n, c) in enumerate(zip(noms, comptes.tolist())):
    print(f'  {i} - {n:28s}: {c}')

print('Total arêtes:', attr.shape[0])
print('Médicaments:', data['medicament'].num_nodes)