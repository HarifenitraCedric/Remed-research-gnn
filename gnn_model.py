"""Architecture commune à l'entraînement et à l'API (compatibilité des anciens poids)."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import HeteroConv, SAGEConv

CLASSES = ["a_prendre_en_compte", "association_deconseillee", "contre_indication",
           "precaution_emploi", "aucune_interaction"]
REL = ('medicament', 'interagit_avec', 'medicament')
LEGACY = "legacy_concat_v1"
SYMMETRIC = "symmetric_residual_v1"


class RemedHeteroGNN(nn.Module):
    def __init__(self, num_patients, in_med_features, embed_dim=64, hidden_dim=64,
                 out_dim=32, architecture=LEGACY, dropout=0.2):
        super().__init__()
        if architecture not in (LEGACY, SYMMETRIC):
            raise ValueError(f"Architecture inconnue : {architecture}")
        self.architecture = architecture
        self.dropout = dropout
        self.patient_emb = nn.Embedding(num_patients, embed_dim)
        self.med_proj = nn.Linear(in_med_features, embed_dim)
        relations = [('patient', 'a_prescrit', 'medicament'),
                     ('medicament', 'rev_a_prescrit', 'patient'), REL]
        self.conv1 = HeteroConv({r: SAGEConv((-1, -1), hidden_dim) for r in relations}, aggr='sum')
        self.conv2 = HeteroConv({r: SAGEConv((-1, -1), out_dim) for r in relations}, aggr='sum')
        if architecture == SYMMETRIC:
            # Conserve l'information ATC propre au médicament après l'agrégation.
            self.med_skip = nn.Linear(embed_dim, out_dim)
            self.med_norm = nn.LayerNorm(out_dim)
        pair_dim = out_dim * (3 if architecture == SYMMETRIC else 2)
        self.decoder = nn.Sequential(nn.Linear(pair_dim, hidden_dim), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden_dim, len(CLASSES)))

    def encode(self, x_dict, edge_index_dict):
        projected = {'patient': x_dict['patient'], 'medicament': self.med_proj(x_dict['medicament'])}
        hidden = {k: F.relu(v) for k, v in self.conv1(projected, edge_index_dict).items()}
        if self.architecture == SYMMETRIC:
            hidden = {k: F.dropout(v, self.dropout, self.training) for k, v in hidden.items()}
        encoded = self.conv2(hidden, edge_index_dict)
        if self.architecture == SYMMETRIC:
            encoded['medicament'] = self.med_norm(
                encoded['medicament'] + self.med_skip(projected['medicament']))
        return encoded

    def decode(self, z_med, pairs):
        a, b = z_med[pairs[0]], z_med[pairs[1]]
        # Invariant exact à A/B -> B/A, sans doubler le calcul du décodeur.
        features = symmetric_pair_features(a, b) if self.architecture == SYMMETRIC else torch.cat([a, b], -1)
        return self.decoder(features)

    def forward(self, x_dict, edge_index_dict, pairs):
        return self.decode(self.encode(x_dict, edge_index_dict)['medicament'], pairs)


def symmetric_pair_features(a, b):
    return torch.cat([a + b, torch.abs(a - b), a * b], dim=-1)


class PairMLP(nn.Module):
    """Ablation : mêmes features ATC, décodeur symétrique, aucun graphe."""
    def __init__(self, n_features, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * n_features, hidden_dim), nn.ReLU(),
                                 nn.Dropout(0.2), nn.Linear(hidden_dim, len(CLASSES)))

    def forward(self, x, pairs):
        return self.net(symmetric_pair_features(x[pairs[0]], x[pairs[1]]))
