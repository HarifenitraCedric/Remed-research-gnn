"""
Entrainement + export des artefacts de deploiement (v3).

Corrections par rapport a la version precedente :
  1. Features medicaments = hierarchie ATC (atc_features.py), TOUJOURS recalculees et
     sauvegardees dans le graphe (plus de torch.randn / eye, plus de test x.sum()==0).
  2. Le message passing n'utilise QUE les vraies aretes ANSM. Les negatifs ("aucune_interaction")
     servent uniquement de labels, comme dans app_api_v2.py (coherence entrainement/inference).
  3. Une mesure honnete sur un jeu de test (aretes absentes du message passing) est affichee
     AVANT l'entrainement final, avec baseline "classe majoritaire" et detection de sortie plate.
  4. Plus de 'best_state = state_dict()' (c'etait une reference, pas une copie) : on garde la
     derniere epoque.
  5. Le graphe sauvegarde est reverifie apres rechargement.
Prerequis : atc_features.py dans le meme dossier.
"""
import copy
import json
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.nn import HeteroConv, SAGEConv

import atc_features as atcf

SEED = 42
EPOCHS = 200
NOMS_CLASSES = ["a_prendre_en_compte", "association_deconseillee", "contre_indication",
                "precaution_emploi", "aucune_interaction"]
REL = ('medicament', 'interagit_avec', 'medicament')


# ---------------------------------------------------------------------------
# Architecture (identique a app_api.py : memes noms de parametres)
# ---------------------------------------------------------------------------
class RemedHeteroGNN(nn.Module):
    def __init__(self, num_patients, in_med_features, embed_dim, hidden_dim, out_dim):
        super().__init__()
        self.patient_emb = nn.Embedding(num_patients, embed_dim)
        self.med_proj = nn.Linear(in_med_features, embed_dim)
        self.conv1 = HeteroConv({
            ('patient', 'a_prescrit', 'medicament'): SAGEConv((-1, -1), hidden_dim),
            ('medicament', 'rev_a_prescrit', 'patient'): SAGEConv((-1, -1), hidden_dim),
            ('medicament', 'interagit_avec', 'medicament'): SAGEConv((-1, -1), hidden_dim),
        }, aggr='sum')
        self.conv2 = HeteroConv({
            ('patient', 'a_prescrit', 'medicament'): SAGEConv((-1, -1), out_dim),
            ('medicament', 'rev_a_prescrit', 'patient'): SAGEConv((-1, -1), out_dim),
            ('medicament', 'interagit_avec', 'medicament'): SAGEConv((-1, -1), out_dim),
        }, aggr='sum')
        self.decoder = nn.Sequential(
            nn.Linear(out_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(p=0.2), nn.Linear(hidden_dim, 5),
        )

    def encode(self, x_dict, edge_index_dict):
        h = self.conv1(x_dict, edge_index_dict)
        h = {k: F.relu(v) for k, v in h.items()}
        return self.conv2(h, edge_index_dict)

    def decode(self, z_med, idx):
        return self.decoder(torch.cat([z_med[idx[0]], z_med[idx[1]]], dim=-1))

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        x_proj = {'patient': x_dict['patient'], 'medicament': self.med_proj(x_dict['medicament'])}
        return self.decode(self.encode(x_proj, edge_index_dict)['medicament'], edge_label_index)


# ---------------------------------------------------------------------------
# Fichiers
# ---------------------------------------------------------------------------
def trouver(nom):
    for p in (nom, os.path.basename(nom), os.path.join("04_gnn", os.path.basename(nom)),
              os.path.join("..", nom)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Impossible de localiser : {nom}")


# ---------------------------------------------------------------------------
# 1. Graphe + mapping ATC (source de verite unique = le graphe)
# ---------------------------------------------------------------------------
data = torch.load(trouver("graphe_heterogene_complet_avec_negatifs.pt"), weights_only=False)

if not hasattr(data['medicament'], 'mapping_cis_to_idx'):
    raise RuntimeError("data['medicament'].mapping_cis_to_idx absent du graphe.")
med_mapping = {str(k).strip().upper(): int(v) for k, v in data['medicament'].mapping_cis_to_idx.items()}

ATC_RE = re.compile(r"^[A-Z]\d{2}([A-Z]([A-Z](\d{2})?)?)?$")
nb_atc = sum(bool(ATC_RE.match(k)) for k in med_mapping)
if nb_atc < 0.9 * len(med_mapping):
    raise RuntimeError(f"Seulement {nb_atc}/{len(med_mapping)} cles ressemblent a des codes ATC : "
                       "les features seraient fausses. Verifiez mapping_cis_to_idx.")
if len(med_mapping) != data['medicament'].num_nodes:
    raise RuntimeError("Mapping ATC et nombre de noeuds 'medicament' incoherents.")
print(f"Mapping ATC repris du graphe : {len(med_mapping)} codes")

# Features : toujours recalculees, jamais conservees d'un ancien fichier
X_np, vocab = atcf.construire_matrice(med_mapping)
X = torch.tensor(X_np)
data['medicament'].x = X
atcf.sauvegarder_vocabulaire(vocab, "atc_feature_vocab.json")
print(f"Features ATC : {tuple(X.shape)} (vocabulaire sauvegarde : atc_feature_vocab.json)")

# Labels : une ligne par arete (positifs ANSM + negatifs), 5 colonnes
ei = data[REL].edge_index
attr = data[REL].edge_attr.float()
if attr.size(1) == 4:
    attr = torch.cat([attr, torch.zeros(attr.size(0), 1)], dim=1)
labels = attr.argmax(dim=1)
is_neg = labels == 4
nb_neg = int((labels == 4).sum())
if nb_neg == 0 or nb_neg < 0.2 * len(labels):
    raise RuntimeError(
        f"Graphe sans vraie classe 'aucune_interaction' ({nb_neg}/{len(labels)} aretes). "
        "Il vient de l'ancien script de negatifs (contamine). Regenerez-le avec add_negative_sampling_v2.py."
    )
print("Repartition des labels :", torch.bincount(labels, minlength=5).tolist(),
      "(ordre :", ", ".join(NOMS_CLASSES), ")")


def graphe_message_passing(masque_aretes_reelles):
    """Graphe d'encodage : uniquement les vraies aretes ANSM selectionnees (jamais les negatifs)."""
    g = copy.deepcopy(data)
    g[REL].edge_index = ei[:, masque_aretes_reelles]
    g[REL].edge_attr = attr[masque_aretes_reelles]
    return T.ToUndirected()(g)


def entrainer(mp, idx_labels, y, epochs=EPOCHS, seed=SEED):
    torch.manual_seed(seed)
    model = RemedHeteroGNN(int(data['patient'].num_nodes), X.shape[1], 64, 64, 32)
    x_init = {'patient': model.patient_emb.weight, 'medicament': X}
    model.eval()
    with torch.no_grad():                       # materialise les couches paresseuses AVANT l'optimiseur
        model(x_init, mp.edge_index_dict, idx_labels[:, :1])
    comptes = torch.bincount(y, minlength=5).float()
    poids = 1.0 / comptes.clamp(min=1)
    poids = poids / poids.sum() * 5
    crit = nn.CrossEntropyLoss(weight=poids)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    perte = float('nan')
    for _ in range(epochs):
        opt.zero_grad()
        loss = crit(model(x_init, mp.edge_index_dict, idx_labels), y)
        loss.backward()
        opt.step()
        perte = loss.item()
    model.eval()
    return model, perte, x_init


@torch.no_grad()
def predire(model, x_init, mp, idx):
    return F.softmax(model(x_init, mp.edge_index_dict, idx), dim=-1)


# ---------------------------------------------------------------------------
# 2. Mesure honnete (80/20 stratifie, aretes de test ABSENTES du message passing)
# ---------------------------------------------------------------------------
# Decoupage PAR PAIRE non orientee : (A,B) et (B,A) vont ensemble dans le test.
# Sinon l'arete inverse reste dans le message passing et "souffle" l'existence de la paire.
n_nodes = X.shape[0]
pair_id = torch.minimum(ei[0], ei[1]) * n_nodes + torch.maximum(ei[0], ei[1])
uniq, inv = torch.unique(pair_id, return_inverse=True)
pair_label = torch.zeros(len(uniq), dtype=torch.long)
pair_label[inv] = labels
N_SEEDS = int(os.environ.get("N_SEEDS", "10"))


def masque_test(seed):
    gen = torch.Generator().manual_seed(seed)
    test_pairs = torch.zeros(len(uniq), dtype=torch.bool)
    for c in range(5):
        ids = (pair_label == c).nonzero().flatten()
        if len(ids) < 5:
            continue
        perm = ids[torch.randperm(len(ids), generator=gen)]
        test_pairs[perm[:max(1, round(0.2 * len(ids)))]] = True
    return test_pairs[inv]


def metriques(pred, vrai):
    res = {"acc": (pred == vrai).float().mean().item(),
           "majo": (torch.bincount(vrai, minlength=5).max().float() / len(vrai)).item(),
           "f1": [], "rappel": [], "n": []}
    for c in range(5):
        tp = ((pred == c) & (vrai == c)).sum().item()
        fp = ((pred == c) & (vrai != c)).sum().item()
        fn = ((pred != c) & (vrai == c)).sum().item()
        p_ = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        res["f1"].append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
        res["rappel"].append(r_)
        res["n"].append(int((vrai == c).sum()))
    res["f1_macro"] = sum(res["f1"]) / 5
    return res


def baseline_mlp(seed, test_mask):
    """Meme information (features ATC des 2 medicaments) mais SANS graphe ni message passing."""
    torch.manual_seed(seed)
    tr, te = ~test_mask, test_mask
    feats = lambda idx: torch.cat([X[idx[0]], X[idx[1]]], dim=1)
    mlp = nn.Sequential(nn.Linear(2 * X.shape[1], 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 5))
    comptes = torch.bincount(labels[tr], minlength=5).float()
    poids = 1.0 / comptes.clamp(min=1)
    crit = nn.CrossEntropyLoss(weight=poids / poids.sum() * 5)
    opt = torch.optim.Adam(mlp.parameters(), lr=0.01, weight_decay=5e-4)
    mlp.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        crit(mlp(feats(ei[:, tr])), labels[tr]).backward()
        opt.step()
    mlp.eval()
    with torch.no_grad():
        return metriques(mlp(feats(ei[:, te])).argmax(1), labels[te])


def evaluer_une_graine(seed):
    test_mask = masque_test(seed)
    mp_tr = graphe_message_passing(~test_mask & ~is_neg)
    tr, te = ~test_mask, test_mask
    model_cv, _, x_cv = entrainer(mp_tr, ei[:, tr], labels[tr], seed=seed)
    pred = predire(model_cv, x_cv, mp_tr, ei[:, te]).argmax(1)
    return metriques(pred, labels[te]), baseline_mlp(seed, test_mask)


def ms(valeurs):
    m = sum(valeurs) / len(valeurs)
    sd = (sum((v - m) ** 2 for v in valeurs) / max(1, len(valeurs) - 1)) ** 0.5
    return m, sd


print(f"\n=== MESURE SUR PAIRES NON VUES ({N_SEEDS} seeds, decoupage par paire) ===")
resultats = [evaluer_une_graine(SEED + k) for k in range(N_SEEDS)]
tous_gnn = [r[0] for r in resultats]
tous_mlp = [r[1] for r in resultats]
m, _ = ms([r["majo"] for r in tous_gnn])
print(f"Baseline 1 - classe majoritaire : accuracy {m:.3f}")
print(f"{'':28s}{'GNN (graphe)':>22s}{'Baseline 2 : MLP sans graphe':>32s}")
for nom, f in [("Accuracy", lambda r: r["acc"]), ("F1 macro", lambda r: r["f1_macro"])]:
    g, sg = ms([f(r) for r in tous_gnn]); b_, sb = ms([f(r) for r in tous_mlp])
    print(f"{nom:28s}{g:>14.3f} +/- {sg:.3f}{b_:>20.3f} +/- {sb:.3f}")
for c in range(5):
    g, sg = ms([r["f1"][c] for r in tous_gnn]); b_, sb = ms([r["f1"][c] for r in tous_mlp])
    n_ = sum(r["n"][c] for r in tous_gnn) / len(tous_gnn)
    print(f"  F1 {NOMS_CLASSES[c]:23s}{g:>14.2f} +/- {sg:.2f}{b_:>20.2f} +/- {sb:.2f}   (n test moyen = {n_:.0f})")
g = ms([r["f1_macro"] for r in tous_gnn])[0]
b_ = ms([r["f1_macro"] for r in tous_mlp])[0]
if g <= b_ + 0.01:
    print("CONSTAT : le graphe n'apporte pas d'avantage mesurable par rapport au MLP sur les seules features ATC.")
else:
    print(f"CONSTAT : le GNN depasse le MLP sans graphe de {g - b_:.3f} point(s) de F1 macro.")

# Comparaison APAREE : meme decoupage pour les deux modeles, seed par seed
diffs = [rg["f1_macro"] - rm["f1_macro"] for rg, rm in resultats]
victoires = sum(d > 0 for d in diffs)
md, sd_ = ms(diffs)
print(f"Difference de F1 macro GNN - MLP, seed par seed : {md:+.3f} +/- {sd_:.3f} | GNN meilleur sur {victoires}/{len(diffs)} seeds")
dc = [rg["f1"][2] - rm["f1"][2] for rg, rm in resultats]
print(f"  dont contre_indication (6 paires de test seulement, indicatif) : {ms(dc)[0]:+.3f} | GNN meilleur sur {sum(d > 0 for d in dc)}/{len(dc)} seeds")

with open("evaluation_gnn.json", "w", encoding="utf-8") as f:
    json.dump({"n_seeds": N_SEEDS, "classes": NOMS_CLASSES, "gnn": tous_gnn, "mlp_sans_graphe": tous_mlp,
               "decoupage": "par paire non orientee, 80/20 stratifie", "epochs": EPOCHS}, f, indent=2)
print("Resultats detailles sauvegardes : evaluation_gnn.json")

# ---------------------------------------------------------------------------
# 3. Entrainement final (toutes les aretes labels, message passing = vraies aretes ANSM)
# ---------------------------------------------------------------------------
mp_all = graphe_message_passing(~is_neg)
model_final, perte, x_init = entrainer(mp_all, ei, labels)
print(f"\nEntrainement final termine (loss derniere epoque : {perte:.4f})")

# Detection de sortie plate sur des paires au hasard
n = X.shape[0]
g2 = torch.Generator().manual_seed(1)
a = torch.randint(0, n, (300,), generator=g2)
b = (a + torch.randint(1, n, (300,), generator=g2)) % n
p_rand = predire(model_final, x_init, mp_all, torch.stack([a, b]))
dispersion = p_rand.std(dim=0).mean().item()
print(f"Dispersion des probabilites sur 300 paires au hasard : {dispersion:.3f}")
if dispersion < 0.02:
    print("ATTENTION : sortie quasi constante -> le modele n'a pas appris de distinction entre paires.")

# Tests de non-regression (attendus : verifies a chaque reentrainement)
CAS_ATTENDUS = [
    ("A01AD05", "B01AF02", "contre_indication"),   # vraie contre-indication du thesaurus
    ("C10AA05", "A01AD05", "aucune_interaction"),  # atorvastatine + aspirine : faux positif historique
]
print("\n=== NON-REGRESSION ===")
nb_echecs = 0
for c1, c2, attendu in CAS_ATTENDUS:
    if c1 not in med_mapping or c2 not in med_mapping:
        print(f"  {c1}/{c2} : code absent du graphe (ignore)")
        continue
    pr = predire(model_final, x_init, mp_all, torch.tensor([[med_mapping[c1]], [med_mapping[c2]]]))[0]
    obtenu = NOMS_CLASSES[int(pr.argmax())]
    ok = obtenu == attendu
    nb_echecs += 0 if ok else 1
    print(f"  {'PASS' if ok else 'FAIL'}  {c1}/{c2} -> {obtenu} ({pr.max():.2f}) | attendu : {attendu}")
if nb_echecs:
    print(f"ATTENTION : {nb_echecs} test(s) de non-regression en echec. Le GNN reste a utiliser en suggestion uniquement (limite a documenter, ne pas regler le modele sur ce cas).")

# ---------------------------------------------------------------------------
# 4. Sauvegarde + verification apres rechargement
# ---------------------------------------------------------------------------
torch.save(model_final.state_dict(), "remed_gnn_weights.pt")
torch.save(data, "graphe_gnn_deploiement.pt")   # oriente, avec x ; N'ECRASE AUCUNE ENTREE ; l'API applique ToUndirected

relu = torch.load("graphe_gnn_deploiement.pt", weights_only=False)
xr = relu['medicament'].x
assert xr.shape == X.shape and torch.equal(xr, X), "Les features rechargees different"
assert float(xr.std(dim=0).mean()) > 1e-6, "Features constantes apres rechargement"
print("Graphe sauvegarde et reverifie (features presentes et non constantes).")

with open("mappings_remed.json", "w", encoding="utf-8") as f:
    json.dump({
        "med_to_idx": med_mapping,
        "idx_to_class": {str(i): c for i, c in enumerate(NOMS_CLASSES)},
        "metadata": {
            "num_patients": int(data['patient'].num_nodes),
            "num_medicaments": len(med_mapping),
            "embed_dim": 64, "hidden_dim": 64, "out_dim": 32,
            "n_features": int(X.shape[1]), "features": "atc_hierarchique_4_niveaux",
        },
    }, f, ensure_ascii=False, indent=2)
print("Mappings sauvegardes : mappings_remed.json")
