"""
Ajoute la 5e classe "aucune_interaction" au graphe PROPRE (4 classes ANSM).

Entree  : graphe_heterogene_complet_propre.pt   (aretes ANSM uniquement, edge_attr one-hot a 4 colonnes)
Sortie  : graphe_heterogene_complet_avec_negatifs.pt   (edge_attr a 5 colonnes, negatifs = [0,0,0,0,1])

Correction du bug historique : les negatifs recevaient la valeur 4 dans chacune des 4 colonnes,
donc argmax = 0 et ils etaient comptes comme "a_prendre_en_compte".
IMPORTANT : chaque paire (positive ou negative) est stockee DANS LES DEUX SENS (A,B) et (B,A).
Avant, seuls les positifs avaient les deux sens : le modele pouvait deviner "negatif" rien qu'a
l'ordre des indices (negatifs toujours tries u<v). Le nombre de paires negatives = nombre de
paires positives (1 pour 1).

Negatifs (tous absents du thesaurus ANSM) : 30 % meme classe ATC niveau 3, 30 % "populaires"
(deux medicaments tres connectes dans le graphe : evite que le modele apprenne
"medicament tres interactif => interaction"), 40 % aleatoires.
"""
import itertools
import random
from collections import defaultdict

import torch

SEED = 42
HARD_RATIO = 0.3   # meme classe ATC niveau 3
POP_RATIO = 0.3    # paires de medicaments tres connectes (hubs) mais absentes du thesaurus
REL = ('medicament', 'interagit_avec', 'medicament')
random.seed(SEED)
torch.manual_seed(SEED)

data = torch.load("graphe_heterogene_complet_propre.pt", weights_only=False)
ei = data[REL].edge_index
attr = data[REL].edge_attr.float()
if attr.dim() != 2 or attr.size(1) != 4 or not torch.all(attr.sum(dim=1) == 1):
    raise RuntimeError("Le graphe d'entree doit etre le graphe PROPRE : edge_attr one-hot a 4 colonnes. "
                       f"Recu : {tuple(attr.shape)}")
n_pos = ei.size(1)
n_meds = data['medicament'].num_nodes
positifs = {tuple(sorted((int(u), int(v)))) for u, v in zip(ei[0], ei[1])}
print(f"Positifs ANSM : {n_pos} aretes, {len(positifs)} paires distinctes, {n_meds} medicaments")

# --- negatifs difficiles : meme prefixe ATC niveau 3, absents du thesaurus ---
candidats_durs = []
mapping = getattr(data['medicament'], 'mapping_cis_to_idx', None)
if mapping:
    groupes = defaultdict(list)
    for code, idx in mapping.items():
        groupes[str(code).strip().upper()[:3]].append(int(idx))
    for membres in groupes.values():
        for a, b in itertools.combinations(sorted(membres), 2):
            if (a, b) not in positifs:
                candidats_durs.append((a, b))
else:
    print("ATTENTION : pas de mapping_cis_to_idx -> negatifs difficiles impossibles, tout sera aleatoire.")

n_paires = len(positifs)
n_dur = min(int(n_paires * HARD_RATIO), len(candidats_durs))
negatifs = set(random.sample(sorted(candidats_durs), n_dur))

# --- negatifs "populaires" : probabilite proportionnelle au degre de chaque medicament ---
degre = [1.0] * n_meds
for a_, b_ in positifs:
    degre[a_] += 1.0
    degre[b_] += 1.0
noeuds = list(range(n_meds))
n_pop = int(n_paires * POP_RATIO)
cible_pop = len(negatifs) + n_pop
essais = 0
while len(negatifs) < cible_pop and essais < 200000:
    essais += 1
    u, v = random.choices(noeuds, weights=degre, k=2)
    if u == v:
        continue
    p = (min(u, v), max(u, v))
    if p not in positifs:
        negatifs.add(p)
n_pop_reel = len(negatifs) - n_dur

while len(negatifs) < n_paires:
    u, v = random.randrange(n_meds), random.randrange(n_meds)
    if u == v:
        continue
    p = (min(u, v), max(u, v))
    if p not in positifs:
        negatifs.add(p)
negatifs = sorted(negatifs)
print(f"Paires negatives : {len(negatifs)} -> {2 * len(negatifs)} aretes orientees (meme classe ATC : {n_dur}, populaires : {n_pop_reel}, aleatoires : {len(negatifs) - n_dur - n_pop_reel})")

neg_index = torch.tensor(negatifs + [(b, a) for a, b in negatifs], dtype=torch.long).t()   # deux sens
pos_attr5 = torch.cat([attr, torch.zeros(n_pos, 1)], dim=1)
neg_attr5 = torch.zeros(neg_index.size(1), 5)
neg_attr5[:, 4] = 1.0

data[REL].edge_index = torch.cat([ei, neg_index], dim=1)
data[REL].edge_attr = torch.cat([pos_attr5, neg_attr5], dim=0)

# --- verification obligatoire ---
comptes = torch.bincount(data[REL].edge_attr.argmax(dim=1), minlength=5).tolist()
print("Repartition finale (a_prendre_en_compte, assoc_deconseillee, contre_indication, precaution, aucune) :", comptes)
assert comptes[4] == 2 * len(negatifs) and sum(comptes[:4]) == n_pos, "Repartition incoherente"
torch.save(data, "graphe_heterogene_complet_avec_negatifs.pt")
print("OK -> graphe_heterogene_complet_avec_negatifs.pt")
