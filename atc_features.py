"""
Features medicaments deterministes a partir du code ATC (hierarchie 4 niveaux).

  N02BE01 -> 'N' | 'N02' | 'N02B' | 'N02BE'   (le niveau 5 = molecule exacte est volontairement exclu)

Deux medicaments de la meme classe partagent des colonnes -> le modele peut generaliser,
et un NOUVEAU code ATC peut recevoir des features sans reentrainement du vocabulaire
(tant que ses prefixes existent dans le vocabulaire sauvegarde).
"""
import json
from typing import Dict, List, Optional

import numpy as np

NIVEAUX = (1, 3, 4, 5)  # longueurs de prefixe : classe anatomique, therapeutique, pharmaco, chimique


def prefixes(code: str) -> List[str]:
    c = str(code).strip().upper()
    return [f"L{n}:{c[:n]}" for n in NIVEAUX if len(c) >= n]


def construire_vocabulaire(med_to_idx: Dict[str, int]) -> List[str]:
    vocab = set()
    for code in med_to_idx:
        vocab.update(prefixes(code))
    return sorted(vocab)


def encoder(code: Optional[str], vocab: List[str]) -> np.ndarray:
    pos = {p: i for i, p in enumerate(vocab)}
    v = np.zeros(len(vocab), dtype=np.float32)
    for p in prefixes(code or ""):
        if p in pos:
            v[pos[p]] = 1.0
    return v


def construire_matrice(med_to_idx: Dict[str, int], vocab: Optional[List[str]] = None):
    """Retourne (matrice [num_meds, dim] en float32, vocabulaire). Ligne i = medicament d'indice i."""
    n = max(med_to_idx.values()) + 1
    if sorted(med_to_idx.values()) != list(range(n)):
        raise ValueError("med_to_idx doit couvrir exactement 0..N-1 sans trou ni doublon")
    vocab = vocab or construire_vocabulaire(med_to_idx)
    X = np.zeros((n, len(vocab)), dtype=np.float32)
    for code, idx in med_to_idx.items():
        X[idx] = encoder(code, vocab)
    if float(X.std(axis=0).mean()) < 1e-6:
        raise ValueError("Features constantes : verifiez que les cles de med_to_idx sont des codes ATC")
    return X, vocab


def sauvegarder_vocabulaire(vocab: List[str], chemin: str = "atc_feature_vocab.json"):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def charger_vocabulaire(chemin: str = "atc_feature_vocab.json") -> List[str]:
    with open(chemin, "r", encoding="utf-8") as f:
        return json.load(f)
