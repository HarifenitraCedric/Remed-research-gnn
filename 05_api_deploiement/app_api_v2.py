import json
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
import torch_geometric.transforms as T


# Architecture unique pour éviter une divergence entraînement / inférence.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gnn_model import LEGACY, RemedHeteroGNN


# =====================================================================
# 2. Gestionnaire d'État Global de l'Application
# =====================================================================
class ModelService:
    def __init__(self):
        self.model: Optional[RemedHeteroGNN] = None
        self.data_bidirect = None
        self.mappings: Dict = {}
        self.med_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[str, str] = {}
        self.cis_to_med: Dict[str, str] = {}
        self.ansm_edges_set: set = set()
        self.ansm_severity: Dict = {}
        self.graph_file: str = ""
        self.med_embeddings = None
        self.temperature = 1.0
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def load_artifacts(
        self,
        weights_path: str = "remed_gnn_weights.pt",
        mappings_path: str = "mappings_remed.json",
        graphe_path: str = "graphe_gnn_deploiement.pt"
    ):
        self.model = None
        self.med_embeddings = None
        base_dir = Path(__file__).resolve().parent

        full_mappings_path = base_dir / mappings_path
        full_weights_path = base_dir / weights_path

        if not full_mappings_path.exists():
            raise FileNotFoundError(f"Fichier de mappings introuvable : {full_mappings_path}")
        if not full_weights_path.exists():
            raise FileNotFoundError(f"Fichier de poids introuvable : {full_weights_path}")

        # 1. Chargement du dictionnaire JSON
        with open(full_mappings_path, "r", encoding="utf-8") as f:
            self.mappings = json.load(f)

        self.med_to_idx = self.mappings.get("med_to_idx", {})
        self.idx_to_class = self.mappings.get("idx_to_class", {})
        self.cis_to_med = self.mappings.get("cis_to_med", {})
        metadata = self.mappings.get("metadata", {})

        # 2. Chargement du graphe -- il DOIT contenir les features x produites
        #    par atc_features.py. Un repli sur des zeros rend tous les
        #    medicaments identiques (sortie quasi constante) : on refuse de demarrer.
        candidats = []
        env_graph = os.environ.get("REMED_GRAPH")
        if env_graph:
            candidats.append(env_graph)
        candidats += [graphe_path, "graphe_heterogene_complet.pt"]
        data, diagnostics = None, []
        for nom in dict.fromkeys(candidats):
            chemin = Path(nom) if Path(nom).is_absolute() else base_dir / nom
            if not chemin.exists():
                diagnostics.append(f"{nom}: introuvable")
                continue
            d = torch.load(chemin, map_location='cpu', weights_only=False)
            x = getattr(d['medicament'], 'x', None) if 'medicament' in d.node_types else None
            if x is None:
                diagnostics.append(f"{nom}: PAS de features x")
                continue
            if not torch.isfinite(x).all() or float(x.float().std(dim=0).mean()) < 1e-6:
                diagnostics.append(f"{nom}: features x constantes (inutilisables)")
                continue
            data = d
            selected_graph_path = chemin
            self.graph_file = str(chemin.name)
            break
        if data is None:
            raise RuntimeError(
                "Aucun graphe avec features medicaments valides. Fichiers testes -> "
                + " | ".join(diagnostics)
                + ". Utilisez le graphe produit par enrichir_graphe_features.py "
                  "(ou definissez REMED_GRAPH)."
            )

        for name, path in [('remed_gnn_weights.pt', full_weights_path),
                           ('graphe_gnn_deploiement.pt', selected_graph_path)]:
            expected = metadata.get('artifact_sha256', {}).get(name)
            if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Artéfacts mélangés ou modifiés : empreinte SHA-256 invalide pour {name}.")

        # Les artefacts doivent provenir du même entraînement. Sans ces
        # contrôles, un ancien mapping ou un ancien graphe peut être chargé
        # avec des poids incompatibles et produire des prédictions silencieusement
        # fausses.
        med_indices = [int(v) for v in self.med_to_idx.values()]
        if sorted(med_indices) != list(range(len(med_indices))):
            raise RuntimeError("Le mapping des médicaments n'est pas contigu (indices 0..N-1).")
        if len(med_indices) != int(data['medicament'].num_nodes):
            raise RuntimeError(
                f"Mapping/graphe incohérents : {len(med_indices)} médicaments dans le mapping, "
                f"{data['medicament'].num_nodes} nœuds dans le graphe."
            )
        graph_mapping = getattr(data['medicament'], 'mapping_cis_to_idx', {})
        normalized_mapping = {str(k).strip().upper(): int(v) for k, v in graph_mapping.items()}
        if normalized_mapping != self.med_to_idx:
            raise RuntimeError("Les codes ATC et leurs indices diffèrent entre mapping et graphe.")
        if metadata.get("num_medicaments") not in (None, len(med_indices)):
            raise RuntimeError("Le nombre de médicaments des métadonnées ne correspond pas au graphe.")
        if metadata.get("num_patients") not in (None, int(data['patient'].num_nodes)):
            raise RuntimeError("Le nombre de patients des métadonnées ne correspond pas au graphe.")

        classes_attendues = {
            "0": "a_prendre_en_compte",
            "1": "association_deconseillee",
            "2": "contre_indication",
            "3": "precaution_emploi",
            "4": "aucune_interaction",
        }
        if self.idx_to_class != classes_attendues:
            raise RuntimeError(
                "Ordre des classes absent ou incohérent dans mappings_remed.json : "
                f"{self.idx_to_class!r}. Attendu : {classes_attendues!r}."
            )

        # Aretes de message passing : on retire les negatifs (5e colonne) s'il y en a
        et = ('medicament', 'interagit_avec', 'medicament')
        self.ansm_severity = {}
        if et in data.edge_types:
            ei = data[et].edge_index
            attr = getattr(data[et], 'edge_attr', None)
            keep = torch.ones(ei.size(1), dtype=torch.bool)
            if attr is not None and attr.dim() == 2 and attr.size(1) >= 5:
                keep = attr[:, 4] == 0
            for k in torch.nonzero(keep).flatten().tolist():
                u, v = int(ei[0, k]), int(ei[1, k])
                sev = int(torch.argmax(attr[k, :4]).item()) if attr is not None and attr.dim() == 2 else None
                self.ansm_severity[(min(u, v), max(u, v))] = sev
            if not bool(keep.all()):
                data[et].edge_index = ei[:, keep]
                data[et].edge_attr = attr[keep]

        if metadata.get('message_graph') == 'train_only':
            message_pairs = getattr(data, 'gnn_message_pair_index', None)
            if message_pairs is None or message_pairs.ndim != 2 or message_pairs.shape[0] != 2:
                raise RuntimeError("Le masque de message passing de l'entraînement est absent ou invalide.")
            for a, b in message_pairs.t().tolist():
                if (min(a, b), max(a, b)) not in self.ansm_severity:
                    raise RuntimeError("Le message passing contient une paire non certifiée ANSM.")
            for relation in list(data.edge_types):
                if relation[0] == relation[2] == 'medicament':
                    del data[relation]
            data[et].edge_index = message_pairs
        self.data_bidirect = T.ToUndirected()(data).to(self.device)
        self.ansm_edges_set = set(self.ansm_severity.keys())
        IN_MED_FEATURES = data['medicament'].x.shape[1]

        # 3. Chargement de la structure du state_dict pour validation
        state_dict = torch.load(full_weights_path, map_location=self.device)

        if tuple(state_dict.get("patient_emb.weight", torch.empty(0)).shape)[:1] != (int(data['patient'].num_nodes),):
            raise RuntimeError("Les poids et le nombre de patients du graphe ne correspondent pas.")
        decoder_weight = state_dict.get("decoder.3.weight")
        if decoder_weight is None or int(decoder_weight.shape[0]) != len(classes_attendues):
            raise RuntimeError("Les poids chargés ne correspondent pas à un classifieur à 5 classes.")

        # Extraction des dimensions exactes depuis le checkpoint
        num_patients = state_dict["patient_emb.weight"].shape[0] if "patient_emb.weight" in state_dict else 27
        in_med_features = state_dict["med_proj.weight"].shape[1] if "med_proj.weight" in state_dict else IN_MED_FEATURES

        if in_med_features != IN_MED_FEATURES:
            raise RuntimeError(
                f"Poids entraines avec {in_med_features} features, graphe fourni avec {IN_MED_FEATURES}."
            )
        embed_dim = metadata.get("embed_dim", 64)
        hidden_dim = metadata.get("hidden_dim", 64)
        out_dim = metadata.get("out_dim", 32)

        # Fixer les graines aléatoires pour le déterminisme
        seed = 42
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.model = RemedHeteroGNN(
            num_patients=num_patients,
            in_med_features=in_med_features,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            architecture=metadata.get('architecture', LEGACY),
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        self.temperature = float(metadata.get('temperature', 1.0))
        if not 0 < self.temperature < float('inf'):
            self.model = None
            raise RuntimeError("Température de calibration invalide.")
        # Le graphe et les poids sont immuables entre deux chargements.
        with torch.inference_mode():
            self.med_embeddings = self.model.encode({
                'patient': self.model.patient_emb.weight,
                'medicament': self.data_bidirect['medicament'].x,
            }, self.data_bidirect.edge_index_dict)['medicament'].detach()
        if not torch.isfinite(self.med_embeddings).all():
            self.model = None
            self.med_embeddings = None
            raise RuntimeError("Embeddings non finis après chargement des poids.")

    @torch.inference_mode()
    def predict_probabilities(self, pairs):
        if self.model is None or self.med_embeddings is None:
            raise HTTPException(status_code=503, detail="Microservice non initialisé.")
        return F.softmax(self.model.decode(self.med_embeddings, pairs) / self.temperature, dim=-1)

    def resolve_med_index(self, identifier: str) -> int:
        clean_id = str(identifier).strip().upper()

        if clean_id in self.med_to_idx:
            return self.med_to_idx[clean_id]

        for key in self.med_to_idx:
            if key.upper() == clean_id:
                return self.med_to_idx[key]

        if clean_id.startswith("MED_"):
            raw_num = clean_id.replace("MED_", "")
            if raw_num in self.med_to_idx:
                return self.med_to_idx[raw_num]
            try:
                num_idx = int(raw_num)
                if 0 <= num_idx < self.data_bidirect['medicament'].num_nodes:
                    return num_idx
            except ValueError:
                pass

        if self.cis_to_med and clean_id in self.cis_to_med:
            internal_code = self.cis_to_med[clean_id]
            if internal_code in self.med_to_idx:
                return self.med_to_idx[internal_code]

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Médicament / Code CIS '{identifier}' introuvable dans le dictionnaire du modèle GNN."
        )


service = ModelService()


# =====================================================================
# 3. Lifecycle FastAPI
# =====================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        service.load_artifacts()
        print("[INFO] Modèle GNN, artéfacts et cache des embeddings chargés.")
    except Exception as e:
        print(f"[ERREUR] Échec du chargement des artéfacts : {e}")
    yield


app = FastAPI(
    title="RemedHeteroGNN Inference API",
    description="API GNN REMED : suggestions statistiques et priorité aux relations du thésaurus ANSM.",
    version="3.0.0",
    lifespan=lifespan
)


# =====================================================================
# 4. Schémas Pydantic
# =====================================================================
class PredictionRequest(BaseModel):
    code_cis_1: str = Field(..., description="Identifiant / Code CIS du premier médicament (ex: 'MED_0', '0' ou '60002283')")
    code_cis_2: str = Field(..., description="Identifiant / Code CIS du second médicament (ex: 'MED_1', '1' ou '60002284')")

class PredictionResponse(BaseModel):
    code_cis_1: str
    code_cis_2: str
    class_id: int = Field(..., description="Index de la classe prédite (0, 1, 2, 3 ou 4 pour 'aucune interaction')")  # <--- Modifié
    niveau_gravite: str = Field(..., description="Libellé de la gravité (ex: 'contre_indication' ou 'aucune_interaction')")  # <--- Modifié
    probabilities: Dict[str, float] = Field(..., description="Probabilités pour chacune des 5 classes")  # <--- Modifié
    is_ansm: bool = Field(False, description="Vrai si l'interaction est issue du thésaurus ANSM, Faux si prédiction GNN pure")
    source: str = Field("gnn", description="'ansm' (gravité du thésaurus) ou 'gnn' (suggestion du modèle)")
    gnn_probabilities: Optional[Dict[str, float]] = Field(None, description="Probabilités GNN après calibration si disponible")
    gnn_reliable: bool = Field(False, description="Indicateur heuristique : probabilité maximale >= 0.5, sans garantie clinique")
class BatchPredictionRequest(BaseModel):
    medicaments: List[str] = Field(
        ..., 
        max_length=256,
        description="Liste des identifiants/codes CIS de l'ordonnance (ex: ['MED_0', 'MED_1', 'MED_2'])"
    )

class BatchPredictionResponse(BaseModel):
    nb_medicaments: int
    nb_paires_analysées: int
    riskScore: float = Field(..., description="Score de risque global maximal calculé pour l'ordonnance (0 à 10)")
    interactions: List[PredictionResponse]
    erreurs_identification: List[Dict[str, str]]
    model_metadata: Dict[str, Any]


# =====================================================================
# 5. Endpoints
# =====================================================================
@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    is_ready = service.model is not None and service.med_embeddings is not None and bool(service.med_to_idx)
    metadata = service.mappings.get('metadata', {})
    return {
        "status": "healthy" if is_ready else "degraded",
        "model_loaded": service.model is not None,
        "device": str(service.device),
        "graph_file": service.graph_file,
        "nb_aretes_ansm": len(service.ansm_edges_set),
        "embeddings_cached": service.med_embeddings is not None,
        "architecture": metadata.get('architecture', LEGACY),
        "training_version": metadata.get('training_version'),
        "evaluation_scope": metadata.get('evaluation_scope', 'transductive_pair_holdout'),
        "negative_label_semantics": metadata.get('negative_label_semantics', 'absent_du_thesaurus_ansm'),
        "nb_medicaments": len(service.med_to_idx),
        "temperature": service.temperature,
    }


POIDS_GRAVITE = {
    "contre_indication": 10.0,
    "association_deconseillee": 7.0,
    "precaution_emploi": 4.0,
    "a_prendre_en_compte": 2.0,
    "aucune_interaction": 0.0,
}

@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest):
    if not service.model or service.med_embeddings is None or not service.med_to_idx:
        raise HTTPException(status_code=503, detail="Microservice non initialisé.")

    meds = payload.medicaments
    n = len(meds)
    indices, erreurs, meds_valides = [], [], []
    for m in meds:
        try:
            resolved = service.resolve_med_index(m)
            if resolved in indices:
                continue  # Alias ou doublon : aucune paire médicament/lui-même.
            indices.append(resolved)
            meds_valides.append(m)
        except HTTPException as e:
            erreurs.append({"paire": m, "erreur": e.detail})

    interactions = []
    
    if len(indices) >= 2:
        with torch.inference_mode():
            paires = [(i, j) for i in range(len(indices)) for j in range(i + 1, len(indices))]
            src = torch.tensor([indices[i] for i, j in paires], device=service.device)
            dst = torch.tensor([indices[j] for i, j in paires], device=service.device)
            edge_label_index = torch.stack([src, dst])

            probs = service.predict_probabilities(edge_label_index)

            for (i, j), p in zip(paires, probs):
                predicted_class_id = int(torch.argmax(p).item())
                class_probs = {
                    service.idx_to_class.get(str(k), f"classe_{k}"): round(float(p[k].item()), 4)
                    for k in range(len(p))
                }
                idx_1 = indices[i]
                idx_2 = indices[j]
                pair_key = (min(idx_1, idx_2), max(idx_1, idx_2))
                is_ansm_certified = pair_key in service.ansm_edges_set
                gnn_probs = dict(class_probs)
                gnn_reliable = float(p.max().item()) >= 0.5

                sev_idx = service.ansm_severity.get(pair_key) if is_ansm_certified else None
                if sev_idx is not None:
                    # Paire certifiee : la gravite vient du thesaurus ANSM (verite symbolique),
                    # pas des probabilites du GNN.
                    predicted_class_id = sev_idx
                    class_probs = {
                        service.idx_to_class.get(str(k), f"classe_{k}"): (1.0 if k == sev_idx else 0.0)
                        for k in range(len(p))
                    }
                    source = "ansm"
                else:
                    source = "gnn"

                interactions.append(PredictionResponse(
                    code_cis_1=meds_valides[i],
                    code_cis_2=meds_valides[j],
                    class_id=predicted_class_id,
                    niveau_gravite=service.idx_to_class.get(str(predicted_class_id), f"classe_{predicted_class_id}"),
                    probabilities=class_probs,
                    is_ansm=is_ansm_certified,
                    source=source,
                    gnn_probabilities=gnn_probs,
                    gnn_reliable=gnn_reliable,
                ))

    max_score = 0.0
    for inter in interactions:
        if not inter.is_ansm:   # le score officiel ne vient que du certifie ANSM
            continue
        pair_score = sum(POIDS_GRAVITE.get(lbl, 0.0) * prob for lbl, prob in inter.probabilities.items())
        if pair_score > max_score:
            max_score = pair_score

    return BatchPredictionResponse(
        nb_medicaments=n,
        nb_paires_analysées=len(interactions),
        riskScore=round(max_score, 2),
        interactions=interactions,
        erreurs_identification=erreurs,
        model_metadata={
            "architecture": service.mappings.get('metadata', {}).get('architecture', LEGACY),
            "training_version": service.mappings.get('metadata', {}).get('training_version'),
            "evaluation_scope": service.mappings.get('metadata', {}).get('evaluation_scope', 'transductive_pair_holdout'),
            "negative_label_semantics": service.mappings.get('metadata', {}).get('negative_label_semantics', 'absent_du_thesaurus_ansm'),
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app_api_v2:app", host="127.0.0.1", port=8888, reload=False)
