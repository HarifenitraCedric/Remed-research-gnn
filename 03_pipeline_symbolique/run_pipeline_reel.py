"""Pipeline reproductible des marches 1 et 2.

Le script produit deux sorties volontairement séparées :

* ``nodes_reel.csv`` / ``edges_reel.csv`` : graphe compact utilisé par le
  prototype GNN historique ;
* ``nodes_connaissances.csv`` / ``edges_connaissances.csv`` : graphe de
  connaissances enrichi, qui conserve les délivrances, les fenêtres de
  couverture, la hiérarchie ATC, les substances, les pharmacies et la
  provenance ANSM des interactions.

Les fenêtres sont représentées comme des intervalles semi-ouverts
``[date_debut, date_fin[``. Une durée de 1 jour couvre donc exactement le jour
de la délivrance, ce qui évite de compter deux fois une frontière temporelle.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from regles_medicales import detecter_alertes_patient


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
INPUT_PATH = PROJECT_ROOT / "01_mapping_atc" / "export_remed_avec_atc.csv"
INTERACTIONS_PATH = PROJECT_ROOT / "02_interactions_ansm" / "interactions_ansm.csv"
DEFAULT_COVERAGE_DAYS = 30.0
CODES_EXCLUS = {"ATC_INCONNU", "DISPOSITIF_NON_MEDICAMENTEUX", "", "NAN"}
ATC_CLASS_LEVELS = (1, 3, 4)
RISK_WEIGHTS = {
    "contre_indication": 10.0,
    "association_deconseillee": 7.0,
    "precaution_emploi": 4.0,
    "a_prendre_en_compte": 2.0,
}


def scalar(value) -> str:
    """Convertit une valeur CSV en identifiant stable, sans ``nan``."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def safe_identifier(value: str) -> str:
    value = scalar(value).upper()
    return re.sub(r"[^A-Z0-9]+", "_", value).strip("_") or "UNKNOWN"


def calculate_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruit la couverture médicamenteuse en explicitant les hypothèses."""
    result = df.copy()
    result["date_achat"] = pd.to_datetime(result["date_achat"], format="mixed", errors="coerce")
    if result["date_achat"].isna().any():
        n_invalid = int(result["date_achat"].isna().sum())
        raise ValueError(f"{n_invalid} dates de délivrance sont invalides.")

    dose_columns = ["dose_morning", "dose_noon", "dose_evening", "dose_night"]
    for column in dose_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    result["dose_journaliere"] = result[dose_columns].sum(axis=1)
    result["quantity"] = pd.to_numeric(result["quantity"], errors="coerce")
    result["duration_days"] = pd.to_numeric(result["duration_days"], errors="coerce")

    # Une durée calculée n'est fiable que si quantité et posologie sont
    # strictement positives. Les zéros de la base ne doivent pas créer une
    # fenêtre de couverture de zéro jour par inadvertance.
    valid_dosage = (
        result["quantity"].gt(0)
        & result["dose_journaliere"].gt(0)
    )
    duree_posologie = result["quantity"].div(result["dose_journaliere"].replace(0, np.nan))
    duree_fournie = result["duration_days"].where(result["duration_days"].gt(0))

    result["couverture_source"] = np.select(
        [valid_dosage, duree_fournie.notna()],
        ["posologie_reelle", "duration_days_fallback"],
        default="default_30_days",
    )
    result["couverture_confiance"] = result["couverture_source"].map({
        "posologie_reelle": "estimee_posologie",
        "duration_days_fallback": "fournie_source",
        "default_30_days": "hypothese_faible",
    })
    result["duree_couverture_jours"] = np.select(
        [valid_dosage, duree_fournie.notna()],
        [duree_posologie, duree_fournie],
        default=DEFAULT_COVERAGE_DAYS,
    ).astype(float)
    result["date_debut_reel"] = result["date_achat"]
    # Intervalle semi-ouvert : [début, fin[
    result["date_fin_reel"] = result["date_achat"] + pd.to_timedelta(
        result["duree_couverture_jours"], unit="D"
    )
    return result


def load_interactions() -> pd.DataFrame:
    if not INTERACTIONS_PATH.exists():
        return pd.DataFrame(columns=["atc_1", "atc_2", "gravite", "description"])
    return pd.read_csv(INTERACTIONS_PATH)


def add_node(nodes: list[dict], registered: set[str], node_id: str, node_type: str,
             label: str, properties: dict | None = None) -> None:
    if node_id in registered:
        return
    row = {"node_id": node_id, "type": node_type, "label": label}
    if properties:
        row.update(properties)
    nodes.append(row)
    registered.add(node_id)


def add_edge(edges: list[dict], source: str, target: str, edge_type: str,
             properties: dict | None = None) -> None:
    row = {"source": source, "target": target, "type": edge_type}
    if properties:
        row.update(properties)
    edges.append(row)


def overlap(a: dict, b: dict) -> bool:
    return max(a["date_debut_reel"], b["date_debut_reel"]) < min(
        a["date_fin_reel"], b["date_fin_reel"]
    )


def build_pipeline() -> dict:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Export ATC introuvable : {INPUT_PATH}")

    df = calculate_coverage(pd.read_csv(INPUT_PATH))
    df.to_csv(SCRIPT_DIR / "data_prete_pour_graphe_reel.csv", index=False)

    df["code_atc"] = df["code_atc"].map(scalar).str.upper()
    df_pharma = df[~df["code_atc"].isin(CODES_EXCLUS)].copy()

    # Graphe compact conservé pour compatibilité avec l'assemblage GNN.
    nodes: list[dict] = []
    edges: list[dict] = []
    registered_nodes: set[str] = set()
    prescribed_edges: dict[tuple[str, str], int] = {}

    # Graphe de connaissances complet.
    kg_nodes: list[dict] = []
    kg_edges: list[dict] = []
    kg_registered: set[str] = set()
    drug_codes: set[str] = set()
    patient_drugs: dict[str, set[str]] = {}
    patient_alerts: dict[str, list[dict]] = {}

    for row_index, row in df_pharma.iterrows():
        patient = scalar(row["patient_id"])
        atc = scalar(row["code_atc"]).upper()
        patient_id = f"PATIENT_{safe_identifier(patient)}"
        drug_id = f"DRUG_{atc}"
        disp_id = f"DISPENSATION_{row_index}"
        drug_codes.add(atc)
        patient_drugs.setdefault(patient, set()).add(atc)

        add_node(nodes, registered_nodes, patient_id, "patient", f"Patient {patient}")
        add_node(nodes, registered_nodes, drug_id, "drug", scalar(row["medicament_nom"]), {"atc": atc})
        key = (patient, atc)
        if key in prescribed_edges:
            edges[prescribed_edges[key]]["nb_delivrances"] += 1
        else:
            add_edge(edges, patient_id, drug_id, "PRESCRIBED_TO", {"nb_delivrances": 1})
            prescribed_edges[key] = len(edges) - 1

        # Nœuds et relations de connaissance pour cette délivrance.
        add_node(kg_nodes, kg_registered, patient_id, "patient", f"Patient {patient}")
        add_node(kg_nodes, kg_registered, drug_id, "drug", scalar(row["medicament_nom"]), {"atc": atc})
        add_node(kg_nodes, kg_registered, disp_id, "dispensation", f"Délivrance {row_index}", {
            "ordonnance_id": scalar(row["ordonnance_id"]),
            "date_achat": row["date_achat"].isoformat(),
            "date_debut_reel": row["date_debut_reel"].isoformat(),
            "date_fin_reel": row["date_fin_reel"].isoformat(),
            "duree_couverture_jours": float(row["duree_couverture_jours"]),
            "couverture_source": row["couverture_source"],
            "couverture_confiance": row["couverture_confiance"],
            "quantity": row["quantity"],
            "dose_journaliere": row["dose_journaliere"],
        })
        add_edge(kg_edges, patient_id, disp_id, "HAS_DISPENSATION")
        add_edge(kg_edges, disp_id, drug_id, "DISPENSES")
        if patient and atc:
            add_edge(kg_edges, patient_id, drug_id, "EXPOSED_TO")

        pharmacy = scalar(row["pharmacie_id"])
        if pharmacy:
            pharmacy_id = f"PHARMACY_{safe_identifier(pharmacy)}"
            add_node(kg_nodes, kg_registered, pharmacy_id, "pharmacy", f"Pharmacie {pharmacy}")
            add_edge(kg_edges, disp_id, pharmacy_id, "DISPENSED_BY")

        substance = scalar(row["denomination_substance"])
        for molecule in [part.strip() for part in substance.split("|") if part.strip()]:
            molecule_id = f"MOLECULE_{safe_identifier(molecule)}"
            add_node(kg_nodes, kg_registered, molecule_id, "molecule", molecule)
            add_edge(kg_edges, drug_id, molecule_id, "HAS_ACTIVE_SUBSTANCE")

        for level in ATC_CLASS_LEVELS:
            prefix = atc[:level]
            class_id = f"ATC_L{level}_{prefix}"
            add_node(kg_nodes, kg_registered, class_id, "atc_class", f"Classe ATC {prefix}", {
                "atc_prefix": prefix, "atc_level": level,
            })
            add_edge(kg_edges, drug_id, class_id, "BELONGS_TO_ATC_CLASS")

    # Relations ANSM pertinentes pour les médicaments réellement présents.
    interaction_pairs: set[tuple[str, str]] = set()
    for _, interaction in load_interactions().iterrows():
        atc_1 = scalar(interaction.get("atc_1", "")).upper()
        atc_2 = scalar(interaction.get("atc_2", "")).upper()
        pair = tuple(sorted((atc_1, atc_2)))
        if not atc_1 or not atc_2 or atc_1 == atc_2 or atc_1 not in drug_codes or atc_2 not in drug_codes:
            continue
        if pair in interaction_pairs:
            continue
        interaction_pairs.add(pair)
        add_edge(kg_edges, f"DRUG_{pair[0]}", f"DRUG_{pair[1]}", "INTERACTS_WITH", {
            "gravite": scalar(interaction.get("gravite", "")),
            "description": scalar(interaction.get("description", "")),
            "source": "ANSM",
            "symmetric": True,
        })

    risk_rows: list[dict] = []
    n_alertes = 0
    for patient, group in df_pharma.groupby("patient_id"):
        patient_key = scalar(patient)
        achats = group.sort_values("date_debut_reel").to_dict("records")
        alertes = detecter_alertes_patient(achats)
        patient_alerts[patient_key] = alertes
        n_alertes += len(alertes)
        score = 0.0
        for alerte in alertes:
            gravite = scalar(alerte.get("gravite", ""))
            score += RISK_WEIGHTS.get(gravite, 0.0)
            if alerte["type"] == "OVERDOSE_RISK":
                add_edge(edges, f"PATIENT_{patient_key}", f"DRUG_{alerte['atc']}", "OVERDOSE_RISK", {
                    "dose_mg": alerte["dose_mg"], "limit_mg": alerte["limit_mg"],
                })
            elif alerte["type"] == "SAME_THERAPEUTIC_CLASS":
                add_edge(edges, f"DRUG_{alerte['atc1']}", f"DRUG_{alerte['atc2']}", "SAME_THERAPEUTIC_CLASS")
            elif alerte["type"] == "TOXIC_INTERACTION":
                add_edge(edges, f"DRUG_{alerte['atc1']}", f"DRUG_{alerte['atc2']}", "TOXIC_INTERACTION", {
                    "gravite": alerte.get("gravite", ""), "source": alerte.get("source", "ANSM"),
                })
                add_edge(kg_edges, f"DRUG_{alerte['atc1']}", f"DRUG_{alerte['atc2']}", "COEXPOSED_RISK", {
                    "patient_id": patient_key, "gravite": alerte.get("gravite", ""),
                    "source": "raisonnement_couverture",
                })
        risk_rows.append({
            "patient_id": patient_key,
            "nb_medicaments": len(patient_drugs.get(patient_key, set())),
            "nb_alertes": len(alertes),
            "risk_score": score,
            "risk_level": "CRITICAL" if score >= 10 else "MODERATE" if score > 0 else "LOW",
        })

    pd.DataFrame(nodes).to_csv(SCRIPT_DIR / "nodes_reel.csv", index=False)
    pd.DataFrame(edges).to_csv(SCRIPT_DIR / "edges_reel.csv", index=False)
    pd.DataFrame(kg_nodes).to_csv(SCRIPT_DIR / "nodes_connaissances.csv", index=False)
    pd.DataFrame(kg_edges).to_csv(SCRIPT_DIR / "edges_connaissances.csv", index=False)
    pd.DataFrame(risk_rows).sort_values("risk_score", ascending=False).to_csv(
        SCRIPT_DIR / "patient_risk_summary.csv", index=False
    )

    manifest = {
        "pipeline_version": "2026-knowledge-graph-v1",
        "input": str(INPUT_PATH),
        "interaction_source": str(INTERACTIONS_PATH),
        "coverage_interval": "[date_debut_reel, date_fin_reel[",
        "default_coverage_days": DEFAULT_COVERAGE_DAYS,
        "coverage_sources": df["couverture_source"].value_counts().to_dict(),
        "compact_graph": {"nodes": len(nodes), "edges": len(edges)},
        "knowledge_graph": {"nodes": len(kg_nodes), "edges": len(kg_edges)},
        "patients": len(patient_drugs),
        "drugs": len(drug_codes),
        "ansm_interaction_pairs": len(interaction_pairs),
        "alerts": n_alertes,
        "assumptions": [
            "La couverture calculée à partir de la posologie suppose une prise conforme.",
            "Une durée absente ou non positive est remplacée par 30 jours et marquée hypothese_faible.",
            "Une interaction absente du thésaurus ANSM ne doit pas être interprétée comme une preuve d'absence.",
        ],
    }
    (SCRIPT_DIR / "knowledge_graph_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = build_pipeline()
    print("✅ Pipeline symbolique terminé")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
