import json
from pathlib import Path
from typing import Dict, List, Set


def charger_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def analyser_couverture(
    export_path: str = r"C:\RMD\api\var\export_couverture_gnn.json", 
    mappings_path: str = "mappings_remed.json"
):
    # Utilisation d'un Path absolu ou direct
    path_json = Path(export_path)
    base_dir = Path(__file__).resolve().parent
    
    # 1. Chargement des fichiers JSON
    data_export = charger_json(path_json)
    mappings = charger_json(base_dir / mappings_path)

    ordonnances = data_export.get("data", [])
    med_to_idx: Dict[str, int] = mappings.get("med_to_idx", {})
    cis_to_med: Dict[str, str] = mappings.get("cis_to_med", {})

    # Ensemble de toutes les clés/identifiants connus par le GNN (en majuscules)
    gnn_known_keys: Set[str] = {str(k).strip().upper() for k in med_to_idx.keys()}
    gnn_known_cis: Set[str] = {str(k).strip().upper() for k in cis_to_med.keys()}

    total_ordonnances = len(ordonnances)
    ordonnances_couvertes_100 = 0
    ordonnances_couvertes_partiel = 0
    ordonnances_non_couvertes = 0

    tous_meds_db: Set[str] = set()
    meds_couverts_db: Set[str] = set()
    meds_manquants_db: Dict[str, int] = {}  # ID/ATC -> fréquence de manque

    # 2. Analyse ordonnance par ordonnance
    for ordonnance in ordonnances:
        med_ids = [str(m).strip().upper() for m in ordonnance.get("medication_ids", [])]
        if not med_ids:
            continue

        meds_valides_ordonnance = 0

        for med_id in med_ids:
            tous_meds_db.add(med_id)

            # Nettoyage et normalisation du code ATC
            med_code_atc = str(med_id).strip().upper()

            # Vérification si le code ATC existe dans le dictionnaire med_to_idx du GNN
            is_known = (
                med_code_atc in gnn_known_keys or 
                med_code_atc in gnn_known_cis or
                f"MED_{med_code_atc}" in gnn_known_keys
            )

            if is_known:
                meds_couverts_db.add(med_code_atc)
                meds_valides_ordonnance += 1
            else:
                meds_manquants_db[med_code_atc] = meds_manquants_db.get(med_code_atc, 0) + 1

        # Statut de couverture de l'ordonnance
        if meds_valides_ordonnance == len(med_ids):
            ordonnances_couvertes_100 += 1
        elif meds_valides_ordonnance > 0:
            ordonnances_couvertes_partiel += 1
        else:
            ordonnances_non_couvertes += 1

    # 3. Métriques globales
    total_meds_distincts = len(tous_meds_db)
    total_meds_couverts = len(meds_couverts_db)
    
    pct_meds = (total_meds_couverts / total_meds_distincts * 100) if total_meds_distincts > 0 else 0
    pct_ord_full = (ordonnances_couvertes_100 / total_ordonnances * 100) if total_ordonnances > 0 else 0

    # 4. Affichage du rapport
    print("==================================================")
    print("      RAPPORT DE COUVERTURE DU MODÈLE GNN        ")
    print("==================================================")
    print(f" Ordonnances analysées : {total_ordonnances}")
    print(f" Médicaments uniques en BDD : {total_meds_distincts}")
    print("--------------------------------------------------")
    print(" COUVERTURE DES MÉDICAMENTS :")
    print(f"   • Médicaments connus par le GNN : {total_meds_couverts} / {total_meds_distincts} ({pct_meds:.2f}%)")
    print(f"   • Médicaments inconnus (Hors Vocabulaire) : {len(meds_manquants_db)}")
    print("--------------------------------------------------")
    print(" COUVERTURE DES ORDONNANCES :")
    print(f"   • 100% exploitables (tous les médicaments connus) : {ordonnances_couvertes_100} ({pct_ord_full:.2f}%)")
    print(f"   • Partiellement exploitables : {ordonnances_couvertes_partiel}")
    print(f"   • Inexploitables (0 médicament connu) : {ordonnances_non_couvertes}")
    print("==================================================")

    # Top 10 des médicaments manquants les plus fréquents
    if meds_manquants_db:
        print("\n Top médicaments manquants à intégrer au graphe en priorité :")
        sorted_manquants = sorted(meds_manquants_db.items(), key=lambda x: x[1], reverse=True)[:10]
        for med_id, freq in sorted_manquants:
            print(f"   - Médicament ID '{med_id}' : présent dans {freq} ordonnance(s)")

    # Exporter le rapport en JSON
    rapport = {
        "total_ordonnances": total_ordonnances,
        "total_meds_db": total_meds_distincts,
        "couverture_medicaments_pct": round(pct_meds, 2),
        "couverture_ordonnances_100_pct": round(pct_ord_full, 2),
        "meds_manquants": meds_manquants_db
    }
    with open(base_dir / "rapport_couverture_result.json", "w", encoding="utf-8") as f:
        json.dump(rapport, f, indent=4, ensure_ascii=False)
        
    print(f"\nRapport détaillé sauvegardé dans : {base_dir / 'rapport_couverture_result.json'}")

if __name__ == "__main__":
    analyser_couverture()