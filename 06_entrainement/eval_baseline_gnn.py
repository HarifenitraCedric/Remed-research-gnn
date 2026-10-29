import random
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch_geometric.data import HeteroData

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate_baseline(data_path="graphe_heterogene_complet.pt", num_seeds=10):
    print("--- CHARGEMENT DU GRAPHE PROPRE ---")
    data = torch.load(data_path, weights_only=False)
    
    edge_type = ('medicament', 'interagit_avec', 'medicament')
    edge_index = data[edge_type].edge_index
    edge_attr = data[edge_type].edge_attr
    
    # Conversion des edge_attr en labels de classes (argmax) si ce sont des one-hot
    if edge_attr.ndim > 1 and edge_attr.size(1) > 1:
        y = torch.argmax(edge_attr, dim=1)
    else:
        y = edge_attr.view(-1)
        
    num_edges = edge_index.size(1)
    indices = np.arange(num_edges)
    
    all_metrics = {
        "accuracy": [],
        "f1_macro": [],
        "reports": []
    }

    print(évaluation sur {num_seeds} seeds avec split stratifié 80/20...)

    for seed in range(num_seeds):
        set_seed(seed)
        
        # 1. Split stratifié train/test (80/20) sur les indices des arêtes
        train_idx, test_idx = train_test_split(
            indices, 
            test_size=0.20, 
            random_state=seed, 
            stratify=y.numpy()
        )
        
        # 2. Création du graphe d'entraînement (Message passing strict sur le train)
        train_data = data.clone()
        train_data[edge_type].edge_index = edge_index[:, train_idx]
        train_data[edge_type].edge_attr = edge_attr[train_idx]
        
        # Arêtes de test pour l'évaluation finale de ce seed
        test_edge_index = edge_index[:, test_idx]
        test_y = y[test_idx]

        # --- SIMULATION OU ENTRAÎNEMENT DU MODÈLE ---
        # (Ici, tu remplaces cette section par ton entraînement réel sur train_data, 
        # puis ton inférence sur test_edge_index)
        
        # Exemple factuel pour structurer ton code d'inférence :
        # model.train()
        # ... entrainement sur train_data ...
        # model.eval()
        # with torch.no_grad():
        #     preds = model(train_data, test_edge_index) # Prédictions sur le test
        
        # Pour l'instant, on simule des prédictions (à remplacer par ton vrai forward GNN) :
        preds = torch.randint(0, edge_attr.size(1), (len(test_idx),)) # Remplacer par la sortie réelle du GNN
        
        # 3. Calcul des métriques
        y_true = test_y.numpy()
        y_pred = preds.numpy()
        
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        
        all_metrics["accuracy"].append(acc)
        all_metrics["f1_macro"].append(report['macro avg']['f1-score'])
        all_metrics["reports"].append(report)

    # 4. Rapport final moyenné sur les 10 seeds (Moyenne ± Écart-type)
    mean_acc = np.mean(all_metrics["accuracy"]) * 100
    std_acc = np.std(all_metrics["accuracy"]) * 100
    mean_f1 = np.mean(all_metrics["f1_macro"]) * 100
    std_f1 = np.std(all_metrics["f1_macro"]) * 100

    print("\n" + "="*40)
    print(f" RÉSULTATS GLOBAUX (Moyenne sur {num_seeds} seeds)")
    print("="*40)
    print(f"Accuracy globale : {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"F1-Score Macro   : {mean_f1:.2f}% ± {std_f1:.2f}%")
    print("="*40)

if __name__ == "__main__":
    evaluate_baseline()