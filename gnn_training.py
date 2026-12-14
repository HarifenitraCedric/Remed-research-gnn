"""Évaluation reproductible par paire : train/validation/test, jamais par sens d'arête."""
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import torch_geometric
import torch_geometric.transforms as T
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from atc_features import construire_matrice
from gnn_model import CLASSES, LEGACY, SYMMETRIC, REL, PairMLP, RemedHeteroGNN

ROOT = Path(__file__).resolve().parent
VERSION = '2026-gnn-validation-v3'
# Fixés avant de consulter les tests ; sélection exclusivement sur la validation.
CANDIDATES = [dict(lr=0.003, weight_power=0.5), dict(lr=0.003, weight_power=1.0)]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def unique_pairs(edge_index, attributes, n_nodes):
    if attributes.ndim != 2 or attributes.shape != (edge_index.shape[1], len(CLASSES)):
        raise ValueError('Il faut exactement cinq labels one-hot par arête.')
    if not torch.all((attributes == 0) | (attributes == 1)) or not torch.all(attributes.sum(1) == 1):
        raise ValueError('Les labels doivent être one-hot, sans gravité ambiguë.')
    if edge_index.numel() == 0 or edge_index.min() < 0 or edge_index.max() >= n_nodes:
        raise ValueError('Indices de médicaments invalides.')
    labels = attributes.argmax(1)
    grouped = {}
    for (a, b), label in zip(edge_index.t().tolist(), labels.tolist()):
        if a == b:
            raise ValueError('Une interaction ne doit pas relier un médicament à lui-même.')
        key = (min(a, b), max(a, b))
        if key in grouped and grouped[key] != label:
            raise ValueError(f'Gravités contradictoires pour la paire {key}.')
        grouped[key] = label
    keys = sorted(grouped)
    return torch.tensor(keys, dtype=torch.long).t(), torch.tensor([grouped[k] for k in keys])


def split_pairs(labels, seed):
    """20 % test, puis 20 % du restant en validation (64/16/20 environ)."""
    generator = torch.Generator().manual_seed(seed)
    test = torch.zeros(len(labels), dtype=torch.bool)
    # Même tirage externe que la v2 ; les paires sont triées dans le même ordre.
    for c in range(len(CLASSES)):
        ids = (labels == c).nonzero().flatten()
        if len(ids) < 5:
            raise ValueError(f'Classe {CLASSES[c]} trop rare pour trois jeux stratifiés.')
        ids = ids[torch.randperm(len(ids), generator=generator)]
        test[ids[:max(1, round(0.2 * len(ids)))]] = True
    validation = torch.zeros_like(test)
    for c in range(len(CLASSES)):
        ids = ((labels == c) & ~test).nonzero().flatten()
        ids = ids[torch.randperm(len(ids), generator=generator)]
        validation[ids[:max(1, round(0.2 * len(ids)))]] = True
    return ~test & ~validation, validation, test


def message_graph(data, pairs, labels, train_mask):
    graph = copy.deepcopy(data)
    # Ne pas conserver une éventuelle relation inverse d'un ancien export.
    for relation in list(graph.edge_types):
        if relation[0] == relation[2] == 'medicament':
            del graph[relation]
    known = pairs[:, train_mask & (labels != 4)]
    graph[REL].edge_index = known
    return T.ToUndirected()(graph)


def class_weights(labels, power):
    counts = torch.bincount(labels, minlength=len(CLASSES)).float().clamp(min=1)
    weights = counts.pow(-power)
    return weights / weights.mean()


def metrics(logits, labels, temperature=1.0):
    probs = (logits / temperature).softmax(-1).detach().cpu().numpy()
    y = labels.cpu().numpy()
    predicted = probs.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=list(range(len(CLASSES))), zero_division=0)
    confidence = probs.max(1)
    ece = 0.0
    for low in np.arange(0, 1, 0.1):
        mask = (confidence > low) & (confidence <= low + 0.1)
        if mask.any():
            ece += mask.mean() * abs((predicted[mask] == y[mask]).mean() - confidence[mask].mean())
    binary = y != 4
    return dict(acc=float(accuracy_score(y, predicted)), f1_macro=float(f1.mean()),
                precision=precision.tolist(), rappel=recall.tolist(), f1=f1.tolist(), n=support.tolist(),
                balanced_accuracy=float(recall.mean()), confusion_matrix=confusion_matrix(y, predicted, labels=range(5)).tolist(),
                auroc_interaction=float(roc_auc_score(binary, 1-probs[:, 4])) if len(np.unique(binary)) == 2 else None,
                auprc_interaction=float(average_precision_score(binary, 1-probs[:, 4])) if binary.any() else None,
                nll=float(F.cross_entropy(logits / temperature, labels)), ece=float(ece),
                brier=float(np.square(probs - np.eye(5)[y]).sum(1).mean()))


def fit(data, x, pairs, labels, train, validation, seed, architecture=SYMMETRIC,
        lr=0.003, weight_power=0.5, max_epochs=200, patience=30, mlp=False, fixed_epochs=False):
    seed_everything(seed)
    graph = message_graph(data, pairs, labels, train)
    model = PairMLP(x.shape[1]) if mlp else RemedHeteroGNN(
        int(data['patient'].num_nodes), x.shape[1], architecture=architecture)
    def forward(idx):
        if mlp:
            return model(x, idx)
        return model({'patient': model.patient_emb.weight, 'medicament': x}, graph.edge_index_dict, idx)
    model.eval()
    with torch.no_grad():
        forward(pairs[:, :1])  # Initialise les couches lazy avant l'optimiseur.
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    weights = class_weights(labels[train], weight_power)
    train_pairs, train_y = pairs[:, train], labels[train]
    if architecture == LEGACY and not mlp:
        train_pairs = torch.cat([train_pairs, train_pairs.flip(0)], 1)
        train_y = train_y.repeat(2)
    best_score, best_loss, best_epoch, best_state = -1., float('inf'), 0, None
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(forward(train_pairs), train_y, weight=weights)
        if not torch.isfinite(loss):
            raise RuntimeError('Perte non finie ; entraînement interrompu.')
        loss.backward()
        if architecture != LEGACY or mlp:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if fixed_epochs:
            best_epoch = epoch
            continue
        model.eval()
        with torch.no_grad():
            val_logits = forward(pairs[:, validation])
            val = metrics(val_logits, labels[validation])
        if val['f1_macro'] > best_score + 1e-6 or (abs(val['f1_macro']-best_score) <= 1e-6 and val['nll'] < best_loss):
            best_score, best_loss, best_epoch = val['f1_macro'], val['nll'], epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = forward(pairs[:, validation]).detach()
    details = dict(best_epoch=best_epoch, epochs_run=epoch, seconds=time.perf_counter()-started,
                   validation=metrics(val_logits, labels[validation]), lr=lr, weight_power=weight_power)
    return model, forward, val_logits, details


def calibrate_temperature(logits, labels):
    # Grille unidimensionnelle déterministe, validation uniquement ; T=1 est candidat.
    temperatures = torch.cat([torch.logspace(-0.5, 1., 80), torch.ones(1)])
    losses = torch.stack([F.cross_entropy(logits / t, labels) for t in temperatures])
    return float(temperatures[losses.argmin()])


def summarize(values):
    # Les splits se recouvrent : ce n'est pas un IC de généralisation indépendant.
    return dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)) if len(values)>1 else 0.,
                min=float(min(values)), max=float(max(values)))


def summarize_records(records):
    summary = {f'{name}_{metric}': summarize([r[name][metric] for r in records])
               for name in ('gnn', 'legacy', 'mlp')
               for metric in ('acc', 'f1_macro', 'auroc_interaction', 'auprc_interaction', 'nll', 'ece', 'brier')}
    for name in ('gnn', 'legacy', 'mlp'):
        summary[f'{name}_precision_macro'] = summarize([float(np.mean(r[name]['precision'])) for r in records])
    summary['paired_f1_gain'] = summarize([r['gnn']['f1_macro']-r['legacy']['f1_macro'] for r in records])
    return summary


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    source = Path(args.graph).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = torch.load(source, map_location='cpu', weights_only=False)
    mapping = {str(k).strip().upper(): int(v) for k, v in data['medicament'].mapping_cis_to_idx.items()}
    atc_pattern = re.compile(r'^[A-Z]\d{2}([A-Z]([A-Z](\d{2})?)?)?$')
    if not mapping or sum(bool(atc_pattern.fullmatch(k)) for k in mapping) < 0.9 * len(mapping):
        raise ValueError('Le mapping doit contenir des codes ATC pour construire les features hiérarchiques.')
    x_np, vocab = construire_matrice(mapping)
    x = torch.from_numpy(x_np)
    if len(mapping) != int(data['medicament'].num_nodes):
        raise ValueError('Mapping et graphe incompatibles.')
    data['medicament'].x = x
    pairs, labels = unique_pairs(data[REL].edge_index, data[REL].edge_attr, len(mapping))
    print(f'{len(mapping)} médicaments, {len(labels)} paires uniques, effectifs {torch.bincount(labels).tolist()}', flush=True)
    records = []
    deployment = None
    for seed in range(args.seed, args.seed + args.seeds):
        train, validation, test = split_pairs(labels, seed)
        candidates = []
        for config in CANDIDATES:
            candidates.append(fit(data, x, pairs, labels, train, validation, seed,
                                  max_epochs=args.epochs, patience=args.patience, **config))
        selected = max(candidates, key=lambda item: (item[3]['validation']['f1_macro'], -item[3]['validation']['nll']))
        model, forward, val_logits, details = selected
        temperature = calibrate_temperature(val_logits, labels[validation])
        with torch.no_grad():
            logits = forward(pairs[:, test])
            improved = metrics(logits, labels[test], temperature)
            raw = metrics(logits, labels[test])
        # Référence historique : mêmes 80 % externes et 200 époques sans validation.
        old_model, old_forward, _, old_details = fit(data, x, pairs, labels, ~test, validation, seed,
            architecture=LEGACY, lr=0.01, weight_power=1., max_epochs=args.epochs, fixed_epochs=True)
        with torch.no_grad():
            # Les deux orientations comptaient deux observations dans l'ancien rapport.
            both = torch.cat([pairs[:, test], pairs[:, test].flip(0)], 1)
            old = metrics(old_forward(both), labels[test].repeat(2))
            old_logits = old_forward(pairs[:, test])
            reverse_logits = old_forward(pairs[:, test].flip(0))
            old['order_probability_gap_max'] = float((old_logits.softmax(-1)-reverse_logits.softmax(-1)).abs().max())
        # Même budget de sélection et même calibration que le nouveau GNN.
        mlp_candidates = [fit(data, x, pairs, labels, train, validation, seed,
            mlp=True, max_epochs=args.epochs, patience=args.patience, **config) for config in CANDIDATES]
        mlp_model, mlp_forward, mlp_val, mlp_details = max(mlp_candidates,
            key=lambda item: (item[3]['validation']['f1_macro'], -item[3]['validation']['nll']))
        mlp_temperature = calibrate_temperature(mlp_val, labels[validation])
        with torch.no_grad():
            mlp_result = metrics(mlp_forward(pairs[:, test]), labels[test], mlp_temperature)
        record = dict(seed=seed, gnn=improved, uncalibrated=raw, legacy=old, mlp=mlp_result,
                      training=details, candidates=[c[3] for c in candidates], temperature=temperature,
                      legacy_training=old_details, mlp_training=mlp_details,
                      mlp_candidates=[c[3] for c in mlp_candidates], mlp_temperature=mlp_temperature,
                      split={name: pairs[:, mask].t().tolist() for name, mask in [('train', train), ('validation', validation), ('test', test)]})
        records.append(record)
        print(f'seed {seed}: F1 ancien={old["f1_macro"]:.3f}, nouveau={improved["f1_macro"]:.3f}, MLP={mlp_result["f1_macro"]:.3f}; époque {details["best_epoch"]}, T={temperature:.2f}', flush=True)
        if deployment is None:
            # Graine fixée à l'avance ; jamais la meilleure graine de test.
            deployment = (copy.deepcopy(model.state_dict()), temperature, details, train.clone())
        (output / 'progress.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    summary = summarize_records(records)
    report = dict(training_version=VERSION, classes=CLASSES, n_seeds=args.seeds, records=records, summary=summary,
        protocol='64/16/20 par paire non orientée ; validation et test absents du message passing GNN/MLP ; référence historique 80/20',
        evaluation_unit='une paire unique pour GNN/MLP ; deux orientations pour la référence historique',
        candidate_selection='F1 macro validation puis NLL validation ; test jamais utilisé pour sélectionner',
        uncertainty='écarts-types descriptifs entre partitions recouvrantes, pas IC indépendant',
        negative_label_semantics='absence du thésaurus, pas absence clinique prouvée',
        scope='transductif, médicaments déjà présents ; pas de validation sur médicaments inconnus',
        graph_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        versions=dict(python=platform.python_version(), torch=torch.__version__, pyg=torch_geometric.__version__),
        command_args=vars(args))
    (output / 'evaluation_gnn.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    state, temperature, details, train = deployment
    # Exporte exactement l'encodeur évalué de la graine préfixée. Le graphe de
    # connaissance reste complet pour ANSM ; le masque limite le message passing.
    data.gnn_message_pair_index = pairs[:, train & (labels != 4)]
    torch.save(data, output / 'graphe_gnn_deploiement.pt')
    torch.save(state, output / 'remed_gnn_weights.pt')
    metadata = dict(num_patients=int(data['patient'].num_nodes), num_medicaments=len(mapping),
                    embed_dim=64, hidden_dim=64, out_dim=32, n_features=x.shape[1],
                    architecture=SYMMETRIC, temperature=temperature, training_version=VERSION,
                    deployment_seed=args.seed, best_epoch=details['best_epoch'],
                    message_graph='train_only', features='atc_hierarchique_4_niveaux',
                    evaluation_scope='transductive_pair_holdout',
                    negative_label_semantics='absent_du_thesaurus_ansm',
                    n_unique_pairs=int(len(labels)),
                    artifact_sha256={name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                                     for name in ('remed_gnn_weights.pt', 'graphe_gnn_deploiement.pt')})
    (output / 'mappings_remed.json').write_text(json.dumps(dict(med_to_idx=mapping,
        idx_to_class={str(i): c for i,c in enumerate(CLASSES)}, metadata=metadata), indent=2), encoding='utf-8')
    (output / 'atc_feature_vocab.json').write_text(json.dumps(vocab, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', default=str(ROOT / 'graphe_heterogene_complet_avec_negatifs.pt'))
    parser.add_argument('--output', default=os.environ.get('REMED_OUTPUT_DIR', str(ROOT / 'experiments/gnn_v3')))
    parser.add_argument('--seeds', type=int, default=int(os.environ.get('N_SEEDS', '10')))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if min(args.seeds, args.epochs, args.patience, args.threads) < 1:
        parser.error('seeds, epochs, patience et threads doivent être positifs')
    run(args)


if __name__ == '__main__':
    main()
