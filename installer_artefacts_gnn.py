"""Installer un lot GNN local après vérification de sa parité avec l'évaluation."""
import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'05_api_deploiement'))
from app_api_v2 import ModelService
from gnn_training import metrics, unique_pairs
from gnn_model import REL

FILES = ['remed_gnn_weights.pt', 'graphe_gnn_deploiement.pt', 'atc_feature_vocab.json',
         'evaluation_gnn.json', 'mappings_remed.json']


def verify(source):
    source = Path(source).resolve()
    for name in FILES:
        if not (source/name).is_file():
            raise ValueError(f'Lot incomplet : {name}')
    service = ModelService()
    service.device = torch.device('cpu')
    service.load_artifacts(str(source/FILES[0]), str(source/'mappings_remed.json'), str(source/FILES[1]))
    metadata = service.mappings['metadata']
    report = json.loads((source/'evaluation_gnn.json').read_text())
    if report['training_version'] != metadata['training_version']:
        raise ValueError('Versions du rapport et des poids incompatibles.')
    record = next(r for r in report['records'] if r['seed'] == metadata['deployment_seed'])
    data = torch.load(source/FILES[1], map_location='cpu', weights_only=False)
    pairs, y = unique_pairs(data[REL].edge_index, data[REL].edge_attr, len(service.med_to_idx))
    labels = {tuple(pair): label for pair, label in zip(pairs.t().tolist(), y.tolist())}
    test_pairs = torch.tensor(record['split']['test']).t()
    test_y = torch.tensor([labels[tuple(pair)] for pair in record['split']['test']])
    with torch.inference_mode():
        logits = service.model.decode(service.med_embeddings, test_pairs)
        actual = metrics(logits, test_y, service.temperature)
    for key in ('acc', 'f1_macro', 'nll'):
        if abs(actual[key] - record['gnn'][key]) > 1e-5:
            raise ValueError(f'Les artefacts ne reproduisent pas le rapport : {key}')
    return actual


def install(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        raise ValueError('La source et la destination doivent être différentes.')
    actual = verify(source)
    backup = ROOT/'experiments/backups'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup.mkdir(parents=True)
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if (target/name).exists():
            shutil.copy2(target/name, backup/name)
    for name in FILES:  # Le mapping et ses empreintes sont publiés en dernier.
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copy2(source/name, temporary)
            os.replace(temporary, target/name)
        finally:
            temporary.unlink(missing_ok=True)
    print(f'Lot vérifié et installé dans {target}. Sauvegarde : {backup}')
    print(f'Parité confirmée : accuracy={actual["acc"]:.6f}, F1={actual["f1_macro"]:.6f}')
    print('Redémarrer le processus Uvicorn pour charger les nouveaux poids en mémoire.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=str(ROOT/'experiments/gnn_v3'))
    parser.add_argument('--target', default=str(ROOT/'05_api_deploiement'))
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.verify_only:
        print(json.dumps(verify(args.source), indent=2))
    else:
        install(args.source, args.target)
