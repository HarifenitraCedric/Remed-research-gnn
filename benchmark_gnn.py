"""Mesure locale du calcul neuronal, sans réseau ni temps de sérialisation HTTP."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '05_api_deploiement'))
from app_api_v2 import ModelService


def benchmark(artifact_dir, repeats=100):
    artifact_dir = Path(artifact_dir).resolve()
    torch.set_num_threads(1)
    service = ModelService()
    service.device = torch.device('cpu')
    service.load_artifacts(str(artifact_dir/'remed_gnn_weights.pt'), str(artifact_dir/'mappings_remed.json'),
                           str(artifact_dir/'graphe_gnn_deploiement.pt'))
    pairs = torch.combinations(torch.arange(min(10, len(service.med_to_idx))), r=2).t()
    x = {'patient': service.model.patient_emb.weight, 'medicament': service.data_bidirect['medicament'].x}
    @torch.inference_mode()
    def uncached():
        logits = service.model(x, service.data_bidirect.edge_index_dict, pairs)
        return (logits / service.temperature).softmax(-1)
    def cached():
        return service.predict_probabilities(pairs)
    torch.testing.assert_close(uncached(), cached())
    functions = [('full_graph_each_request', uncached), ('cached_embeddings', cached)]
    times = {name: [] for name, _ in functions}
    for _ in range(10):
        for _, fn in functions: fn()
    for repeat in range(repeats):
        # Alterner l'ordre réduit le biais de charge/température du processeur.
        for name, fn in (functions if repeat % 2 == 0 else functions[::-1]):
            start = time.perf_counter_ns()
            fn()
            times[name].append((time.perf_counter_ns()-start)/1e6)
    results = {name: dict(median_ms=statistics.median(values), min_ms=min(values)) for name, values in times.items()}
    results.update(pairs=int(pairs.shape[1]), repeats=repeats, threads=1, device='cpu',
                   scope='calcul neuronal uniquement, hors HTTP et sérialisation')
    results['speedup'] = results['full_graph_each_request']['median_ms']/results['cached_embeddings']['median_ms']
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', default=str(ROOT/'05_api_deploiement'))
    parser.add_argument('--output')
    args = parser.parse_args()
    results = benchmark(args.artifacts)
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))
