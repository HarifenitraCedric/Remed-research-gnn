"""Régressions du protocole, des artefacts et de l'inférence GNN."""
import json
import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import HeteroData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '05_api_deploiement'))
from gnn_model import CLASSES, LEGACY, SYMMETRIC, REL, RemedHeteroGNN
from gnn_training import split_pairs, unique_pairs, message_graph, calibrate_temperature
import app_api_v2 as api


def asgi_request(path, payload=None):
    """Exerce le routage HTTP ASGI sans socket ni dépendance httpx."""
    async def request():
        messages = []
        body = json.dumps(payload).encode() if payload is not None else b''
        scope = dict(type='http', asgi={'version': '3.0'}, http_version='1.1',
                     method='POST' if payload is not None else 'GET', scheme='http',
                     path=path, raw_path=path.encode(), query_string=b'', root_path='',
                     headers=[(b'content-type', b'application/json')],
                     server=('test', 80), client=('test', 123))
        async def receive():
            return {'type': 'http.request', 'body': body, 'more_body': False}
        async def send(message):
            messages.append(message)
        await asyncio.wait_for(api.app(scope, receive, send), timeout=5)
        status = next(m['status'] for m in messages if m['type'] == 'http.response.start')
        result = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
        return status, json.loads(result)
    return asyncio.run(request())


def small_graph():
    data = HeteroData()
    data['patient'].num_nodes = 2
    data['medicament'].num_nodes = 4
    data['medicament'].x = torch.eye(4)
    data['medicament'].mapping_cis_to_idx = {'A01AA01': 0, 'A01AA02': 1, 'B01AA01': 2, 'C01AA01': 3}
    data['patient', 'a_prescrit', 'medicament'].edge_index = torch.tensor([[0, 0, 1], [0, 1, 2]])
    data[REL].edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    data[REL].edge_attr = torch.nn.functional.one_hot(torch.tensor([2, 2, 4, 4]), 5).float()
    return data


class ProtocolTests(unittest.TestCase):
    def test_inverse_edges_count_as_one_pair(self):
        data = small_graph()
        pairs, y = unique_pairs(data[REL].edge_index, data[REL].edge_attr, 4)
        self.assertEqual(pairs.t().tolist(), [[0, 1], [2, 3]])
        self.assertEqual(y.tolist(), [2, 4])

    def test_conflicting_labels_are_rejected(self):
        data = small_graph()
        data[REL].edge_attr[1] = torch.tensor([1., 0., 0., 0., 0.])
        with self.assertRaisesRegex(ValueError, 'contradictoires'):
            unique_pairs(data[REL].edge_index, data[REL].edge_attr, 4)

    def test_split_is_reproducible_disjoint_and_stratified(self):
        y = torch.arange(5).repeat_interleave(20)
        masks = split_pairs(y, 42)
        for mask, again in zip(masks, split_pairs(y, 42)):
            self.assertTrue(torch.equal(mask, again))
            self.assertEqual(set(y[mask].tolist()), set(range(5)))
        self.assertTrue(torch.all(sum(m.int() for m in masks) == 1))

    def test_message_graph_excludes_heldout_and_negative_pairs_in_both_directions(self):
        data = small_graph()
        data['medicament', 'rev_interagit_avec', 'medicament'].edge_index = data[REL].edge_index
        pairs = torch.tensor([[0, 1, 2], [1, 2, 3]])
        y = torch.tensor([2, 1, 4])
        graph = message_graph(data, pairs, y, torch.tensor([True, False, True]))
        self.assertEqual(set(map(tuple, graph[REL].edge_index.t().tolist())), {(0, 1), (1, 0)})
        self.assertNotIn(('medicament', 'rev_interagit_avec', 'medicament'), graph.edge_types)

    def test_temperature_improves_validation_nll_without_changing_class(self):
        logits = torch.tensor([[8., 0., 0., 0., 0.], [8., 0., 0., 0., 0.], [0., 8., 0., 0., 0.]])
        y = torch.tensor([0, 1, 1])
        t = calibrate_temperature(logits, y)
        self.assertGreater(t, 0)
        self.assertTrue(torch.equal(logits.argmax(1), (logits / t).argmax(1)))
        self.assertLessEqual(float(torch.nn.functional.cross_entropy(logits / t, y)),
                             float(torch.nn.functional.cross_entropy(logits, y)))


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.data = small_graph()
        self.pairs, self.y = unique_pairs(self.data[REL].edge_index, self.data[REL].edge_attr, 4)
        graph = message_graph(self.data, self.pairs, self.y, torch.tensor([True, False]))
        self.model = RemedHeteroGNN(2, 4, architecture=SYMMETRIC).eval()
        with torch.no_grad():
            self.model({'patient': self.model.patient_emb.weight, 'medicament': self.data['medicament'].x},
                       graph.edge_index_dict, self.pairs)
        self.data.gnn_message_pair_index = self.pairs[:, :1]
        self.mapping = dict(med_to_idx=self.data['medicament'].mapping_cis_to_idx,
            idx_to_class={str(i): c for i,c in enumerate(CLASSES)},
            metadata=dict(architecture=SYMMETRIC, message_graph='train_only', temperature=1.7))
        torch.save(self.data, self.path/'graph.pt')
        torch.save(self.model.state_dict(), self.path/'weights.pt')
        self.mapping_path = self.path/'mapping.json'
        self.mapping_path.write_text(json.dumps(self.mapping))
        self.service = api.ModelService()
        self.service.device = torch.device('cpu')
        self.load()

    def load(self):
        self.service.load_artifacts(str(self.path/'weights.pt'), str(self.mapping_path), str(self.path/'graph.pt'))

    def test_cached_and_uncached_predictions_are_equal_and_symmetric(self):
        service = self.service
        pairs = torch.tensor([[0, 1, 2], [2, 3, 0]])
        with torch.no_grad():
            expected = (service.model({'patient': service.model.patient_emb.weight,
                'medicament': service.data_bidirect['medicament'].x}, service.data_bidirect.edge_index_dict, pairs) / 1.7).softmax(-1)
        with patch.object(service.model, 'encode', side_effect=AssertionError('Cache non utilisé')):
            actual = service.predict_probabilities(pairs)
            reverse = service.predict_probabilities(pairs.flip(0))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual, reverse, rtol=0, atol=0)

    def test_ansm_priority_duplicates_unknowns_and_pair_count(self):
        with patch.object(api, 'service', self.service):
            result = api.predict_batch(api.BatchPredictionRequest(medicaments=['A01AA01', 'MED_0', 'A01AA02', 'INCONNU']))
            self.assertEqual(result.nb_paires_analysées, 1)
            self.assertEqual(len(result.erreurs_identification), 1)
            self.assertEqual(result.interactions[0].niveau_gravite, 'contre_indication')
            self.assertEqual(result.interactions[0].source, 'ansm')
            self.assertEqual(result.riskScore, 10)
            single = api.predict_batch(api.BatchPredictionRequest(medicaments=['INCONNU']))
            self.assertEqual(len(single.erreurs_identification), 1)
            self.assertEqual(single.nb_paires_analysées, 0)

    def test_same_size_permuted_mapping_is_rejected_and_clears_cache(self):
        self.mapping['med_to_idx']['A01AA01'], self.mapping['med_to_idx']['A01AA02'] = 1, 0
        self.mapping_path.write_text(json.dumps(self.mapping))
        with self.assertRaisesRegex(RuntimeError, 'indices diffèrent'):
            self.load()
        self.assertIsNone(self.service.med_embeddings)
        self.assertIsNone(self.service.model)

    def test_legacy_weights_still_load(self):
        old = RemedHeteroGNN(2, 4, architecture=LEGACY).eval()
        with torch.no_grad():
            old({'patient': old.patient_emb.weight, 'medicament': self.data['medicament'].x},
                self.service.data_bidirect.edge_index_dict, self.pairs)
        torch.save(old.state_dict(), self.path/'weights.pt')
        self.mapping['metadata'] = {}
        self.mapping_path.write_text(json.dumps(self.mapping))
        self.load()
        self.assertEqual(self.service.model.architecture, LEGACY)
        self.assertEqual(self.service.temperature, 1.)

    def test_mixed_artifact_bundle_is_rejected(self):
        self.mapping['metadata']['artifact_sha256'] = {'remed_gnn_weights.pt': '0' * 64}
        self.mapping_path.write_text(json.dumps(self.mapping))
        with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
            self.load()

    def test_http_routes_serialize_predictions_and_validate_batch_size(self):
        with patch.object(api, 'service', self.service):
            status, health = asgi_request('/health')
            self.assertEqual(status, 200)
            self.assertTrue(health['embeddings_cached'])
            status, body = asgi_request('/predict-batch', {'medicaments': list(self.mapping['med_to_idx'])})
            self.assertEqual(status, 200)
            self.assertEqual(body['nb_paires_analysées'], 6)
            self.assertEqual(len(body['interactions']), 6)
            status, _ = asgi_request('/predict-batch', {'medicaments': ['A01AA01'] * 257})
            self.assertEqual(status, 422)

    def test_http_returns_503_without_loaded_embeddings(self):
        self.service.med_embeddings = None
        with patch.object(api, 'service', self.service):
            status, _ = asgi_request('/predict-batch', {'medicaments': ['A01AA01', 'A01AA02']})
            self.assertEqual(status, 503)


if __name__ == '__main__':
    unittest.main()
