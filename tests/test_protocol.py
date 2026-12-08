import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tune_hyperparameters as tuning


def make_data(path, squeeze_spatiotemporal=False):
    import numpy as np
    rng = np.random.default_rng(42)
    times, nodes = 240, 8
    targets = (30 + rng.normal(size=(times, nodes))).astype(np.float32)
    targets[10:20, 2] = np.nan
    targets[:160, 6] = np.nan
    targets[211:214, 1] = np.nan
    targets[219, 4] = 0
    dynamic = targets[:, :, None].copy()
    np.savez_compressed(
        path, targets=targets, num_nodes=nodes, num_timestamps=times,
        unix_timestamps=1719792000 + np.arange(times) * 300,
        train_timestamps=np.arange(160), val_timestamps=np.arange(160, 200),
        test_timestamps=np.arange(200, times),
        edges=np.stack([np.arange(nodes), np.roll(np.arange(nodes), -1)], axis=1),
        spatial_node_features=rng.normal(size=(1, nodes, 2)).astype(np.float32),
        spatial_node_feature_names=np.array(['length', 'limit']),
        temporal_node_features=np.empty((times, 1, 0), dtype=np.float32),
        temporal_node_feature_names=np.array([], dtype=str),
        spatiotemporal_node_features=dynamic[:, :, 0] if squeeze_spatiotemporal else dynamic,
        spatiotemporal_node_feature_names=np.array(['travel_speed']),
        num_feature_names=np.array(['length', 'limit', 'travel_speed']),
        cat_feature_names=np.array([], dtype=str), bin_feature_names=np.array([], dtype=str))


class ConfigurationTests(unittest.TestCase):
    def test_selected_parameters_and_cli_overrides(self):
        from run_single_experiment import get_args
        args, _ = get_args(argv=['--name', 'check', '--preset', 'SVR-GNN',
                                 '--dataset', 'city_traffic_l_speed', '--lr', '0.003', '--num_runs', '1'])
        self.assertEqual((args.lr, args.hidden_dim, args.train_batch_size), (0.003, 256, 10))
        self.assertEqual((args.time_budget_hours, args.num_epochs, args.num_runs), (12, 0, 1))
        self.assertTrue(args.use_learnable_node_embeddings and args.use_spatiotemporal_history)
        fixed = tuning.load_config(ROOT / 'configs/paper.json', 'Linear', 'city_traffic_m_volume')
        self.assertEqual(fixed['lr'], 0.0003)
        self.assertFalse(fixed['use_learnable_node_embeddings'])
        self.assertEqual(args.sequence_time_order, 'newest-first')
        with self.assertRaises(ValueError):
            tuning.load_config(ROOT / 'configs/paper.json', 'STGCN', 'city_traffic_l_volume')

    def test_linear_is_not_searched(self):
        with mock.patch.object(sys, 'argv', ['tune_hyperparameters.py', '--preset', 'Linear',
                                            '--dataset', 'city_traffic_m_volume']), \
                mock.patch.object(tuning.subprocess, 'run') as launch, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            tuning.main()
        self.assertEqual(error.exception.code, 2)
        launch.assert_not_called()

    def test_search_contract_and_saved_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            seen = []

            def launch(command, stdout, stderr):
                config = json.loads(Path(command[-1]).read_text())
                seen.append(config)
                self.assertEqual((config['num_runs'], config['time_budget_hours'], config['seed']), (1, 12, 1))
                self.assertTrue(config['do_not_evaluate_on_test'])
                result = Path(config['output_dir']) / 'run_1/result.json'
                result.parent.mkdir(parents=True)
                score = abs(config['lr'] - 0.001) * 100 + abs(config['hidden_dim'] - 128) / 1000
                result.write_text(json.dumps({'stop_reason': 'budget', 'budget_seconds': 43200,
                                              'metric': 'MAE', 'test_metric': None, 'validation_metric': score}))
                return subprocess.CompletedProcess(command, 0)

            with mock.patch.object(sys, 'argv', ['tune_hyperparameters.py', '--preset', 'SVR-GNN',
                                                '--dataset', 'city_traffic_m_volume', '--output_dir', temporary]), \
                    mock.patch.object(tuning.subprocess, 'run', side_effect=launch):
                tuning.main()
            self.assertEqual(len(seen), 12)
            selected = tuning.load_config(output / 'best_config.json')
            self.assertEqual((selected['lr'], selected['hidden_dim'], selected['num_runs']), (0.001, 128, 3))
            self.assertFalse(selected['do_not_evaluate_on_test'])
            self.assertNotIn('output_dir', selected)

    def test_failed_trials_cannot_be_selected(self):
        with self.assertRaises(ValueError):
            tuning.select_best([{'status': 'failed'}])
        result = tuning.select_best([{'status': 'oom'}, {'status': 'completed', 'validation_MAE': 2,
                                                       'lr': 0.001, 'hidden_dim': 64}])
        self.assertEqual(result['validation_MAE'], 2)


class TrainingTests(unittest.TestCase):
    def test_single_dynamic_feature_without_channel_axis(self):
        import torch
        from dataset import Dataset
        from utils import DummyHandler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = [root / 'three_dimensional.npz', root / 'two_dimensional.npz']
            make_data(paths[0])
            make_data(paths[1], squeeze_spatiotemporal=True)
            for sequence in (False, True):
                with self.subTest(sequence=sequence):
                    datasets = [Dataset(str(path), DummyHandler(root / 'state.pt', root, 1),
                                        train_batch_size=1, device='cpu', use_spatiotemporal_history=True,
                                        provide_sequnce_inputs=sequence,
                                        targets_for_features_transform='standard-scaler',
                                        numerical_features_transform='standard-scaler',
                                        add_nan_indicators_to_targets_for_features=True)
                                for path in paths]
                    expected, actual = [dataset.get_timestamp_features(47) for dataset in datasets]
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertEqual(actual.shape[-1], datasets[1].features_dim)
                    self.assertEqual(datasets[1].spatiotemporal_feature_names,
                                     datasets[0].spatiotemporal_feature_names)

    def test_chunked_metrics_do_not_require_multiprocessing_temporary_files(self):
        import torch
        import numpy as np
        from types import SimpleNamespace
        from run_single_experiment import compute_metric
        from data_transforms import StandardScaler
        scaler = StandardScaler()
        scaler.fit(np.array([[8.], [12.]], dtype=np.float32))
        scaler.torch().to('cpu')
        dataset = SimpleNamespace(device='cpu', eval_max_num_timestamps_per_step=2,
                                  transform_preds_for_metrics=scaler.inverse_transform)
        targets = torch.tensor([[0., 2.], [3., 4.], [5., 6.], [7., 8.]])
        preds = targets + torch.tensor([[2., 1.], [1., 2.], [3., 1.], [4., 1.]])
        missing = torch.tensor([[False, False], [False, True], [False, False], [False, False]])
        original = preds.clone()
        expected_preds = preds * 2 + 10
        for metric, loss in [('MAE', torch.nn.functional.l1_loss), ('RMSE', torch.nn.functional.mse_loss)]:
            for limit in (2, 4, 10):
                dataset.eval_max_num_timestamps_per_step = limit
                with mock.patch('torch.utils.data.dataloader._MultiProcessingDataLoaderIter',
                                side_effect=OSError('No space left on temporary device')):
                    measured, transformed, _ = compute_metric(preds, targets, missing, dataset, loss, metric)
                expected = loss(expected_preds, targets, reduction='none')[~missing].mean()
                if metric == 'RMSE':
                    expected = expected.sqrt()
                self.assertAlmostEqual(measured, expected.item(), places=6)
                self.assertTrue(torch.equal(transformed, expected_preds))
                self.assertTrue(torch.equal(preds, original))

    def test_sequential_windows_keep_upstream_order_by_default(self):
        import torch
        from dataset import Dataset
        from utils import DummyHandler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'city_traffic_m_speed.npz'
            make_data(data)
            default = Dataset(str(data), DummyHandler(root / 'state.pt', root, 1),
                              train_batch_size=1, use_spatiotemporal_history=True,
                              provide_sequnce_inputs=True)
            self.assertEqual(default.sequence_time_order, 'newest-first')
            self.assertTrue(torch.equal(default.past_timestamp_shifts_for_features, -torch.arange(48)))
            for order in ('oldest-first', 'newest-first'):
                dataset = Dataset(str(data), DummyHandler(root / 'state.pt', root, 1),
                                  train_batch_size=1, use_spatiotemporal_history=True,
                                  provide_sequnce_inputs=True, sequence_time_order=order)
                times = torch.arange(53, 101) if order == 'oldest-first' else torch.arange(100, 52, -1)
                self.assertTrue(torch.equal(100 + dataset.past_timestamp_shifts_for_features, times))
                expected = dataset.targets[times].T
                single = dataset.get_timestamp_features(100)
                batched = dataset.get_timestamps_batch_features(torch.tensor([100, 101]))
                self.assertTrue(torch.equal(single[:, :, 0], expected))
                self.assertTrue(torch.equal(batched[:dataset.num_nodes], single))

    def test_completed_nirvana_run_does_not_initialize_the_next_seed(self):
        import torch
        from utils import NirvanaStateHandler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'state.pt'
            previous = torch.nn.Linear(2, 1)
            torch.save({'model_state': previous.state_dict(), 'optimizer_state': None, 'scaler_state': None,
                        'logger_state': {}, 'steps_after_run_start': 0, 'epochs_finished': 0,
                        'optimizer_steps_done': 0, 'loss': 0.0, 'runs_completed': 1}, path)
            handler = NirvanaStateHandler(path, root, 1)
            handler.load_checkpoint()
            following = torch.nn.Linear(2, 1)
            expected = following.weight.detach().clone()
            handler.add_model(following)
            self.assertTrue(torch.equal(following.weight, expected))

    def test_both_histories_missingness_and_no_future_fill(self):
        import torch
        from dataset import Dataset
        from utils import DummyHandler
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'city_traffic_m_volume.npz'
            make_data(data)
            dataset = Dataset(str(data), DummyHandler(root / 'state.pt', root, 1),
                              train_batch_size=1, device='cpu', use_spatiotemporal_history=True,
                              targets_for_features_transform='standard-scaler',
                              numerical_features_transform='standard-scaler',
                              add_nan_indicators_to_targets_for_features=True)
            features = dataset.get_timestamp_features(47)
            self.assertEqual(len(dataset.numerical_features_mask), dataset.features_dim)
            dynamic = features[:, -96:].reshape(dataset.num_nodes, 48, 2)
            self.assertEqual(dynamic[2, 32, 1], 1)
            self.assertEqual(dynamic[2, 38, 1], 0)
            self.assertEqual(dynamic[2, 32, 0], dynamic[2, 38, 0])
            self.assertTrue(torch.isfinite(features).all())
            self.assertTrue(dataset.targets_nan_mask[:160, 6].all())

    def test_real_cli_budget_per_seed_and_best_checkpoint(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / 'city_traffic_m_volume.npz', root / 'run'
            make_data(data)
            command = [sys.executable, str(ROOT / 'run_single_experiment.py'), '--name', 'check',
                       '--preset', 'Linear', '--dataset', str(data), '--output_dir', str(output),
                       '--device', 'cpu', '--num_threads', '2', '--time_budget_hours', '0.0005',
                       '--num_runs', '2', '--seed', '7', '--eval_every', '10', '--no_amp']
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            for run in (1, 2):
                directory = output / f'run_{run}'
                result = json.loads((directory / 'result.json').read_text())
                checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
                history = [json.loads(line) for line in (directory / 'history.jsonl').read_text().splitlines()]
                scores = [row['validation_metric'] for row in history if row['eligible']]
                self.assertEqual(result['seed'], run + 6)
                self.assertEqual(result['stop_reason'], 'budget')
                self.assertGreaterEqual(result['charged_seconds'], 1.8)
                self.assertLess(result['charged_seconds'], 4)
                self.assertLessEqual(result['best_checkpoint_elapsed_seconds'], 1.8)
                self.assertEqual(result['validation_metric'], min(scores))
                self.assertEqual(result['validation_metric'], checkpoint['validation_metric'])
                self.assertTrue(torch.isfinite(torch.tensor(result['test_metric'])))
                self.assertEqual(history[0]['step'], 1)


if __name__ == '__main__':
    unittest.main()
