"""Select learning rate and hidden dimension using validation MAE."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys


def load_config(path, preset=None, dataset=None, allow_unselected=False):
    config = json.loads(Path(path).read_text())
    if 'presets' not in config:
        if preset is not None:
            raise ValueError('--preset requires a configuration containing presets.')
        return config
    if preset not in config['presets']:
        raise ValueError('Specify --preset: ' + ', '.join(config['presets']))
    specification = config['presets'][preset]
    parameters = config['defaults'] | specification['parameters']
    if 'selected' in specification:
        name = Path(dataset or '').stem.replace('-', '_')
        city = next((city for city in ('m', 'l') if name.startswith(f'city_traffic_{city}_')), None)
        if city is None:
            raise ValueError('A paper preset requires a city_traffic_m/l_speed/volume dataset name or path.')
        selected = specification['selected'][city]
        if selected is None:
            if not allow_unselected:
                raise ValueError(f'No selected parameters for {preset}/{city}: the paper reports OOM. '
                                 'Use explicit --lr and --hidden_dim to try a configuration.')
            selected = {}
        parameters |= selected
    if dataset is not None:
        parameters['dataset'] = dataset
    return parameters


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def select_best(trials):
    if not trials or any(trial['status'] not in ('completed', 'oom', 'diverged') for trial in trials):
        raise ValueError('Search has incomplete or failed trials.')
    completed = [trial for trial in trials if trial['status'] == 'completed']
    return min(completed, key=lambda trial: (trial['validation_MAE'], trial['lr'], trial['hidden_dim'])) if completed else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'configs/paper.json'))
    parser.add_argument('--preset', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--num_threads', type=int, default=32)
    parser.add_argument('--output_dir', default=None)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    specification = config.get('presets', {}).get(args.preset)
    if specification is None:
        parser.error('Unknown preset: ' + args.preset)
    if not specification.get('tune', True):
        parser.error(f'{args.preset} uses fixed parameters and is not included in hyperparameter search.')
    base = load_config(args.config, args.preset, args.dataset, allow_unselected=True)
    base.update(device=args.device, seed=args.seed, num_threads=args.num_threads,
                metric='MAE', time_budget_hours=12, num_epochs=0, num_runs=1,
                do_not_evaluate_on_test=True)
    root = Path(args.output_dir or Path('experiments') / Path(args.dataset).stem / ('search_' + args.preset))
    root.mkdir(parents=True, exist_ok=True)
    request = {'parameters': base, 'search_space': config['search_space']}
    request_path = root / 'search.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        parser.error('The output directory belongs to a different search. Use another --output_dir.')
    write_json(request_path, request)
    trials = []
    runner = Path(__file__).with_name('run_single_experiment.py')
    for lr, hidden_dim in product(config['search_space']['lr'], config['search_space']['hidden_dim']):
        directory = root / f'lr_{lr}_dim_{hidden_dim}'
        directory.mkdir(exist_ok=True)
        record_path = directory / 'trial.json'
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if record['status'] in ('completed', 'oom', 'diverged'):
                trials.append(record)
                continue
            parser.error(f'Unresolved failed trial: {directory}. Inspect process.log before retrying.')
        parameters = base | {'lr': lr, 'hidden_dim': hidden_dim,
                             'output_dir': str(directory / 'run')}
        configuration = directory / 'config.json'
        write_json(configuration, parameters)
        with (directory / 'process.log').open('w') as stream:
            process = subprocess.run([sys.executable, '-u', str(runner), '--name', directory.name,
                                      '--config', str(configuration)], stdout=stream, stderr=subprocess.STDOUT)
        result_path = directory / 'run/run_1/result.json'
        record = {'lr': lr, 'hidden_dim': hidden_dim, 'returncode': process.returncode}
        if process.returncode == 0 and result_path.exists():
            result = json.loads(result_path.read_text())
            if (result['stop_reason'] != 'budget' or result['budget_seconds'] != 43200 or
                    result['test_metric'] is not None or result['metric'] != 'MAE'):
                raise ValueError('Invalid search result: ' + str(result_path))
            record.update(status='completed', validation_MAE=result['validation_metric'])
        else:
            log = (directory / 'process.log').read_text()[-16000:]
            status = ('oom' if 'out of memory' in log.lower() else
                      'diverged' if 'FloatingPointError: Non-finite' in log else 'failed')
            record.update(status=status)
        write_json(record_path, record)
        trials.append(record)
        write_json(root / 'trials.json', trials)
        if record['status'] == 'failed':
            raise RuntimeError(f'Trial failed: {directory}. See process.log.')
    write_json(root / 'trials.json', trials)
    best = select_best(trials)
    write_json(root / 'selection.json', {'criterion': 'best validation MAE within 12 hours', 'best': best})
    if best is None:
        raise RuntimeError('No valid configuration: all trials ran out of memory or diverged.')
    selected = base | {'lr': best['lr'], 'hidden_dim': best['hidden_dim'],
                       'num_runs': 3, 'do_not_evaluate_on_test': False}
    write_json(root / 'best_config.json', selected)
    print('Best configuration:', root / 'best_config.json')
    print('Validation MAE:', best['validation_MAE'])


if __name__ == '__main__':
    main()
