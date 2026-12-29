#!/usr/bin/env python3
"""Check the two completed K1 runs, then run matched CPU MuJoCo diagnostics.

Run this file in the existing server project. It preserves the old evaluator,
training runs, checkpoints, and environments. No packages are installed.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys

PROJECT = Path('/mnt/data/code_lyxy2/projects/supermimic_k1')
PYTHON = Path('/mnt/data/code_lyxy2/supermimic_ws/supermimic/.venv/bin/python')
RUNS = {
    'partial': 'backflip_train_20261222_191529_647391',
    'scratch': 'backflip_train_20261222_194620_470143',
}
ORIGINAL_SOURCE_SHA = '85906867107a5e5df629f24ffa171d02c3ec18b134b5ee1cf074f6911cf3f571'
REFERENCE_HASHES = {
    '90_19_v16': '5e265b710315c7a2e3b5bb6c307e2dcf062569795b83e09cae2ebc3d35e20d3b',
    '85_14_v11': '558cd2f0870d9014fb0d2999d2518bac3ff99ccccbfabbc50264c89381d1d02a',
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checked_replace(source, old, new):
    require(source.count(old) == 1, f'Expected one source anchor: {old[:100]!r}')
    return source.replace(old, new, 1)


def patch_source(source):
    normalized = '\n'.join(line.rstrip() for line in source.lstrip('\ufeff').replace('\r\n', '\n').replace('\r', '\n').splitlines()).strip() + '\n'
    ast.parse(normalized)
    actual = hashlib.sha256(normalized.encode('utf-8')).hexdigest()
    require(actual == ORIGINAL_SOURCE_SHA,
            f'The original evaluator source differs from the reviewed attachment (normalized SHA256={actual}). No files changed.')
    source = normalized
    replacements = [
        ("RUN = 'backflip_train_20261219_143530_911680'", f'RUNS = {RUNS!r}'),
        ("    parser.add_argument('--gl',", "    parser.add_argument('--group', required=True, choices=('partial', 'scratch'))\n    parser.add_argument('--gl',"),
        ("choices=('both', '90_19_v16', '85_14_v4')", "choices=('both', '90_19_v16', '85_14_v11')"),
        ("run = PROJECT / 'runs' / RUN", "run = PROJECT / 'runs' / RUNS[args.group]"),
        ("entry = runpy.run_path(str(PROJECT / 'tools/k1_backflip_transfer.py'))",
         "entry_name = 'k1_backflip_transfer_v11.py' if args.group == 'partial' else 'k1_backflip_scratch_v11.py'\n    entry = runpy.run_path(str(PROJECT / 'tools' / entry_name))"),
        ("('sim2sim_visual_' + datetime.now().strftime", "('sim2sim_v11_' + args.group + '_' + datetime.now().strftime"),
        ("        'checkpoint': str(checkpoint), 'physics': 'CPU MuJoCo',",
         "        'training_run': str(run), 'group': args.group,\n        'checkpoint': str(checkpoint), 'physics': 'CPU MuJoCo',"),
    ]
    for old, new in replacements:
        source = checked_replace(source, old, new)

    old = """                e = np.asarray(errors)
                result.update(mean_root_position_error_m=float(e[:, 0].mean()),"""
    new = """                e = np.asarray(errors)
                sample_times = np.arange(1, len(e) + 1) * dt
                trajectory = output / f'{label}_tracking.csv'
                np.savetxt(trajectory, np.column_stack((sample_times, e, heights)),
                           delimiter=',', comments='',
                           header='time_s,root_position_error_m,root_orientation_error_rad,joint_mse_rad2,trunk_height_m')
                result['tracking_csv'] = str(trajectory)
                result['evaluated_control_steps'] = len(e)
                result['reference_horizon_completed'] = (
                    status == 'reference_horizon_completed' and len(e) == total - 1)
                result['max_root_position_error_m'] = float(e[:, 0].max())
                result['max_root_orientation_error_deg'] = float(np.rad2deg(e[:, 1].max()))
                result['window_metrics'] = {}
                for window, start, end in (
                    ('0_10s', 0., 10.), ('10_18s', 10., 18.),
                    ('18_19s', 18., 19.), ('19_22s', 19., 22.),
                    ('22s_end', 22., float('inf')),
                ):
                    mask = (sample_times >= start) & (sample_times < end)
                    if not mask.any():
                        continue
                    segment = e[mask]
                    result['window_metrics'][window] = {
                        'samples': int(mask.sum()),
                        'mean_root_position_error_m': float(segment[:, 0].mean()),
                        'mean_root_orientation_error_deg': float(np.rad2deg(segment[:, 1].mean())),
                        'joint_rmse_rad': float(np.sqrt(segment[:, 2].mean())),
                    }
                with (output / f'{label}_contacts.csv').open(newline='') as contact_file:
                    first_contact = next((float(r['time_s']) for r in csv.DictReader(contact_file)
                                          if r['foot'] == 'False'), None)
                result['first_force_confirmed_nonfoot_contact_s'] = first_contact
                result.update(mean_root_position_error_m=float(e[:, 0].mean()),"""
    source = checked_replace(source, old, new)
    compile(source, '<K1 v11 matched CPU evaluator>', 'exec')
    return source


def verify_runs(project):
    records = {}
    for group, folder in RUNS.items():
        root = project / 'runs' / folder
        finished = read_json(root / 'finished.json')
        require(finished.get('completed_budget') is True
                and finished.get('raw_steps_completed') == 50000
                and finished.get('raw_steps_budget') == 50000
                and finished.get('stop_requested') is False,
                f'{group}: training did not complete the expected 50000-step budget')
        require(not (root / 'failure.json').exists(), f'{group}: failure.json exists; inspect it first')
        experiment = read_json(root / 'experiment.json')
        contract = experiment['contract']
        init = read_json(root / 'initialization.json')
        require(contract['init_mode'] == init['init_mode'] == group,
                f'{group}: actual initialization differs from the expected group')
        require(experiment['num_envs'] == 8192 and experiment['seed'] == 0
                and experiment['raw_steps_budget'] == 50000,
                f'{group}: unexpected seed, budget, or environment count')
        require({r['label']: r['sha256'] for r in experiment['references']} == REFERENCE_HASHES,
                f'{group}: reference identities differ from v16 + v11')
        entry = project / 'tools' / ('k1_backflip_transfer_v11.py' if group == 'partial'
                                    else 'k1_backflip_scratch_v11.py')
        require(digest(entry) == contract['entrypoint_sha256'],
                f'{group}: installed training entry differs from its saved contract')
        transfers = {r['component']: r for r in init['transfer']}
        require(set(transfers) == {'actor', 'dynamics'}, f'{group}: unexpected initialization report')
        for component, report in transfers.items():
            copied = report['copied_parameter_count']
            require((copied > 0 if group == 'partial' else copied == 0),
                    f'{group}: unexpected copied parameter count for {component}')
        checkpoint = root / 'checkpoints/raw_000050000'
        require(read_json(checkpoint / 'checkpoint.json')['raw_steps_completed'] == 50000,
                f'{group}: checkpoint metadata differs')
        for name in ('actor.pt', 'world_model.pt', 'critic.pt'):
            require((checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0,
                    f'{group}: missing/empty final checkpoint: {name}')
        records[group] = experiment
    a, b = records['partial'], records['scratch']
    for key in ('seed', 'num_envs', 'raw_steps_budget', 'references', 'algorithm'):
        require(a[key] == b[key], f'Unmatched experiment setting: {key}')
    configs = [dict(r['runner_cfg']) for r in (a, b)]
    for cfg in configs:
        cfg.pop('run_name', None)
    require(configs[0] == configs[1], 'The saved learner configurations differ')
    contracts = [dict(r['contract']) for r in (a, b)]
    for cfg in contracts:
        cfg.pop('init_mode', None)
        cfg.pop('entrypoint_sha256', None)
    require(contracts[0] == contracts[1],
            'The saved data/source/model contracts differ beyond initialization and entrypoint')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gl', choices=('osmesa', 'egl'), default='osmesa')
    parser.add_argument('--validate-only', action='store_true',
                        help='Check runs and evaluator without creating files or launching simulation.')
    args = parser.parse_args()
    require(PROJECT.is_dir() and PYTHON.is_file(), 'Run this script on the server with the existing environment')
    original = PROJECT / 'tools/k1_sim2sim_visual.py'
    source = patch_source(original.read_text(encoding='utf-8-sig'))
    verify_runs(PROJECT)
    target = PROJECT / 'tools/k1_sim2sim_compare_v11.py'
    if target.exists():
        require(not target.is_symlink() and target.read_text(encoding='utf-8') == source,
                'An existing comparison evaluator differs. It was preserved; no evaluation launched.')
    print('[CONFIG_MATCH] Same saved learner/data/model/source settings; partial vs scratch confirmed.', flush=True)
    if args.validate_only:
        print('[VALIDATION_ONLY] No files created and no simulations started.', flush=True)
        return
    if not target.exists():
        with target.open('x', encoding='utf-8') as stream:
            stream.write(source)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    logdir = PROJECT / 'logs' / ('k1_v11_comparison_' + stamp)
    logdir.mkdir(exist_ok=False)
    evaluated = {}
    for group in RUNS:
        command = [str(PYTHON), '-u', str(target), '--group', group, '--clip', 'both', '--gl', args.gl]
        print('[EVALUATING]', group, 'full clips; CPU policy and physics; rendering=' + args.gl, flush=True)
        output = None
        with (logdir / f'{group}.log').open('x', encoding='utf-8') as logfile:
            process = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            try:
                for line in process.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    logfile.write(line)
                    logfile.flush()
                    if line.startswith('[OUTPUT] '):
                        output = Path(line[len('[OUTPUT] '):].strip())
            finally:
                process.stdout.close()
                code = process.wait()
        require(code == 0, f'{group}: evaluation exited with code {code}; log: {logdir / (group + ".log")}')
        require(output is not None and output.resolve().is_relative_to((PROJECT / 'runs').resolve()),
                f'{group}: no valid evaluation output directory reported')
        metadata = read_json(output / 'test_config.json')
        require(metadata['group'] == group
                and Path(metadata['training_run']).name == RUNS[group], 'Wrong run was evaluated')
        rows = read_json(output / 'summary.json')
        require({r['motion'] for r in rows} == set(REFERENCE_HASHES), 'Both clips were not evaluated')
        evaluated[group] = {'output': str(output), 'test_config': metadata, 'results': rows}
    result = {
        'method': 'One reference-frame-0 initialized rollout per group and clip; CPU MuJoCo',
        'limits': 'Original K1 ground not fully aligned with training terrain. Full horizon is not task success. No success rate, repeat seeds, or post-clip standing hold was tested.',
        'evaluations': evaluated,
    }
    report = logdir / 'comparison.json'
    with report.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    fields = ('group', 'motion', 'status', 'control_steps', 'expected_control_steps',
              'reference_horizon_completed', 'mean_root_position_error_m',
              'mean_root_orientation_error_deg', 'joint_rmse_rad',
              'force_confirmed_nonfoot_control_step_fraction',
              'first_force_confirmed_nonfoot_contact_s', 'final_trunk_height_m', 'video')
    with (logdir / 'comparison.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group, evaluation in evaluated.items():
            for row in evaluation['results']:
                writer.writerow({k: group if k == 'group' else row.get(k) for k in fields})
                print('[COMPARISON]', json.dumps({k: group if k == 'group' else row.get(k)
                                                  for k in fields if k != 'video'}), flush=True)
    print('[COMPARISON_DONE]', report, flush=True)
    print('Four side-by-side videos, per-frame tracking/contact CSVs, and stage summaries were retained.', flush=True)
    print('These are matched nominal sim2sim diagnostics, not verified flip success rates.', flush=True)


if __name__ == '__main__':
    main()
