"""Run the paired Category study and the supplied comparisons on AVITO."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'experiments' / 'a08_gill'
CHOICE = json.loads((HERE / 'selection.json').read_text())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def setup(work):
    package = work / 'FAR_Trans_AVITO_Final'
    llm = package / 'far_trans_llm_baselines'
    # Load the official adapter first. The study imports these modules by name.
    sys.path[:0] = [str(llm), str(STUDY)]
    import data_adapter
    import ranker
    import rank_a08 as study
    require(Path(data_adapter.__file__).parent == llm, 'Incorrect data adapter')
    require(Path(ranker.__file__).parent == llm, 'Incorrect Ranker')
    require(study.file_hash(package / 'protocol.json') == CHOICE['protocol_sha256'],
            'Official protocol has changed')
    require(study.file_hash(STUDY / 'category_instruction.txt') == CHOICE['category_instruction_sha256'],
            'Category instruction has changed')
    require((study.MODEL, study.REVISION, study.CANDIDATE_COUNT) ==
            (CHOICE['model'], CHOICE['revision'], CHOICE['candidate_count']), 'Study configuration changed')
    protocol = read(package / 'protocol.json')
    users = package / protocol['users_file']
    require(study.file_hash(users) == protocol['users_sha256'], 'Incorrect user list')
    data = work / 'data' / 'FAR-Trans'
    for name, checksum in protocol['source_sha256'].items():
        require(study.file_hash(data / name) == checksum, f'Wrong data file: {name}')
    return SimpleNamespace(
        package=package, starter_dir=package / 'far_trans_starter', data_dir=data,
        outputs=work / 'outputs', model_dir=work / 'model', users_file=users,
        cutoff=protocol['cutoff'], horizon_days=protocol['horizon_days'], max_users=protocol['users'],
        candidate_count=study.CANDIDATE_COUNT, model=study.MODEL, revision=study.REVISION,
        history_events=study.HISTORY_EVENTS, prepare_only=False, on_invalid='fallback', shuffle_seed=None,
    )


def prepare(args):
    import analyze_a08
    import data_adapter
    import rank_a08 as study
    import ranker

    common = ['--data-dir', args.data_dir, '--users-file', args.users_file, '--cutoff', args.cutoff,
              '--horizon-days', str(args.horizon_days)]
    classical = args.outputs / 'classical'
    encoder = args.outputs / 'encoder'
    if not (classical / 'metrics.json').exists():
        subprocess.run([sys.executable, args.starter_dir / 'starter.py', 'run', *common,
                        '--cohort', 'warm', '--candidate-count', str(args.candidate_count),
                        '--output-dir', classical], check=True)
    if not (encoder / 'metrics.json').exists():
        subprocess.run([sys.executable, args.package / 'far_trans_llm_baselines' / 'hybrid.py',
                        '--encoder-only', '--asset-rewrites', args.package / 'reference_metrics' / 'asset_rewrites.json',
                        *common, '--output-dir', encoder, '--model', args.model, '--revision', args.revision,
                        '--on-invalid', 'fallback'], check=True)
    expected = read(args.package / 'reference_metrics' / 'encoder.json')
    require(read(encoder / 'metrics.json') == expected, 'Encoder replay differs from course reference')
    require(read(classical / 'metrics.json')['methods'] == {k: expected[k] for k in analyze_a08.CLASSICAL},
            'Classical results differ from course reference')
    bundle = data_adapter.load(args)
    manifest = bundle[-1]
    protocol = analyze_a08.load_protocol(classical / 'protocol.json')
    protocol.pop('protocol_hash')
    require(protocol['users'] == manifest['users'] == args.users_file.read_text().splitlines()
            and len(manifest['users']) == args.max_users, 'Incorrect user cohort or ordering')
    require(protocol['source_sha256'] == manifest['data_sha256'] and
            protocol['eligible_assets'] == sorted(bundle[1]) and protocol['cutoff'] == args.cutoff and
            protocol['end_exclusive'] == manifest['end_exclusive'] and not protocol['exclude_seen'] and
            protocol['candidate_count'] == args.candidate_count, 'Protocol mismatch')
    pair = args.outputs / 'pair'
    study.write_prompts(bundle, protocol, pair)
    analyze_a08.audit(args.data_dir, pair)
    args.output_dir = args.outputs / 'ranker'
    args.prepare_only = True
    print(ranker.run(args, bundle))


def evaluate(args, csv_file, output):
    result = subprocess.check_output([sys.executable, args.package / 'avito_final_evaluate.py',
                                      '--data-dir', args.data_dir, '--predictions', csv_file])
    report = json.loads(result)
    require(report['protocol_sha256'] == CHOICE['protocol_sha256'], 'Wrong evaluator protocol')
    output.write_bytes(result)
    return report


def validate_settings(saved, current=None):
    """Check the frozen study design on replay, plus the live runtime on resume."""
    frozen = read(HERE / 'study_settings.json')
    runtime = {'hardware', 'system', 'python', 'packages'}
    for key in sorted(frozen):
        # CPU-only scoring may replay a run produced on another machine.
        require(key in saved and (key in runtime or saved[key] == frozen[key]),
                f'Unexpected study setting: {key}')
    if current is not None:
        changed = sorted(k for k in saved.keys() | current.keys()
                         if k not in saved or k not in current or saved[k] != current[k])
        require(not changed, f'Cannot reuse inference with different settings: {", ".join(changed)}')


def verify_pair(args, hardware=None):
    import analyze_a08
    import rank_a08 as study

    base = args.outputs / 'pair'
    protocol = analyze_a08.load_protocol(base / 'expected_ranker_protocol.json')
    settings = read(base / 'inference' / 'settings.json')
    validate_settings(settings)
    require(settings['protocol_hash'] == protocol['protocol_hash'] and
            settings['prompts_sha256'] == study.file_hash(base / 'prompts.jsonl'), 'Run identity mismatch')
    if hardware is not None:
        options = SimpleNamespace(output_dir=base, model_dir=args.model_dir, hardware=hardware,
                                  users_per_batch=4, pilot_users=0)
        validate_settings(settings, study.inference_settings(options, protocol))
    return protocol


def score_pair(args, hardware=None):
    protocol = verify_pair(args, hardware)
    import rank_a08 as study
    import ranker

    base = args.outputs / 'pair'
    prompts = study.read_jsonl(base / 'prompts.jsonl')
    require([p['user_id'] for p in prompts] == args.users_file.read_text().splitlines(), 'Prompt coverage')
    submission = args.outputs / 'submission'
    submission.mkdir(exist_ok=True)
    for arm in study.VARIANTS:
        rows = study.read_jsonl(base / 'inference' / f'{arm}_responses.jsonl')
        out = submission if arm == CHOICE['submission'] else base / arm
        out.mkdir(exist_ok=True)
        temporary = out / 'predictions.tmp'
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
            for prompt, row in zip(prompts, rows, strict=True):
                uid = prompt['user_id']
                ids = prompt['candidate_ids']
                require((row['user_id'], row['variant'], row['protocol_hash']) ==
                        (uid, arm, protocol['protocol_hash']), 'Response belongs to another run')
                if row['raw_response'] is None:
                    require(row['input_tokens'] + study.MAX_TOKENS > study.CONTEXT_LIMIT,
                            'Missing model output within context budget')
                try:
                    if row['raw_response'] is None:
                        raise ValueError('Prompt exceeds the context budget')
                    order, repaired = ranker.parse_ranking(row['raw_response'], set(ids))
                    error = None
                except ValueError as exc:
                    order, repaired, error = ids[:10], False, str(exc)
                require((order, repaired, error, error is not None) ==
                        (row['ranked_ids'], row['parse_repaired'], row['error'], row['fallback']),
                        'Served order or validation decision differs from replay')
                writer.writerows((arm, uid, i, isin) for i, isin in enumerate(order, 1))
        temporary.replace(out / 'predictions.csv')
        report = evaluate(args, out / 'predictions.csv', out / 'evaluation.json')
        print(arm, report['metrics'], 'fallbacks', sum(r['fallback'] for r in rows))


def run_all(args, hardware):
    """Isolate GPU allocations between the paired study and the CBF reference."""
    prepare(args)
    inference = [sys.executable, '-B', STUDY / 'rank_a08.py', 'infer',
                 '--output-dir', args.outputs / 'pair', '--model-dir', args.model_dir,
                 '--users-per-batch', '4', '--hardware', hardware]
    timing = args.outputs / 'pair' / 'inference' / 'timing.json'
    if not timing.exists():
        subprocess.run(inference, check=True)
    score_pair(args, hardware)
    subprocess.run([sys.executable, '-B', HERE / 'run.py', 'ranker',
                    '--work', args.outputs.parent], check=True)
    from evidence import summarize
    summarize(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'score', 'ranker', 'summary', 'all'])
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--hardware', help='Measured Apple chip and unified memory for the full run')
    options = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0' or not __debug__:
        parser.error('Run with PYTHONHASHSEED=0 and Python assertions enabled')
    args = setup(options.work.resolve())
    if options.stage == 'all':
        if not options.hardware:
            parser.error('The full run needs --hardware')
        run_all(args, options.hardware)
    elif options.stage == 'prepare':
        prepare(args)
    elif options.stage == 'score':
        score_pair(args)
    elif options.stage == 'ranker':
        verify_pair(args)
        from reference import run_reference
        run_reference(args)
    else:
        verify_pair(args)
        from evidence import summarize
        summarize(args)


if __name__ == '__main__':
    main()
