"""Cross-check the exact submission and preserve evidence for the paper."""
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def ndcg(order, relevant):
    hits = [i for i, asset in enumerate(order, start=1) if asset in relevant]
    score = sum(1 / math.log2(rank + 1) for rank in hits)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(relevant)) + 1))
    return hits, score / ideal if ideal else 0.0


def check_file(path, report, users, truth, responses):
    with path.open('rb') as stream:
        if report['predictions_sha256'] != hashlib.file_digest(stream, 'sha256').hexdigest():
            raise ValueError('The evaluated CSV has changed')
    metrics = report['metrics']
    if len(set(users)) != 1000 or len(users) != 1000 or metrics['users'] != 1000:
        raise ValueError('Expected 1,000 distinct official users')
    scores = []
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ['method', 'user_id', 'rank', 'ISIN']:
            raise ValueError('Unexpected CSV header')
        for uid, response in zip(users, responses, strict=True):
            if response.get('user_id') != uid or response.get('variant') != report['method']:
                raise ValueError('Response user_id or variant differs from the expected CSV group')
            order = response['ranked_ids']
            if len(order) != 10 or len(set(order)) != 10:
                raise ValueError('Expected ten distinct recommendations')
            for i, asset in enumerate(order, 1):
                if next(reader, None) != [report['method'], uid, str(i), asset]:
                    raise ValueError('CSV differs from the served recommendations')
            scores.append(ndcg(order, truth[uid])[1])
        if next(reader, None) is not None:
            raise ValueError('Unexpected trailing CSV rows')
    buyers = sum(bool(truth[uid]) for uid in users)
    if buyers != 149 or metrics['nonempty_truth_users'] != buyers:
        raise ValueError('Unexpected number of buyers')
    for key, count in [('ndcg_at_10', len(users)), ('ndcg_at_10_nonempty', buyers)]:
        if not math.isclose(math.fsum(scores) / count, metrics[key], rel_tol=0, abs_tol=1e-14):
            raise ValueError(f'Independent score differs from evaluator: {key}')
    return scores


def diagnostics(rows):
    return dict(users=len(rows), fallbacks=sum(r['fallback'] for r in rows),
                repairs=sum(r['parse_repaired'] for r in rows),
                reasons=dict(Counter(r['error'] for r in rows if r['fallback'])))


def summarize(args):
    import analyze_a08
    import rank_a08 as study

    out = args.outputs
    pair = out / 'pair'
    submission = out / 'submission'
    protocol = analyze_a08.load_protocol(pair / 'expected_ranker_protocol.json')
    users = protocol['users']
    _, _, _, truth, _ = analyze_a08.sample_transactions(args.data_dir, protocol, None)
    expected = read(args.package / 'reference_metrics' / 'encoder.json')
    baseline = read(out / 'classical' / 'metrics.json')['methods']
    ranker = read(out / 'ranker' / 'metrics.json')
    assert {name: ranker[name] for name in baseline} == baseline
    assert ranker['candidate_order_first10'] == baseline['cbf']
    assert expected == read(out / 'encoder' / 'metrics.json')
    reports = {}
    responses = {}
    checks = {}
    scores = {}
    for arm, folder in [('original', submission), ('category', pair / 'category')]:
        reports[arm] = read(folder / 'evaluation.json')
        responses[arm] = study.read_jsonl(pair / 'inference' / f'{arm}_responses.jsonl')
        assert reports[arm]['method'] == arm
        scores[arm] = check_file(folder / 'predictions.csv', reports[arm], users, truth, responses[arm])
        checks[arm] = diagnostics(responses[arm])
    ranker_report = json.loads(subprocess.check_output([
        sys.executable, args.package / 'avito_final_evaluate.py', '--data-dir', args.data_dir,
        '--predictions', out / 'ranker' / 'predictions.csv', '--method', 'llmrank']))
    assert ranker_report['metrics'] == ranker['llmrank']
    study.write_json(out / 'ranker' / 'evaluation.json', ranker_report)
    ranker_rows = study.read_jsonl(out / 'ranker' / 'final_responses.jsonl')
    assert [r['user_id'] for r in ranker_rows] == users
    checks['llmrank'] = diagnostics(ranker_rows)
    metrics = dict(baseline, latest_llm_encoder_fill=expected['latest_llm_encoder_fill'],
                   llmrank=ranker['llmrank'], original=reports['original']['metrics'],
                   category=reports['category']['metrics'])
    diff = [b - a for a, b in zip(scores['original'], scores['category'], strict=True)]
    audit = read(pair / 'input_audit.json')
    prompts = study.read_jsonl(pair / 'prompts.jsonl')
    offsets = [i for i, uid in enumerate(users) if truth[uid]]
    failures = [i for i in offsets if diff[i] < 0]
    if not failures:
        failures = [i for i in offsets if scores['original'][i] == 0]
    case = {}
    if failures:
        i = failures[0]
        relevant = truth[users[i]]
        case = dict(record_number_one_based=i + 1, relevant_assets=len(relevant),
                    relevant_in_top50=len(set(prompts[i]['candidate_ids']) & relevant))
        for arm in study.VARIANTS:
            row = responses[arm][i]
            hits, score = ndcg(row['ranked_ids'], relevant)
            case[arm] = dict(relevant_positions=hits, ndcg_at_10=score, fallback=row['fallback'],
                             error=row['error'], repaired=row['parse_repaired'])
    paths = [submission / 'predictions.csv', submission / 'evaluation.json', pair / 'prompts.jsonl',
             pair / 'input_audit.json', pair / 'expected_ranker_protocol.json',
             pair / 'inference' / 'settings.json', pair / 'inference' / 'original_responses.jsonl',
             pair / 'inference' / 'category_responses.jsonl', pair / 'category' / 'predictions.csv',
             pair / 'category' / 'evaluation.json', out / 'ranker' / 'evaluation.json',
             out / 'ranker' / 'ranker_prompts.jsonl', out / 'ranker' / 'generations.jsonl',
             out / 'ranker' / 'final_responses.jsonl', out / 'ranker' / 'predictions.csv']
    summary = dict(
        protocol_sha256=reports['original']['protocol_sha256'],
        selection=read(Path(__file__).with_name('selection.json')),
        metrics=metrics, output_validation=checks,
        original_minus_encoder=metrics['original']['ndcg_at_10'] - metrics['latest_llm_encoder_fill']['ndcg_at_10'],
        category_minus_original=metrics['category']['ndcg_at_10'] - metrics['original']['ndcg_at_10'],
        improved=sum(d > 0 for d in diff), worsened=sum(d < 0 for d in diff),
        unchanged=sum(d == 0 for d in diff),
        served_order_changed=sum(a['ranked_ids'] != b['ranked_ids']
                                 for a, b in zip(responses['original'], responses['category'], strict=True)),
        failure_case=case, asset_fields_audited=audit['asset_fields_compared_to_source'],
        matched_order='Popularity first 10 of the same ordered 50',
        independent_verification='Both means agree within 1e-14 for both study CSVs. All rows match served orders.',
        study_timing=read(pair / 'inference' / 'timing.json'),
        reference_timing=read(out / 'ranker' / 'timing.json'),
        sha256={str(path.relative_to(out)): study.file_hash(path) for path in paths})
    study.write_json(out / 'summary.json', summary)
    print(json.dumps(metrics, indent=2))
