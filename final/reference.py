"""Apple Silicon inference backend for the unmodified course CBF Ranker."""
import hashlib
import json
import time

import data_adapter
import ranker
import rank_a08 as study


def prompt_key(prompt):
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


class RecordedGenerator:
    """Give the course code each original response, keyed by the exact prompt."""

    def __init__(self, metadata, responses):
        self.metadata = metadata
        self.responses = responses

    def generate(self, prompt, max_new_tokens):
        if max_new_tokens != self.metadata['max_new_tokens']:
            raise AssertionError('Generation settings differ from the frozen run')
        key = prompt_key(prompt)
        if key not in self.responses:
            raise AssertionError('Course prompt differs from the prepared prompt')
        record = self.responses[key]
        if record['input_tokens'] + max_new_tokens > self.metadata['context_limit']:
            raise ValueError('Prompt exceeds the fixed context budget; reduce candidate/history count')
        return record


def generate(model, tokenizer, batch):
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler

    valid = {key: tokens for key, tokens in batch
             if len(tokens) + study.MAX_TOKENS <= study.CONTEXT_LIMIT}
    texts = {}
    started = time.perf_counter()
    if valid:
        result = batch_generate(model, tokenizer, list(valid.values()), max_tokens=study.MAX_TOKENS,
                                sampler=make_sampler(temp=0.0))
        texts = dict(zip(valid, result.texts, strict=True))
        if any(type(text) is not str for text in texts.values()):
            raise RuntimeError('Model returned an invalid response type')
    elapsed = time.perf_counter() - started
    rows = {}
    for key, tokens in batch:
        text = texts.get(key)
        rows[key] = {'text': text, 'input_tokens': len(tokens),
                     'response_tokens_without_eos': len(tokenizer.encode(text, add_special_tokens=False))
                     if text is not None else 0}
    return {'batch_seconds': elapsed, 'outputs': rows}


def run_reference(args):
    import mlx.core as mx

    args.output_dir = out = args.outputs / 'ranker'
    prompts = out / 'ranker_prompts.jsonl'
    rows = study.read_jsonl(prompts)
    bundle = data_adapter.load(args)
    if [row['user_id'] for row in rows] != bundle[-1]['users']:
        raise ValueError('Mismatch between the prepared and official user lists')
    source = json.loads((args.outputs / 'pair' / 'inference' / 'settings.json').read_text())
    for name, expected in source['model_files_sha256'].items():
        if study.file_hash(args.model_dir / name) != expected:
            raise ValueError(f'Unexpected model file {name}')
    settings = {key: source[key] for key in (
        'model_id', 'revision', 'model_files_sha256', 'device', 'hardware', 'system', 'python',
        'packages', 'dtype', 'sampler_temperature', 'thinking', 'max_new_tokens', 'context_limit',
        'eos_token_ids', 'history_events')}
    settings.update(prompts_sha256=study.file_hash(prompts), candidate_source='cbf',
                    candidate_count=args.candidate_count, batch_size=8,
                    generator='MLX greedy batch inference on exact course Ranker prompts',
                    ranker_sha256=study.file_hash(args.package / 'far_trans_llm_baselines' / 'ranker.py'))
    settings_file = out / 'settings.json'
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError('Ranker checkpoint metadata differs from the requested settings')
    study.write_json(settings_file, settings)
    parts = out / 'batches'
    parts.mkdir(exist_ok=True)
    model, tokenizer = study.open_model(args.model_dir)
    tokenizer.eos_token_ids = settings['eos_token_ids']
    prompts_by_hash = {prompt_key(row['prompt']): row['prompt'] for row in rows}
    tokenized = [(key, tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False)) for key, prompt in prompts_by_hash.items()]
    tokenized.sort(key=lambda item: len(item[1]))
    responses = {}
    seconds = 0.0
    resumed = 0
    size = settings['batch_size']
    for start in range(0, len(tokenized), size):
        batch = tokenized[start:start + size]
        file = parts / f'{start:04d}.json'
        if file.exists():
            record = json.loads(file.read_text())
            resumed += 1
        else:
            record = generate(model, tokenizer, batch)
            study.write_json(file, record)
            mx.clear_cache()
        if list(record['outputs']) != [key for key, _ in batch]:
            raise ValueError('Resume batch does not match the frozen prompts')
        responses.update(record['outputs'])
        seconds += record['batch_seconds']
        print(f'CBF Ranker: {len(responses)}/{len(tokenized)} distinct prompts, {seconds:.1f}s', flush=True)
    generations = [dict(row, stage='ranker', prompt_sha256=prompt_key(row['prompt']),
                        response=responses[prompt_key(row['prompt'])]) for row in rows]
    study.write_jsonl(out / 'generations.jsonl', generations)
    timing = dict(batch_generation_seconds=seconds, resumed_batches=resumed,
                  users=len(rows), unique_prompts=len(responses), duplicate_prompts=len(rows)-len(responses),
                  over_budget=sum(r['text'] is None for r in responses.values()))
    study.write_json(out / 'timing.json', timing)
    # The supplied run() handles parsing, fallbacks, served order and evaluation.
    ranker.run(args, bundle, RecordedGenerator(dict(settings, **timing), responses))
