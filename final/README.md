# TrioRio · AVITO final evaluation

We test the effect of adding one instruction on past purchase categories to the original Qwen prompt. We chose the Original arm for submission on the 100-user development comparison (0.0336 versus 0.0225). The [frozen choice](selection.json) records this decision before final evaluation. The paired experiment uses the same 50 Popularity candidates in the same order, with identical user histories and asset fields. Popularity is the order control. Removing the instruction from Category gives the Original arm.

The course Ranker uses 50 CBF candidates per user. Its separate reference run uses the supplied prompt builder, parser, fallback rule, scoring and `ranker.run` from the final package. The injected generator runs the pinned, unquantized Qwen weights on Apple Metal through MLX. Inference uses greedy decoding, thinking off, at most 512 new tokens and an 8192-token budget. Exact repeated prompts share a response. Hardware, numerical precision and batching can affect generated text across backends.

## Reproduce on Apple Silicon

Start at the repository root. Put the course archive `FAR_Trans_AVITO_Final.zip` in the parent folder. Use an empty work directory for an independent run. The commands below use Python 3.13.

```bash
set -e
export PYTHONHASHSEED=0
work="$PWD/../AVITO_run"
mkdir -p "$work/data"
unzip -q ../FAR_Trans_AVITO_Final.zip -d "$work"
curl -fL https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip -o "$work/data/FAR-Trans.zip"
unzip -q "$work/data/FAR-Trans.zip" -d "$work/data"
python3.13 -m venv "$work/.venv"
source "$work/.venv/bin/activate"
python -m pip install -r experiments/a08_gill/requirements-mlx-lock.txt
python -B experiments/a08_gill/fetch_model.py "$work/model"
python -B final/run.py all --work "$work" --hardware 'Apple M3 Pro, 36 GB'
```

Supply the actual chip and memory in `--hardware`. The full command validates the hashes of four source files, the official protocol and the ordered list of 1,000 users. It checks all four classical methods and replays the supplied Encoder rewrites, then audits the two prompts against the source rows. The cutoff is 1 September 2021 and the 60-day test window ends before 31 October 2021. Repeat purchases count. Both means include the served fallback order. Users without eligible purchases contribute zero to the primary mean.

Repeat the last command to resume matching batches after an interruption. For the paired study, each batch contains four users and both arms. The code retains the total generation time for both arms together. The Ranker records its own batch time and exact-prompt cache counts. All timing files use seconds.

## Evidence in the work directory

| File under `outputs/` | Contents |
|---|---|
| `submission/predictions.csv` | Only the frozen Original method, 10 ranks per official user |
| `submission/evaluation.json` | Direct output from the course evaluator on the submitted file |
| `summary.json` | Full-precision comparisons, independent checks, hashes, failure analysis and timing |
| `pair/prompts.jsonl`, `pair/inference/*_responses.jsonl` | Both prompts, raw text, parse repairs, fallback reasons and served orders, aligned by user |
| `pair/input_audit.json`, `pair/inference/settings.json` | As-of input checks and inference settings |
| `pair/category/` | Intervention predictions and evaluator output |
| `ranker/` | Supplied CBF Ranker prompts, generations, final responses, predictions and evaluation |

The official scorer can be run independently from the repository root after setting `work` as above.

```bash
python "$work/FAR_Trans_AVITO_Final/avito_final_evaluate.py" \
  --data-dir "$work/data/FAR-Trans" \
  --predictions "$work/outputs/submission/predictions.csv"
```

Per-user evidence is stored outside the source repository. The comparison summary uses the submitted file's SHA-256 to bind the reported metrics to the exact CSV.
