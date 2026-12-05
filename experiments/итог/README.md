# A08 risk-aware reranker · TrioRio

The Risk arm adds the instruction in [risk_instruction.txt](risk_instruction.txt) to the Original prompt. Both arms use the same user payload and ordered Popularity candidates. Risk values are sourced from the latest verified profile before 1 June 2021. Missing, estimated and unverified values are masked. The [protocol](protocol.json) and [profile audit](profile_audit.json) record the development setup.

## Development results

| Method | nDCG@10 · all 100 | nDCG@10 · 11 with purchases | Fallbacks |
| --- | ---: | ---: | ---: |
| Popularity | 0.0286 | 0.2599 | — |
| CBF | 0.0201 | 0.1827 | — |
| Latest buy | 0.0277 | 0.2520 | — |
| Latest buy or sell | 0.0271 | 0.2464 | — |
| Original | 0.0241 | 0.2193 | 18 |
| Risk | 0.0166 | 0.1511 | 15 |

Both means include the final rankings served after fallback. The Risk instruction reduced all-user nDCG@10 by 0.0075 on this development cohort.

## Reproduce from the repository root

Use the Risk branch, Python 3.11, Apple Silicon, and a local extraction of [FAR-Trans](https://researchdata.gla.ac.uk/1658/). Replace the example data directory below.

```bash
export DATA="$HOME/path/to/FAR-Trans"
export EXP="$PWD/experiments/итог"
python3.11 -m venv "$EXP/.venv"
source "$EXP/.venv/bin/activate"
python -m pip install -r experiments/a08_gill/requirements-mlx-lock.txt
python -m unittest discover -s "$EXP/test" -v
python experiments/a08_gill/course/far-trans/starter.py run --data-dir "$DATA" --output-dir "$EXP/runs/baseline"
python "$EXP/rank_risk.py" prepare --data-dir "$DATA" --baseline-dir "$EXP/runs/baseline" --output-dir "$EXP/runs/paired"
python experiments/a08_gill/fetch_model.py "$EXP/model"
python "$EXP/rank_risk.py" infer --output-dir "$EXP/runs/paired" --model-dir "$EXP/model" --hardware 'Apple Silicon; record chip and RAM' --pilot-users 3
```

After checking the pilot, repeat the inference command with `--pilot-users 0` for the full frozen cohort. The paired response files are written under `runs/paired/inference/`. To replay the saved responses and rebuild the summary:

```bash
for arm in original risk; do
  python experiments/a08_gill/course/far-trans/starter.py run --data-dir "$DATA" --output-dir "$EXP/runs/$arm" --candidate-count 50 --ranker-candidate-source popularity --responses "$EXP/runs/paired/inference/${arm}_responses.jsonl" --on-invalid error
done
python "$EXP/rank_risk.py" analyze --paired-dir "$EXP/runs/paired" --baseline-dir "$EXP/runs/baseline" --original-dir "$EXP/runs/original" --risk-dir "$EXP/runs/risk" --output "$EXP/runs/subgroup_summary.json"
```

The team-held HW3 archive contains the frozen cohort, recorded responses, replay outputs and failure cases. It can be used to verify the development scores without repeating model inference.
