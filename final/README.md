# TrioRio · AVITO final evaluation

We test the effect of adding one instruction on past purchase categories to the original Qwen prompt. We chose the Original arm for submission on the 100-user development comparison (0.0336 versus 0.0225). The [frozen choice](selection.json) records this decision before final evaluation. The paired experiment uses the same 50 Popularity candidates in the same order, with identical user histories and asset fields. Popularity is the order control. Removing the instruction from Category gives the Original arm.

The course Ranker uses 50 CBF candidates per user. Its separate reference run uses the supplied prompt builder, parser, fallback rule, scoring and `ranker.run` from the final package. The injected generator runs the pinned, unquantized Qwen weights on Apple Metal through MLX. Inference uses greedy decoding, thinking off, at most 512 new tokens and an 8192-token budget. Exact repeated prompts share a response. Hardware, numerical precision and batching can affect generated text across backends.

## Official results

The first column of scores includes all users, with zero for 851 users without eligible test purchases. The second covers only the 149 buyers. The official ranking uses the unrounded first column.

| Method | nDCG@10 · 1,000 | nDCG@10 · 149 | Fallbacks |
|---|---:|---:|---:|
| Popularity · matched initial order | 0.020800 | 0.139600 | — |
| CBF | 0.032076 | 0.215275 | — |
| Latest Buy | 0.065580 | 0.440136 | — |
| Latest Buy or Sell | 0.064270 | 0.431341 | — |
| Supplied Encoder | 0.065255 | 0.437955 | — |
| Supplied Ranker · CBF candidates | 0.034237 | 0.229776 | 286 |
| **Original · selected for submission** | **0.034955** | **0.234597** | **191** |
| Category · same Popularity candidates | 0.034829 | 0.233750 | 171 |

Original fell 0.030300 below the supplied Encoder. Category changed the served list for 629 users. The metric rose for 18, fell for 15 and stayed equal for 967. The all-user difference of −0.000126 gives little evidence of a benefit from this instruction on this cohort. Comparing Original against the supplied Ranker also changes the candidate source, so only the paired Original–Category difference isolates the instruction.

The course parser repaired 205 Category responses. The 171 Category fallbacks comprised 144 out-of-set IDs and 27 duplicate-ID results. Original had 168 out-of-set, 21 duplicate-ID and 2 length or type failures. In every fallback the first ten candidates were served. The [validation summary](summary.json) includes the corresponding counts for the supplied Ranker.

### Post-evaluation analysis

We used the recorded rankings after selection and scoring. Each interval uses the 2.5th and 97.5th percentiles of 10,000 bootstrap means, drawing 1,000 users with replacement per replicate and keeping both scores for each user together (seed 42). These intervals describe variation across users in this cohort. They do not cover new time periods or changes to the model.

| Difference in all-user nDCG@10 | Mean | 95% interval | Higher / lower / tied |
|---|---:|---:|---:|
| Original − Popularity | +0.014155 | [+0.008275, +0.020719] | 43 / 6 / 951 |
| Category − Original | −0.000126 | [−0.003855, +0.003449] | 18 / 15 / 967 |
| Original − Encoder | −0.030300 | [−0.039135, −0.021872] | 19 / 78 / 903 |

**Candidate coverage.** The ordered pool contained 233 of 322 relevant user–asset pairs. For 23 of 149 buyers it contained no relevant asset. Of 205 repeat purchases, 35 fell outside the pool and 76 were available but missed by Original.

**Repeat purchases.** The Encoder keeps earlier purchases in Latest Buy order and fills spare slots using asset text and Qwen rewrites. It placed 175 repeats and four new assets in the Top 10. Original placed 94 repeats and ten new assets there. Keeping each user's full ideal DCG in both components gives the Encoder a 0.031638 advantage on repeats and Original a 0.001337 advantage on new assets. The total gap uses unrounded components. This comparison changes both retrieval and ranking.

**Validation.** A repaired list counts as valid if the parser accepts it. Category replaced 63 fallbacks with valid lists (+0.001743 contribution to the overall mean) and introduced 43 new fallbacks (−0.002704). The 766 pairs with two valid lists contributed +0.000835. Both prompts served the same fallback for the other 128 users. These groups describe the observed change and cannot identify a causal effect of fallback alone.

To reproduce the [recorded analysis](diagnostics.json) on CPU, use Python 3.13 with NumPy 2.4.6, the team submission ZIP and the four public CSVs. Run from the repository root.

```bash
python -B final/diagnostics.py /path/to/TrioRio_AVITO_Final_revised.zip /path/to/FAR-Trans
```

The [script](diagnostics.py) checks the source and evidence hashes, rebuilds the ordered candidate pool and recomputes scores from served rankings. The per-user evidence stays in the team archive. Codex assisted with the post-evaluation analysis, verification code and writing.

### Failure case

Record 14 in the official user order had five distinct relevant assets, four of them in the candidate list. Original placed three at ranks 1, 3 and 10. Category returned an out-of-set ID, so the fallback retained only the hit at rank 1. With the same ideal DCG over five positions, nDCG@10 fell from 0.6068 to 0.3392. The change in this case includes the effect of validation and fallback.

### Run identity and verification

The selection commit is `654db1d628454fa5fcf9ebbde553035cc748b734` and the code commit is `ae3adaef95f1ae7f80be8f96d4942d7cd8b2a864`. On an Apple M3 Pro with 36 GB, the two study arms together used 4,191.6 seconds of batch generation. The course Ranker used 4,303.5 seconds over 897 distinct prompts, with 103 exact repeats and nine over-budget prompts. These times exclude separate data preparation and scoring.

The [official evaluator output](evaluation.json) identifies the selected CSV by SHA-256. A separate implementation read the source transactions, checked the 10,000 CSV rows against the served lists and reproduced both means within 1e-14. The [study settings](study_settings.json), [Ranker settings](ranker_settings.json) and [file hashes](summary.json) bind the run to the saved evidence.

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

### Additional checks after the recorded run

The [run commit](https://github.com/gillsha/ML_Avito_team_project_TrioRio/tree/ae3adaef95f1ae7f80be8f96d4942d7cd8b2a864) preserves the implementation that produced the results. The current code also checks model files, revision, decoding parameters, protocol and prompts before reusing saved responses. A full resume checks the current software, hardware label and model files against the saved batch settings. For scoring only, the original inference environment need not be installed. Each CSV group must match its response user ID, method and ten distinct served assets, even for users with zero scores.

Run the [regression tests](test_verification.py) from the repository root without a model or dataset.

```bash
python3.13 -B -m unittest discover -s final -v
```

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
