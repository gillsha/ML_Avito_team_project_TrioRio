# TrioRio · FAR-Trans

AVITO LLM4Rec team project by Polina, Katya and Liza. We test how explicit risk-profile and purchase-category instructions affect LLM reranking of financial assets.

## Official AVITO evaluation

The Original prompt on 50 Popularity candidates scored **0.034955 nDCG@10** across 1,000 users and **0.234597** across the 149 users with eligible purchases. Adding category guidance changed the overall mean by −0.000126. The submitted method was selected on development data before this evaluation.

[Results, failure case and run commands](final/README.md) · [Frozen choice](final/selection.json) · [Evaluator output](final/evaluation.json) · [Full-precision comparisons](final/summary.json)

## Development experiments

| Experiment | Author | Original nDCG@10 | Modified nDCG@10 | Reproduction |
| --- | --- | ---: | ---: | --- |
| Risk-profile guidance | Ekaterina Zueva | 0.0241 | 0.0166 | [Code, prompt, tests and audits](https://github.com/gillsha/ML_Avito_team_project_TrioRio/tree/a08/ekaterina-risk-profile/experiments/%D0%B8%D1%82%D0%BE%D0%B3) |
| Purchase-category guidance | Elizaveta Gill | 0.0336 | 0.0225 | [Method and run commands](experiments/a08_gill/README.md) · [Aggregate results](experiments/a08_gill/aggregate_results.json) |

These are all-user development scores on 100 FAR-Trans users, 11 with eligible purchases. The cutoff is 1 June 2021 and the evaluation window is 30 days. Each modified prompt is compared with its own original run on the same ordered candidates. Scores include the served fallback rankings. Popularity scored 0.0286 on this cohort.

## Verification

Risk affected three development users, including one switch from fallback to a valid model response. This small negative result is specific to the tested prompt and cohort. The team-held HW3 archive contains the Risk evidence for `3670d76`. The Category README describes the separate development evidence for `e201b5f`.

The final run used code commit `ae3adaef95f1ae7f80be8f96d4942d7cd8b2a864`. The official evaluator verified the 10,000 rows in the Original submission. The [independent check](final/evidence.py) confirmed both nDCG@10 means from the source transactions and matched each CSV entry to its served order. The evaluator output records the exact file hash.

[Course project instructions](https://github.com/dryjins/RecSys-LLMs/blob/main/project/far-trans/instructions/project_GSB_AVITO.md) · [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/)
          
