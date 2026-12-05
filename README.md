# TrioRio · FAR-Trans

AVITO LLM4Rec team project by Polina, Katya and Liza. We test how explicit risk-profile and purchase-category instructions affect LLM reranking of financial assets.

## Experiments

| Experiment | Author | Original nDCG@10 | Modified nDCG@10 | Reproduction |
| --- | --- | ---: | ---: | --- |
| Risk-profile guidance | Ekaterina Zueva | 0.0241 | 0.0166 | [Code, prompt, tests and audits](https://github.com/gillsha/ML_Avito_team_project_TrioRio/tree/a08/ekaterina-risk-profile/experiments/%D0%B8%D1%82%D0%BE%D0%B3) |
| Purchase-category guidance | Elizaveta Gill | 0.0336 | 0.0225 | [Method and run commands](experiments/a08_gill/README.md) · [Aggregate results](experiments/a08_gill/aggregate_results.json) |

These are all-user development scores on 100 FAR-Trans users, 11 with eligible purchases. The cutoff is 1 June 2021 and the evaluation window is 30 days. Each modified prompt is compared with its own original run on the same ordered candidates. Scores include the served fallback rankings. Popularity scored 0.0286 on this cohort.

## Verification

The Risk experiment's saved responses, replay outputs and failure cases are in the team-held HW3 archive. The Category README describes its separate private run artifacts. Polina is assigned to verify the exact final prediction file against the official evaluator and reconcile both nDCG@10 metrics with the paper. Official AVITO results are pending.

[Course project instructions](https://github.com/dryjins/RecSys-LLMs/blob/main/project/far-trans/instructions/project_GSB_AVITO.md) · [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/)
          
