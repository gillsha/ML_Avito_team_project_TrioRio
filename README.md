# TrioRio · FAR-Trans

AVITO LLM4Rec team project by Polina, Katya and Liza. We test how explicit risk-profile and purchase-category instructions affect LLM reranking of financial assets.

## Official AVITO evaluation

**Polina Elatontseva** coordinated the official evaluation of the Original and Category prompts and the verification of all 10,000 rows in the final CSV.

The Original prompt on 50 Popularity candidates scored **0.034955 nDCG@10** across 1,000 users and **0.234597** across the 149 users with eligible purchases. Adding category guidance changed the overall mean by −0.000126. The submitted method was selected on development data before this evaluation.

[Results, failure case and run commands](final/README.md) · [Frozen choice](final/selection.json) · [Evaluator output](final/evaluation.json) · [Full-precision comparisons](final/summary.json) · [Post-evaluation analysis](final/README.md#post-evaluation-analysis)

Original improved on the initial Popularity order by **0.014155**. Category changed 629 lists, but its paired 95% interval for the mean change was **[−0.003855, +0.003449]**. The supplied Encoder led Original by 0.030300. Of 205 repeat purchases, the Encoder placed 175 in the Top 10 and Original placed 94. The [analysis script](final/diagnostics.py) reproduces these [aggregate results](final/diagnostics.json) from the team archive and public data.

## Experiments and team contributions

| Contribution | Author | Cohort | Original nDCG@10 | Modified nDCG@10 | Evidence |
| --- | --- | --- | ---: | ---: | --- |
| Risk-profile guidance | Ekaterina Zueva | Development · 100 users | 0.0241 | 0.0166 | [Code, prompt, tests and audits](https://github.com/gillsha/ML_Avito_team_project_TrioRio/tree/3670d7652288d9a182d9d4ff2a6f96e58c37e141/experiments/%D0%B8%D1%82%D0%BE%D0%B3) · [Corrected run instructions](https://github.com/gillsha/ML_Avito_team_project_TrioRio/blob/b1957fdbbcabed30932a0e0fdc3b3f49a6be7fe7/experiments/%D0%B8%D1%82%D0%BE%D0%B3/README.md#L18-L42) |
| Purchase-category guidance | Elizaveta Gill | Development · 100 users | 0.0336 | 0.0225 | [Method and run commands](experiments/a08_gill/README.md) · [Aggregate results](experiments/a08_gill/aggregate_results.json) |
| Final Category evaluation and CSV verification | Polina Elatontseva | Official AVITO · 1,000 users | 0.034955 | 0.034829 | [Run code](final/run.py) · [Checks](final/evidence.py) · [Evaluator output](final/evaluation.json) |

Compare scores within each row. Each modified prompt uses the same ordered candidates as its own Original control. Both means include all users and served fallback rankings.

The development cohort had 11 buyers among 100 users over 30 days from 1 June 2021. Popularity scored 0.0286 on this cohort. The official AVITO cohort had 149 buyers among 1,000 users over 60 days from 1 September 2021.

### Why the two development controls differ

Original means removing the extra instruction within each experiment. The Risk pipeline masked estimated and unverified profile values and omitted some timestamp fields. The Category pipeline kept estimates with status information and dates. The profile payloads differed for all 100 development users, and the runs used different computing environments. The gap between 0.0241 and 0.0336 cannot isolate any one of those differences. The official pair uses the Category pipeline for both prompts.

## Verification

Risk changed the nDCG@10 of three development users, including one switch from fallback to a valid model response. This small negative result is specific to the tested prompt and cohort. The team-held HW3 archive contains the Risk evidence for `3670d76`. The Category README describes the separate development evidence for `e201b5f`.

The final run used [code at ae3adae](https://github.com/gillsha/ML_Avito_team_project_TrioRio/tree/ae3adaef95f1ae7f80be8f96d4942d7cd8b2a864). Later verification checks and analysis preserve the selection and scores. The official evaluator verified the 10,000 rows in the Original submission. The [independent check](final/evidence.py) confirmed both nDCG@10 means from the source transactions and matched each CSV entry to its served order. The evaluator output records the exact file hash.

[Course project instructions](https://github.com/dryjins/RecSys-LLMs/blob/main/project/far-trans/instructions/project_GSB_AVITO.md) · [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/)
