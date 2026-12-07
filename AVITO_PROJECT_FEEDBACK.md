# AVITO Final Project Feedback - TrioRio

Feedback on the reviewed draft or repository evidence, not a grade or defence decision.

**C1 - Use each intervention's own control.** Compare Risk 0.0166 with its own 0.0241 baseline and Category 0.0225 with its own 0.0336 baseline. The Risk change affected three users, including one that switched from fallback to a valid answer. Present it as a small negative development result, not a conclusion about risk information in general. Pick one main intervention for the defence and keep the inputs and candidates otherwise fixed.

**C2 - Close the verification chain.** The draft links Risk to `3670d76` and Category to `e201b5f`. Keep the prompt, raw answer, validation/fallback decision and served order tied to those runs. Document the official-file check actually completed and link the exact CSV and evaluator output rather than describing the check as pending.

## Final submission

Freeze your method on development data. Use the official AVITO 1,000-user package, report all-user nDCG@10 as primary, and label development and FKN scores separately. Report the four classical baselines and **both supplied LLM references: Encoder and Ranker**. The only performance target is to beat the supplied LLM Encoder on unrounded all-user nDCG@10. You do not need to beat the Ranker, Latest Buy, or Latest Buy or Sell. If your method falls short of the Encoder, report the shortfall. Also include the matched control for your claim. Link the exact commit, settings, submitted CSV and evaluator output. In Credit, link evidence of each member's completed contribution.
