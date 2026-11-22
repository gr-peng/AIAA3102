# Two released tasks, one autonomous classifier

**AIAA 3102 · L01 · General Algorithm SuperAgent · Frozen release 1.0.0**

Group members: ______________________________

The same search controller learned two prediction pipelines using the school DeepSeek Flash service. It received aggregate training statistics and validation feedback, proposed bounded feature and estimator recipes, and compared fitted candidates. The selected recipe was refitted before one designated-test evaluation per task.

| Task | Trials | Validation | Train CV | Test correct | Test accuracy |
| --- | --- | --- | --- | --- | --- |
| Headline preference | 8 | 70.11% | 69.90% | 2268/3232 | 70.17% |
| Coupon acceptance | 8 | 75.91% | 74.67% | 1973/2537 | 77.77% |

The validation score belongs to the selected train-only candidate. CV is its mean accuracy across three folds of the training set. The test column measures the final serialized pipeline. The freeze record was created before either run and identifies settings, data contracts and source hashes.

![Validation accuracy per trial. Dark green identifies the selected recipe.](figures/validation.png)

\newpage

# How the agent makes a decision

**Inputs.** Each task contract specifies files, features, target, split roles and accuracy. The headline contract identifies the meaning of the two input texts. The other contract allows modality inference. The search policy receives aggregate data characteristics and anonymous column indices.

**Experiment design.** Trial 0 fits a majority classifier. DeepSeek proposes a hypothesis, feature recipe and estimator parameters. The controller validates the types and ranges, assigns an ID from the normalized recipe and launches a bounded training worker. Invalid or repeated proposals trigger logged recovery. Every completed trial contributes training and validation metrics, class and confidence summaries, and comparisons with earlier predictions.

**Available representations.** Categorical tables support training-only frequency encoding, column interactions and models including CatBoost, Extra Trees and random forests. Paired text uses shared word or character TF-IDF difference features, style differences and optional supervised log-count weights. Generic text and fixed-size image arrays are also supported. Images use pixel samples, gradients and histograms. All learned transformations sit inside the model pipeline.

**Combining models.** For each pair, the agent counts examples only the new model classified correctly and examples only its reference classified correctly. It can cite successful models by ID in an ensemble proposal. The scheduler can compare a feature-diversity partner with an error-complementarity partner using the same anchor and 2:1 weights. Soft voting calibrates SVM members inside training data. Candidate selection still uses measured accuracy.

**Selection fixed in advance.** Each task gets up to eight search trials, four compute threads, 300 seconds per worker and an 1,800-second overall budget. The two highest validation candidates enter three-fold training CV. Successful finalists are ranked by 0.75 × validation accuracy + 0.25 × mean CV accuracy. The controller logs any validation-only or train-only fallback. No model choice or search setting was changed during these runs.

\newpage

# Headline preference

Predict which headline received higher observed CTR. Label 1 means A wins. Training rows: 8,301. Validation rows: 940. Exact-feature overlap from validation into training: 0.00%; allowing A/B reversal, 0.00%.

| Trial | Candidate | Train | Validation | Fit seconds |
| --- | --- | --- | --- | --- |
| 0 | Majority | 50.30% | 51.17% | 0.0 |
| 1 | Logistic regression | 93.51% | 69.36% | 8.9 |
| 2 | Logistic regression | 79.05% | 67.66% | 8.6 |
| 3 | Linear SVM | 93.66% | 69.47% | 8.5 |
| 4 | Voting ensemble | 87.11% | 69.26% | 31.6 |
| 5 | Voting ensemble | 91.63% | 70.11% | 33.2 |
| 6 | Voting ensemble | 90.93% | 70.11% | 33.9 |
| 7 | Voting ensemble | 87.64% | 69.26% | 33.4 |

**Experimental feedback.** In trial_07, Voting ensemble corrected 7 validation mistakes of the previous leader and introduced 15. Its measured net change was -8 rows.

**Recorded hypothesis for the selected trial (trial_05).** “Soft-voting the two strongest diverse base models with equal weights will correct a subset of their complementary mistakes and exceed the single-model validation accuracy of 0.695.”

| Finalist | Training-fold accuracies | Selection score |
| --- | --- | --- |
| trial_05 | 69.14%, 70.29%, 70.26% | 70.05% |
| trial_06 | 68.92%, 69.97%, 70.22% | 70.01% |

**Selected solution.** Soft voting with Logistic regression (weight 1), Linear SVM (weight 1). Training + validation refit: True. Logistic regression used vectorizer=both, word n-gram limit 2, minimum document frequency 2, NB weighting False. Linear SVM used vectorizer=both, word n-gram limit 2, minimum document frequency 2, NB weighting False.

**Designated test.** Accuracy 70.17%; balanced accuracy 70.20%. In true class 0, 1129 were predicted correctly and 514 were predicted as 1. In true class 1, 1139 were predicted correctly and 450 were predicted as 0. Test accuracy differs from the train-only validation result by +0.07 percentage points. The evaluation samples and fitting sets both changed, so this difference cannot be assigned to refitting alone.

\newpage

# Coupon acceptance

Predict whether a driver accepts a coupon from 21 context and driver fields. Label 1 means acceptance. Training rows: 8,117. Validation rows: 2,030. Exact-feature overlap from validation into training: 3.65%.

| Trial | Candidate | Train | Validation | Fit seconds |
| --- | --- | --- | --- | --- |
| 0 | Majority | 56.84% | 56.85% | 0.0 |
| 1 | CatBoost | 82.31% | 74.68% | 9.3 |
| 2 | CatBoost | 79.02% | 73.65% | 5.9 |
| 3 | Random forest | 94.60% | 74.38% | 40.9 |
| 4 | Voting ensemble | 88.73% | 74.83% | 49.5 |
| 5 | CatBoost | 82.03% | 74.93% | 11.5 |
| 6 | Voting ensemble | 82.25% | 75.02% | 20.4 |
| 7 | Voting ensemble | 86.44% | 75.91% | 54.3 |

**Experimental feedback.** In trial_07, Voting ensemble corrected 47 validation mistakes of the previous leader and introduced 29. Its measured net change was +18 rows. Earlier, reducing CatBoost depth lowered validation accuracy from 74.68% to 73.65%. The planner then tried a random forest, which corrected 124 CatBoost errors and introduced 130. Its next proposal combined the two models and reached 74.83%.

**Recorded hypothesis for the selected trial (trial_07).** “Test whether validation error complementarity improves measured voting accuracy”

| Finalist | Training-fold accuracies | Selection score |
| --- | --- | --- |
| trial_07 | 73.81%, 72.94%, 77.26% | 75.60% |
| trial_06 | 72.59%, 72.35%, 76.60% | 74.73% |

**Selected solution.** Soft voting with CatBoost (weight 2), Random forest (weight 1). Training + validation refit: True. CatBoost used categorical table, frequency features True, 3 column interactions. Random forest used mixed table, frequency features True, 3 column interactions.

**Designated test.** Accuracy 77.77%; balanced accuracy 76.78%. In true class 0, 762 were predicted correctly and 333 were predicted as 1. In true class 1, 1211 were predicted correctly and 231 were predicted as 0. Test accuracy differs from the train-only validation result by +1.86 percentage points. The evaluation samples and fitting sets both changed, so this difference cannot be assigned to refitting alone.

\newpage

# Where the frozen models make errors

![Designated-test confusion matrices. Percentages are within each true class.](figures/test_errors.png)

| Task | True label | Support | Recall | Precision |
| --- | --- | --- | --- | --- |
| Headline preference | 0 | 1643 | 68.72% | 71.50% |
| Headline preference | 1 | 1589 | 71.68% | 68.91% |
| Coupon acceptance | 0 | 1095 | 69.59% | 76.74% |
| Coupon acceptance | 1 | 1442 | 83.98% | 78.43% |

Recall measures how often the model retrieves examples of each true class; precision answers how often predictions of that class are correct. For headlines, classes 0 and 1 mean B and A respectively. For coupons, 0 is a decline and 1 is an acceptance. Balanced accuracy gives the two class recalls equal weight, while reported task accuracy counts each example once.

The confusion matrices are descriptive results of the one final evaluation. Their counts come directly from the sealed test_metrics.json files. Feature selection, thresholds and ensemble weights were all determined before these labels were opened.

\newpage

# Model usage and budget

The school gateway identifies DeepSeek-V4.1-Flash as Flash-1017. The vendor release date is 17 October 2026. Course accounting uses RMB 2 per million input tokens and RMB 8 per million output tokens. Cached input and reasoning output are counted at the same standard rates. The school tariff is excluded from this calculation.

| Frozen run | Calls | Input tokens | Output tokens | Confirmed RMB |
| --- | --- | --- | --- | --- |
| Headline preference | 5 | 18,481 | 6,068 | 0.085506 |
| Coupon acceptance | 5 | 27,958 | 4,902 | 0.095132 |

The controller checks each response usage against the run log and its task ledger. A task-wide lock and a conservative reservation before sending each request bound cumulative spending across run directories.

| Task, all versions | Confirmed RMB | Unconfirmed ceiling | Budget occupancy / 20 |
| --- | --- | --- | --- |
| Headline preference | 0.723880 | 4.235264 | 4.959144 |
| Coupon acceptance | 0.867054 | 2.105344 | 2.972398 |

**Historical uncertainty.** Two earlier TLS failures and one interrupted development request returned no recorded usage. Three local request IDs and timestamps are listed in docs/unresolved_usage.csv. The ceiling is a budget provision; the exact historical charges require service-side records. Every request in both frozen runs has a matched response and confirmed token counts.

**Sources.** [University model mapping](https://docs.hpc.hkust-gz.edu.cn/docs/aigc/api-model-list/), [vendor release](https://api-docs.deepseek.com/news/news261017/), [pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/). The cutoff pricing basis and its historical inference are documented in docs/PROVIDER_EVIDENCE.md.

\newpage

# Reproduction and limitations

**Trace a decision.** Open the task's research_report.html, locate its selected trial, then inspect its generated candidate.py, spec.json and validation predictions. The checkpoint lists each finalist's OOF scores and selection score. The source snapshot, runtime versions, input hashes and event log bind this evidence to a particular run. The final manifest covers test metrics, both prediction formats and the original development manifest.

**Reproduce inference.** Install requirements.lock.txt with Python 3.11, obtain the course datasets, and use the exact prediction commands in README.md. Each final model stores its preprocessing. The audit command recomputes file hashes and token charges. SHA-256 establishes file consistency, not independent authentication of a service-side account.

**Limitations.** Adaptive search reuses validation examples and can favor a lucky candidate. Training-fold confirmation shares the training corpus and the candidate shortlist was chosen on validation. It provides a stability check, not an independent performance estimate. Grouping identical rows and swapped text pairs protects those relationships inside outer training folds. Related headlines or repeated drivers without explicit group identifiers may still cross folds. The supplied development and test partitions are preserved.

**Generality.** The agent accepts declared CSV/NPY accuracy-classification tasks and constructs pipelines from a bounded grammar. A different scoring rule or an unsupported file layout requires an adapter. Small handcrafted image features may miss complex spatial patterns. The actual unseen course task is an external future assessment; its predictions must be generated with this frozen code after release.

**AI assistance.** Codex assisted design, implementation, debugging, experiments and documentation. School DeepSeek provided runtime proposals. The release includes the separate AI usage statement, model-call logs, setup instructions and presentation deck. Group members are responsible for review and explanation.
