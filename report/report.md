# Results overview

Group members: ______________________________

| Task | Trials | Validation | Train CV | Test correct | Test accuracy |
| --- | --- | --- | --- | --- | --- |
| Headline preference | 8 | 70.11% | 69.90% | 2268/3232 | 70.17% |
| Coupon acceptance | 8 | 75.91% | 74.67% | 1973/2537 | 77.77% |

Validation scores are from train-only candidates, and Train CV averages three training folds. Test scores are from the final serialized pipelines. The pre-run freeze record identifies settings, data contracts and source hashes.

![Validation accuracy per trial. Dark green identifies the selected recipe.](figures/validation.png){width=90% fig-pos=H}

# How the agent makes a decision

**Inputs.** The contract declares files, features, target, splits and accuracy. It can declare paired-text semantics or let the agent infer the modality. The planner receives aggregate statistics and anonymous column indices.

**Experiment design.** Trial 0 fits the majority baseline. DeepSeek proposes a hypothesis, feature recipe and estimator parameters. The controller validates and hashes each recipe before a bounded worker fits it. Invalid or duplicate proposals trigger logged recovery. The next iteration can use metrics, class and confidence summaries, and comparisons with earlier predictions.

**Available representations.** Tabular recipes use training-only frequency encoding, interactions and classifiers such as CatBoost, Extra Trees and random forests. Paired text uses shared word or character TF-IDF differences, style features and optional supervised log-count weights. Generic text and fixed-size image arrays are supported. Image features include pixels, gradients and histograms. Learned transformations are in the pipeline.

**Combining models.** The agent counts corrected and newly introduced validation errors relative to prior models. It can reference successful recipes by ID and compare two 2:1 votes with the same anchor, choosing partners for feature diversity or error complementarity. Soft voting calibrates SVMs within training data. Selection uses measured accuracy.

**Selection fixed in advance.** Each task gets up to eight search trials, four compute threads, 300 seconds per worker and an 1,800-second overall budget. The two highest validation candidates enter three-fold training CV. Successful finalists are ranked by 0.75 × validation accuracy + 0.25 × mean CV accuracy. The controller logs any validation-only or train-only fallback. No model choice or search setting was changed during these runs.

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

**Designated test.** Accuracy 70.17%; balanced accuracy 70.20%. Test accuracy differs from the train-only validation result by +0.07 percentage points.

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

**Designated test.** Accuracy 77.77%; balanced accuracy 76.78%. Test accuracy differs from the train-only validation result by +1.86 percentage points.

# Where the frozen models make errors

![Designated-test confusion matrices. Percentages are within each true class.](figures/test_errors.png){width=72% fig-pos=H}

| Task | True label | Support | Recall | Precision |
| --- | --- | --- | --- | --- |
| Headline preference | 0 | 1643 | 68.72% | 71.50% |
| Headline preference | 1 | 1589 | 71.68% | 68.91% |
| Coupon acceptance | 0 | 1095 | 69.59% | 76.74% |
| Coupon acceptance | 1 | 1442 | 83.98% | 78.43% |

Recall measures how often the model retrieves examples of each true class; precision answers how often predictions of that class are correct. For headlines, classes 0 and 1 mean B and A respectively. For coupons, 0 is a decline and 1 is an acceptance. Balanced accuracy gives the two class recalls equal weight, while reported task accuracy counts each example once.

The two comparisons with train-only validation use different evaluation samples and fitting sets. The confusion matrices describe the final evaluation. Their counts come directly from the sealed test_metrics.json files. Feature selection, thresholds and ensemble weights were all determined before these labels were opened.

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

# Reproduction and limitations

**Trace a decision.** Open research_report.html to find the selected trial, then inspect its recipe, factory and validation predictions. The checkpoint stores finalist fold scores. The source snapshot, environment, input hashes and event log identify the run. The final manifest covers test metrics, both prediction formats and the development manifest.

**Reproduce inference.** Install requirements.lock.txt with Python 3.11 and obtain the course data. README.md provides prediction and audit commands. Models include preprocessing. The auditor verifies file hashes and recomputes token charges from the stored records.

**Limitations.** Adaptive search reuses validation data. Training-fold confirmation gives a stability check on candidates already shortlisted using validation. It shares the training corpus. Outer folds group identical rows and swapped text pairs. Related headlines or drivers without explicit group IDs may still cross folds. The course partitions remain intact.

**Generality.** The agent uses a bounded recipe space for CSV/NPY tasks scored by accuracy. Other metrics and layouts require an adapter. Handcrafted image features may miss complex patterns. The course will release its unseen task for evaluation with the frozen runtime.

**AI assistance.** Codex assisted development, experiments and documentation. The school DeepSeek endpoint proposed runtime trials. Group members are responsible for review and explanation. See the accompanying AI usage statement and logs.
