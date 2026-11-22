# Autonomous research run

Final designated-test accuracy: 70.1733%. See test_metrics.json and test_predictions.csv.

- Engine: research_v2; planner: llm
- Selected validation accuracy: 0.701064
- Training-fold confirmation mean: 0.6989519335019877
- Selection rule: 0.75 validation + 0.25 training CV among confirmed finalists; validation fallback if none confirmed
- Final train+val refit: True
- Confirmed cost for THIS run: RMB 0.085506; input/output tokens: 18481/6068
- Task cumulative budget occupancy: RMB 4.959144
- Unconfirmed historical reservation: RMB 4.235264

## Experiments

| Trial | Family | Status | Train accuracy | Validation accuracy | Seconds |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | dummy | ok | 0.5030 | 0.5117 | 0.0 |
| 1 | logistic | ok | 0.9351 | 0.6936 | 8.9 |
| 2 | logistic | ok | 0.7905 | 0.6766 | 8.6 |
| 3 | svm | ok | 0.9366 | 0.6947 | 8.5 |
| 4 | ensemble | ok | 0.8711 | 0.6926 | 31.6 |
| 5 | ensemble | ok | 0.9163 | 0.7011 | 33.2 |
| 6 | ensemble | ok | 0.9093 | 0.7011 | 33.9 |
| 7 | ensemble | ok | 0.8764 | 0.6926 | 33.4 |

## Hypotheses and decisions

### Trial 0: dummy

Measure majority reference accuracy

Mandatory reference baseline

### Trial 1: logistic

A logistic regression on word(1-2)+char(3-5) TF-IDF features captures lexical/preference signal and will substantially beat the 0.512 majority baseline.

Only the dummy majority baseline exists (0.512 val acc, train-val gap 0), so a real TF-IDF linear baseline is needed to establish signal before tuning or ensembling.

### Trial 2: logistic

Lowering logistic C from 1.0 to 0.1 will shrink TF-IDF coefficients, reduce the train-validation gap, and improve or preserve validation accuracy.

The logistic baseline achieves 0.694 validation accuracy but overfits heavily (0.935 train vs 0.694 validation, gap 0.241), so stronger regularization is the cheapest next test.

### Trial 3: svm

A linear SVM at C=0.1 on the same word+char TF-IDF will match or exceed 0.694 validation accuracy with a smaller generalization gap and provide algorithmic diversity for ensembling.

Logistic C=1.0 has a large train-validation gap (0.241) while C=0.1 narrows it but loses accuracy, so a differently regularized linear model is worth testing.

### Trial 4: ensemble

Soft-voting the SVM with higher weight and the lower-C logistic will preserve SVM accuracy while recovering a subset of rows where the logistic is correct and the SVM is wrong.

The SVM (0.695) and low-C logistic (0.677) disagree on 11.9% of validation rows, and the SVM fixes 66 rows the logistic misses while introducing only 49, so their errors are complementary enough to test a weighted soft vote; the large train-validation gaps also favor combining regularized linear models rather than adding capacity.

### Trial 5: ensemble

Soft-voting the two strongest diverse base models with equal weights will correct a subset of their complementary mistakes and exceed the single-model validation accuracy of 0.695.

The strongest base models, logistic C=1 (0.6936, train-validation gap 0.241) and SVM C=0.1 (0.6947, gap 0.242), have nearly symmetric complementary errors (9 fixed vs 8 introduced relative to each other), so an equal-weight soft ensemble is the most cost-effective way to test whether their disagreement can be converted into accuracy gain.

### Trial 6: ensemble

Test whether feature or family diversity improves measured voting accuracy

Reserved ensemble trial: feature or family diversity

### Trial 7: ensemble

Test whether validation error complementarity improves measured voting accuracy

Reserved ensemble trial: validation error complementarity

## Training-only confirmation

```json
[
  {
    "status": "ok",
    "cv_mean": 0.6989519335019877,
    "cv_std": 0.005368577269041624,
    "fold_scores": [
      0.6913624864474159,
      0.7029273581496205,
      0.7025659559089267
    ],
    "method": "stratified_kfold",
    "training_rows_only": true,
    "candidate": {
      "family": "ensemble",
      "members": [
        {
          "family": "logistic",
          "params": {
            "C": 1.0,
            "class_weight": "none"
          },
          "features": {
            "min_df": 2,
            "max_features": 60000,
            "word_ngram": 2,
            "char_min": 3,
            "char_max": 5,
            "style_weight": 0.1,
            "char_weight": 1.0,
            "vectorizer": "both",
            "nb_weight": false
          },
          "id": "c206297dbb29"
        },
        {
          "family": "svm",
          "params": {
            "C": 0.1,
            "class_weight": "none"
          },
          "features": {
            "min_df": 2,
            "max_features": 60000,
            "word_ngram": 2,
            "char_min": 3,
            "char_max": 5,
            "style_weight": 0.1,
            "char_weight": 1.0,
            "vectorizer": "both",
            "nb_weight": false
          },
          "id": "2f48f63574d3"
        }
      ],
      "weights": [
        1.0,
        1.0
      ],
      "voting": "soft",
      "id": "d0999b94ea20"
    },
    "seconds": 44.66799877397716,
    "worker_wall_seconds": 46.16759080067277,
    "validation_accuracy": 0.701063829787234,
    "trial": "trial_05",
    "selection_score": 0.7005358557159225
  },
  {
    "status": "ok",
    "cv_mean": 0.6970244548849536,
    "cv_std": 0.005632415240361867,
    "fold_scores": [
      0.6891940730032526,
      0.6996747379833755,
      0.7022045536682328
    ],
    "method": "stratified_kfold",
    "training_rows_only": true,
    "candidate": {
      "family": "ensemble",
      "members": [
        {
          "family": "svm",
          "params": {
            "C": 0.1,
            "class_weight": "none"
          },
          "features": {
            "min_df": 2,
            "max_features": 60000,
            "word_ngram": 2,
            "char_min": 3,
            "char_max": 5,
            "style_weight": 0.1,
            "char_weight": 1.0,
            "vectorizer": "both",
            "nb_weight": false
          },
          "id": "2f48f63574d3"
        },
        {
          "family": "logistic",
          "params": {
            "C": 1.0,
            "class_weight": "none"
          },
          "features": {
            "min_df": 2,
            "max_features": 60000,
            "word_ngram": 2,
            "char_min": 3,
            "char_max": 5,
            "style_weight": 0.1,
            "char_weight": 1.0,
            "vectorizer": "both",
            "nb_weight": false
          },
          "id": "c206297dbb29"
        }
      ],
      "weights": [
        2.0,
        1.0
      ],
      "voting": "soft",
      "id": "eb26e5ca92d8"
    },
    "seconds": 41.46653813123703,
    "worker_wall_seconds": 42.77175112999976,
    "validation_accuracy": 0.701063829787234,
    "trial": "trial_06",
    "selection_score": 0.7000539860616639
  }
]
```

## Limitations

Validation is reused during adaptive search; intervals and comparisons are descriptive, not adjusted for selection. Training-fold confirmation is an additional robustness check, not a new held-out test. This is a compositional experiment-language agent, not an unrestricted code-generation system. Historical unresolved usage remains explicitly reserved. Search and confirmation scores describe development performance.
