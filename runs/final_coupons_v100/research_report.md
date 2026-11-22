# Autonomous research run

Final designated-test accuracy: 77.7690%. See test_metrics.json and test_predictions.csv.

- Engine: research_v2; planner: llm
- Selected validation accuracy: 0.759113
- Training-fold confirmation mean: 0.7467065714251246
- Selection rule: 0.75 validation + 0.25 training CV among confirmed finalists; validation fallback if none confirmed
- Final train+val refit: True
- Confirmed cost for THIS run: RMB 0.095132; input/output tokens: 27958/4902
- Task cumulative budget occupancy: RMB 2.972398
- Unconfirmed historical reservation: RMB 2.105344

## Experiments

| Trial | Family | Status | Train accuracy | Validation accuracy | Seconds |
| --- | --- | --- | ---: | ---: | ---: |
| 0 | dummy | ok | 0.5684 | 0.5685 | 0.0 |
| 1 | catboost | ok | 0.8231 | 0.7468 | 9.3 |
| 2 | catboost | ok | 0.7902 | 0.7365 | 5.9 |
| 3 | random_forest | ok | 0.9460 | 0.7438 | 40.9 |
| 4 | ensemble | ok | 0.8873 | 0.7483 | 49.5 |
| 5 | catboost | ok | 0.8203 | 0.7493 | 11.5 |
| 6 | ensemble | ok | 0.8225 | 0.7502 | 20.4 |
| 7 | ensemble | ok | 0.8644 | 0.7591 | 54.3 |

## Hypotheses and decisions

### Trial 0: dummy

Measure majority reference accuracy

Mandatory reference baseline

### Trial 1: catboost

A gradient-boosted tree model on mixed-categorical features will capture the modest per-column signal (top MI ~0.035 on column 2) and clear the 0.5685 majority baseline.

Only the dummy majority baseline exists (0.5685 val, zero gap), so a first real learner is needed; the profile is mostly low-cardinality categoricals with weak mutual information, which suits CatBoost's native categorical handling.

### Trial 2: catboost

Reducing depth to 4 and raising L2 regularization will shrink the generalization gap and improve validation accuracy beyond 0.7468.

The first CatBoost run shows a 0.076 train-validation gap, indicating overfitting on 21 mostly categorical columns, so regularization is the highest-value next step.

### Trial 3: random_forest

A random forest using frequency encoding and interactions among the highest-MI columns 2, 1, and 12 will reduce the boosting overfit gap while matching or exceeding 0.7468 validation accuracy.

The best CatBoost model has a 0.076 train-validation gap and depth reduction lowered accuracy, so a variance-reducing bagged tree ensemble with train-only frequency encoding and targeted top-MI interactions is a cost-effective alternative.

### Trial 4: ensemble

Soft-voting the depth-6 CatBoost with the frequency/interaction Random Forest at near-equal weights will exceed the 0.7468 best single-model validation accuracy by cancelling each member's idiosyncratic errors.

The depth-6 CatBoost (0.7468) and the frequency/interaction Random Forest (0.7438) are strongly complementary on the reused validation (RF fixes 124 of CatBoost's errors while introducing 130), and both overfit (gaps 0.076 and 0.202), so averaging them should cut variance without new feature work.

### Trial 5: catboost

Treating numeric-coded columns as categorical, adding train-only frequency encoding, and including interactions among the highest-MI columns 1, 2, and 12 will capture joint signal and exceed the 0.7483 ensemble validation accuracy.

The best CatBoost shows a 0.076 train-validation gap while the complementary RF adds diversity but has a 0.202 gap, so a more regularized CatBoost with categorical treatment of coded columns and top-MI interactions may improve accuracy without increasing overfit.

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
    "cv_mean": 0.7467065714251246,
    "cv_std": 0.018680480817875978,
    "fold_scores": [
      0.7380864425563354,
      0.7293900184842883,
      0.7726432532347505
    ],
    "method": "stratified_group_kfold_exact_feature_rows",
    "training_rows_only": true,
    "candidate": {
      "family": "ensemble",
      "members": [
        {
          "family": "catboost",
          "params": {
            "iterations": 1000,
            "depth": 5,
            "learning_rate": 0.03,
            "l2_leaf_reg": 10.0,
            "class_weight": "none"
          },
          "features": {
            "numeric_mode": "categorical",
            "frequency": true,
            "interactions": [
              [
                1,
                2
              ],
              [
                1,
                12
              ],
              [
                2,
                12
              ]
            ]
          },
          "id": "cf5611bf643f"
        },
        {
          "family": "random_forest",
          "params": {
            "n_estimators": 600,
            "min_samples_leaf": 3,
            "max_features": 0.6,
            "class_weight": "none"
          },
          "features": {
            "numeric_mode": "mixed",
            "frequency": true,
            "interactions": [
              [
                1,
                2
              ],
              [
                1,
                12
              ],
              [
                2,
                12
              ]
            ]
          },
          "id": "8e2b25f11fcb"
        }
      ],
      "weights": [
        2.0,
        1.0
      ],
      "voting": "soft",
      "id": "47a9c71ab710"
    },
    "seconds": 95.07916567102075,
    "worker_wall_seconds": 96.64696864783764,
    "validation_accuracy": 0.7591133004926108,
    "trial": "trial_07",
    "selection_score": 0.7560116182257393
  },
  {
    "status": "ok",
    "cv_mean": 0.7384532604249815,
    "cv_std": 0.01949570923270374,
    "fold_scores": [
      0.7258958256372368,
      0.7234750462107209,
      0.765988909426987
    ],
    "method": "stratified_group_kfold_exact_feature_rows",
    "training_rows_only": true,
    "candidate": {
      "family": "ensemble",
      "members": [
        {
          "family": "catboost",
          "params": {
            "iterations": 1000,
            "depth": 5,
            "learning_rate": 0.03,
            "l2_leaf_reg": 10.0,
            "class_weight": "none"
          },
          "features": {
            "numeric_mode": "categorical",
            "frequency": true,
            "interactions": [
              [
                1,
                2
              ],
              [
                1,
                12
              ],
              [
                2,
                12
              ]
            ]
          },
          "id": "cf5611bf643f"
        },
        {
          "family": "catboost",
          "params": {
            "iterations": 800,
            "depth": 6,
            "learning_rate": 0.05,
            "l2_leaf_reg": 5.0,
            "class_weight": "none"
          },
          "features": {
            "numeric_mode": "mixed",
            "frequency": false,
            "interactions": []
          },
          "id": "e99142c3d2dd"
        }
      ],
      "weights": [
        2.0,
        1.0
      ],
      "voting": "soft",
      "id": "42f00d12ab57"
    },
    "seconds": 48.54903038032353,
    "worker_wall_seconds": 49.97207683138549,
    "validation_accuracy": 0.7502463054187192,
    "trial": "trial_06",
    "selection_score": 0.7472980441702847
  }
]
```

## Limitations

Validation is reused during adaptive search; intervals and comparisons are descriptive, not adjusted for selection. Training-fold confirmation is an additional robustness check, not a new held-out test. This is a compositional experiment-language agent, not an unrestricted code-generation system. Historical unresolved usage remains explicitly reserved. Search and confirmation scores describe development performance.
