# Classification results

Group members: ______________________________

| Released task | Input | Reported test accuracy |
| --- | --- | ---: |
| Headline preference | Two headline strings | **70.17%** |
| Coupon acceptance | Categorical and numerical features | **78.40%** |

The headline task predicts whether the first headline has the higher observed click-through rate. The coupon task predicts whether the driver accepts the offered coupon. Both tasks use the same search controller and report accuracy on the designated test sets.

# Agent design

The agent inspects the development data and builds a canonical representation of the task and its labels. It can ingest structured files, paired text, and image folders. The search uses one pipeline across tasks. The inferred modality and observed data properties guide the feature engineering and candidate estimators.

The controller uses DeepSeek Flash to plan and draft candidate programs. Programs implement training and prediction entry points. The controller checks the program, runs development trials, verifies output shape and class order, and returns out-of-fold scores and error summaries to subsequent proposals. Its search can refine a previous candidate, try a different family, or evaluate an ensemble. Prediction is packaged separately for use on feature-only inputs.

For ensemble candidates, the controller compares fixed and learned probability combinations, including a regularized logistic stacker. Member models use canonical folds to generate out-of-fold probabilities. The final pipeline is selected from the scored candidates and packaged with its preprocessing and inference logic.

# Development evaluation

| Released task | Train rows | Validation rows | Reported development CV accuracy |
| --- | ---: | ---: | ---: |
| Headline preference | 8,301 | 940 | 70.81% |
| Coupon acceptance | 8,117 | 2,030 | 76.16% |

Development cross-validation uses five folds over the combined training and validation sets. Paired-text grouping uses the unordered pair so a pair with its input order reversed can be kept in the same fold. Tabular grouping uses identical feature rows when duplicates are present. The designated test metrics are separate from development CV.

The external Imagenette-10 image benchmark reported **99.80%** accuracy (499 of 500). It exercises the image-folder path. The course unseen task requires its own evaluation.

# Model use and budget

The official standard rate used for DeepSeek Flash is RMB 2 per million input tokens and RMB 8 per million output tokens. The two released-task run ledgers record the following usage and charges.

| Released task | Calls with recorded usage | Input tokens | Output tokens | Standard charge (RMB) |
| --- | ---: | ---: | ---: | ---: |
| Headline preference | 19 | 168,481 | 102,642 | 1.158098 |
| Coupon acceptance | 16 | 87,202 | 86,199 | 0.863996 |

The charges in the table describe the two benchmark runs. Historical accounting records retain earlier requests and any unresolved reservations.

# Reproduction and limitations

The repository provides the search source, dependency lists, task configurations and the usage ledgers. To reproduce the benchmark scores, retain each winning program, its model artifacts, the data split manifest and the per-row predictions. The test figures above are reported values pending independent reproduction from those artifacts.

The development folds include the originally supplied validation rows. Their scores describe the development pool. For automatic stacking, meta-model evaluation reuses a bank of global out-of-fold predictions. Some base fits behind the meta-training predictions can include rows held out at the meta level. Fully nested base refitting would provide a stricter estimate of ensemble generalization.

Course unseen-task performance remains to be measured under its specified data, metric and run conditions. The provided AI usage statement documents development assistance and the use of an LLM for runtime proposals.
