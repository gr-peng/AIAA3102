# Dataset layout

Obtain the task files from the course Canvas page, then keep the original file names. Place the files as follows. These paths correspond to the contracts in [configs](../configs/).

```text
data/
├── headlines_ctr_clean/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── in_vehicle_coupon_recommendation/
    ├── C_train.npy
    ├── C_val.npy
    ├── C_test.npy
    ├── y_train.npy
    ├── y_val.npy
    └── y_test.npy
```

The demo and the integrity audits run directly after dependencies are installed. Use the course files for reproduction from raw inputs. For an unseen task, declare the actual file paths and schema in a new contract.
