Project Structure


├── src/
│   ├── config.py          # Configuration and constants
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── train.py           # Unified training for all models
│   ├── evaluate.py        # Model evaluation and comparison
│   ├── explain.py         # SHAP explainability
│   └── utils.py           # Utility functions
├── models/
├── reports/
│   ├── figures/
│   └── shap/
└── data/
    ├── raw/
    └── processed/