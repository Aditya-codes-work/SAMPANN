**SYNTHETIC: generated data, only tests the code. Says nothing about the real mess.**

### SYNTHETIC: Demand forecast (served kg per head), rolling-origin backtest

| model           | wape            | mae_kg          | mae_g_per_head   |
|:----------------|:----------------|:----------------|:-----------------|
| ridge           | 0.0672 ± 0.0011 | 1.8596 ± 0.1532 | 5.5807 ± 0.0907  |
| baseline_mean   | 0.0675 ± 0.0005 | 1.8712 ± 0.1632 | 5.6045 ± 0.0419  |
| lightgbm        | 0.0710 ± 0.0018 | 1.9682 ± 0.1793 | 5.8991 ± 0.1372  |
| xgboost         | 0.0718 ± 0.0016 | 1.9875 ± 0.1319 | 5.9912 ± 0.2030  |
| random_forest   | 0.0720 ± 0.0020 | 1.9966 ± 0.2065 | 5.9686 ± 0.1282  |
| baseline_recent | 0.0746 ± 0.0021 | 2.0694 ± 0.2205 | 6.2291 ± 0.1408  |
