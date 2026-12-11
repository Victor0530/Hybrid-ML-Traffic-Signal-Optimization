# Grid versus randomised search

Both runs use the frozen chronological train/validation splits; the
test split is not used. Negative ΔMAE means randomised search was
better.

| Model | Grid MAE | Random MAE | ΔMAE | Δ% | Grid fit (s) | Random fit (s) | Random draws |
|---|---|---|---|---|---|---|---|
| hist_gradient_boosting | 4.8877 | 4.8923 | +0.0046 | +0.09% | 10.4 | 97.9 | 30 |
| xgboost | 4.8690 | 4.9258 | +0.0568 | +1.17% | 14.0 | 77.8 | 30 |
