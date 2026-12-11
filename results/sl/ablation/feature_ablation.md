# F0--F4 feature-set ablation

Controlled ablation on the frozen chronological validation split: the
same model and hyperparameters are trained on each feature set. The
test split was not used.

## Validation MAE

| Feature set | persistence | xgboost |
|---|---|---|
| F0 | 6.1915 | 5.9669 |
| F1 | 6.1915 | 5.0830 |
| F2 | 6.1915 | 4.9296 |
| F3 | 6.1915 | 4.9084 |
| F4 | 6.1915 | 4.9328 |

## Validation RMSE

| Feature set | persistence | xgboost |
|---|---|---|
| F0 | 8.3032 | 8.1688 |
| F1 | 8.3032 | 7.2736 |
| F2 | 8.3032 | 7.0689 |
| F3 | 8.3032 | 7.0396 |
| F4 | 8.3032 | 6.9777 |

## Validation R²

| Feature set | persistence | xgboost |
|---|---|---|
| F0 | 0.7172 | 0.7263 |
| F1 | 0.7172 | 0.7830 |
| F2 | 0.7172 | 0.7950 |
| F3 | 0.7172 | 0.7967 |
| F4 | 0.7172 | 0.8003 |

## Incremental effect (MAE)

| Model | Feature set | MAE | Δ vs previous | Δ vs first | Δ % vs first |
|---|---|---|---|---|---|
| persistence | F0 | 6.1915 | — | +0.0000 | +0.00% |
| persistence | F1 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
| persistence | F2 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
| persistence | F3 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
| persistence | F4 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
| xgboost | F0 | 5.9669 | — | +0.0000 | +0.00% |
| xgboost | F1 | 5.0830 | -0.8839 | -0.8839 | -14.81% |
| xgboost | F2 | 4.9296 | -0.1534 | -1.0373 | -17.38% |
| xgboost | F3 | 4.9084 | -0.0212 | -1.0585 | -17.74% |
| xgboost | F4 | 4.9328 | +0.0244 | -1.0341 | -17.33% |
