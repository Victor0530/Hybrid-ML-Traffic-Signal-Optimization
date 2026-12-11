# F0--F4 feature-set ablation

Controlled ablation on the frozen chronological validation split: the
same model and hyperparameters are trained on each feature set. The
test split was not used.

## Validation MAE

| Feature set | hist_gradient_boosting | persistence |
|---|---|---|
| F0 | 5.9901 | 6.1915 |
| F1 | 5.0982 | 6.1915 |
| F2 | 4.9402 | 6.1915 |
| F3 | 4.9317 | 6.1915 |
| F4 | 4.8876 | 6.1915 |

## Validation RMSE

| Feature set | hist_gradient_boosting | persistence |
|---|---|---|
| F0 | 8.1964 | 8.3032 |
| F1 | 7.2985 | 8.3032 |
| F2 | 7.0806 | 8.3032 |
| F3 | 7.0695 | 8.3032 |
| F4 | 6.9019 | 8.3032 |

## Validation R²

| Feature set | hist_gradient_boosting | persistence |
|---|---|---|
| F0 | 0.7244 | 0.7172 |
| F1 | 0.7815 | 0.7172 |
| F2 | 0.7943 | 0.7172 |
| F3 | 0.7950 | 0.7172 |
| F4 | 0.8046 | 0.7172 |

## Incremental effect (MAE)

| Model | Feature set | MAE | Δ vs previous | Δ vs first | Δ % vs first |
|---|---|---|---|---|---|
| hist_gradient_boosting | F0 | 5.9901 | — | +0.0000 | +0.00% |
| hist_gradient_boosting | F1 | 5.0982 | -0.8919 | -0.8919 | -14.89% |
| hist_gradient_boosting | F2 | 4.9402 | -0.1580 | -1.0498 | -17.53% |
| hist_gradient_boosting | F3 | 4.9317 | -0.0086 | -1.0584 | -17.67% |
| hist_gradient_boosting | F4 | 4.8876 | -0.0440 | -1.1024 | -18.40% |
| persistence | F0 | 6.1915 | — | +0.0000 | +0.00% |
| persistence | F1 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
| persistence | F2 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
| persistence | F3 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
| persistence | F4 | 6.1915 | +0.0000 | +0.0000 | +0.00% |
