## Overall controller comparison

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| ddqn_s0 | 15.637 ± 7.498 | 338.782 ± 188.850 | 115.528 ± 10.477 | 1,995.683 ± 527.834 | -11,883.7 ± 6,324.5 |
| s0_dqn | 15.888 ± 8.061 | 341.745 ± 206.845 | 116.165 ± 11.728 | 1,995.383 ± 526.848 | -12,015.0 ± 6,890.9 |
| s0p_ddqn | 15.947 ± 7.437 | 336.044 ± 182.359 | 116.711 ± 11.004 | 1,996.433 ± 529.468 | -11,892.4 ± 6,156.1 |
| s0p_dqn | 15.479 ± 6.947 | 326.573 ± 169.264 | 115.423 ± 9.710 | 1,997.350 ± 529.202 | -11,552.8 ± 5,722.8 |
| s1p_ddqn | 16.358 ± 7.425 | 346.445 ± 179.803 | 117.887 ± 11.288 | 1,995.567 ± 529.506 | -12,240.7 ± 6,086.2 |
| s2_dqn | 17.283 ± 8.980 | 349.934 ± 198.204 | 120.045 ± 14.155 | 1,992.217 ± 525.676 | -12,546.3 ± 6,908.6 |

## By scenario

| Scenario | Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) |
|---|---|---:|---:|---:|---:|
| changing | ddqn_s0 | 16.324 ± 1.988 | 372.318 ± 61.378 | 120.448 ± 5.535 | 1,964.083 ± 44.093 |
| changing | s0_dqn | 17.187 ± 2.765 | 372.757 ± 58.713 | 123.214 ± 7.976 | 1,964.583 ± 45.192 |
| changing | s0p_ddqn | 16.854 ± 2.472 | 365.143 ± 60.606 | 122.144 ± 7.113 | 1,964.917 ± 44.286 |
| changing | s0p_dqn | 16.501 ± 2.414 | 364.266 ± 62.731 | 121.090 ± 6.607 | 1,964.833 ± 44.858 |
| changing | s1p_ddqn | 16.467 ± 2.102 | 367.965 ± 58.166 | 120.907 ± 5.734 | 1,963.917 ± 43.847 |
| changing | s2_dqn | 17.224 ± 2.362 | 349.762 ± 42.521 | 123.569 ± 6.771 | 1,965.167 ± 45.301 |
| high | ddqn_s0 | 27.256 ± 4.613 | 632.816 ± 118.328 | 128.545 ± 7.993 | 2,691.083 ± 57.224 |
| high | s0_dqn | 27.980 ± 6.883 | 653.847 ± 206.563 | 129.868 ± 11.351 | 2,687.583 ± 59.077 |
| high | s0p_ddqn | 27.145 ± 4.497 | 613.751 ± 123.433 | 128.687 ± 7.668 | 2,693.750 ± 58.702 |
| high | s0p_dqn | 25.917 ± 2.893 | 582.426 ± 84.806 | 126.089 ± 4.443 | 2,696.500 ± 62.383 |
| high | s1p_ddqn | 27.637 ± 2.628 | 614.189 ± 87.842 | 129.511 ± 3.857 | 2,695.500 ± 64.578 |
| high | s2_dqn | 31.511 ± 5.983 | 666.905 ± 121.044 | 137.553 ± 11.497 | 2,680.250 ± 59.325 |
| low | ddqn_s0 | 5.237 ± 0.361 | 85.275 ± 5.849 | 100.258 ± 0.681 | 1,179.083 ± 37.327 |
| low | s0_dqn | 5.324 ± 0.365 | 86.984 ± 6.287 | 100.511 ± 0.769 | 1,178.833 ± 36.724 |
| low | s0p_ddqn | 5.282 ± 0.300 | 86.532 ± 4.949 | 100.356 ± 0.534 | 1,177.750 ± 37.901 |
| low | s0p_dqn | 5.246 ± 0.436 | 85.204 ± 7.142 | 100.315 ± 0.915 | 1,179.833 ± 36.907 |
| low | s1p_ddqn | 5.294 ± 0.424 | 86.151 ± 7.140 | 100.508 ± 0.917 | 1,178.750 ± 37.125 |
| low | s2_dqn | 5.280 ± 0.359 | 85.664 ± 6.143 | 100.460 ± 0.732 | 1,177.833 ± 38.535 |
| medium | ddqn_s0 | 15.424 ± 0.585 | 298.397 ± 18.430 | 111.739 ± 1.260 | 2,349.667 ± 29.760 |
| medium | s0_dqn | 15.540 ± 0.682 | 302.039 ± 19.790 | 111.902 ± 1.125 | 2,349.583 ± 30.941 |
| medium | s0p_ddqn | 15.367 ± 0.619 | 292.959 ± 17.257 | 111.765 ± 1.122 | 2,352.250 ± 29.075 |
| medium | s0p_dqn | 15.666 ± 0.530 | 300.508 ± 14.311 | 112.165 ± 0.848 | 2,350.250 ± 29.387 |
| medium | s1p_ddqn | 15.780 ± 0.684 | 296.796 ± 15.834 | 112.586 ± 1.408 | 2,349.083 ± 28.378 |
| medium | s2_dqn | 15.922 ± 0.740 | 300.512 ± 17.489 | 112.865 ± 1.555 | 2,349.083 ± 30.190 |
| uneven | ddqn_s0 | 13.945 ± 1.276 | 305.103 ± 39.779 | 116.648 ± 2.949 | 1,794.500 ± 27.704 |
| uneven | s0_dqn | 13.410 ± 1.255 | 293.100 ± 38.344 | 115.330 ± 2.881 | 1,796.333 ± 29.457 |
| uneven | s0p_ddqn | 15.089 ± 1.437 | 321.834 ± 40.910 | 120.601 ± 3.998 | 1,793.500 ± 27.304 |
| uneven | s0p_dqn | 14.066 ± 1.406 | 300.461 ± 37.428 | 117.455 ± 3.702 | 1,795.333 ± 28.590 |
| uneven | s1p_ddqn | 16.615 ± 1.955 | 367.123 ± 54.363 | 125.922 ± 6.157 | 1,790.583 ± 25.545 |
| uneven | s2_dqn | 16.477 ± 1.816 | 346.829 ± 40.645 | 125.780 ± 6.221 | 1,788.750 ± 26.448 |

## Paired comparisons

A minus B; negative queue/waiting/travel differences favour A, positive throughput/reward differences favour A.

| Comparison | Scope | Metric | Mean diff | 95% CI | A better cells | Wilcoxon p |
|---|---|---|---:|---:|---:|---:|
| ddqn_s0 - s0_dqn | all | queue | -0.251 | [-0.780, 0.183] | 12/20 | 0.522 |
| ddqn_s0 - s0_dqn | all | waiting | -2.963 | [-20.865, 10.556] | 10/20 | 0.841 |
| ddqn_s0 - s0_dqn | all | travel | -0.637 | [-1.695, 0.284] | 12/20 | 0.475 |
| ddqn_s0 - s0_dqn | all | throughput | 0.300 | [-0.983, 1.883] | 8/20 | 0.681 |
| ddqn_s0 - s0_dqn | all | reward | 131.3 | [-288.6, 679.0] | 10/20 | 0.985 |
| ddqn_s0 - s0_dqn | changing | queue | -0.863 | [-1.675, -0.247] | 4/4 | 0.125 |
| ddqn_s0 - s0_dqn | changing | waiting | -0.439 | [-13.283, 16.144] | 3/4 | 0.875 |
| ddqn_s0 - s0_dqn | changing | travel | -2.766 | [-5.318, -0.927] | 4/4 | 0.125 |
| ddqn_s0 - s0_dqn | changing | throughput | -0.500 | [-2.083, 1.083] | 1/4 | 0.625 |
| ddqn_s0 - s0_dqn | changing | reward | 217.7 | [-322.2, 520.7] | 3/4 | 0.875 |
| ddqn_s0 - s0_dqn | high | queue | -0.724 | [-2.638, 1.124] | 2/4 | 0.875 |
| ddqn_s0 - s0_dqn | high | waiting | -21.031 | [-99.689, 43.338] | 2/4 | 1.000 |
| ddqn_s0 - s0_dqn | high | travel | -1.323 | [-4.485, 1.840] | 2/4 | 0.625 |
| ddqn_s0 - s0_dqn | high | throughput | 3.500 | [-1.833, 8.833] | 2/4 | 0.625 |
| ddqn_s0 - s0_dqn | high | reward | 678.6 | [-1,309.9, 3,025.5] | 2/4 | 0.875 |
| ddqn_s0 - s0_dqn | low | queue | -0.086 | [-0.130, -0.032] | 4/4 | 0.125 |
| ddqn_s0 - s0_dqn | low | waiting | -1.708 | [-2.613, -0.419] | 3/4 | 0.250 |
| ddqn_s0 - s0_dqn | low | travel | -0.253 | [-0.434, -0.079] | 4/4 | 0.125 |
| ddqn_s0 - s0_dqn | low | throughput | 0.250 | [-1.167, 1.667] | 2/4 | 1.000 |
| ddqn_s0 - s0_dqn | low | reward | 61.8 | [17.7, 94.0] | 3/4 | 0.250 |
| ddqn_s0 - s0_dqn | medium | queue | -0.115 | [-0.424, 0.127] | 2/4 | 0.875 |
| ddqn_s0 - s0_dqn | medium | waiting | -3.642 | [-12.411, 2.218] | 2/4 | 1.000 |
| ddqn_s0 - s0_dqn | medium | travel | -0.163 | [-0.664, 0.192] | 2/4 | 1.000 |
| ddqn_s0 - s0_dqn | medium | throughput | 0.083 | [-1.167, 1.333] | 2/4 | 1.000 |
| ddqn_s0 - s0_dqn | medium | reward | 115.1 | [-83.7, 399.0] | 2/4 | 0.875 |
| ddqn_s0 - s0_dqn | uneven | queue | 0.535 | [0.411, 0.705] | 0/4 | 0.125 |
| ddqn_s0 - s0_dqn | uneven | waiting | 12.003 | [7.813, 16.744] | 0/4 | 0.125 |
| ddqn_s0 - s0_dqn | uneven | travel | 1.318 | [1.011, 1.612] | 0/4 | 0.125 |
| ddqn_s0 - s0_dqn | uneven | throughput | -1.833 | [-3.000, -0.167] | 1/4 | 0.250 |
| ddqn_s0 - s0_dqn | uneven | reward | -416.4 | [-571.3, -285.9] | 0/4 | 0.125 |
| ddqn_s0 - s0p_ddqn | all | queue | -0.310 | [-0.582, -0.042] | 13/20 | 0.133 |
| ddqn_s0 - s0p_ddqn | all | waiting | 2.738 | [-4.835, 11.178] | 11/20 | 0.841 |
| ddqn_s0 - s0p_ddqn | all | travel | -1.183 | [-2.020, -0.426] | 12/20 | 0.048 |
| ddqn_s0 - s0p_ddqn | all | throughput | -0.750 | [-2.217, 0.467] | 8/20 | 0.459 |
| ddqn_s0 - s0p_ddqn | all | reward | 8.7 | [-244.2, 242.8] | 12/20 | 0.756 |
| ddqn_s0 - s0p_ddqn | changing | queue | -0.531 | [-1.072, 0.011] | 3/4 | 0.375 |
| ddqn_s0 - s0p_ddqn | changing | waiting | 7.175 | [-13.532, 32.092] | 2/4 | 0.875 |
| ddqn_s0 - s0p_ddqn | changing | travel | -1.697 | [-3.403, 0.009] | 3/4 | 0.375 |
| ddqn_s0 - s0p_ddqn | changing | throughput | -0.833 | [-1.333, -0.083] | 1/4 | 0.250 |
| ddqn_s0 - s0p_ddqn | changing | reward | -44.9 | [-807.9, 570.8] | 3/4 | 0.875 |
| ddqn_s0 - s0p_ddqn | high | queue | 0.110 | [-0.582, 0.552] | 1/4 | 0.875 |
| ddqn_s0 - s0p_ddqn | high | waiting | 19.065 | [-0.175, 31.692] | 1/4 | 0.250 |
| ddqn_s0 - s0p_ddqn | high | travel | -0.142 | [-1.093, 0.489] | 1/4 | 0.875 |
| ddqn_s0 - s0p_ddqn | high | throughput | -2.667 | [-8.000, 0.833] | 1/4 | 0.750 |
| ddqn_s0 - s0p_ddqn | high | reward | -484.1 | [-847.1, 143.8] | 1/4 | 0.250 |
| ddqn_s0 - s0p_ddqn | low | queue | -0.045 | [-0.103, 0.014] | 3/4 | 0.375 |
| ddqn_s0 - s0p_ddqn | low | waiting | -1.257 | [-2.380, -0.136] | 3/4 | 0.250 |
| ddqn_s0 - s0p_ddqn | low | travel | -0.098 | [-0.341, 0.143] | 2/4 | 0.875 |
| ddqn_s0 - s0p_ddqn | low | throughput | 1.333 | [0.000, 3.333] | 3/4 | 0.375 |
| ddqn_s0 - s0p_ddqn | low | reward | 40.9 | [0.9, 80.9] | 3/4 | 0.250 |
| ddqn_s0 - s0p_ddqn | medium | queue | 0.058 | [-0.115, 0.231] | 2/4 | 0.875 |
| ddqn_s0 - s0p_ddqn | medium | waiting | 5.438 | [0.010, 11.906] | 1/4 | 0.250 |
| ddqn_s0 - s0p_ddqn | medium | travel | -0.026 | [-0.301, 0.288] | 2/4 | 1.000 |
| ddqn_s0 - s0p_ddqn | medium | throughput | -2.583 | [-4.833, -1.000] | 0/4 | 0.125 |
| ddqn_s0 - s0p_ddqn | medium | reward | -144.4 | [-341.1, 26.8] | 1/4 | 0.375 |
| ddqn_s0 - s0p_ddqn | uneven | queue | -1.144 | [-1.299, -0.988] | 4/4 | 0.125 |
| ddqn_s0 - s0p_ddqn | uneven | waiting | -16.732 | [-18.681, -14.019] | 4/4 | 0.125 |
| ddqn_s0 - s0p_ddqn | uneven | travel | -3.953 | [-4.830, -3.076] | 4/4 | 0.125 |
| ddqn_s0 - s0p_ddqn | uneven | throughput | 1.000 | [0.333, 1.667] | 3/4 | 0.250 |
| ddqn_s0 - s0p_ddqn | uneven | reward | 676.1 | [589.9, 756.6] | 4/4 | 0.125 |
| ddqn_s0 - s0p_dqn | all | queue | 0.158 | [-0.180, 0.639] | 10/20 | 0.985 |
| ddqn_s0 - s0p_dqn | all | waiting | 12.209 | [2.316, 24.409] | 8/20 | 0.105 |
| ddqn_s0 - s0p_dqn | all | travel | 0.105 | [-0.669, 1.093] | 10/20 | 0.648 |
| ddqn_s0 - s0p_dqn | all | throughput | -1.667 | [-4.450, 0.117] | 5/20 | 0.066 |
| ddqn_s0 - s0p_dqn | all | reward | -330.9 | [-745.9, -14.2] | 9/20 | 0.330 |
| ddqn_s0 - s0p_dqn | changing | queue | -0.178 | [-0.678, 0.374] | 3/4 | 0.625 |
| ddqn_s0 - s0p_dqn | changing | waiting | 8.052 | [-7.903, 30.733] | 2/4 | 0.875 |
| ddqn_s0 - s0p_dqn | changing | travel | -0.643 | [-2.037, 0.824] | 3/4 | 0.625 |
| ddqn_s0 - s0p_dqn | changing | throughput | -0.750 | [-1.833, 0.083] | 1/4 | 0.375 |
| ddqn_s0 - s0p_dqn | changing | reward | -150.6 | [-819.6, 276.4] | 3/4 | 0.875 |
| ddqn_s0 - s0p_dqn | high | queue | 1.339 | [0.293, 3.042] | 0/4 | 0.125 |
| ddqn_s0 - s0p_dqn | high | waiting | 50.391 | [26.921, 84.585] | 0/4 | 0.125 |
| ddqn_s0 - s0p_dqn | high | travel | 2.457 | [0.421, 5.972] | 0/4 | 0.125 |
| ddqn_s0 - s0p_dqn | high | throughput | -5.417 | [-19.000, 3.250] | 1/4 | 0.750 |
| ddqn_s0 - s0p_dqn | high | reward | -1,530.8 | [-2,760.0, -726.5] | 0/4 | 0.125 |
| ddqn_s0 - s0p_dqn | low | queue | -0.009 | [-0.087, 0.075] | 2/4 | 1.000 |
| ddqn_s0 - s0p_dqn | low | waiting | 0.072 | [-1.178, 1.354] | 2/4 | 1.000 |
| ddqn_s0 - s0p_dqn | low | travel | -0.057 | [-0.336, 0.231] | 2/4 | 1.000 |
| ddqn_s0 - s0p_dqn | low | throughput | -0.750 | [-1.500, 0.000] | 0/4 | 0.500 |
| ddqn_s0 - s0p_dqn | low | reward | 0.4 | [-50.4, 49.1] | 2/4 | 1.000 |
| ddqn_s0 - s0p_dqn | medium | queue | -0.242 | [-0.552, 0.079] | 3/4 | 0.375 |
| ddqn_s0 - s0p_dqn | medium | waiting | -2.111 | [-9.564, 4.849] | 2/4 | 0.875 |
| ddqn_s0 - s0p_dqn | medium | travel | -0.426 | [-1.044, 0.359] | 3/4 | 0.625 |
| ddqn_s0 - s0p_dqn | medium | throughput | -0.583 | [-2.000, 0.583] | 1/4 | 0.750 |
| ddqn_s0 - s0p_dqn | medium | reward | 108.7 | [-127.2, 362.0] | 2/4 | 0.875 |
| ddqn_s0 - s0p_dqn | uneven | queue | -0.121 | [-0.528, 0.287] | 2/4 | 0.875 |
| ddqn_s0 - s0p_dqn | uneven | waiting | 4.642 | [-3.675, 16.820] | 2/4 | 0.875 |
| ddqn_s0 - s0p_dqn | uneven | travel | -0.807 | [-2.055, 0.441] | 2/4 | 0.625 |
| ddqn_s0 - s0p_dqn | uneven | throughput | -0.833 | [-2.167, 0.500] | 2/4 | 0.625 |
| ddqn_s0 - s0p_dqn | uneven | reward | -82.4 | [-449.7, 195.7] | 2/4 | 1.000 |
| ddqn_s0 - s1p_ddqn | all | queue | -0.721 | [-1.309, -0.114] | 17/20 | 0.005 |
| ddqn_s0 - s1p_ddqn | all | waiting | -7.663 | [-22.345, 6.664] | 10/20 | 0.465 |
| ddqn_s0 - s1p_ddqn | all | travel | -2.359 | [-4.247, -0.675] | 17/20 | 0.003 |
| ddqn_s0 - s1p_ddqn | all | throughput | 0.117 | [-3.050, 2.583] | 11/20 | 0.276 |
| ddqn_s0 - s1p_ddqn | all | reward | 357.0 | [-127.2, 854.3] | 13/20 | 0.145 |
| ddqn_s0 - s1p_ddqn | changing | queue | -0.143 | [-0.687, 0.478] | 3/4 | 0.625 |
| ddqn_s0 - s1p_ddqn | changing | waiting | 4.353 | [-17.476, 27.498] | 2/4 | 0.875 |
| ddqn_s0 - s1p_ddqn | changing | travel | -0.460 | [-1.793, 1.075] | 3/4 | 0.625 |
| ddqn_s0 - s1p_ddqn | changing | throughput | 0.167 | [-0.667, 1.000] | 2/4 | 0.875 |
| ddqn_s0 - s1p_ddqn | changing | reward | -70.1 | [-774.6, 584.4] | 2/4 | 0.875 |
| ddqn_s0 - s1p_ddqn | high | queue | -0.381 | [-1.723, 1.737] | 3/4 | 0.875 |
| ddqn_s0 - s1p_ddqn | high | waiting | 18.627 | [-10.707, 51.932] | 1/4 | 0.625 |
| ddqn_s0 - s1p_ddqn | high | travel | -0.966 | [-3.452, 3.221] | 3/4 | 0.875 |
| ddqn_s0 - s1p_ddqn | high | throughput | -4.417 | [-18.083, 6.167] | 1/4 | 0.625 |
| ddqn_s0 - s1p_ddqn | high | reward | -355.6 | [-1,663.3, 670.4] | 2/4 | 0.875 |
| ddqn_s0 - s1p_ddqn | low | queue | -0.057 | [-0.112, -0.001] | 3/4 | 0.250 |
| ddqn_s0 - s1p_ddqn | low | waiting | -0.875 | [-2.033, 0.127] | 2/4 | 0.500 |
| ddqn_s0 - s1p_ddqn | low | travel | -0.250 | [-0.480, -0.021] | 3/4 | 0.250 |
| ddqn_s0 - s1p_ddqn | low | throughput | 0.333 | [0.000, 0.667] | 2/4 | 0.500 |
| ddqn_s0 - s1p_ddqn | low | reward | 34.6 | [-2.9, 74.8] | 2/4 | 0.500 |
| ddqn_s0 - s1p_ddqn | medium | queue | -0.355 | [-0.467, -0.244] | 4/4 | 0.125 |
| ddqn_s0 - s1p_ddqn | medium | waiting | 1.601 | [-1.943, 5.300] | 1/4 | 0.625 |
| ddqn_s0 - s1p_ddqn | medium | travel | -0.847 | [-1.041, -0.699] | 4/4 | 0.125 |
| ddqn_s0 - s1p_ddqn | medium | throughput | 0.583 | [-1.833, 2.917] | 2/4 | 0.875 |
| ddqn_s0 - s1p_ddqn | medium | reward | 46.8 | [-60.8, 148.5] | 3/4 | 0.625 |
| ddqn_s0 - s1p_ddqn | uneven | queue | -2.669 | [-3.313, -2.091] | 4/4 | 0.125 |
| ddqn_s0 - s1p_ddqn | uneven | waiting | -62.020 | [-72.054, -45.095] | 4/4 | 0.125 |
| ddqn_s0 - s1p_ddqn | uneven | travel | -9.273 | [-12.627, -6.791] | 4/4 | 0.125 |
| ddqn_s0 - s1p_ddqn | uneven | throughput | 3.917 | [0.333, 9.083] | 4/4 | 0.125 |
| ddqn_s0 - s1p_ddqn | uneven | reward | 2,129.2 | [1,588.9, 2,444.1] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | all | queue | -1.646 | [-2.433, -0.933] | 19/20 | 0.000 |
| ddqn_s0 - s2_dqn | all | waiting | -11.152 | [-23.058, 1.714] | 17/20 | 0.011 |
| ddqn_s0 - s2_dqn | all | travel | -4.518 | [-6.530, -2.620] | 18/20 | 0.000 |
| ddqn_s0 - s2_dqn | all | throughput | 3.467 | [0.967, 6.483] | 11/20 | 0.026 |
| ddqn_s0 - s2_dqn | all | reward | 662.6 | [218.4, 1,115.0] | 18/20 | 0.002 |
| ddqn_s0 - s2_dqn | changing | queue | -0.900 | [-1.684, 0.055] | 3/4 | 0.250 |
| ddqn_s0 - s2_dqn | changing | waiting | 22.557 | [-8.293, 53.406] | 2/4 | 0.625 |
| ddqn_s0 - s2_dqn | changing | travel | -3.122 | [-5.300, -0.629] | 3/4 | 0.250 |
| ddqn_s0 - s2_dqn | changing | throughput | -1.083 | [-2.167, 0.000] | 0/4 | 0.500 |
| ddqn_s0 - s2_dqn | changing | reward | -325.3 | [-1,197.6, 547.0] | 2/4 | 0.625 |
| ddqn_s0 - s2_dqn | high | queue | -4.256 | [-5.537, -2.974] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | high | waiting | -34.089 | [-52.380, -22.761] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | high | travel | -9.008 | [-11.963, -6.130] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | high | throughput | 10.833 | [2.667, 19.000] | 3/4 | 0.250 |
| ddqn_s0 - s2_dqn | high | reward | 1,839.5 | [1,285.1, 2,393.9] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | low | queue | -0.042 | [-0.068, -0.028] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | low | waiting | -0.388 | [-0.688, -0.128] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | low | travel | -0.203 | [-0.484, -0.000] | 3/4 | 0.250 |
| ddqn_s0 - s2_dqn | low | throughput | 1.250 | [0.000, 3.250] | 2/4 | 0.500 |
| ddqn_s0 - s2_dqn | low | reward | 19.5 | [12.8, 26.0] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | medium | queue | -0.498 | [-0.621, -0.367] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | medium | waiting | -2.115 | [-5.485, -0.035] | 3/4 | 0.250 |
| ddqn_s0 - s2_dqn | medium | travel | -1.125 | [-1.390, -0.860] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | medium | throughput | 0.583 | [-1.667, 2.083] | 3/4 | 0.875 |
| ddqn_s0 - s2_dqn | medium | reward | 170.3 | [112.1, 248.8] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | uneven | queue | -2.532 | [-3.165, -2.118] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | uneven | waiting | -41.726 | [-43.892, -39.311] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | uneven | travel | -9.131 | [-12.478, -6.751] | 4/4 | 0.125 |
| ddqn_s0 - s2_dqn | uneven | throughput | 5.750 | [1.167, 11.250] | 3/4 | 0.250 |
| ddqn_s0 - s2_dqn | uneven | reward | 1,609.1 | [1,441.1, 1,823.7] | 4/4 | 0.125 |
| s0p_ddqn - s0_dqn | all | queue | 0.059 | [-0.570, 0.570] | 11/20 | 1.000 |
| s0p_ddqn - s0_dqn | all | waiting | -5.701 | [-25.668, 8.355] | 12/20 | 0.812 |
| s0p_ddqn - s0_dqn | all | travel | 0.546 | [-0.705, 1.815] | 10/20 | 0.729 |
| s0p_ddqn - s0_dqn | all | throughput | 1.050 | [-0.917, 3.550] | 9/20 | 0.984 |
| s0p_ddqn - s0_dqn | all | reward | 122.6 | [-339.9, 751.5] | 11/20 | 0.869 |
| s0p_ddqn - s0_dqn | changing | queue | -0.333 | [-0.730, 0.049] | 3/4 | 0.250 |
| s0p_ddqn - s0_dqn | changing | waiting | -7.614 | [-15.948, 2.736] | 3/4 | 0.250 |
| s0p_ddqn - s0_dqn | changing | travel | -1.069 | [-2.172, -0.099] | 3/4 | 0.250 |
| s0p_ddqn - s0_dqn | changing | throughput | 0.333 | [-0.750, 1.167] | 3/4 | 0.750 |
| s0p_ddqn - s0_dqn | changing | reward | 262.6 | [-46.3, 484.2] | 3/4 | 0.250 |
| s0p_ddqn - s0_dqn | high | queue | -0.835 | [-3.190, 0.827] | 2/4 | 0.875 |
| s0p_ddqn - s0_dqn | high | waiting | -40.095 | [-125.367, 13.654] | 3/4 | 0.625 |
| s0p_ddqn - s0_dqn | high | travel | -1.181 | [-4.438, 1.661] | 2/4 | 0.875 |
| s0p_ddqn - s0_dqn | high | throughput | 6.167 | [-1.000, 13.917] | 2/4 | 0.625 |
| s0p_ddqn - s0_dqn | high | reward | 1,162.6 | [-526.1, 3,774.4] | 2/4 | 0.875 |
| s0p_ddqn - s0_dqn | low | queue | -0.042 | [-0.107, 0.008] | 2/4 | 0.625 |
| s0p_ddqn - s0_dqn | low | waiting | -0.451 | [-1.910, 1.007] | 2/4 | 0.625 |
| s0p_ddqn - s0_dqn | low | travel | -0.155 | [-0.438, 0.048] | 3/4 | 0.625 |
| s0p_ddqn - s0_dqn | low | throughput | -1.083 | [-2.333, 0.167] | 1/4 | 0.375 |
| s0p_ddqn - s0_dqn | low | reward | 20.8 | [-26.0, 68.5] | 2/4 | 0.625 |
| s0p_ddqn - s0_dqn | medium | queue | -0.173 | [-0.316, -0.088] | 4/4 | 0.125 |
| s0p_ddqn - s0_dqn | medium | waiting | -9.080 | [-14.028, -4.132] | 4/4 | 0.125 |
| s0p_ddqn - s0_dqn | medium | travel | -0.137 | [-0.420, 0.128] | 2/4 | 0.625 |
| s0p_ddqn - s0_dqn | medium | throughput | 2.667 | [0.000, 6.333] | 3/4 | 0.250 |
| s0p_ddqn - s0_dqn | medium | reward | 259.4 | [120.3, 398.5] | 4/4 | 0.125 |
| s0p_ddqn - s0_dqn | uneven | queue | 1.678 | [1.426, 1.931] | 0/4 | 0.125 |
| s0p_ddqn - s0_dqn | uneven | waiting | 28.734 | [22.165, 34.425] | 0/4 | 0.125 |
| s0p_ddqn - s0_dqn | uneven | travel | 5.271 | [4.198, 6.344] | 0/4 | 0.125 |
| s0p_ddqn - s0_dqn | uneven | throughput | -2.833 | [-4.667, -1.000] | 0/4 | 0.250 |
| s0p_ddqn - s0_dqn | uneven | reward | -1,092.5 | [-1,285.0, -888.9] | 0/4 | 0.125 |
| s0p_dqn - s0_dqn | all | queue | -0.409 | [-1.332, 0.217] | 11/20 | 0.869 |
| s0p_dqn - s0_dqn | all | waiting | -15.172 | [-42.078, 2.217] | 14/20 | 0.452 |
| s0p_dqn - s0_dqn | all | travel | -0.742 | [-2.453, 0.567] | 10/20 | 0.812 |
| s0p_dqn - s0_dqn | all | throughput | 1.967 | [-0.367, 5.767] | 9/20 | 0.556 |
| s0p_dqn - s0_dqn | all | reward | 462.3 | [-108.5, 1,344.9] | 14/20 | 0.430 |
| s0p_dqn - s0_dqn | changing | queue | -0.685 | [-1.037, -0.433] | 4/4 | 0.125 |
| s0p_dqn - s0_dqn | changing | waiting | -8.491 | [-13.585, -3.396] | 4/4 | 0.125 |
| s0p_dqn - s0_dqn | changing | travel | -2.123 | [-3.505, -1.096] | 4/4 | 0.125 |
| s0p_dqn - s0_dqn | changing | throughput | 0.250 | [-1.167, 1.500] | 2/4 | 1.000 |
| s0p_dqn - s0_dqn | changing | reward | 368.3 | [235.2, 489.5] | 4/4 | 0.125 |
| s0p_dqn - s0_dqn | high | queue | -2.064 | [-5.613, 0.831] | 2/4 | 0.625 |
| s0p_dqn - s0_dqn | high | waiting | -71.421 | [-180.450, 13.867] | 2/4 | 0.625 |
| s0p_dqn - s0_dqn | high | travel | -3.779 | [-9.862, 1.419] | 2/4 | 0.625 |
| s0p_dqn - s0_dqn | high | throughput | 8.917 | [-1.333, 24.917] | 2/4 | 0.625 |
| s0p_dqn - s0_dqn | high | reward | 2,209.4 | [-532.3, 5,678.0] | 2/4 | 0.625 |
| s0p_dqn - s0_dqn | low | queue | -0.077 | [-0.205, -0.010] | 4/4 | 0.125 |
| s0p_dqn - s0_dqn | low | waiting | -1.780 | [-3.953, -0.472] | 4/4 | 0.125 |
| s0p_dqn - s0_dqn | low | travel | -0.196 | [-0.714, 0.163] | 3/4 | 0.625 |
| s0p_dqn - s0_dqn | low | throughput | 1.000 | [-0.333, 2.333] | 2/4 | 0.500 |
| s0p_dqn - s0_dqn | low | reward | 61.3 | [15.5, 144.0] | 4/4 | 0.125 |
| s0p_dqn - s0_dqn | medium | queue | 0.126 | [0.007, 0.301] | 1/4 | 0.250 |
| s0p_dqn - s0_dqn | medium | waiting | -1.531 | [-5.006, 4.247] | 3/4 | 0.875 |
| s0p_dqn - s0_dqn | medium | travel | 0.263 | [-0.190, 0.600] | 1/4 | 0.375 |
| s0p_dqn - s0_dqn | medium | throughput | 0.667 | [-1.583, 3.417] | 2/4 | 0.875 |
| s0p_dqn - s0_dqn | medium | reward | 6.4 | [-174.2, 118.6] | 3/4 | 0.875 |
| s0p_dqn - s0_dqn | uneven | queue | 0.656 | [0.294, 1.017] | 0/4 | 0.125 |
| s0p_dqn - s0_dqn | uneven | waiting | 7.361 | [0.402, 14.319] | 1/4 | 0.250 |
| s0p_dqn - s0_dqn | uneven | travel | 2.125 | [0.864, 3.420] | 0/4 | 0.125 |
| s0p_dqn - s0_dqn | uneven | throughput | -1.000 | [-2.583, 0.083] | 1/4 | 0.375 |
| s0p_dqn - s0_dqn | uneven | reward | -334.0 | [-587.7, -80.3] | 1/4 | 0.250 |
| s1p_ddqn - s0_dqn | all | queue | 0.470 | [-0.588, 1.384] | 9/20 | 0.294 |
| s1p_ddqn - s0_dqn | all | waiting | 4.700 | [-23.420, 27.741] | 11/20 | 0.701 |
| s1p_ddqn - s0_dqn | all | travel | 1.722 | [-0.737, 4.187] | 8/20 | 0.312 |
| s1p_ddqn - s0_dqn | all | throughput | 0.183 | [-2.783, 4.217] | 10/20 | 0.351 |
| s1p_ddqn - s0_dqn | all | reward | -225.6 | [-1,000.8, 720.0] | 10/20 | 0.571 |
| s1p_ddqn - s0_dqn | changing | queue | -0.720 | [-1.480, -0.104] | 3/4 | 0.250 |
| s1p_ddqn - s0_dqn | changing | waiting | -4.792 | [-12.549, 6.680] | 3/4 | 0.875 |
| s1p_ddqn - s0_dqn | changing | travel | -2.306 | [-4.657, -0.614] | 4/4 | 0.125 |
| s1p_ddqn - s0_dqn | changing | throughput | -0.667 | [-1.833, 0.500] | 2/4 | 0.625 |
| s1p_ddqn - s0_dqn | changing | reward | 287.8 | [-122.6, 621.9] | 3/4 | 0.375 |
| s1p_ddqn - s0_dqn | high | queue | -0.343 | [-4.222, 2.589] | 2/4 | 1.000 |
| s1p_ddqn - s0_dqn | high | waiting | -39.658 | [-149.672, 43.544] | 2/4 | 0.875 |
| s1p_ddqn - s0_dqn | high | travel | -0.357 | [-6.933, 5.129] | 2/4 | 1.000 |
| s1p_ddqn - s0_dqn | high | throughput | 7.917 | [-1.750, 24.167] | 3/4 | 0.625 |
| s1p_ddqn - s0_dqn | high | reward | 1,034.1 | [-1,666.4, 4,604.8] | 2/4 | 1.000 |
| s1p_ddqn - s0_dqn | low | queue | -0.030 | [-0.108, 0.031] | 3/4 | 0.625 |
| s1p_ddqn - s0_dqn | low | waiting | -0.833 | [-2.155, 0.179] | 3/4 | 0.375 |
| s1p_ddqn - s0_dqn | low | travel | -0.003 | [-0.343, 0.261] | 1/4 | 0.875 |
| s1p_ddqn - s0_dqn | low | throughput | -0.083 | [-1.500, 1.333] | 2/4 | 1.000 |
| s1p_ddqn - s0_dqn | low | reward | 27.2 | [-9.6, 77.7] | 3/4 | 0.375 |
| s1p_ddqn - s0_dqn | medium | queue | 0.240 | [-0.061, 0.570] | 1/4 | 0.375 |
| s1p_ddqn - s0_dqn | medium | waiting | -5.243 | [-11.257, 0.771] | 3/4 | 0.375 |
| s1p_ddqn - s0_dqn | medium | travel | 0.684 | [0.138, 1.209] | 1/4 | 0.250 |
| s1p_ddqn - s0_dqn | medium | throughput | -0.500 | [-3.333, 2.000] | 2/4 | 1.000 |
| s1p_ddqn - s0_dqn | medium | reward | 68.3 | [-136.5, 273.0] | 2/4 | 0.625 |
| s1p_ddqn - s0_dqn | uneven | queue | 3.204 | [2.586, 3.840] | 0/4 | 0.125 |
| s1p_ddqn - s0_dqn | uneven | waiting | 74.023 | [55.031, 87.560] | 0/4 | 0.125 |
| s1p_ddqn - s0_dqn | uneven | travel | 10.591 | [8.024, 14.044] | 0/4 | 0.125 |
| s1p_ddqn - s0_dqn | uneven | throughput | -5.750 | [-11.583, -1.000] | 1/4 | 0.250 |
| s1p_ddqn - s0_dqn | uneven | reward | -2,545.6 | [-2,928.7, -1,991.2] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | all | queue | 1.395 | [0.676, 2.139] | 6/20 | 0.005 |
| s2_dqn - s0_dqn | all | waiting | 8.189 | [-11.454, 26.274] | 10/20 | 0.522 |
| s2_dqn - s0_dqn | all | travel | 3.880 | [1.863, 5.995] | 4/20 | 0.002 |
| s2_dqn - s0_dqn | all | throughput | -3.167 | [-5.367, -1.267] | 4/20 | 0.006 |
| s2_dqn - s0_dqn | all | reward | -531.3 | [-1,123.8, 52.3] | 8/20 | 0.154 |
| s2_dqn - s0_dqn | changing | queue | 0.037 | [-0.708, 0.782] | 2/4 | 1.000 |
| s2_dqn - s0_dqn | changing | waiting | -22.995 | [-41.262, -4.990] | 4/4 | 0.125 |
| s2_dqn - s0_dqn | changing | travel | 0.356 | [-1.655, 2.452] | 2/4 | 0.875 |
| s2_dqn - s0_dqn | changing | throughput | 0.583 | [-0.167, 1.333] | 2/4 | 0.500 |
| s2_dqn - s0_dqn | changing | reward | 543.0 | [-67.9, 1,153.8] | 3/4 | 0.375 |
| s2_dqn - s0_dqn | high | queue | 3.531 | [2.548, 4.509] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | high | waiting | 13.058 | [-73.607, 68.467] | 1/4 | 0.875 |
| s2_dqn - s0_dqn | high | travel | 7.685 | [6.545, 8.824] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | high | throughput | -7.333 | [-10.167, -4.500] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | high | reward | -1,160.9 | [-2,756.5, 1,186.2] | 1/4 | 0.625 |
| s2_dqn - s0_dqn | low | queue | -0.044 | [-0.089, 0.001] | 3/4 | 0.375 |
| s2_dqn - s0_dqn | low | waiting | -1.320 | [-2.184, -0.177] | 3/4 | 0.250 |
| s2_dqn - s0_dqn | low | travel | -0.051 | [-0.428, 0.330] | 2/4 | 0.875 |
| s2_dqn - s0_dqn | low | throughput | -1.000 | [-2.333, 0.833] | 1/4 | 0.500 |
| s2_dqn - s0_dqn | low | reward | 42.3 | [3.3, 75.5] | 3/4 | 0.250 |
| s2_dqn - s0_dqn | medium | queue | 0.383 | [0.034, 0.673] | 1/4 | 0.250 |
| s2_dqn - s0_dqn | medium | waiting | -1.527 | [-6.926, 2.869] | 2/4 | 1.000 |
| s2_dqn - s0_dqn | medium | travel | 0.962 | [0.362, 1.466] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | medium | throughput | -0.500 | [-1.833, 0.833] | 1/4 | 0.625 |
| s2_dqn - s0_dqn | medium | reward | -55.2 | [-205.0, 161.9] | 1/4 | 0.875 |
| s2_dqn - s0_dqn | uneven | queue | 3.067 | [2.561, 3.652] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | uneven | waiting | 53.729 | [47.604, 58.631] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | uneven | travel | 10.450 | [7.873, 13.803] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | uneven | throughput | -7.583 | [-13.083, -2.500] | 0/4 | 0.125 |
| s2_dqn - s0_dqn | uneven | reward | -2,025.5 | [-2,264.5, -1,781.9] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | all | queue | 0.468 | [0.119, 0.893] | 6/20 | 0.044 |
| s0p_ddqn - s0p_dqn | all | waiting | 9.471 | [0.720, 19.837] | 8/20 | 0.177 |
| s0p_ddqn - s0p_dqn | all | travel | 1.288 | [0.476, 2.228] | 6/20 | 0.012 |
| s0p_ddqn - s0p_dqn | all | throughput | -0.917 | [-2.783, 0.483] | 9/20 | 0.663 |
| s0p_ddqn - s0p_dqn | all | reward | -339.7 | [-691.0, -46.6] | 7/20 | 0.114 |
| s0p_ddqn - s0p_dqn | changing | queue | 0.353 | [0.152, 0.601] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | changing | waiting | 0.877 | [-3.914, 6.337] | 2/4 | 1.000 |
| s0p_ddqn - s0p_dqn | changing | travel | 1.054 | [0.386, 1.722] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | changing | throughput | 0.083 | [-0.833, 0.833] | 2/4 | 1.000 |
| s0p_ddqn - s0p_dqn | changing | reward | -105.7 | [-296.3, 20.6] | 1/4 | 0.375 |
| s0p_ddqn - s0p_dqn | high | queue | 1.229 | [-0.067, 2.525] | 1/4 | 0.375 |
| s0p_ddqn - s0p_dqn | high | waiting | 31.326 | [-2.221, 64.872] | 1/4 | 0.375 |
| s0p_ddqn - s0p_dqn | high | travel | 2.598 | [0.242, 5.423] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | high | throughput | -2.750 | [-10.833, 2.250] | 2/4 | 1.000 |
| s0p_ddqn - s0p_dqn | high | reward | -1,046.7 | [-2,162.9, 69.5] | 1/4 | 0.375 |
| s0p_ddqn - s0p_dqn | low | queue | 0.036 | [-0.094, 0.178] | 1/4 | 0.625 |
| s0p_ddqn - s0p_dqn | low | waiting | 1.328 | [-0.872, 3.221] | 1/4 | 0.375 |
| s0p_ddqn - s0p_dqn | low | travel | 0.041 | [-0.418, 0.623] | 3/4 | 0.875 |
| s0p_ddqn - s0p_dqn | low | throughput | -2.083 | [-4.500, -0.250] | 1/4 | 0.250 |
| s0p_ddqn - s0p_dqn | low | reward | -40.5 | [-120.7, 44.1] | 1/4 | 0.625 |
| s0p_ddqn - s0p_dqn | medium | queue | -0.299 | [-0.470, -0.128] | 4/4 | 0.125 |
| s0p_ddqn - s0p_dqn | medium | waiting | -7.549 | [-10.907, -3.431] | 4/4 | 0.125 |
| s0p_ddqn - s0p_dqn | medium | travel | -0.400 | [-0.737, -0.001] | 3/4 | 0.250 |
| s0p_ddqn - s0p_dqn | medium | throughput | 2.000 | [1.417, 2.917] | 4/4 | 0.125 |
| s0p_ddqn - s0p_dqn | medium | reward | 253.0 | [131.4, 374.6] | 4/4 | 0.125 |
| s0p_ddqn - s0p_dqn | uneven | queue | 1.023 | [0.636, 1.470] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | uneven | waiting | 21.374 | [13.079, 33.913] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | uneven | travel | 3.146 | [2.007, 4.317] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | uneven | throughput | -1.833 | [-3.500, -0.667] | 0/4 | 0.125 |
| s0p_ddqn - s0p_dqn | uneven | reward | -758.5 | [-1,191.4, -471.5] | 0/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | all | queue | -0.411 | [-0.868, 0.057] | 12/20 | 0.076 |
| s0p_ddqn - s1p_ddqn | all | waiting | -10.401 | [-21.358, 0.086] | 13/20 | 0.048 |
| s0p_ddqn - s1p_ddqn | all | travel | -1.176 | [-2.472, 0.072] | 15/20 | 0.070 |
| s0p_ddqn - s1p_ddqn | all | throughput | 0.867 | [-1.283, 2.800] | 13/20 | 0.178 |
| s0p_ddqn - s1p_ddqn | all | reward | 348.2 | [-12.2, 716.8] | 13/20 | 0.058 |
| s0p_ddqn - s1p_ddqn | changing | queue | 0.388 | [0.065, 0.776] | 0/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | changing | waiting | -2.822 | [-5.716, 0.613] | 3/4 | 0.375 |
| s0p_ddqn - s1p_ddqn | changing | travel | 1.237 | [0.243, 2.651] | 1/4 | 0.250 |
| s0p_ddqn - s1p_ddqn | changing | throughput | 1.000 | [0.500, 1.500] | 4/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | changing | reward | -25.3 | [-211.9, 95.4] | 3/4 | 0.875 |
| s0p_ddqn - s1p_ddqn | high | queue | -0.492 | [-1.870, 1.287] | 3/4 | 0.625 |
| s0p_ddqn - s1p_ddqn | high | waiting | -0.438 | [-36.580, 31.022] | 2/4 | 1.000 |
| s0p_ddqn - s1p_ddqn | high | travel | -0.824 | [-3.469, 2.669] | 3/4 | 0.875 |
| s0p_ddqn - s1p_ddqn | high | throughput | -1.750 | [-9.667, 4.917] | 2/4 | 0.875 |
| s0p_ddqn - s1p_ddqn | high | reward | 128.5 | [-1,037.6, 1,326.7] | 2/4 | 0.875 |
| s0p_ddqn - s1p_ddqn | low | queue | -0.012 | [-0.137, 0.082] | 1/4 | 0.875 |
| s0p_ddqn - s1p_ddqn | low | waiting | 0.382 | [-1.897, 1.813] | 1/4 | 0.875 |
| s0p_ddqn - s1p_ddqn | low | travel | -0.152 | [-0.625, 0.305] | 3/4 | 0.625 |
| s0p_ddqn - s1p_ddqn | low | throughput | -1.000 | [-3.333, 0.667] | 1/4 | 0.625 |
| s0p_ddqn - s1p_ddqn | low | reward | -6.3 | [-58.7, 77.7] | 1/4 | 0.875 |
| s0p_ddqn - s1p_ddqn | medium | queue | -0.413 | [-0.690, -0.231] | 4/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | medium | waiting | -3.837 | [-9.484, 1.445] | 3/4 | 0.375 |
| s0p_ddqn - s1p_ddqn | medium | travel | -0.821 | [-1.344, -0.478] | 4/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | medium | throughput | 3.167 | [-0.333, 6.000] | 3/4 | 0.250 |
| s0p_ddqn - s1p_ddqn | medium | reward | 191.2 | [30.6, 391.4] | 3/4 | 0.250 |
| s0p_ddqn - s1p_ddqn | uneven | queue | -1.526 | [-2.000, -1.051] | 4/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | uneven | waiting | -45.289 | [-56.927, -27.785] | 4/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | uneven | travel | -5.320 | [-7.591, -3.361] | 4/4 | 0.125 |
| s0p_ddqn - s1p_ddqn | uneven | throughput | 2.917 | [0.000, 7.833] | 3/4 | 0.375 |
| s0p_ddqn - s1p_ddqn | uneven | reward | 1,453.1 | [930.2, 1,785.4] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | all | queue | -1.335 | [-2.139, -0.661] | 16/20 | 0.000 |
| s0p_ddqn - s2_dqn | all | waiting | -13.890 | [-24.613, -3.052] | 14/20 | 0.019 |
| s0p_ddqn - s2_dqn | all | travel | -3.335 | [-5.102, -1.784] | 19/20 | 0.000 |
| s0p_ddqn - s2_dqn | all | throughput | 4.217 | [1.367, 7.883] | 12/20 | 0.013 |
| s0p_ddqn - s2_dqn | all | reward | 653.9 | [244.1, 1,090.2] | 14/20 | 0.009 |
| s0p_ddqn - s2_dqn | changing | queue | -0.370 | [-0.821, 0.081] | 2/4 | 0.625 |
| s0p_ddqn - s2_dqn | changing | waiting | 15.382 | [0.198, 35.110] | 1/4 | 0.250 |
| s0p_ddqn - s2_dqn | changing | travel | -1.425 | [-2.651, -0.199] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | changing | throughput | -0.250 | [-1.083, 0.833] | 1/4 | 0.625 |
| s0p_ddqn - s2_dqn | changing | reward | -280.4 | [-787.2, 112.1] | 1/4 | 0.375 |
| s0p_ddqn - s2_dqn | high | queue | -4.366 | [-5.761, -3.335] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | high | waiting | -53.153 | [-55.495, -50.812] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | high | travel | -8.866 | [-12.516, -6.309] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | high | throughput | 13.500 | [3.500, 24.083] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | high | reward | 2,323.5 | [2,098.0, 2,632.4] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | low | queue | 0.002 | [-0.054, 0.054] | 2/4 | 1.000 |
| s0p_ddqn - s2_dqn | low | waiting | 0.869 | [-0.623, 2.258] | 1/4 | 0.375 |
| s0p_ddqn - s2_dqn | low | travel | -0.104 | [-0.401, 0.291] | 3/4 | 0.875 |
| s0p_ddqn - s2_dqn | low | throughput | -0.083 | [-0.750, 0.667] | 1/4 | 1.000 |
| s0p_ddqn - s2_dqn | low | reward | -21.4 | [-61.2, 24.7] | 1/4 | 0.375 |
| s0p_ddqn - s2_dqn | medium | queue | -0.556 | [-0.787, -0.347] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | medium | waiting | -7.553 | [-12.564, -4.064] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | medium | travel | -1.099 | [-1.508, -0.705] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | medium | throughput | 3.167 | [-0.583, 6.917] | 3/4 | 0.250 |
| s0p_ddqn - s2_dqn | medium | reward | 314.6 | [209.7, 488.3] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | uneven | queue | -1.388 | [-1.889, -1.085] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | uneven | waiting | -24.994 | [-25.725, -23.781] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | uneven | travel | -5.178 | [-7.826, -3.535] | 4/4 | 0.125 |
| s0p_ddqn - s2_dqn | uneven | throughput | 4.750 | [0.750, 9.833] | 3/4 | 0.250 |
| s0p_ddqn - s2_dqn | uneven | reward | 933.0 | [843.8, 1,060.7] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | all | queue | -0.879 | [-1.393, -0.390] | 15/20 | 0.007 |
| s0p_dqn - s1p_ddqn | all | waiting | -19.872 | [-33.239, -7.818] | 16/20 | 0.009 |
| s0p_dqn - s1p_ddqn | all | travel | -2.464 | [-4.085, -1.002] | 17/20 | 0.002 |
| s0p_dqn - s1p_ddqn | all | throughput | 1.783 | [0.517, 3.217] | 16/20 | 0.011 |
| s0p_dqn - s1p_ddqn | all | reward | 687.9 | [278.5, 1,128.8] | 16/20 | 0.007 |
| s0p_dqn - s1p_ddqn | changing | queue | 0.035 | [-0.406, 0.483] | 2/4 | 0.875 |
| s0p_dqn - s1p_ddqn | changing | waiting | -3.699 | [-12.256, 4.814] | 3/4 | 0.625 |
| s0p_dqn - s1p_ddqn | changing | travel | 0.183 | [-0.927, 1.376] | 2/4 | 0.875 |
| s0p_dqn - s1p_ddqn | changing | throughput | 0.917 | [-0.250, 2.333] | 3/4 | 0.375 |
| s0p_dqn - s1p_ddqn | changing | reward | 80.4 | [-231.4, 391.6] | 3/4 | 0.625 |
| s0p_dqn - s1p_ddqn | high | queue | -1.720 | [-2.183, -1.258] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | high | waiting | -31.764 | [-40.697, -20.744] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | high | travel | -3.422 | [-3.893, -2.842] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | high | throughput | 1.000 | [-1.417, 3.417] | 3/4 | 0.625 |
| s0p_dqn - s1p_ddqn | high | reward | 1,175.2 | [876.7, 1,444.7] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | low | queue | -0.048 | [-0.099, -0.003] | 3/4 | 0.250 |
| s0p_dqn - s1p_ddqn | low | waiting | -0.947 | [-1.702, -0.192] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | low | travel | -0.193 | [-0.331, -0.056] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | low | throughput | 1.083 | [0.667, 1.500] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | low | reward | 34.1 | [5.4, 63.4] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | medium | queue | -0.114 | [-0.521, 0.186] | 2/4 | 1.000 |
| s0p_dqn - s1p_ddqn | medium | waiting | 3.712 | [-2.445, 8.699] | 1/4 | 0.375 |
| s0p_dqn - s1p_ddqn | medium | travel | -0.421 | [-1.393, 0.236] | 3/4 | 0.625 |
| s0p_dqn - s1p_ddqn | medium | throughput | 1.167 | [-2.417, 3.917] | 3/4 | 0.625 |
| s0p_dqn - s1p_ddqn | medium | reward | -61.8 | [-250.1, 183.8] | 1/4 | 0.625 |
| s0p_dqn - s1p_ddqn | uneven | queue | -2.549 | [-2.937, -1.847] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | uneven | waiting | -66.662 | [-87.487, -41.624] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | uneven | travel | -8.466 | [-10.624, -5.933] | 4/4 | 0.125 |
| s0p_dqn - s1p_ddqn | uneven | throughput | 4.750 | [1.000, 9.000] | 3/4 | 0.250 |
| s0p_dqn - s1p_ddqn | uneven | reward | 2,211.6 | [1,436.9, 2,806.3] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | all | queue | -1.804 | [-2.970, -0.860] | 16/20 | 0.000 |
| s0p_dqn - s2_dqn | all | waiting | -23.361 | [-41.802, -6.174] | 13/20 | 0.044 |
| s0p_dqn - s2_dqn | all | travel | -4.623 | [-7.182, -2.419] | 18/20 | 0.000 |
| s0p_dqn - s2_dqn | all | throughput | 5.133 | [1.633, 10.200] | 16/20 | 0.004 |
| s0p_dqn - s2_dqn | all | reward | 993.5 | [365.5, 1,718.8] | 14/20 | 0.007 |
| s0p_dqn - s2_dqn | changing | queue | -0.723 | [-1.314, -0.224] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | changing | waiting | 14.505 | [-1.994, 36.787] | 1/4 | 0.375 |
| s0p_dqn - s2_dqn | changing | travel | -2.479 | [-4.461, -1.094] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | changing | throughput | -0.333 | [-1.417, 0.500] | 2/4 | 1.000 |
| s0p_dqn - s2_dqn | changing | reward | -174.7 | [-736.3, 340.8] | 2/4 | 1.000 |
| s0p_dqn - s2_dqn | high | queue | -5.595 | [-8.248, -3.267] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | high | waiting | -84.479 | [-115.684, -53.274] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | high | travel | -11.464 | [-17.935, -6.551] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | high | throughput | 16.250 | [3.167, 35.083] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | high | reward | 3,370.2 | [2,062.8, 4,677.8] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | low | queue | -0.033 | [-0.117, 0.033] | 2/4 | 0.875 |
| s0p_dqn - s2_dqn | low | waiting | -0.460 | [-1.769, 0.685] | 2/4 | 0.875 |
| s0p_dqn - s2_dqn | low | travel | -0.146 | [-0.307, 0.055] | 3/4 | 0.375 |
| s0p_dqn - s2_dqn | low | throughput | 2.000 | [0.333, 4.417] | 3/4 | 0.250 |
| s0p_dqn - s2_dqn | low | reward | 19.0 | [-23.6, 68.9] | 2/4 | 0.875 |
| s0p_dqn - s2_dqn | medium | queue | -0.256 | [-0.635, 0.123] | 2/4 | 0.625 |
| s0p_dqn - s2_dqn | medium | waiting | -0.004 | [-4.919, 4.876] | 2/4 | 1.000 |
| s0p_dqn - s2_dqn | medium | travel | -0.700 | [-1.507, 0.031] | 3/4 | 0.375 |
| s0p_dqn - s2_dqn | medium | throughput | 1.167 | [-2.250, 4.083] | 3/4 | 0.625 |
| s0p_dqn - s2_dqn | medium | reward | 61.6 | [-146.5, 269.7] | 2/4 | 0.875 |
| s0p_dqn - s2_dqn | uneven | queue | -2.411 | [-2.844, -1.978] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | uneven | waiting | -46.368 | [-57.624, -38.665] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | uneven | travel | -8.324 | [-10.356, -6.292] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | uneven | throughput | 6.583 | [2.500, 10.667] | 4/4 | 0.125 |
| s0p_dqn - s2_dqn | uneven | reward | 1,691.5 | [1,402.6, 2,028.6] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | all | queue | -0.925 | [-1.940, -0.210] | 15/20 | 0.013 |
| s1p_ddqn - s2_dqn | all | waiting | -3.489 | [-17.996, 9.186] | 11/20 | 0.841 |
| s1p_ddqn - s2_dqn | all | travel | -2.159 | [-4.319, -0.594] | 17/20 | 0.002 |
| s1p_ddqn - s2_dqn | all | throughput | 3.350 | [0.233, 8.217] | 11/20 | 0.117 |
| s1p_ddqn - s2_dqn | all | reward | 305.6 | [-153.8, 888.2] | 12/20 | 0.622 |
| s1p_ddqn - s2_dqn | changing | queue | -0.757 | [-1.024, -0.448] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | changing | waiting | 18.203 | [3.508, 34.550] | 1/4 | 0.250 |
| s1p_ddqn - s2_dqn | changing | travel | -2.662 | [-3.826, -1.498] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | changing | throughput | -1.250 | [-2.333, 0.167] | 1/4 | 0.250 |
| s1p_ddqn - s2_dqn | changing | reward | -255.1 | [-591.0, 63.9] | 1/4 | 0.375 |
| s1p_ddqn - s2_dqn | high | queue | -3.874 | [-7.048, -1.484] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | high | waiting | -52.716 | [-82.435, -17.300] | 3/4 | 0.250 |
| s1p_ddqn - s2_dqn | high | travel | -8.042 | [-15.184, -2.840] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | high | throughput | 15.250 | [2.583, 34.667] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | high | reward | 2,195.0 | [771.3, 3,670.0] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | low | queue | 0.014 | [-0.027, 0.077] | 2/4 | 1.000 |
| s1p_ddqn - s2_dqn | low | waiting | 0.487 | [-0.410, 1.384] | 2/4 | 0.625 |
| s1p_ddqn - s2_dqn | low | travel | 0.048 | [-0.149, 0.293] | 2/4 | 0.875 |
| s1p_ddqn - s2_dqn | low | throughput | 0.917 | [-0.500, 3.250] | 1/4 | 1.000 |
| s1p_ddqn - s2_dqn | low | reward | -15.1 | [-49.3, 16.3] | 2/4 | 0.625 |
| s1p_ddqn - s2_dqn | medium | queue | -0.143 | [-0.300, -0.052] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | medium | waiting | -3.716 | [-5.885, -1.952] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | medium | travel | -0.278 | [-0.623, -0.098] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | medium | throughput | -0.000 | [-1.917, 1.917] | 2/4 | 1.000 |
| s1p_ddqn - s2_dqn | medium | reward | 123.4 | [64.6, 213.3] | 4/4 | 0.125 |
| s1p_ddqn - s2_dqn | uneven | queue | 0.138 | [-0.233, 0.553] | 1/4 | 0.625 |
| s1p_ddqn - s2_dqn | uneven | waiting | 20.294 | [2.644, 32.489] | 1/4 | 0.250 |
| s1p_ddqn - s2_dqn | uneven | travel | 0.142 | [-0.814, 1.548] | 3/4 | 0.875 |
| s1p_ddqn - s2_dqn | uneven | throughput | 1.833 | [0.167, 3.167] | 3/4 | 0.250 |
| s1p_ddqn - s2_dqn | uneven | reward | -520.1 | [-891.1, -4.9] | 1/4 | 0.250 |
