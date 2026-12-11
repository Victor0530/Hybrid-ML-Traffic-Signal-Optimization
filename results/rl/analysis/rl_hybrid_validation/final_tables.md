## Overall controller comparison

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| ddqn_s0 | 15.637 ± 7.498 | 338.782 ± 188.850 | 115.528 ± 10.477 | 1,995.683 ± 527.834 | -11,883.7 ± 6,324.5 |
| ddqn_s1 | 17.323 ± 8.911 | 354.655 ± 203.136 | 120.079 ± 14.082 | 1,992.750 ± 526.096 | -12,669.2 ± 7,010.2 |
| dqn_s0 | 15.888 ± 8.061 | 341.745 ± 206.845 | 116.165 ± 11.728 | 1,995.383 ± 526.848 | -12,015.0 ± 6,890.9 |
| dqn_s1 | 17.141 ± 8.509 | 361.015 ± 207.592 | 119.751 ± 13.443 | 1,993.267 ± 527.523 | -12,778.3 ± 7,004.1 |
| fixed | 22.436 ± 11.595 | 469.937 ± 246.926 | 130.337 ± 25.201 | 1,975.650 ± 528.057 | -16,663.2 ± 8,703.8 |
| hybrid_s2 | 17.283 ± 8.980 | 349.934 ± 198.204 | 120.045 ± 14.155 | 1,992.217 ± 525.676 | -12,546.3 ± 6,908.6 |
| ql_s0 | 20.995 ± 11.785 | 425.337 ± 265.342 | 130.596 ± 25.134 | 1,978.450 ± 528.580 | -15,246.9 ± 9,184.1 |
| ql_s1 | 20.639 ± 11.410 | 521.095 ± 341.670 | 127.633 ± 18.061 | 1,985.783 ± 524.343 | -17,459.7 ± 10,893.9 |

## By scenario

| Scenario | Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) |
|---|---|---:|---:|---:|---:|
| changing | ddqn_s0 | 16.324 ± 1.988 | 372.318 ± 61.378 | 120.448 ± 5.535 | 1,964.083 ± 44.093 |
| changing | ddqn_s1 | 17.771 ± 2.447 | 366.772 ± 47.417 | 125.284 ± 7.223 | 1,964.833 ± 44.594 |
| changing | dqn_s0 | 17.187 ± 2.765 | 372.757 ± 58.713 | 123.214 ± 7.976 | 1,964.583 ± 45.192 |
| changing | dqn_s1 | 17.489 ± 2.789 | 401.518 ± 127.969 | 124.051 ± 7.422 | 1,963.500 ± 46.337 |
| changing | fixed | 20.312 ± 1.903 | 431.181 ± 33.057 | 128.357 ± 5.999 | 1,961.500 ± 43.286 |
| changing | hybrid_s2 | 17.224 ± 2.362 | 349.762 ± 42.521 | 123.569 ± 6.771 | 1,965.167 ± 45.301 |
| changing | ql_s0 | 18.603 ± 2.154 | 380.389 ± 46.711 | 127.398 ± 6.563 | 1,963.500 ± 45.093 |
| changing | ql_s1 | 20.287 ± 1.549 | 545.991 ± 68.432 | 130.520 ± 2.926 | 1,962.250 ± 46.069 |
| high | ddqn_s0 | 27.256 ± 4.613 | 632.816 ± 118.328 | 128.545 ± 7.993 | 2,691.083 ± 57.224 |
| high | ddqn_s1 | 31.358 ± 5.525 | 676.574 ± 129.312 | 137.247 ± 10.463 | 2,683.833 ± 55.293 |
| high | dqn_s0 | 27.980 ± 6.883 | 653.847 ± 206.563 | 129.868 ± 11.351 | 2,687.583 ± 59.077 |
| high | dqn_s1 | 30.306 ± 4.845 | 667.601 ± 140.423 | 134.840 ± 8.676 | 2,688.667 ± 56.685 |
| high | fixed | 36.951 ± 8.873 | 800.464 ± 178.074 | 145.057 ± 16.371 | 2,669.000 ± 57.579 |
| high | hybrid_s2 | 31.511 ± 5.983 | 666.905 ± 121.044 | 137.553 ± 11.497 | 2,680.250 ± 59.325 |
| high | ql_s0 | 37.053 ± 9.053 | 815.223 ± 213.904 | 148.665 ± 17.532 | 2,672.750 ± 47.989 |
| high | ql_s1 | 39.296 ± 10.544 | 1,073.059 ± 390.344 | 151.730 ± 19.270 | 2,666.917 ± 61.739 |
| low | ddqn_s0 | 5.237 ± 0.361 | 85.275 ± 5.849 | 100.258 ± 0.681 | 1,179.083 ± 37.327 |
| low | ddqn_s1 | 5.296 ± 0.423 | 86.211 ± 7.125 | 100.510 ± 0.917 | 1,178.750 ± 37.125 |
| low | dqn_s0 | 5.324 ± 0.365 | 86.984 ± 6.287 | 100.511 ± 0.769 | 1,178.833 ± 36.724 |
| low | dqn_s1 | 5.247 ± 0.417 | 85.572 ± 7.002 | 100.277 ± 0.879 | 1,179.167 ± 37.172 |
| low | fixed | 6.807 ± 0.473 | 136.990 ± 10.729 | 100.537 ± 1.044 | 1,177.500 ± 35.791 |
| low | hybrid_s2 | 5.280 ± 0.359 | 85.664 ± 6.143 | 100.460 ± 0.732 | 1,177.833 ± 38.535 |
| low | ql_s0 | 5.384 ± 0.409 | 88.775 ± 6.924 | 100.840 ± 0.826 | 1,178.167 ± 37.634 |
| low | ql_s1 | 8.085 ± 0.054 | 239.433 ± 11.362 | 108.505 ± 0.760 | 1,172.500 ± 36.456 |
| medium | ddqn_s0 | 15.424 ± 0.585 | 298.397 ± 18.430 | 111.739 ± 1.260 | 2,349.667 ± 29.760 |
| medium | ddqn_s1 | 15.864 ± 0.764 | 298.158 ± 17.521 | 112.771 ± 1.554 | 2,347.750 ± 29.868 |
| medium | dqn_s0 | 15.540 ± 0.682 | 302.039 ± 19.790 | 111.902 ± 1.125 | 2,349.583 ± 30.941 |
| medium | dqn_s1 | 15.828 ± 0.738 | 299.076 ± 18.365 | 112.646 ± 1.496 | 2,348.000 ± 29.477 |
| medium | fixed | 17.611 ± 0.898 | 365.719 ± 20.258 | 113.206 ± 1.740 | 2,346.500 ± 30.293 |
| medium | hybrid_s2 | 15.922 ± 0.740 | 300.512 ± 17.489 | 112.865 ± 1.555 | 2,349.083 ± 30.190 |
| medium | ql_s0 | 16.358 ± 0.838 | 311.160 ± 19.178 | 113.624 ± 1.664 | 2,348.833 ± 29.760 |
| medium | ql_s1 | 16.471 ± 0.697 | 323.756 ± 16.027 | 113.607 ± 1.361 | 2,347.833 ± 26.674 |
| uneven | ddqn_s0 | 13.945 ± 1.276 | 305.103 ± 39.779 | 116.648 ± 2.949 | 1,794.500 ± 27.704 |
| uneven | ddqn_s1 | 16.327 ± 2.394 | 345.559 ± 56.495 | 124.581 ± 7.290 | 1,788.583 ± 26.409 |
| uneven | dqn_s0 | 13.410 ± 1.255 | 293.100 ± 38.344 | 115.330 ± 2.881 | 1,796.333 ± 29.457 |
| uneven | dqn_s1 | 16.837 ± 2.076 | 351.308 ± 50.372 | 126.942 ± 6.406 | 1,787.000 ± 26.200 |
| uneven | fixed | 30.500 ± 6.139 | 615.333 ± 121.207 | 164.529 ± 16.912 | 1,723.750 ± 3.594 |
| uneven | hybrid_s2 | 16.477 ± 1.816 | 346.829 ± 40.645 | 125.780 ± 6.221 | 1,788.750 ± 26.448 |
| uneven | ql_s0 | 27.578 ± 5.416 | 531.137 ± 94.019 | 162.453 ± 16.740 | 1,729.000 ± 5.142 |
| uneven | ql_s1 | 19.057 ± 3.091 | 423.235 ± 66.251 | 133.804 ± 9.865 | 1,779.417 ± 22.125 |

## Paired comparisons

A minus B; negative queue/waiting/travel differences favour A, positive throughput/reward differences favour A.

| Comparison | Scope | Metric | Mean diff | 95% CI | A better cells | Wilcoxon p |
|---|---|---|---:|---:|---:|---:|
| ddqn_s0 - fixed | all | queue | -6.799 | [-9.717, -4.217] | 20/20 | 0.000 |
| ddqn_s0 - fixed | all | waiting | -131.155 | [-182.393, -86.574] | 20/20 | 0.000 |
| ddqn_s0 - fixed | all | travel | -14.810 | [-23.646, -7.069] | 19/20 | 0.000 |
| ddqn_s0 - fixed | all | throughput | 20.033 | [8.199, 33.900] | 17/20 | 0.000 |
| ddqn_s0 - fixed | all | reward | 4,779.5 | [3,063.0, 6,629.3] | 20/20 | 0.000 |
| ddqn_s0 - fixed | changing | queue | -3.989 | [-4.830, -3.372] | 4/4 | 0.125 |
| ddqn_s0 - fixed | changing | waiting | -58.863 | [-90.088, -27.638] | 4/4 | 0.125 |
| ddqn_s0 - fixed | changing | travel | -7.909 | [-11.050, -6.287] | 4/4 | 0.125 |
| ddqn_s0 - fixed | changing | throughput | 2.583 | [0.167, 4.250] | 3/4 | 0.250 |
| ddqn_s0 - fixed | changing | reward | 2,370.0 | [1,472.5, 3,267.6] | 4/4 | 0.125 |
| ddqn_s0 - fixed | high | queue | -9.695 | [-13.205, -6.287] | 4/4 | 0.125 |
| ddqn_s0 - fixed | high | waiting | -167.647 | [-219.062, -116.232] | 4/4 | 0.125 |
| ddqn_s0 - fixed | high | travel | -16.511 | [-23.756, -9.916] | 4/4 | 0.125 |
| ddqn_s0 - fixed | high | throughput | 22.083 | [7.167, 43.250] | 4/4 | 0.125 |
| ddqn_s0 - fixed | high | reward | 6,350.4 | [4,298.4, 8,402.3] | 4/4 | 0.125 |
| ddqn_s0 - fixed | low | queue | -1.570 | [-1.696, -1.449] | 4/4 | 0.125 |
| ddqn_s0 - fixed | low | waiting | -51.714 | [-56.424, -47.585] | 4/4 | 0.125 |
| ddqn_s0 - fixed | low | travel | -0.280 | [-0.597, 0.104] | 3/4 | 0.375 |
| ddqn_s0 - fixed | low | throughput | 1.583 | [0.333, 2.917] | 3/4 | 0.250 |
| ddqn_s0 - fixed | low | reward | 1,618.0 | [1,489.8, 1,761.3] | 4/4 | 0.125 |
| ddqn_s0 - fixed | medium | queue | -2.187 | [-2.645, -1.831] | 4/4 | 0.125 |
| ddqn_s0 - fixed | medium | waiting | -67.322 | [-74.815, -57.747] | 4/4 | 0.125 |
| ddqn_s0 - fixed | medium | travel | -1.467 | [-2.404, -0.865] | 4/4 | 0.125 |
| ddqn_s0 - fixed | medium | throughput | 3.167 | [0.750, 5.417] | 3/4 | 0.250 |
| ddqn_s0 - fixed | medium | reward | 2,140.6 | [1,832.5, 2,424.4] | 4/4 | 0.125 |
| ddqn_s0 - fixed | uneven | queue | -16.555 | [-20.735, -12.046] | 4/4 | 0.125 |
| ddqn_s0 - fixed | uneven | waiting | -310.231 | [-393.875, -233.791] | 4/4 | 0.125 |
| ddqn_s0 - fixed | uneven | travel | -47.881 | [-59.867, -35.851] | 4/4 | 0.125 |
| ddqn_s0 - fixed | uneven | throughput | 70.750 | [47.000, 88.750] | 4/4 | 0.125 |
| ddqn_s0 - fixed | uneven | reward | 11,418.7 | [8,502.0, 14,429.3] | 4/4 | 0.125 |
| ddqn_s1 - fixed | all | queue | -5.113 | [-7.646, -2.942] | 20/20 | 0.000 |
| ddqn_s1 - fixed | all | waiting | -115.282 | [-159.524, -79.072] | 20/20 | 0.000 |
| ddqn_s1 - fixed | all | travel | -10.258 | [-17.973, -3.677] | 18/20 | 0.000 |
| ddqn_s1 - fixed | all | throughput | 17.100 | [6.216, 30.135] | 17/20 | 0.000 |
| ddqn_s1 - fixed | all | reward | 3,994.0 | [2,587.1, 5,597.5] | 20/20 | 0.000 |
| ddqn_s1 - fixed | changing | queue | -2.542 | [-3.017, -1.928] | 4/4 | 0.125 |
| ddqn_s1 - fixed | changing | waiting | -64.409 | [-80.474, -53.492] | 4/4 | 0.125 |
| ddqn_s1 - fixed | changing | travel | -3.072 | [-4.460, -1.247] | 4/4 | 0.125 |
| ddqn_s1 - fixed | changing | throughput | 3.333 | [1.000, 6.417] | 4/4 | 0.125 |
| ddqn_s1 - fixed | changing | reward | 2,155.8 | [1,732.5, 2,658.7] | 4/4 | 0.125 |
| ddqn_s1 - fixed | high | queue | -5.593 | [-8.544, -3.142] | 4/4 | 0.125 |
| ddqn_s1 - fixed | high | waiting | -123.890 | [-166.357, -87.634] | 4/4 | 0.125 |
| ddqn_s1 - fixed | high | travel | -7.810 | [-12.969, -3.359] | 4/4 | 0.125 |
| ddqn_s1 - fixed | high | throughput | 14.833 | [2.333, 33.250] | 4/4 | 0.125 |
| ddqn_s1 - fixed | high | reward | 4,315.8 | [2,857.2, 6,043.1] | 4/4 | 0.125 |
| ddqn_s1 - fixed | low | queue | -1.511 | [-1.581, -1.441] | 4/4 | 0.125 |
| ddqn_s1 - fixed | low | waiting | -50.779 | [-54.477, -47.081] | 4/4 | 0.125 |
| ddqn_s1 - fixed | low | travel | -0.027 | [-0.199, 0.231] | 3/4 | 0.875 |
| ddqn_s1 - fixed | low | throughput | 1.250 | [0.000, 2.500] | 2/4 | 0.500 |
| ddqn_s1 - fixed | low | reward | 1,581.4 | [1,475.8, 1,686.9] | 4/4 | 0.125 |
| ddqn_s1 - fixed | medium | queue | -1.748 | [-2.040, -1.460] | 4/4 | 0.125 |
| ddqn_s1 - fixed | medium | waiting | -67.560 | [-73.721, -60.946] | 4/4 | 0.125 |
| ddqn_s1 - fixed | medium | travel | -0.435 | [-1.019, 0.085] | 3/4 | 0.250 |
| ddqn_s1 - fixed | medium | throughput | 1.250 | [0.333, 2.250] | 3/4 | 0.250 |
| ddqn_s1 - fixed | medium | reward | 2,041.0 | [1,813.2, 2,258.8] | 4/4 | 0.125 |
| ddqn_s1 - fixed | uneven | queue | -14.173 | [-18.652, -9.694] | 4/4 | 0.125 |
| ddqn_s1 - fixed | uneven | waiting | -269.774 | [-354.534, -186.120] | 4/4 | 0.125 |
| ddqn_s1 - fixed | uneven | travel | -39.948 | [-53.791, -26.106] | 4/4 | 0.125 |
| ddqn_s1 - fixed | uneven | throughput | 64.833 | [41.750, 82.583] | 4/4 | 0.125 |
| ddqn_s1 - fixed | uneven | reward | 9,876.2 | [6,793.6, 12,958.8] | 4/4 | 0.125 |
| dqn_s0 - fixed | all | queue | -6.548 | [-9.516, -3.917] | 20/20 | 0.000 |
| dqn_s0 - fixed | all | waiting | -128.192 | [-181.471, -83.182] | 20/20 | 0.000 |
| dqn_s0 - fixed | all | travel | -14.172 | [-23.273, -6.232] | 17/20 | 0.000 |
| dqn_s0 - fixed | all | throughput | 19.733 | [7.583, 34.035] | 18/20 | 0.000 |
| dqn_s0 - fixed | all | reward | 4,648.2 | [2,930.6, 6,552.8] | 20/20 | 0.000 |
| dqn_s0 - fixed | changing | queue | -3.126 | [-4.209, -1.847] | 4/4 | 0.125 |
| dqn_s0 - fixed | changing | waiting | -58.424 | [-76.804, -30.188] | 4/4 | 0.125 |
| dqn_s0 - fixed | changing | travel | -5.143 | [-8.719, -1.352] | 3/4 | 0.250 |
| dqn_s0 - fixed | changing | throughput | 3.083 | [-0.667, 5.500] | 3/4 | 0.250 |
| dqn_s0 - fixed | changing | reward | 2,152.3 | [1,187.8, 2,788.5] | 4/4 | 0.125 |
| dqn_s0 - fixed | high | queue | -8.971 | [-10.828, -6.824] | 4/4 | 0.125 |
| dqn_s0 - fixed | high | waiting | -146.617 | [-183.871, -109.363] | 4/4 | 0.125 |
| dqn_s0 - fixed | high | travel | -15.189 | [-20.264, -9.943] | 4/4 | 0.125 |
| dqn_s0 - fixed | high | throughput | 18.583 | [7.833, 36.750] | 4/4 | 0.125 |
| dqn_s0 - fixed | high | reward | 5,671.8 | [4,708.0, 6,635.6] | 4/4 | 0.125 |
| dqn_s0 - fixed | low | queue | -1.484 | [-1.587, -1.412] | 4/4 | 0.125 |
| dqn_s0 - fixed | low | waiting | -50.006 | [-54.223, -46.763] | 4/4 | 0.125 |
| dqn_s0 - fixed | low | travel | -0.026 | [-0.378, 0.326] | 2/4 | 0.625 |
| dqn_s0 - fixed | low | throughput | 1.333 | [-0.750, 3.083] | 3/4 | 0.375 |
| dqn_s0 - fixed | low | reward | 1,556.2 | [1,466.2, 1,684.9] | 4/4 | 0.125 |
| dqn_s0 - fixed | medium | queue | -2.072 | [-2.555, -1.702] | 4/4 | 0.125 |
| dqn_s0 - fixed | medium | waiting | -63.680 | [-72.252, -55.108] | 4/4 | 0.125 |
| dqn_s0 - fixed | medium | travel | -1.304 | [-2.311, -0.511] | 4/4 | 0.125 |
| dqn_s0 - fixed | medium | throughput | 3.083 | [1.500, 4.667] | 4/4 | 0.125 |
| dqn_s0 - fixed | medium | reward | 2,025.6 | [1,748.8, 2,302.4] | 4/4 | 0.125 |
| dqn_s0 - fixed | uneven | queue | -17.090 | [-21.440, -12.510] | 4/4 | 0.125 |
| dqn_s0 - fixed | uneven | waiting | -322.233 | [-411.155, -243.136] | 4/4 | 0.125 |
| dqn_s0 - fixed | uneven | travel | -49.199 | [-61.171, -37.084] | 4/4 | 0.125 |
| dqn_s0 - fixed | uneven | throughput | 72.583 | [47.167, 91.750] | 4/4 | 0.125 |
| dqn_s0 - fixed | uneven | reward | 11,835.1 | [8,837.6, 15,013.2] | 4/4 | 0.125 |
| dqn_s1 - fixed | all | queue | -5.295 | [-7.671, -3.168] | 20/20 | 0.000 |
| dqn_s1 - fixed | all | waiting | -108.922 | [-154.249, -67.621] | 19/20 | 0.000 |
| dqn_s1 - fixed | all | travel | -10.586 | [-17.665, -4.389] | 18/20 | 0.000 |
| dqn_s1 - fixed | all | throughput | 17.617 | [6.783, 30.450] | 17/20 | 0.000 |
| dqn_s1 - fixed | all | reward | 3,885.0 | [2,356.2, 5,499.6] | 19/20 | 0.000 |
| dqn_s1 - fixed | changing | queue | -2.824 | [-3.593, -1.785] | 4/4 | 0.125 |
| dqn_s1 - fixed | changing | waiting | -29.663 | [-87.925, 68.768] | 3/4 | 0.875 |
| dqn_s1 - fixed | changing | travel | -4.306 | [-6.659, -1.935] | 4/4 | 0.125 |
| dqn_s1 - fixed | changing | throughput | 2.000 | [-1.000, 5.000] | 2/4 | 0.500 |
| dqn_s1 - fixed | changing | reward | 1,389.7 | [-1,248.8, 2,999.4] | 3/4 | 0.375 |
| dqn_s1 - fixed | high | queue | -6.645 | [-10.170, -3.679] | 4/4 | 0.125 |
| dqn_s1 - fixed | high | waiting | -132.862 | [-166.581, -99.144] | 4/4 | 0.125 |
| dqn_s1 - fixed | high | travel | -10.217 | [-16.969, -4.469] | 4/4 | 0.125 |
| dqn_s1 - fixed | high | throughput | 19.667 | [6.667, 40.917] | 4/4 | 0.125 |
| dqn_s1 - fixed | high | reward | 4,783.4 | [3,262.4, 6,304.4] | 4/4 | 0.125 |
| dqn_s1 - fixed | low | queue | -1.561 | [-1.721, -1.401] | 4/4 | 0.125 |
| dqn_s1 - fixed | low | waiting | -51.418 | [-56.933, -45.903] | 4/4 | 0.125 |
| dqn_s1 - fixed | low | travel | -0.261 | [-0.695, 0.222] | 3/4 | 0.375 |
| dqn_s1 - fixed | low | throughput | 1.667 | [0.667, 3.000] | 4/4 | 0.125 |
| dqn_s1 - fixed | low | reward | 1,608.6 | [1,437.8, 1,779.4] | 4/4 | 0.125 |
| dqn_s1 - fixed | medium | queue | -1.784 | [-2.221, -1.373] | 4/4 | 0.125 |
| dqn_s1 - fixed | medium | waiting | -66.643 | [-75.586, -56.117] | 4/4 | 0.125 |
| dqn_s1 - fixed | medium | travel | -0.560 | [-1.486, 0.215] | 3/4 | 0.375 |
| dqn_s1 - fixed | medium | throughput | 1.500 | [0.583, 2.333] | 3/4 | 0.250 |
| dqn_s1 - fixed | medium | reward | 2,027.5 | [1,676.3, 2,347.2] | 4/4 | 0.125 |
| dqn_s1 - fixed | uneven | queue | -13.663 | [-17.512, -9.999] | 4/4 | 0.125 |
| dqn_s1 - fixed | uneven | waiting | -264.025 | [-346.645, -198.695] | 4/4 | 0.125 |
| dqn_s1 - fixed | uneven | travel | -37.587 | [-48.047, -27.128] | 4/4 | 0.125 |
| dqn_s1 - fixed | uneven | throughput | 63.250 | [39.750, 79.833] | 4/4 | 0.125 |
| dqn_s1 - fixed | uneven | reward | 9,615.7 | [7,168.5, 12,522.4] | 4/4 | 0.125 |
| hybrid_s2 - fixed | all | queue | -5.154 | [-7.652, -3.031] | 20/20 | 0.000 |
| hybrid_s2 - fixed | all | waiting | -120.003 | [-162.302, -84.347] | 20/20 | 0.000 |
| hybrid_s2 - fixed | all | travel | -10.292 | [-17.740, -3.979] | 17/20 | 0.000 |
| hybrid_s2 - fixed | all | throughput | 16.567 | [5.733, 29.667] | 17/20 | 0.001 |
| hybrid_s2 - fixed | all | reward | 4,116.9 | [2,725.9, 5,690.3] | 20/20 | 0.000 |
| hybrid_s2 - fixed | changing | queue | -3.089 | [-3.599, -2.523] | 4/4 | 0.125 |
| hybrid_s2 - fixed | changing | waiting | -81.419 | [-90.179, -72.285] | 4/4 | 0.125 |
| hybrid_s2 - fixed | changing | travel | -4.788 | [-6.665, -2.911] | 4/4 | 0.125 |
| hybrid_s2 - fixed | changing | throughput | 3.667 | [0.667, 6.000] | 3/4 | 0.250 |
| hybrid_s2 - fixed | changing | reward | 2,695.3 | [2,312.2, 3,053.2] | 4/4 | 0.125 |
| hybrid_s2 - fixed | high | queue | -5.440 | [-7.999, -3.312] | 4/4 | 0.125 |
| hybrid_s2 - fixed | high | waiting | -133.559 | [-186.152, -87.707] | 4/4 | 0.125 |
| hybrid_s2 - fixed | high | travel | -7.504 | [-11.793, -3.445] | 4/4 | 0.125 |
| hybrid_s2 - fixed | high | throughput | 11.250 | [2.167, 26.250] | 4/4 | 0.125 |
| hybrid_s2 - fixed | high | reward | 4,510.9 | [2,924.9, 6,387.4] | 4/4 | 0.125 |
| hybrid_s2 - fixed | low | queue | -1.528 | [-1.651, -1.422] | 4/4 | 0.125 |
| hybrid_s2 - fixed | low | waiting | -51.326 | [-55.742, -47.375] | 4/4 | 0.125 |
| hybrid_s2 - fixed | low | travel | -0.077 | [-0.407, 0.253] | 2/4 | 0.875 |
| hybrid_s2 - fixed | low | throughput | 0.333 | [-2.750, 2.833] | 2/4 | 1.000 |
| hybrid_s2 - fixed | low | reward | 1,598.5 | [1,478.2, 1,734.0] | 4/4 | 0.125 |
| hybrid_s2 - fixed | medium | queue | -1.689 | [-2.080, -1.307] | 4/4 | 0.125 |
| hybrid_s2 - fixed | medium | waiting | -65.207 | [-74.241, -55.923] | 4/4 | 0.125 |
| hybrid_s2 - fixed | medium | travel | -0.342 | [-1.076, 0.323] | 3/4 | 0.625 |
| hybrid_s2 - fixed | medium | throughput | 2.583 | [1.667, 3.583] | 4/4 | 0.125 |
| hybrid_s2 - fixed | medium | reward | 1,970.4 | [1,653.1, 2,283.7] | 4/4 | 0.125 |
| hybrid_s2 - fixed | uneven | queue | -14.023 | [-18.308, -9.738] | 4/4 | 0.125 |
| hybrid_s2 - fixed | uneven | waiting | -268.505 | [-351.894, -192.070] | 4/4 | 0.125 |
| hybrid_s2 - fixed | uneven | travel | -38.749 | [-52.238, -25.260] | 4/4 | 0.125 |
| hybrid_s2 - fixed | uneven | throughput | 65.000 | [41.833, 83.333] | 4/4 | 0.125 |
| hybrid_s2 - fixed | uneven | reward | 9,809.6 | [6,973.4, 12,780.8] | 4/4 | 0.125 |
| ql_s0 - fixed | all | queue | -1.441 | [-2.124, -0.520] | 19/20 | 0.001 |
| ql_s0 - fixed | all | waiting | -44.600 | [-63.989, -17.276] | 19/20 | 0.001 |
| ql_s0 - fixed | all | travel | 0.259 | [-1.133, 2.039] | 7/20 | 0.674 |
| ql_s0 - fixed | all | throughput | 2.800 | [-0.300, 5.983] | 15/20 | 0.049 |
| ql_s0 - fixed | all | reward | 1,416.3 | [566.3, 2,017.8] | 19/20 | 0.001 |
| ql_s0 - fixed | changing | queue | -1.709 | [-2.003, -1.376] | 4/4 | 0.125 |
| ql_s0 - fixed | changing | waiting | -50.792 | [-59.305, -34.576] | 4/4 | 0.125 |
| ql_s0 - fixed | changing | travel | -0.959 | [-2.047, 0.226] | 3/4 | 0.375 |
| ql_s0 - fixed | changing | throughput | 2.000 | [-1.083, 4.167] | 3/4 | 0.375 |
| ql_s0 - fixed | changing | reward | 1,629.2 | [1,160.1, 1,904.0] | 4/4 | 0.125 |
| ql_s0 - fixed | high | queue | 0.102 | [-2.498, 3.898] | 3/4 | 0.875 |
| ql_s0 - fixed | high | waiting | 14.759 | [-48.971, 117.952] | 3/4 | 0.875 |
| ql_s0 - fixed | high | travel | 3.609 | [0.242, 10.114] | 0/4 | 0.125 |
| ql_s0 - fixed | high | throughput | 3.750 | [-9.833, 17.417] | 3/4 | 0.625 |
| ql_s0 - fixed | high | reward | -378.6 | [-3,716.1, 1,713.5] | 3/4 | 0.875 |
| ql_s0 - fixed | low | queue | -1.424 | [-1.544, -1.303] | 4/4 | 0.125 |
| ql_s0 - fixed | low | waiting | -48.215 | [-53.046, -43.383] | 4/4 | 0.125 |
| ql_s0 - fixed | low | travel | 0.302 | [0.035, 0.569] | 1/4 | 0.250 |
| ql_s0 - fixed | low | throughput | 0.667 | [-1.083, 2.333] | 2/4 | 0.750 |
| ql_s0 - fixed | low | reward | 1,498.8 | [1,354.0, 1,643.6] | 4/4 | 0.125 |
| ql_s0 - fixed | medium | queue | -1.253 | [-1.363, -1.138] | 4/4 | 0.125 |
| ql_s0 - fixed | medium | waiting | -54.559 | [-57.460, -51.658] | 4/4 | 0.125 |
| ql_s0 - fixed | medium | travel | 0.417 | [0.159, 0.670] | 0/4 | 0.125 |
| ql_s0 - fixed | medium | throughput | 2.333 | [1.667, 3.167] | 4/4 | 0.125 |
| ql_s0 - fixed | medium | reward | 1,610.2 | [1,520.4, 1,705.8] | 4/4 | 0.125 |
| ql_s0 - fixed | uneven | queue | -2.922 | [-4.218, -1.927] | 4/4 | 0.125 |
| ql_s0 - fixed | uneven | waiting | -84.196 | [-115.940, -62.946] | 4/4 | 0.125 |
| ql_s0 - fixed | uneven | travel | -2.076 | [-5.089, 2.515] | 3/4 | 0.625 |
| ql_s0 - fixed | uneven | throughput | 5.250 | [-2.167, 11.250] | 3/4 | 0.375 |
| ql_s0 - fixed | uneven | reward | 2,722.0 | [2,015.5, 3,744.9] | 4/4 | 0.125 |
| ql_s1 - fixed | all | queue | -1.797 | [-4.280, 0.350] | 11/20 | 0.622 |
| ql_s1 - fixed | all | waiting | 51.157 | [-27.744, 136.412] | 8/20 | 0.216 |
| ql_s1 - fixed | all | travel | -2.704 | [-9.973, 3.452] | 7/20 | 0.475 |
| ql_s1 - fixed | all | throughput | 10.133 | [0.417, 21.984] | 11/20 | 0.411 |
| ql_s1 - fixed | all | reward | -796.5 | [-3,072.5, 1,563.5] | 8/20 | 0.388 |
| ql_s1 - fixed | changing | queue | -0.025 | [-0.819, 1.326] | 3/4 | 0.875 |
| ql_s1 - fixed | changing | waiting | 114.810 | [64.918, 148.253] | 0/4 | 0.125 |
| ql_s1 - fixed | changing | travel | 2.163 | [-0.380, 6.284] | 2/4 | 0.625 |
| ql_s1 - fixed | changing | throughput | 0.750 | [-2.833, 3.833] | 3/4 | 0.875 |
| ql_s1 - fixed | changing | reward | -2,749.4 | [-3,751.2, -1,364.5] | 0/4 | 0.125 |
| ql_s1 - fixed | high | queue | 2.345 | [0.664, 3.975] | 0/4 | 0.125 |
| ql_s1 - fixed | high | waiting | 272.595 | [105.000, 483.423] | 0/4 | 0.125 |
| ql_s1 - fixed | high | travel | 6.674 | [3.721, 9.398] | 0/4 | 0.125 |
| ql_s1 - fixed | high | throughput | -2.083 | [-8.167, 3.417] | 2/4 | 0.875 |
| ql_s1 - fixed | high | reward | -7,105.0 | [-12,566.2, -2,669.2] | 0/4 | 0.125 |
| ql_s1 - fixed | low | queue | 1.278 | [0.851, 1.519] | 0/4 | 0.125 |
| ql_s1 - fixed | low | waiting | 102.443 | [82.215, 116.179] | 0/4 | 0.125 |
| ql_s1 - fixed | low | travel | 7.968 | [6.436, 8.920] | 0/4 | 0.125 |
| ql_s1 - fixed | low | throughput | -5.000 | [-7.750, -2.917] | 0/4 | 0.125 |
| ql_s1 - fixed | low | reward | -2,765.4 | [-3,145.0, -2,178.7] | 0/4 | 0.125 |
| ql_s1 - fixed | medium | queue | -1.140 | [-1.781, -0.676] | 4/4 | 0.125 |
| ql_s1 - fixed | medium | waiting | -41.963 | [-57.358, -30.505] | 4/4 | 0.125 |
| ql_s1 - fixed | medium | travel | 0.401 | [-0.863, 1.328] | 1/4 | 0.875 |
| ql_s1 - fixed | medium | throughput | 1.333 | [-1.833, 4.500] | 2/4 | 0.750 |
| ql_s1 - fixed | medium | reward | 1,280.8 | [894.4, 1,803.8] | 4/4 | 0.125 |
| ql_s1 - fixed | uneven | queue | -11.443 | [-15.683, -7.203] | 4/4 | 0.125 |
| ql_s1 - fixed | uneven | waiting | -192.098 | [-265.792, -118.404] | 4/4 | 0.125 |
| ql_s1 - fixed | uneven | travel | -30.725 | [-42.957, -18.494] | 4/4 | 0.125 |
| ql_s1 - fixed | uneven | throughput | 55.667 | [38.000, 73.333] | 4/4 | 0.125 |
| ql_s1 - fixed | uneven | reward | 7,356.6 | [4,570.4, 10,142.8] | 4/4 | 0.125 |
