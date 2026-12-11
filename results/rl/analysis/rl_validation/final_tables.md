## Overall controller comparison

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| double_dqn | 17.323 ± 8.911 | 354.655 ± 203.136 | 120.079 ± 14.082 | 1,992.750 ± 526.096 | -12,669.2 ± 7,010.2 |
| dqn_s0 | 15.888 ± 8.061 | 341.745 ± 206.845 | 116.165 ± 11.728 | 1,995.383 ± 526.848 | -12,015.0 ± 6,890.9 |
| dqn_s1 | 17.141 ± 8.509 | 361.015 ± 207.592 | 119.751 ± 13.443 | 1,993.267 ± 527.523 | -12,778.3 ± 7,004.1 |
| fixed | 22.436 ± 11.595 | 469.937 ± 246.926 | 130.337 ± 25.201 | 1,975.650 ± 528.057 | -16,663.2 ± 8,703.8 |
| q_learning | 20.639 ± 11.410 | 521.095 ± 341.670 | 127.633 ± 18.061 | 1,985.783 ± 524.343 | -17,459.7 ± 10,893.9 |

## By scenario

| Scenario | Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) |
|---|---|---:|---:|---:|---:|
| changing | double_dqn | 17.771 ± 2.447 | 366.772 ± 47.417 | 125.284 ± 7.223 | 1,964.833 ± 44.594 |
| changing | dqn_s0 | 17.187 ± 2.765 | 372.757 ± 58.713 | 123.214 ± 7.976 | 1,964.583 ± 45.192 |
| changing | dqn_s1 | 17.489 ± 2.789 | 401.518 ± 127.969 | 124.051 ± 7.422 | 1,963.500 ± 46.337 |
| changing | fixed | 20.312 ± 1.903 | 431.181 ± 33.057 | 128.357 ± 5.999 | 1,961.500 ± 43.286 |
| changing | q_learning | 20.287 ± 1.549 | 545.991 ± 68.432 | 130.520 ± 2.926 | 1,962.250 ± 46.069 |
| high | double_dqn | 31.358 ± 5.525 | 676.574 ± 129.312 | 137.247 ± 10.463 | 2,683.833 ± 55.293 |
| high | dqn_s0 | 27.980 ± 6.883 | 653.847 ± 206.563 | 129.868 ± 11.351 | 2,687.583 ± 59.077 |
| high | dqn_s1 | 30.306 ± 4.845 | 667.601 ± 140.423 | 134.840 ± 8.676 | 2,688.667 ± 56.685 |
| high | fixed | 36.951 ± 8.873 | 800.464 ± 178.074 | 145.057 ± 16.371 | 2,669.000 ± 57.579 |
| high | q_learning | 39.296 ± 10.544 | 1,073.059 ± 390.344 | 151.730 ± 19.270 | 2,666.917 ± 61.739 |
| low | double_dqn | 5.296 ± 0.423 | 86.211 ± 7.125 | 100.510 ± 0.917 | 1,178.750 ± 37.125 |
| low | dqn_s0 | 5.324 ± 0.365 | 86.984 ± 6.287 | 100.511 ± 0.769 | 1,178.833 ± 36.724 |
| low | dqn_s1 | 5.247 ± 0.417 | 85.572 ± 7.002 | 100.277 ± 0.879 | 1,179.167 ± 37.172 |
| low | fixed | 6.807 ± 0.473 | 136.990 ± 10.729 | 100.537 ± 1.044 | 1,177.500 ± 35.791 |
| low | q_learning | 8.085 ± 0.054 | 239.433 ± 11.362 | 108.505 ± 0.760 | 1,172.500 ± 36.456 |
| medium | double_dqn | 15.864 ± 0.764 | 298.158 ± 17.521 | 112.771 ± 1.554 | 2,347.750 ± 29.868 |
| medium | dqn_s0 | 15.540 ± 0.682 | 302.039 ± 19.790 | 111.902 ± 1.125 | 2,349.583 ± 30.941 |
| medium | dqn_s1 | 15.828 ± 0.738 | 299.076 ± 18.365 | 112.646 ± 1.496 | 2,348.000 ± 29.477 |
| medium | fixed | 17.611 ± 0.898 | 365.719 ± 20.258 | 113.206 ± 1.740 | 2,346.500 ± 30.293 |
| medium | q_learning | 16.471 ± 0.697 | 323.756 ± 16.027 | 113.607 ± 1.361 | 2,347.833 ± 26.674 |
| uneven | double_dqn | 16.327 ± 2.394 | 345.559 ± 56.495 | 124.581 ± 7.290 | 1,788.583 ± 26.409 |
| uneven | dqn_s0 | 13.410 ± 1.255 | 293.100 ± 38.344 | 115.330 ± 2.881 | 1,796.333 ± 29.457 |
| uneven | dqn_s1 | 16.837 ± 2.076 | 351.308 ± 50.372 | 126.942 ± 6.406 | 1,787.000 ± 26.200 |
| uneven | fixed | 30.500 ± 6.139 | 615.333 ± 121.207 | 164.529 ± 16.912 | 1,723.750 ± 3.594 |
| uneven | q_learning | 19.057 ± 3.091 | 423.235 ± 66.251 | 133.804 ± 9.865 | 1,779.417 ± 22.125 |

## Paired comparisons

A minus B; negative queue/waiting/travel differences favour A, positive throughput/reward differences favour A.

| Comparison | Scope | Metric | Mean diff | 95% CI | A better cells | Wilcoxon p |
|---|---|---|---:|---:|---:|---:|
| double_dqn - fixed | all | queue | -5.113 | [-7.646, -2.942] | 20/20 | 0.000 |
| double_dqn - fixed | all | waiting | -115.282 | [-159.524, -79.072] | 20/20 | 0.000 |
| double_dqn - fixed | all | travel | -10.258 | [-17.973, -3.677] | 18/20 | 0.000 |
| double_dqn - fixed | all | throughput | 17.100 | [6.216, 30.135] | 17/20 | 0.000 |
| double_dqn - fixed | all | reward | 3,994.0 | [2,587.1, 5,597.5] | 20/20 | 0.000 |
| double_dqn - fixed | changing | queue | -2.542 | [-3.017, -1.928] | 4/4 | 0.125 |
| double_dqn - fixed | changing | waiting | -64.409 | [-80.474, -53.492] | 4/4 | 0.125 |
| double_dqn - fixed | changing | travel | -3.072 | [-4.460, -1.247] | 4/4 | 0.125 |
| double_dqn - fixed | changing | throughput | 3.333 | [1.000, 6.417] | 4/4 | 0.125 |
| double_dqn - fixed | changing | reward | 2,155.8 | [1,732.5, 2,658.7] | 4/4 | 0.125 |
| double_dqn - fixed | high | queue | -5.593 | [-8.544, -3.142] | 4/4 | 0.125 |
| double_dqn - fixed | high | waiting | -123.890 | [-166.357, -87.634] | 4/4 | 0.125 |
| double_dqn - fixed | high | travel | -7.810 | [-12.969, -3.359] | 4/4 | 0.125 |
| double_dqn - fixed | high | throughput | 14.833 | [2.333, 33.250] | 4/4 | 0.125 |
| double_dqn - fixed | high | reward | 4,315.8 | [2,857.2, 6,043.1] | 4/4 | 0.125 |
| double_dqn - fixed | low | queue | -1.511 | [-1.581, -1.441] | 4/4 | 0.125 |
| double_dqn - fixed | low | waiting | -50.779 | [-54.477, -47.081] | 4/4 | 0.125 |
| double_dqn - fixed | low | travel | -0.027 | [-0.199, 0.231] | 3/4 | 0.875 |
| double_dqn - fixed | low | throughput | 1.250 | [0.000, 2.500] | 2/4 | 0.500 |
| double_dqn - fixed | low | reward | 1,581.4 | [1,475.8, 1,686.9] | 4/4 | 0.125 |
| double_dqn - fixed | medium | queue | -1.748 | [-2.040, -1.460] | 4/4 | 0.125 |
| double_dqn - fixed | medium | waiting | -67.560 | [-73.721, -60.946] | 4/4 | 0.125 |
| double_dqn - fixed | medium | travel | -0.435 | [-1.019, 0.085] | 3/4 | 0.250 |
| double_dqn - fixed | medium | throughput | 1.250 | [0.333, 2.250] | 3/4 | 0.250 |
| double_dqn - fixed | medium | reward | 2,041.0 | [1,813.2, 2,258.8] | 4/4 | 0.125 |
| double_dqn - fixed | uneven | queue | -14.173 | [-18.652, -9.694] | 4/4 | 0.125 |
| double_dqn - fixed | uneven | waiting | -269.774 | [-354.534, -186.120] | 4/4 | 0.125 |
| double_dqn - fixed | uneven | travel | -39.948 | [-53.791, -26.106] | 4/4 | 0.125 |
| double_dqn - fixed | uneven | throughput | 64.833 | [41.750, 82.583] | 4/4 | 0.125 |
| double_dqn - fixed | uneven | reward | 9,876.2 | [6,793.6, 12,958.8] | 4/4 | 0.125 |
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
| q_learning - fixed | all | queue | -1.797 | [-4.280, 0.350] | 11/20 | 0.622 |
| q_learning - fixed | all | waiting | 51.157 | [-27.744, 136.412] | 8/20 | 0.216 |
| q_learning - fixed | all | travel | -2.704 | [-9.973, 3.452] | 7/20 | 0.475 |
| q_learning - fixed | all | throughput | 10.133 | [0.417, 21.984] | 11/20 | 0.411 |
| q_learning - fixed | all | reward | -796.5 | [-3,072.5, 1,563.5] | 8/20 | 0.388 |
| q_learning - fixed | changing | queue | -0.025 | [-0.819, 1.326] | 3/4 | 0.875 |
| q_learning - fixed | changing | waiting | 114.810 | [64.918, 148.253] | 0/4 | 0.125 |
| q_learning - fixed | changing | travel | 2.163 | [-0.380, 6.284] | 2/4 | 0.625 |
| q_learning - fixed | changing | throughput | 0.750 | [-2.833, 3.833] | 3/4 | 0.875 |
| q_learning - fixed | changing | reward | -2,749.4 | [-3,751.2, -1,364.5] | 0/4 | 0.125 |
| q_learning - fixed | high | queue | 2.345 | [0.664, 3.975] | 0/4 | 0.125 |
| q_learning - fixed | high | waiting | 272.595 | [105.000, 483.423] | 0/4 | 0.125 |
| q_learning - fixed | high | travel | 6.674 | [3.721, 9.398] | 0/4 | 0.125 |
| q_learning - fixed | high | throughput | -2.083 | [-8.167, 3.417] | 2/4 | 0.875 |
| q_learning - fixed | high | reward | -7,105.0 | [-12,566.2, -2,669.2] | 0/4 | 0.125 |
| q_learning - fixed | low | queue | 1.278 | [0.851, 1.519] | 0/4 | 0.125 |
| q_learning - fixed | low | waiting | 102.443 | [82.215, 116.179] | 0/4 | 0.125 |
| q_learning - fixed | low | travel | 7.968 | [6.436, 8.920] | 0/4 | 0.125 |
| q_learning - fixed | low | throughput | -5.000 | [-7.750, -2.917] | 0/4 | 0.125 |
| q_learning - fixed | low | reward | -2,765.4 | [-3,145.0, -2,178.7] | 0/4 | 0.125 |
| q_learning - fixed | medium | queue | -1.140 | [-1.781, -0.676] | 4/4 | 0.125 |
| q_learning - fixed | medium | waiting | -41.963 | [-57.358, -30.505] | 4/4 | 0.125 |
| q_learning - fixed | medium | travel | 0.401 | [-0.863, 1.328] | 1/4 | 0.875 |
| q_learning - fixed | medium | throughput | 1.333 | [-1.833, 4.500] | 2/4 | 0.750 |
| q_learning - fixed | medium | reward | 1,280.8 | [894.4, 1,803.8] | 4/4 | 0.125 |
| q_learning - fixed | uneven | queue | -11.443 | [-15.683, -7.203] | 4/4 | 0.125 |
| q_learning - fixed | uneven | waiting | -192.098 | [-265.792, -118.404] | 4/4 | 0.125 |
| q_learning - fixed | uneven | travel | -30.725 | [-42.957, -18.494] | 4/4 | 0.125 |
| q_learning - fixed | uneven | throughput | 55.667 | [38.000, 73.333] | 4/4 | 0.125 |
| q_learning - fixed | uneven | reward | 7,356.6 | [4,570.4, 10,142.8] | 4/4 | 0.125 |
