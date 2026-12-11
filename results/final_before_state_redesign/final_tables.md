## Overall controller comparison

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| actuated | 17.123 ± 8.409 | 358.989 ± 212.470 | 119.273 ± 13.204 | 1,996.000 ± 531.294 | -12,725.2 ± 7,107.3 |
| fixed | 23.325 ± 11.763 | 487.512 ± 250.690 | 132.892 ± 27.780 | 1,975.200 ± 529.711 | -17,298.2 ± 8,836.1 |
| hybrid | 17.388 ± 8.239 | 360.124 ± 190.481 | 120.546 ± 14.219 | 1,994.000 ± 531.024 | -12,816.1 ± 6,539.0 |
| rl_only | 16.472 ± 8.552 | 345.630 ± 205.020 | 117.219 ± 12.925 | 1,995.300 ± 529.274 | -12,248.4 ± 6,963.1 |

## By scenario

| Scenario | Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) |
|---|---|---:|---:|---:|---:|
| changing | actuated | 16.276 ± 1.415 | 349.168 ± 39.921 | 121.849 ± 4.266 | 1,957.750 ± 41.676 |
| changing | fixed | 21.123 ± 1.656 | 446.123 ± 34.819 | 131.212 ± 4.330 | 1,955.000 ± 43.581 |
| changing | hybrid | 19.045 ± 3.308 | 401.988 ± 61.796 | 128.477 ± 8.892 | 1,956.000 ± 42.513 |
| changing | rl_only | 18.358 ± 1.877 | 388.773 ± 46.544 | 126.670 ± 5.716 | 1,955.000 ± 43.841 |
| high | actuated | 29.180 ± 2.880 | 687.695 ± 76.195 | 132.144 ± 5.422 | 2,701.250 ± 26.912 |
| high | fixed | 36.695 ± 5.826 | 790.283 ± 116.907 | 144.415 ± 12.742 | 2,673.000 ± 19.235 |
| high | hybrid | 29.170 ± 4.425 | 641.675 ± 82.919 | 132.689 ± 9.028 | 2,692.500 ± 38.388 |
| high | rl_only | 29.947 ± 5.010 | 674.278 ± 125.502 | 133.587 ± 8.984 | 2,690.500 ± 33.531 |
| low | actuated | 3.791 ± 0.138 | 43.826 ± 1.433 | 96.897 ± 0.337 | 1,157.500 ± 43.008 |
| low | fixed | 6.565 ± 0.342 | 128.865 ± 8.733 | 100.138 ± 1.260 | 1,156.750 ± 45.522 |
| low | hybrid | 5.056 ± 0.458 | 82.970 ± 12.626 | 99.909 ± 1.373 | 1,155.000 ± 41.207 |
| low | rl_only | 5.094 ± 0.438 | 83.640 ± 13.385 | 99.989 ± 1.208 | 1,156.000 ± 42.340 |
| medium | actuated | 17.835 ± 0.533 | 346.802 ± 13.262 | 116.334 ± 1.184 | 2,326.750 ± 10.210 |
| medium | fixed | 17.764 ± 1.134 | 369.860 ± 27.141 | 112.959 ± 2.099 | 2,330.000 ± 5.888 |
| medium | hybrid | 15.728 ± 0.920 | 294.376 ± 21.274 | 111.928 ± 1.739 | 2,333.500 ± 12.662 |
| medium | rl_only | 15.286 ± 0.683 | 287.899 ± 19.146 | 111.037 ± 1.237 | 2,332.250 ± 8.884 |
| uneven | actuated | 18.531 ± 1.454 | 367.452 ± 37.552 | 129.139 ± 4.061 | 1,836.750 ± 32.816 |
| uneven | fixed | 34.477 ± 3.431 | 702.428 ± 79.195 | 175.736 ± 10.590 | 1,761.250 ± 30.292 |
| uneven | hybrid | 17.941 ± 1.647 | 379.613 ± 42.028 | 129.729 ± 7.430 | 1,833.000 ± 38.842 |
| uneven | rl_only | 13.674 ± 1.477 | 293.562 ± 40.940 | 114.812 ± 3.283 | 1,842.750 ± 32.180 |

## Paired comparisons

A minus B; negative queue/waiting/travel differences favour A, positive throughput/reward differences favour A.

| Comparison | Scope | Metric | Mean diff | 95% CI | A better cells | Wilcoxon p |
|---|---|---|---:|---:|---:|---:|
| actuated - fixed | all | queue | -6.202 | [-8.822, -3.746] | 17/20 | 0.000 |
| actuated - fixed | all | waiting | -128.523 | [-180.753, -81.205] | 20/20 | 0.000 |
| actuated - fixed | all | travel | -13.619 | [-21.757, -6.106] | 16/20 | 0.001 |
| actuated - fixed | all | throughput | 20.800 | [7.950, 35.750] | 15/20 | 0.008 |
| actuated - fixed | all | reward | 4,573.0 | [2,833.0, 6,460.4] | 19/20 | 0.000 |
| actuated - fixed | changing | queue | -4.847 | [-5.052, -4.642] | 4/4 | 0.125 |
| actuated - fixed | changing | waiting | -96.955 | [-103.667, -91.734] | 4/4 | 0.125 |
| actuated - fixed | changing | travel | -9.363 | [-10.508, -8.561] | 4/4 | 0.125 |
| actuated - fixed | changing | throughput | 2.750 | [1.250, 5.000] | 4/4 | 0.125 |
| actuated - fixed | changing | reward | 3,490.2 | [3,402.2, 3,601.7] | 4/4 | 0.125 |
| actuated - fixed | high | queue | -7.515 | [-11.180, -4.081] | 4/4 | 0.125 |
| actuated - fixed | high | waiting | -102.589 | [-173.775, -31.402] | 4/4 | 0.125 |
| actuated - fixed | high | travel | -12.272 | [-21.974, -3.894] | 4/4 | 0.125 |
| actuated - fixed | high | throughput | 28.250 | [14.250, 41.000] | 4/4 | 0.125 |
| actuated - fixed | high | reward | 4,265.6 | [1,733.1, 6,831.1] | 4/4 | 0.125 |
| actuated - fixed | low | queue | -2.774 | [-2.969, -2.482] | 4/4 | 0.125 |
| actuated - fixed | low | waiting | -85.039 | [-91.081, -77.650] | 4/4 | 0.125 |
| actuated - fixed | low | travel | -3.241 | [-3.890, -2.152] | 4/4 | 0.125 |
| actuated - fixed | low | throughput | 0.750 | [-2.000, 3.500] | 2/4 | 0.750 |
| actuated - fixed | low | reward | 2,706.7 | [2,459.6, 2,898.4] | 4/4 | 0.125 |
| actuated - fixed | medium | queue | 0.072 | [-0.920, 0.867] | 1/4 | 0.875 |
| actuated - fixed | medium | waiting | -23.058 | [-38.878, -11.595] | 4/4 | 0.125 |
| actuated - fixed | medium | travel | 3.375 | [1.605, 4.884] | 0/4 | 0.125 |
| actuated - fixed | medium | throughput | -3.250 | [-7.000, 0.500] | 1/4 | 0.500 |
| actuated - fixed | medium | reward | 536.2 | [70.3, 1,153.8] | 3/4 | 0.250 |
| actuated - fixed | uneven | queue | -15.946 | [-17.721, -14.171] | 4/4 | 0.125 |
| actuated - fixed | uneven | waiting | -334.976 | [-374.565, -295.387] | 4/4 | 0.125 |
| actuated - fixed | uneven | travel | -46.597 | [-52.281, -40.913] | 4/4 | 0.125 |
| actuated - fixed | uneven | throughput | 75.500 | [59.000, 94.000] | 4/4 | 0.125 |
| actuated - fixed | uneven | reward | 11,866.4 | [10,490.3, 13,242.5] | 4/4 | 0.125 |
| actuated - hybrid | all | queue | -0.265 | [-1.209, 0.620] | 11/20 | 0.701 |
| actuated - hybrid | all | waiting | -1.136 | [-22.620, 19.615] | 10/20 | 1.000 |
| actuated - hybrid | all | travel | -1.274 | [-3.480, 0.821] | 11/20 | 0.388 |
| actuated - hybrid | all | throughput | 2.000 | [-2.550, 8.100] | 9/20 | 0.660 |
| actuated - hybrid | all | reward | 90.9 | [-585.8, 795.4] | 10/20 | 0.784 |
| actuated - hybrid | changing | queue | -2.769 | [-4.584, -1.293] | 4/4 | 0.125 |
| actuated - hybrid | changing | waiting | -52.820 | [-83.499, -32.433] | 4/4 | 0.125 |
| actuated - hybrid | changing | travel | -6.628 | [-10.641, -2.612] | 4/4 | 0.125 |
| actuated - hybrid | changing | throughput | 1.750 | [0.500, 2.750] | 3/4 | 0.250 |
| actuated - hybrid | changing | reward | 1,932.2 | [1,243.5, 3,094.0] | 4/4 | 0.125 |
| actuated - hybrid | high | queue | 0.010 | [-1.779, 1.027] | 1/4 | 0.875 |
| actuated - hybrid | high | waiting | 46.020 | [35.398, 56.642] | 0/4 | 0.125 |
| actuated - hybrid | high | travel | -0.545 | [-4.374, 1.837] | 1/4 | 0.875 |
| actuated - hybrid | high | throughput | 8.750 | [-9.000, 36.250] | 1/4 | 1.000 |
| actuated - hybrid | high | reward | -1,107.0 | [-1,563.0, -720.4] | 0/4 | 0.125 |
| actuated - hybrid | low | queue | -1.266 | [-1.667, -0.914] | 4/4 | 0.125 |
| actuated - hybrid | low | waiting | -39.144 | [-48.449, -30.137] | 4/4 | 0.125 |
| actuated - hybrid | low | travel | -3.011 | [-4.041, -1.964] | 4/4 | 0.125 |
| actuated - hybrid | low | throughput | 2.500 | [0.000, 5.000] | 2/4 | 0.500 |
| actuated - hybrid | low | reward | 1,243.2 | [966.8, 1,562.8] | 4/4 | 0.125 |
| actuated - hybrid | medium | queue | 2.107 | [1.235, 2.979] | 0/4 | 0.125 |
| actuated - hybrid | medium | waiting | 52.426 | [39.498, 66.606] | 0/4 | 0.125 |
| actuated - hybrid | medium | travel | 4.406 | [2.815, 6.055] | 0/4 | 0.125 |
| actuated - hybrid | medium | throughput | -6.750 | [-11.750, 0.000] | 1/4 | 0.250 |
| actuated - hybrid | medium | reward | -1,764.0 | [-2,293.4, -1,244.4] | 0/4 | 0.125 |
| actuated - hybrid | uneven | queue | 0.591 | [-0.494, 1.675] | 2/4 | 0.625 |
| actuated - hybrid | uneven | waiting | -12.160 | [-44.763, 20.442] | 2/4 | 0.625 |
| actuated - hybrid | uneven | travel | -0.591 | [-4.907, 3.634] | 2/4 | 1.000 |
| actuated - hybrid | uneven | throughput | 3.750 | [-1.500, 9.000] | 2/4 | 0.625 |
| actuated - hybrid | uneven | reward | 150.1 | [-892.6, 1,192.8] | 2/4 | 0.625 |
| actuated - rl_only | all | queue | 0.651 | [-0.573, 1.922] | 11/20 | 0.294 |
| actuated - rl_only | all | waiting | 13.358 | [-10.787, 37.241] | 10/20 | 0.202 |
| actuated - rl_only | all | travel | 2.054 | [-1.031, 5.291] | 11/20 | 0.368 |
| actuated - rl_only | all | throughput | 0.700 | [-3.000, 6.000] | 5/20 | 0.409 |
| actuated - rl_only | all | reward | -476.8 | [-1,345.9, 397.3] | 11/20 | 0.216 |
| actuated - rl_only | changing | queue | -2.082 | [-2.676, -1.596] | 4/4 | 0.125 |
| actuated - rl_only | changing | waiting | -39.605 | [-56.094, -22.024] | 4/4 | 0.125 |
| actuated - rl_only | changing | travel | -4.821 | [-6.301, -3.235] | 4/4 | 0.125 |
| actuated - rl_only | changing | throughput | 2.750 | [-0.500, 6.000] | 2/4 | 0.500 |
| actuated - rl_only | changing | reward | 1,450.3 | [927.6, 2,013.5] | 4/4 | 0.125 |
| actuated - rl_only | high | queue | -0.767 | [-2.729, 1.408] | 3/4 | 0.625 |
| actuated - rl_only | high | waiting | 13.417 | [-39.629, 73.791] | 2/4 | 1.000 |
| actuated - rl_only | high | travel | -1.443 | [-4.493, 2.815] | 3/4 | 0.625 |
| actuated - rl_only | high | throughput | 10.750 | [-1.500, 32.250] | 2/4 | 0.750 |
| actuated - rl_only | high | reward | -138.0 | [-2,241.5, 1,456.1] | 3/4 | 0.875 |
| actuated - rl_only | low | queue | -1.303 | [-1.592, -0.991] | 4/4 | 0.125 |
| actuated - rl_only | low | waiting | -39.814 | [-50.983, -30.137] | 4/4 | 0.125 |
| actuated - rl_only | low | travel | -3.092 | [-3.872, -2.024] | 4/4 | 0.125 |
| actuated - rl_only | low | throughput | 1.500 | [0.000, 4.500] | 1/4 | 1.000 |
| actuated - rl_only | low | reward | 1,268.3 | [966.8, 1,571.1] | 4/4 | 0.125 |
| actuated - rl_only | medium | queue | 2.549 | [1.960, 3.137] | 0/4 | 0.125 |
| actuated - rl_only | medium | waiting | 58.903 | [51.625, 66.181] | 0/4 | 0.125 |
| actuated - rl_only | medium | travel | 5.297 | [4.033, 6.561] | 0/4 | 0.125 |
| actuated - rl_only | medium | throughput | -5.500 | [-7.750, -4.000] | 0/4 | 0.125 |
| actuated - rl_only | medium | reward | -2,025.4 | [-2,341.3, -1,709.5] | 0/4 | 0.125 |
| actuated - rl_only | uneven | queue | 4.857 | [4.753, 4.956] | 0/4 | 0.125 |
| actuated - rl_only | uneven | waiting | 73.890 | [65.949, 80.377] | 0/4 | 0.125 |
| actuated - rl_only | uneven | travel | 14.326 | [13.387, 15.184] | 0/4 | 0.125 |
| actuated - rl_only | uneven | throughput | -6.000 | [-7.500, -4.500] | 0/4 | 0.125 |
| actuated - rl_only | uneven | reward | -2,939.1 | [-3,118.6, -2,746.0] | 0/4 | 0.125 |
| hybrid - fixed | all | queue | -5.937 | [-8.803, -3.383] | 19/20 | 0.000 |
| hybrid - fixed | all | waiting | -127.388 | [-178.752, -80.596] | 19/20 | 0.000 |
| hybrid - fixed | all | travel | -12.346 | [-20.795, -4.806] | 16/20 | 0.003 |
| hybrid - fixed | all | throughput | 18.800 | [6.400, 33.250] | 12/20 | 0.022 |
| hybrid - fixed | all | reward | 4,482.1 | [2,750.2, 6,403.4] | 19/20 | 0.000 |
| hybrid - fixed | changing | queue | -2.078 | [-3.514, -0.354] | 3/4 | 0.250 |
| hybrid - fixed | changing | waiting | -44.135 | [-61.942, -13.027] | 3/4 | 0.250 |
| hybrid - fixed | changing | travel | -2.735 | [-7.086, 1.944] | 3/4 | 0.625 |
| hybrid - fixed | changing | throughput | 1.000 | [-0.500, 2.500] | 2/4 | 0.500 |
| hybrid - fixed | changing | reward | 1,558.0 | [398.8, 2,220.6] | 3/4 | 0.250 |
| hybrid - fixed | high | queue | -7.525 | [-11.978, -3.276] | 4/4 | 0.125 |
| hybrid - fixed | high | waiting | -148.608 | [-213.071, -86.465] | 4/4 | 0.125 |
| hybrid - fixed | high | travel | -11.726 | [-23.020, -1.327] | 3/4 | 0.250 |
| hybrid - fixed | high | throughput | 19.500 | [1.000, 40.250] | 3/4 | 0.250 |
| hybrid - fixed | high | reward | 5,372.6 | [2,861.4, 7,988.4] | 4/4 | 0.125 |
| hybrid - fixed | low | queue | -1.508 | [-1.690, -1.271] | 4/4 | 0.125 |
| hybrid - fixed | low | waiting | -45.895 | [-51.038, -39.011] | 4/4 | 0.125 |
| hybrid - fixed | low | travel | -0.229 | [-0.861, 0.481] | 3/4 | 0.625 |
| hybrid - fixed | low | throughput | -1.750 | [-5.500, 2.250] | 1/4 | 0.625 |
| hybrid - fixed | low | reward | 1,463.5 | [1,244.5, 1,629.4] | 4/4 | 0.125 |
| hybrid - fixed | medium | queue | -2.035 | [-2.415, -1.569] | 4/4 | 0.125 |
| hybrid - fixed | medium | waiting | -75.484 | [-85.502, -64.500] | 4/4 | 0.125 |
| hybrid - fixed | medium | travel | -1.030 | [-1.623, -0.324] | 3/4 | 0.250 |
| hybrid - fixed | medium | throughput | 3.500 | [-1.500, 10.500] | 2/4 | 0.750 |
| hybrid - fixed | medium | reward | 2,300.1 | [1,924.5, 2,631.6] | 4/4 | 0.125 |
| hybrid - fixed | uneven | queue | -16.536 | [-18.452, -14.605] | 4/4 | 0.125 |
| hybrid - fixed | uneven | waiting | -322.816 | [-372.011, -282.931] | 4/4 | 0.125 |
| hybrid - fixed | uneven | travel | -46.006 | [-51.938, -40.532] | 4/4 | 0.125 |
| hybrid - fixed | uneven | throughput | 71.750 | [53.750, 90.000] | 4/4 | 0.125 |
| hybrid - fixed | uneven | reward | 11,716.3 | [10,295.6, 13,356.8] | 4/4 | 0.125 |
| rl_only - fixed | all | queue | -6.853 | [-10.370, -3.797] | 20/20 | 0.000 |
| rl_only - fixed | all | waiting | -141.881 | [-206.278, -84.308] | 20/20 | 0.000 |
| rl_only - fixed | all | travel | -15.673 | [-26.438, -6.038] | 18/20 | 0.000 |
| rl_only - fixed | all | throughput | 20.100 | [6.750, 36.000] | 12/20 | 0.009 |
| rl_only - fixed | all | reward | 5,049.8 | [2,929.9, 7,472.8] | 20/20 | 0.000 |
| rl_only - fixed | changing | queue | -2.765 | [-3.287, -2.242] | 4/4 | 0.125 |
| rl_only - fixed | changing | waiting | -57.350 | [-72.562, -41.540] | 4/4 | 0.125 |
| rl_only - fixed | changing | travel | -4.542 | [-6.234, -2.822] | 4/4 | 0.125 |
| rl_only - fixed | changing | throughput | 0.000 | [-2.500, 2.500] | 2/4 | 1.000 |
| rl_only - fixed | changing | reward | 2,039.9 | [1,514.9, 2,464.6] | 4/4 | 0.125 |
| rl_only - fixed | high | queue | -6.748 | [-11.245, -2.786] | 4/4 | 0.125 |
| rl_only - fixed | high | waiting | -116.005 | [-174.092, -57.919] | 4/4 | 0.125 |
| rl_only - fixed | high | travel | -10.828 | [-21.537, -1.868] | 3/4 | 0.250 |
| rl_only - fixed | high | throughput | 17.500 | [3.000, 33.000] | 3/4 | 0.250 |
| rl_only - fixed | high | reward | 4,403.6 | [2,215.5, 6,591.7] | 4/4 | 0.125 |
| rl_only - fixed | low | queue | -1.471 | [-1.576, -1.361] | 4/4 | 0.125 |
| rl_only - fixed | low | waiting | -45.225 | [-50.081, -38.958] | 4/4 | 0.125 |
| rl_only - fixed | low | travel | -0.149 | [-0.512, 0.253] | 3/4 | 0.625 |
| rl_only - fixed | low | throughput | -0.750 | [-3.000, 2.250] | 1/4 | 0.875 |
| rl_only - fixed | low | reward | 1,438.4 | [1,282.3, 1,575.1] | 4/4 | 0.125 |
| rl_only - fixed | medium | queue | -2.477 | [-2.881, -2.131] | 4/4 | 0.125 |
| rl_only - fixed | medium | waiting | -81.961 | [-89.181, -75.719] | 4/4 | 0.125 |
| rl_only - fixed | medium | travel | -1.922 | [-2.715, -1.128] | 4/4 | 0.125 |
| rl_only - fixed | medium | throughput | 2.250 | [-0.500, 5.000] | 2/4 | 0.500 |
| rl_only - fixed | medium | reward | 2,561.6 | [2,328.8, 2,831.5] | 4/4 | 0.125 |
| rl_only - fixed | uneven | queue | -20.803 | [-22.594, -19.012] | 4/4 | 0.125 |
| rl_only - fixed | uneven | waiting | -408.866 | [-444.933, -372.798] | 4/4 | 0.125 |
| rl_only - fixed | uneven | travel | -60.923 | [-67.465, -54.382] | 4/4 | 0.125 |
| rl_only - fixed | uneven | throughput | 81.500 | [64.500, 98.750] | 4/4 | 0.125 |
| rl_only - fixed | uneven | reward | 14,805.5 | [13,510.1, 16,100.9] | 4/4 | 0.125 |
| hybrid - rl_only | all | queue | 0.916 | [0.012, 1.865] | 6/20 | 0.090 |
| hybrid - rl_only | all | waiting | 14.494 | [-6.369, 35.412] | 6/20 | 0.181 |
| hybrid - rl_only | all | travel | 3.327 | [0.627, 6.483] | 5/20 | 0.038 |
| hybrid - rl_only | all | throughput | -1.300 | [-4.300, 1.300] | 7/20 | 0.551 |
| hybrid - rl_only | all | reward | -567.7 | [-1,317.9, 124.1] | 6/20 | 0.119 |
| hybrid - rl_only | changing | queue | 0.686 | [-0.477, 1.850] | 2/4 | 0.625 |
| hybrid - rl_only | changing | waiting | 13.215 | [0.558, 28.465] | 1/4 | 0.250 |
| hybrid - rl_only | changing | travel | 1.807 | [-0.918, 4.533] | 1/4 | 0.375 |
| hybrid - rl_only | changing | throughput | 1.000 | [-1.500, 3.500] | 2/4 | 0.750 |
| hybrid - rl_only | changing | reward | -481.9 | [-1,116.2, 70.6] | 1/4 | 0.375 |
| hybrid - rl_only | high | queue | -0.777 | [-2.819, 0.933] | 2/4 | 0.875 |
| hybrid - rl_only | high | waiting | -32.603 | [-75.027, 18.938] | 3/4 | 0.375 |
| hybrid - rl_only | high | travel | -0.898 | [-4.387, 2.591] | 2/4 | 0.875 |
| hybrid - rl_only | high | throughput | 2.000 | [-3.750, 7.250] | 3/4 | 0.625 |
| hybrid - rl_only | high | reward | 969.0 | [-678.5, 2,443.3] | 3/4 | 0.375 |
| hybrid - rl_only | low | queue | -0.037 | [-0.231, 0.119] | 1/4 | 1.000 |
| hybrid - rl_only | low | waiting | -0.670 | [-10.834, 8.825] | 1/4 | 1.000 |
| hybrid - rl_only | low | travel | -0.080 | [-0.523, 0.283] | 1/4 | 1.000 |
| hybrid - rl_only | low | throughput | -1.000 | [-3.000, 0.000] | 0/4 | 1.000 |
| hybrid - rl_only | low | reward | 25.1 | [-240.3, 315.5] | 1/4 | 1.000 |
| hybrid - rl_only | medium | queue | 0.442 | [0.016, 0.725] | 1/4 | 0.250 |
| hybrid - rl_only | medium | waiting | 6.477 | [-3.686, 14.920] | 1/4 | 0.375 |
| hybrid - rl_only | medium | travel | 0.891 | [0.157, 1.402] | 1/4 | 0.250 |
| hybrid - rl_only | medium | throughput | 1.250 | [-4.250, 6.000] | 2/4 | 0.750 |
| hybrid - rl_only | medium | reward | -261.4 | [-539.6, 93.5] | 1/4 | 0.250 |
| hybrid - rl_only | uneven | queue | 4.267 | [3.135, 5.398] | 0/4 | 0.125 |
| hybrid - rl_only | uneven | waiting | 86.050 | [55.800, 116.300] | 0/4 | 0.125 |
| hybrid - rl_only | uneven | travel | 14.917 | [10.263, 20.224] | 0/4 | 0.125 |
| hybrid - rl_only | uneven | throughput | -9.750 | [-16.000, -4.250] | 0/4 | 0.125 |
| hybrid - rl_only | uneven | reward | -3,089.2 | [-4,086.7, -2,091.7] | 0/4 | 0.125 |
