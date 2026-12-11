## Overall controller comparison

| Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) | Reward |
|---|---:|---:|---:|---:|---:|
| actuated | 17.402 ± 8.621 | 365.688 ± 216.067 | 120.212 ± 13.908 | 1,995.550 ± 538.989 | -12,953.1 ± 7,245.7 |
| fixed | 22.101 ± 10.592 | 459.197 ± 223.836 | 129.633 ± 23.346 | 1,975.900 ± 535.080 | -16,325.0 ± 7,905.1 |
| hybrid | 15.218 ± 6.804 | 320.238 ± 165.982 | 114.626 ± 9.628 | 1,997.550 ± 539.680 | -11,338.0 ± 5,606.0 |
| rl_only | 15.731 ± 7.389 | 329.565 ± 174.585 | 115.786 ± 11.159 | 1,998.350 ± 538.437 | -11,685.0 ± 5,954.1 |

## By scenario

| Scenario | Controller | Queue | Waiting (s) | Travel time (s) | Throughput (veh/h) |
|---|---|---:|---:|---:|---:|
| changing | actuated | 15.613 ± 2.454 | 333.956 ± 71.626 | 120.539 ± 7.055 | 1,931.000 ± 29.989 |
| changing | fixed | 21.231 ± 4.419 | 446.383 ± 91.873 | 132.361 ± 13.695 | 1,931.000 ± 31.401 |
| changing | hybrid | 16.002 ± 3.222 | 355.925 ± 102.648 | 120.446 ± 8.467 | 1,932.000 ± 29.017 |
| changing | rl_only | 17.003 ± 4.681 | 356.836 ± 107.345 | 123.522 ± 12.662 | 1,930.500 ± 33.848 |
| high | actuated | 29.649 ± 1.824 | 695.952 ± 48.369 | 132.878 ± 4.345 | 2,726.500 ± 28.349 |
| high | fixed | 35.101 ± 2.242 | 757.824 ± 48.176 | 140.827 ± 5.872 | 2,697.500 ± 19.365 |
| high | hybrid | 25.384 ± 0.480 | 564.516 ± 18.085 | 124.658 ± 1.561 | 2,729.250 ± 23.200 |
| high | rl_only | 26.795 ± 0.731 | 592.967 ± 17.753 | 127.152 ± 2.593 | 2,725.500 ± 23.587 |
| low | actuated | 3.840 ± 0.263 | 43.841 ± 2.827 | 96.950 ± 0.513 | 1,155.000 ± 32.280 |
| low | fixed | 6.461 ± 0.110 | 128.266 ± 2.486 | 99.766 ± 0.513 | 1,153.750 ± 33.350 |
| low | hybrid | 5.027 ± 0.169 | 80.544 ± 3.525 | 99.695 ± 0.698 | 1,154.000 ± 32.187 |
| low | rl_only | 5.060 ± 0.142 | 80.708 ± 3.480 | 99.797 ± 0.819 | 1,154.750 ± 30.729 |
| medium | actuated | 18.853 ± 0.751 | 377.584 ± 21.077 | 118.983 ± 1.030 | 2,322.000 ± 28.202 |
| medium | fixed | 18.010 ± 1.429 | 378.015 ± 37.505 | 114.251 ± 3.035 | 2,319.750 ± 29.904 |
| medium | hybrid | 15.349 ± 0.760 | 290.594 ± 23.709 | 111.936 ± 1.523 | 2,321.750 ± 29.534 |
| medium | rl_only | 15.620 ± 0.858 | 298.729 ± 20.884 | 112.323 ± 1.566 | 2,324.750 ± 30.934 |
| uneven | actuated | 19.057 ± 2.176 | 377.108 ± 49.971 | 131.711 ± 6.412 | 1,843.250 ± 57.979 |
| uneven | fixed | 29.701 ± 5.667 | 585.497 ± 99.702 | 160.960 ± 15.164 | 1,777.500 ± 40.021 |
| uneven | hybrid | 14.326 ± 1.952 | 309.611 ± 62.111 | 116.396 ± 4.434 | 1,850.750 ± 64.054 |
| uneven | rl_only | 14.177 ± 1.471 | 318.585 ± 57.028 | 116.137 ± 3.053 | 1,856.250 ± 59.427 |

## Paired comparisons

A minus B; negative queue/waiting/travel differences favour A, positive throughput/reward differences favour A.

| Comparison | Scope | Metric | Mean diff | 95% CI | A better cells | Wilcoxon p |
|---|---|---|---:|---:|---:|---:|
| actuated - fixed | all | queue | -4.699 | [-6.575, -2.867] | 18/20 | 0.000 |
| actuated - fixed | all | waiting | -93.509 | [-127.957, -59.915] | 18/20 | 0.000 |
| actuated - fixed | all | travel | -9.421 | [-15.047, -4.237] | 16/20 | 0.002 |
| actuated - fixed | all | throughput | 19.650 | [8.600, 33.150] | 14/20 | 0.001 |
| actuated - fixed | all | reward | 3,371.9 | [2,159.2, 4,643.8] | 18/20 | 0.000 |
| actuated - fixed | changing | queue | -5.619 | [-7.310, -3.927] | 4/4 | 0.125 |
| actuated - fixed | changing | waiting | -112.427 | [-135.050, -94.613] | 4/4 | 0.125 |
| actuated - fixed | changing | travel | -11.822 | [-17.606, -6.039] | 4/4 | 0.125 |
| actuated - fixed | changing | throughput | 0.000 | [-2.000, 2.500] | 1/4 | 1.000 |
| actuated - fixed | changing | reward | 4,046.8 | [3,249.8, 4,873.5] | 4/4 | 0.125 |
| actuated - fixed | high | queue | -5.452 | [-6.615, -4.290] | 4/4 | 0.125 |
| actuated - fixed | high | waiting | -61.872 | [-93.381, -30.363] | 4/4 | 0.125 |
| actuated - fixed | high | travel | -7.949 | [-10.411, -5.487] | 4/4 | 0.125 |
| actuated - fixed | high | throughput | 29.000 | [20.750, 37.750] | 4/4 | 0.125 |
| actuated - fixed | high | reward | 2,793.4 | [1,758.2, 3,828.6] | 4/4 | 0.125 |
| actuated - fixed | low | queue | -2.622 | [-2.815, -2.429] | 4/4 | 0.125 |
| actuated - fixed | low | waiting | -84.425 | [-87.171, -82.219] | 4/4 | 0.125 |
| actuated - fixed | low | travel | -2.817 | [-3.520, -2.114] | 4/4 | 0.125 |
| actuated - fixed | low | throughput | 1.250 | [-0.500, 3.000] | 2/4 | 0.500 |
| actuated - fixed | low | reward | 2,655.4 | [2,558.8, 2,764.1] | 4/4 | 0.125 |
| actuated - fixed | medium | queue | 0.843 | [-0.854, 2.540] | 2/4 | 0.625 |
| actuated - fixed | medium | waiting | -0.430 | [-44.323, 43.462] | 2/4 | 1.000 |
| actuated - fixed | medium | travel | 4.732 | [1.755, 7.709] | 0/4 | 0.125 |
| actuated - fixed | medium | throughput | 2.250 | [0.500, 4.000] | 3/4 | 0.250 |
| actuated - fixed | medium | reward | -191.9 | [-1,652.6, 1,268.8] | 2/4 | 0.875 |
| actuated - fixed | uneven | queue | -10.644 | [-14.216, -7.995] | 4/4 | 0.125 |
| actuated - fixed | uneven | waiting | -208.389 | [-253.623, -163.154] | 4/4 | 0.125 |
| actuated - fixed | uneven | travel | -29.249 | [-38.410, -23.565] | 4/4 | 0.125 |
| actuated - fixed | uneven | throughput | 65.750 | [43.000, 94.250] | 4/4 | 0.125 |
| actuated - fixed | uneven | reward | 7,555.8 | [5,887.2, 9,487.5] | 4/4 | 0.125 |
| actuated - hybrid | all | queue | 2.185 | [1.032, 3.327] | 7/20 | 0.006 |
| actuated - hybrid | all | waiting | 45.450 | [15.485, 76.460] | 7/20 | 0.017 |
| actuated - hybrid | all | travel | 5.586 | [2.606, 8.564] | 5/20 | 0.004 |
| actuated - hybrid | all | throughput | -2.000 | [-4.100, 0.000] | 8/20 | 0.163 |
| actuated - hybrid | all | reward | -1,615.1 | [-2,629.4, -592.5] | 7/20 | 0.007 |
| actuated - hybrid | changing | queue | -0.390 | [-1.218, 0.280] | 3/4 | 0.625 |
| actuated - hybrid | changing | waiting | -21.969 | [-48.215, 4.277] | 3/4 | 0.375 |
| actuated - hybrid | changing | travel | 0.092 | [-2.077, 1.375] | 1/4 | 0.875 |
| actuated - hybrid | changing | throughput | -1.000 | [-2.000, 0.250] | 1/4 | 0.375 |
| actuated - hybrid | changing | reward | 620.8 | [-156.6, 1,398.1] | 3/4 | 0.375 |
| actuated - hybrid | high | queue | 4.265 | [3.021, 6.027] | 0/4 | 0.125 |
| actuated - hybrid | high | waiting | 131.436 | [95.152, 175.925] | 0/4 | 0.125 |
| actuated - hybrid | high | travel | 8.220 | [5.220, 12.088] | 0/4 | 0.125 |
| actuated - hybrid | high | throughput | -2.750 | [-7.000, 2.000] | 1/4 | 0.375 |
| actuated - hybrid | high | reward | -4,178.0 | [-5,668.7, -3,012.6] | 0/4 | 0.125 |
| actuated - hybrid | low | queue | -1.188 | [-1.346, -1.021] | 4/4 | 0.125 |
| actuated - hybrid | low | waiting | -36.703 | [-38.757, -33.252] | 4/4 | 0.125 |
| actuated - hybrid | low | travel | -2.745 | [-3.357, -2.134] | 4/4 | 0.125 |
| actuated - hybrid | low | throughput | 1.000 | [0.250, 1.750] | 3/4 | 0.250 |
| actuated - hybrid | low | reward | 1,165.9 | [1,044.6, 1,246.0] | 4/4 | 0.125 |
| actuated - hybrid | medium | queue | 3.504 | [2.550, 4.560] | 0/4 | 0.125 |
| actuated - hybrid | medium | waiting | 86.991 | [53.231, 119.822] | 0/4 | 0.125 |
| actuated - hybrid | medium | travel | 7.047 | [5.427, 8.666] | 0/4 | 0.125 |
| actuated - hybrid | medium | throughput | 0.250 | [-2.500, 3.000] | 2/4 | 1.000 |
| actuated - hybrid | medium | reward | -2,928.8 | [-3,970.2, -1,917.0] | 0/4 | 0.125 |
| actuated - hybrid | uneven | queue | 4.731 | [4.305, 5.234] | 0/4 | 0.125 |
| actuated - hybrid | uneven | waiting | 67.497 | [44.680, 94.802] | 0/4 | 0.125 |
| actuated - hybrid | uneven | travel | 15.316 | [13.390, 16.772] | 0/4 | 0.125 |
| actuated - hybrid | uneven | throughput | -7.500 | [-11.500, -1.000] | 1/4 | 0.250 |
| actuated - hybrid | uneven | reward | -2,755.4 | [-3,544.0, -2,140.6] | 0/4 | 0.125 |
| actuated - rl_only | all | queue | 1.671 | [0.385, 2.940] | 7/20 | 0.027 |
| actuated - rl_only | all | waiting | 36.123 | [8.426, 64.362] | 7/20 | 0.015 |
| actuated - rl_only | all | travel | 4.426 | [0.899, 7.892] | 7/20 | 0.027 |
| actuated - rl_only | all | throughput | -2.800 | [-5.651, -0.200] | 6/20 | 0.089 |
| actuated - rl_only | all | reward | -1,268.1 | [-2,214.3, -266.1] | 7/20 | 0.017 |
| actuated - rl_only | changing | queue | -1.391 | [-3.906, 0.703] | 3/4 | 0.625 |
| actuated - rl_only | changing | waiting | -22.880 | [-64.879, 14.998] | 3/4 | 0.375 |
| actuated - rl_only | changing | travel | -2.983 | [-9.701, 2.123] | 3/4 | 0.625 |
| actuated - rl_only | changing | throughput | 0.500 | [-3.000, 5.000] | 1/4 | 1.000 |
| actuated - rl_only | changing | reward | 882.9 | [-526.7, 2,502.9] | 3/4 | 0.375 |
| actuated - rl_only | high | queue | 2.854 | [1.290, 5.022] | 0/4 | 0.125 |
| actuated - rl_only | high | waiting | 102.985 | [67.590, 158.042] | 0/4 | 0.125 |
| actuated - rl_only | high | travel | 5.726 | [1.995, 10.584] | 0/4 | 0.125 |
| actuated - rl_only | high | throughput | 1.000 | [-3.000, 5.000] | 2/4 | 0.875 |
| actuated - rl_only | high | reward | -3,156.6 | [-5,051.5, -1,883.7] | 0/4 | 0.125 |
| actuated - rl_only | low | queue | -1.221 | [-1.412, -1.029] | 4/4 | 0.125 |
| actuated - rl_only | low | waiting | -36.868 | [-39.251, -33.252] | 4/4 | 0.125 |
| actuated - rl_only | low | travel | -2.847 | [-3.563, -2.134] | 4/4 | 0.125 |
| actuated - rl_only | low | throughput | 0.250 | [-1.250, 1.500] | 2/4 | 1.000 |
| actuated - rl_only | low | reward | 1,177.8 | [1,044.6, 1,272.5] | 4/4 | 0.125 |
| actuated - rl_only | medium | queue | 3.233 | [2.129, 4.337] | 0/4 | 0.125 |
| actuated - rl_only | medium | waiting | 78.855 | [51.694, 106.017] | 0/4 | 0.125 |
| actuated - rl_only | medium | travel | 6.659 | [4.715, 8.604] | 0/4 | 0.125 |
| actuated - rl_only | medium | throughput | -2.750 | [-5.250, 0.000] | 1/4 | 0.250 |
| actuated - rl_only | medium | reward | -2,668.5 | [-3,585.4, -1,751.7] | 0/4 | 0.125 |
| actuated - rl_only | uneven | queue | 4.880 | [4.189, 5.508] | 0/4 | 0.125 |
| actuated - rl_only | uneven | waiting | 58.523 | [42.567, 78.715] | 0/4 | 0.125 |
| actuated - rl_only | uneven | travel | 15.575 | [12.275, 18.159] | 0/4 | 0.125 |
| actuated - rl_only | uneven | throughput | -13.000 | [-17.500, -10.000] | 0/4 | 0.125 |
| actuated - rl_only | uneven | reward | -2,575.8 | [-3,205.5, -2,220.4] | 0/4 | 0.125 |
| hybrid - fixed | all | queue | -6.883 | [-9.318, -4.611] | 20/20 | 0.000 |
| hybrid - fixed | all | waiting | -138.959 | [-178.481, -101.782] | 20/20 | 0.000 |
| hybrid - fixed | all | travel | -15.007 | [-22.769, -8.106] | 18/20 | 0.000 |
| hybrid - fixed | all | throughput | 21.650 | [9.300, 36.800] | 15/20 | 0.002 |
| hybrid - fixed | all | reward | 4,987.0 | [3,540.7, 6,516.0] | 20/20 | 0.000 |
| hybrid - fixed | changing | queue | -5.229 | [-6.306, -4.152] | 4/4 | 0.125 |
| hybrid - fixed | changing | waiting | -90.458 | [-107.312, -76.094] | 4/4 | 0.125 |
| hybrid - fixed | changing | travel | -11.915 | [-16.484, -7.345] | 4/4 | 0.125 |
| hybrid - fixed | changing | throughput | 1.000 | [-2.000, 4.250] | 2/4 | 0.875 |
| hybrid - fixed | changing | reward | 3,426.0 | [3,124.5, 3,727.5] | 4/4 | 0.125 |
| hybrid - fixed | high | queue | -9.717 | [-11.018, -7.772] | 4/4 | 0.125 |
| hybrid - fixed | high | waiting | -193.308 | [-219.021, -156.884] | 4/4 | 0.125 |
| hybrid - fixed | high | travel | -16.169 | [-19.584, -11.161] | 4/4 | 0.125 |
| hybrid - fixed | high | throughput | 31.750 | [27.500, 36.000] | 4/4 | 0.125 |
| hybrid - fixed | high | reward | 6,971.4 | [5,631.6, 7,898.5] | 4/4 | 0.125 |
| hybrid - fixed | low | queue | -1.434 | [-1.546, -1.298] | 4/4 | 0.125 |
| hybrid - fixed | low | waiting | -47.722 | [-51.146, -44.298] | 4/4 | 0.125 |
| hybrid - fixed | low | travel | -0.071 | [-0.384, 0.241] | 2/4 | 1.000 |
| hybrid - fixed | low | throughput | 0.250 | [-1.000, 1.500] | 2/4 | 1.000 |
| hybrid - fixed | low | reward | 1,489.6 | [1,380.6, 1,598.5] | 4/4 | 0.125 |
| hybrid - fixed | medium | queue | -2.661 | [-3.404, -1.919] | 4/4 | 0.125 |
| hybrid - fixed | medium | waiting | -87.421 | [-102.779, -72.063] | 4/4 | 0.125 |
| hybrid - fixed | medium | travel | -2.315 | [-3.672, -0.957] | 4/4 | 0.125 |
| hybrid - fixed | medium | throughput | 2.000 | [-0.750, 4.250] | 3/4 | 0.375 |
| hybrid - fixed | medium | reward | 2,736.8 | [2,190.0, 3,283.7] | 4/4 | 0.125 |
| hybrid - fixed | uneven | queue | -15.375 | [-18.994, -12.300] | 4/4 | 0.125 |
| hybrid - fixed | uneven | waiting | -275.885 | [-307.796, -241.615] | 4/4 | 0.125 |
| hybrid - fixed | uneven | travel | -44.565 | [-55.383, -36.969] | 4/4 | 0.125 |
| hybrid - fixed | uneven | throughput | 73.250 | [44.000, 104.750] | 4/4 | 0.125 |
| hybrid - fixed | uneven | reward | 10,311.2 | [8,750.8, 11,945.6] | 4/4 | 0.125 |
| rl_only - fixed | all | queue | -6.370 | [-8.908, -4.101] | 20/20 | 0.000 |
| rl_only - fixed | all | waiting | -129.632 | [-167.757, -93.825] | 20/20 | 0.000 |
| rl_only - fixed | all | travel | -13.847 | [-21.920, -6.828] | 18/20 | 0.000 |
| rl_only - fixed | all | throughput | 22.450 | [9.600, 38.150] | 17/20 | 0.001 |
| rl_only - fixed | all | reward | 4,640.0 | [3,234.1, 6,176.5] | 20/20 | 0.000 |
| rl_only - fixed | changing | queue | -4.228 | [-5.635, -2.821] | 4/4 | 0.125 |
| rl_only - fixed | changing | waiting | -89.547 | [-122.617, -56.477] | 4/4 | 0.125 |
| rl_only - fixed | changing | travel | -8.839 | [-12.943, -4.996] | 4/4 | 0.125 |
| rl_only - fixed | changing | throughput | -0.500 | [-6.250, 3.250] | 3/4 | 0.875 |
| rl_only - fixed | changing | reward | 3,163.9 | [2,032.4, 4,295.3] | 4/4 | 0.125 |
| rl_only - fixed | high | queue | -8.306 | [-10.012, -6.063] | 4/4 | 0.125 |
| rl_only - fixed | high | waiting | -164.857 | [-195.148, -125.686] | 4/4 | 0.125 |
| rl_only - fixed | high | travel | -13.675 | [-18.149, -8.241] | 4/4 | 0.125 |
| rl_only - fixed | high | throughput | 28.000 | [23.500, 32.500] | 4/4 | 0.125 |
| rl_only - fixed | high | reward | 5,950.1 | [4,415.2, 7,071.5] | 4/4 | 0.125 |
| rl_only - fixed | low | queue | -1.401 | [-1.546, -1.256] | 4/4 | 0.125 |
| rl_only - fixed | low | waiting | -47.557 | [-51.146, -43.969] | 4/4 | 0.125 |
| rl_only - fixed | low | travel | 0.030 | [-0.384, 0.445] | 2/4 | 0.625 |
| rl_only - fixed | low | throughput | 1.000 | [-1.000, 3.500] | 2/4 | 1.000 |
| rl_only - fixed | low | reward | 1,477.6 | [1,356.8, 1,598.5] | 4/4 | 0.125 |
| rl_only - fixed | medium | queue | -2.391 | [-3.341, -1.650] | 4/4 | 0.125 |
| rl_only - fixed | medium | waiting | -79.285 | [-101.936, -61.222] | 4/4 | 0.125 |
| rl_only - fixed | medium | travel | -1.928 | [-3.654, -0.477] | 4/4 | 0.125 |
| rl_only - fixed | medium | throughput | 5.000 | [3.500, 6.500] | 4/4 | 0.125 |
| rl_only - fixed | medium | reward | 2,476.6 | [1,865.3, 3,248.2] | 4/4 | 0.125 |
| rl_only - fixed | uneven | queue | -15.524 | [-19.678, -12.010] | 4/4 | 0.125 |
| rl_only - fixed | uneven | waiting | -266.911 | [-306.614, -231.671] | 4/4 | 0.125 |
| rl_only - fixed | uneven | travel | -44.824 | [-56.933, -35.614] | 4/4 | 0.125 |
| rl_only - fixed | uneven | throughput | 78.750 | [55.000, 106.250] | 4/4 | 0.125 |
| rl_only - fixed | uneven | reward | 10,131.6 | [8,442.6, 12,081.5] | 4/4 | 0.125 |
| hybrid - rl_only | all | queue | -0.513 | [-0.956, -0.114] | 12/20 | 0.040 |
| hybrid - rl_only | all | waiting | -9.327 | [-18.186, -0.261] | 13/20 | 0.057 |
| hybrid - rl_only | all | travel | -1.160 | [-2.360, -0.199] | 11/20 | 0.045 |
| hybrid - rl_only | all | throughput | -0.800 | [-2.950, 1.300] | 7/20 | 0.512 |
| hybrid - rl_only | all | reward | 347.1 | [69.9, 634.5] | 13/20 | 0.040 |
| hybrid - rl_only | changing | queue | -1.001 | [-2.636, 0.371] | 3/4 | 0.375 |
| hybrid - rl_only | changing | waiting | -0.911 | [-31.492, 29.669] | 2/4 | 1.000 |
| hybrid - rl_only | changing | travel | -3.076 | [-7.623, 0.748] | 3/4 | 0.250 |
| hybrid - rl_only | changing | throughput | 1.500 | [-3.250, 6.250] | 3/4 | 0.625 |
| hybrid - rl_only | changing | reward | 262.1 | [-729.0, 1,253.3] | 2/4 | 0.625 |
| hybrid - rl_only | high | queue | -1.410 | [-1.748, -1.005] | 4/4 | 0.125 |
| hybrid - rl_only | high | waiting | -28.451 | [-45.331, -13.808] | 4/4 | 0.125 |
| hybrid - rl_only | high | travel | -2.494 | [-3.562, -1.268] | 4/4 | 0.125 |
| hybrid - rl_only | high | throughput | 3.750 | [1.500, 6.000] | 4/4 | 0.125 |
| hybrid - rl_only | high | reward | 1,021.3 | [625.9, 1,416.8] | 4/4 | 0.125 |
| hybrid - rl_only | low | queue | -0.033 | [-0.100, 0.000] | 1/4 | 1.000 |
| hybrid - rl_only | low | waiting | -0.165 | [-0.494, 0.000] | 1/4 | 1.000 |
| hybrid - rl_only | low | travel | -0.102 | [-0.306, 0.000] | 1/4 | 1.000 |
| hybrid - rl_only | low | throughput | -0.750 | [-2.250, 0.000] | 0/4 | 1.000 |
| hybrid - rl_only | low | reward | 11.9 | [0.0, 35.8] | 1/4 | 1.000 |
| hybrid - rl_only | medium | queue | -0.271 | [-0.725, 0.179] | 2/4 | 0.625 |
| hybrid - rl_only | medium | waiting | -8.135 | [-21.300, 6.360] | 3/4 | 0.375 |
| hybrid - rl_only | medium | travel | -0.387 | [-1.107, 0.265] | 2/4 | 0.625 |
| hybrid - rl_only | medium | throughput | -3.000 | [-7.000, -0.500] | 0/4 | 0.250 |
| hybrid - rl_only | medium | reward | 260.2 | [-163.7, 684.2] | 3/4 | 0.375 |
| hybrid - rl_only | uneven | queue | 0.149 | [-0.247, 0.642] | 2/4 | 0.875 |
| hybrid - rl_only | uneven | waiting | -8.974 | [-15.796, -0.891] | 3/4 | 0.250 |
| hybrid - rl_only | uneven | travel | 0.259 | [-1.115, 1.387] | 1/4 | 0.875 |
| hybrid - rl_only | uneven | throughput | -5.500 | [-10.000, -1.000] | 0/4 | 0.250 |
| hybrid - rl_only | uneven | reward | 179.6 | [-135.9, 366.6] | 3/4 | 0.375 |
