# Verified results

All 464 timing groups passed verification. Each group has nine timed rollouts after three warmups. Rates are world-steps per second, rounded to the nearest whole step. Each step lasts 1/60 s. Unless marked otherwise, each control interval includes four physics substeps and a limit of eight solver iterations.

See the [interpretation](../REPORT.md), [protocol](../README.md), [dashboard](../dashboard.html) and [raw durations](samples.json). Entries marked — were inapplicable or unmeasured.

† For the two quadruped tasks, the MJX GPU column uses an [alternative JAX reduction](../README.md#mjx-on-the-quadruped) for repeatability on ROCm. The [stock compiler diagnostics](run-notes.md) are separate. The other five tasks use the default indexed additions.

## Matched throughput at 4,096 worlds

The last column divides anySim throughput by the fastest other backend measured in that row.

| Scene | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Cart-pole | 59,563,535 | 998,340 | 635,170 | 1,100,830 | 4,858,116 | 12.26× |
| Two-link arm | 63,767,411 | 968,038 | 2,617,035 | 1,120,850 | 4,685,602 | 13.61× |
| Sphere drop | 153,043,007 | 930,242 | 493,232 | 504,381 | 2,619,159 | 58.43× |
| Five-box stack | 3,328,282 | 126,305 | 6,463 | 52,875 | 25,677 | 26.35× |
| Quadruped | 7,799,220 | 243,895 | 31,381 | 157,813 | 262,727 | 29.69× |
| Cart balance | 67,410,345 | 992,310 | 652,984 | 1,075,026 | 4,291,337 | 15.71× |
| Feedback gait | 7,840,108 | 185,867 | 26,490 | 129,638 | 297,779 | 26.33× |

## Scaling for each scene

A host step includes a completion fence at every interval. The normal anySim path waits after a full rollout. Host steps were measured for open-loop cases only.

### Cart-pole

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | anySim host step |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 29,022 | 177,509 | 242 | 415 | 1,389 | 4,694 |
| 2 | 62,129 | 290,011 | — | — | — | 20,476 |
| 4 | 124,163 | 446,298 | — | — | — | 12,183 |
| 8 | 202,119 | 576,679 | — | — | — | 49,228 |
| 16 | 377,591 | 710,340 | — | — | — | 52,938 |
| 32 | 839,785 | 824,597 | — | — | — | 302,919 |
| 64 | 1,563,399 | 855,526 | — | — | — | 193,808 |
| 128 | 3,486,750 | 938,239 | 23,905 | 52,298 | 152,668 | 1,129,943 |
| 256 | 6,519,677 | 954,862 | — | — | — | 2,589,658 |
| 512 | 16,686,374 | 992,676 | — | — | — | 3,065,705 |
| 1,024 | 28,277,431 | 995,703 | 169,033 | 390,754 | 1,335,731 | 4,232,522 |
| 4,096 | 59,563,535 | 998,340 | 635,170 | 1,100,830 | 4,858,116 | 11,293,353 |

### Two-link arm

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | anySim host step |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 30,728 | 168,911 | 1,493 | 406 | 1,387 | 4,581 |
| 2 | 56,449 | 255,610 | — | — | — | 16,789 |
| 4 | 132,149 | 554,920 | — | — | — | 34,667 |
| 8 | 220,506 | 549,467 | — | — | — | 65,266 |
| 16 | 424,148 | 806,624 | — | — | — | 46,776 |
| 32 | 942,694 | 813,717 | — | — | — | 297,320 |
| 64 | 1,760,831 | 922,964 | — | — | — | 730,388 |
| 128 | 3,205,284 | 913,036 | 169,935 | 51,465 | 142,239 | 588,459 |
| 256 | 6,467,402 | 955,397 | — | — | — | 1,497,100 |
| 512 | 13,071,583 | 949,538 | — | — | — | 2,976,544 |
| 1,024 | 26,458,880 | 941,997 | 1,105,051 | 384,742 | 1,288,985 | 5,795,768 |
| 4,096 | 63,767,411 | 968,038 | 2,617,035 | 1,120,850 | 4,685,602 | 11,485,495 |

### Sphere drop

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | anySim host step |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 71,188 | 167,200 | 226 | 333 | 1,008 | 6,895 |
| 2 | 115,903 | 240,349 | — | — | — | 13,932 |
| 4 | 262,560 | 540,192 | — | — | — | 31,615 |
| 8 | 470,621 | 489,554 | — | — | — | 70,016 |
| 16 | 1,003,274 | 712,842 | — | — | — | 143,043 |
| 32 | 1,719,428 | 782,699 | — | — | — | 343,030 |
| 64 | 4,755,282 | 848,701 | — | — | — | 496,231 |
| 128 | 5,755,218 | 718,597 | 25,755 | 38,366 | 99,801 | 1,276,372 |
| 256 | 14,847,815 | 902,257 | — | — | — | 2,240,254 |
| 512 | 24,818,677 | 919,718 | — | — | — | 5,901,898 |
| 1,024 | 51,505,735 | 924,489 | 164,531 | 242,644 | 751,404 | 6,911,262 |
| 4,096 | 153,043,007 | 930,242 | 493,232 | 504,381 | 2,619,159 | 36,562,880 |

### Five-box stack

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | anySim host step |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 7,454 | 23,048 | 47 | 169 | 227 | 4,274 |
| 2 | 14,290 | 42,890 | — | — | — | 9,267 |
| 4 | 27,188 | 83,125 | — | — | — | 9,164 |
| 8 | 55,099 | 84,878 | — | — | — | 20,992 |
| 16 | 109,296 | 110,546 | — | — | — | 37,206 |
| 32 | 216,633 | 116,529 | — | — | — | 124,705 |
| 64 | 434,539 | 109,238 | — | — | — | 137,864 |
| 128 | 872,922 | 123,712 | 3,457 | 13,282 | 17,984 | 465,549 |
| 256 | 1,755,058 | 123,189 | — | — | — | 574,190 |
| 512 | 3,219,723 | 124,327 | — | — | — | 2,044,821 |
| 1,024 | 3,124,637 | 124,426 | 6,109 | 43,137 | 49,326 | 2,245,251 |
| 4,096 | 3,328,282 | 126,305 | 6,463 | 52,875 | 25,677 | 2,884,109 |

### Quadruped

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | anySim host step |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 19,082 | 44,059 | 53 | 213 | 284 | 5,742 |
| 2 | 39,923 | 80,767 | — | — | — | 10,903 |
| 4 | 78,389 | 151,127 | — | — | — | 29,481 |
| 8 | 143,593 | 159,332 | — | — | — | 40,097 |
| 16 | 299,888 | 216,235 | — | — | — | 121,834 |
| 32 | 561,828 | 221,853 | — | — | — | 257,676 |
| 64 | 1,097,833 | 235,331 | — | — | — | 311,030 |
| 128 | 2,388,501 | 239,574 | 3,901 | 19,485 | 15,945 | 386,083 |
| 256 | 3,899,974 | 238,000 | — | — | — | 608,703 |
| 512 | 5,021,942 | 238,566 | — | — | — | 1,555,130 |
| 1,024 | 6,739,301 | 237,117 | 23,222 | 98,205 | 103,917 | 3,275,749 |
| 4,096 | 7,799,220 | 243,895 | 31,381 | 157,813 | 262,727 | 5,123,119 |

### Cart balance

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. |
|---|---:|---:|---:|---:|---:|
| 1 | 44,529 | 155,041 | 296 | 367 | 1,143 |
| 2 | 84,652 | 336,403 | — | — | — |
| 4 | 172,967 | 697,208 | — | — | — |
| 8 | 343,746 | 696,038 | — | — | — |
| 16 | 615,812 | 935,461 | — | — | — |
| 32 | 1,237,024 | 924,937 | — | — | — |
| 64 | 2,487,628 | 964,505 | — | — | — |
| 128 | 4,690,317 | 481,172 | 24,491 | 46,962 | 126,788 |
| 256 | 9,821,829 | 1,015,485 | — | — | — |
| 512 | 19,723,719 | 1,024,091 | — | — | — |
| 1,024 | 39,895,574 | 868,456 | 173,822 | 353,384 | 1,151,137 |
| 4,096 | 67,410,345 | 992,310 | 652,984 | 1,075,026 | 4,291,337 |
| 16,384 | 101,135,998 | 1,010,823 | 1,172,452 | 1,928,492 | 13,724,840 |
| 65,536 | 103,533,114 | 1,001,703 | 1,442,265 | 2,395,327 | 14,771,854 |

### Feedback gait

| Worlds | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. |
|---|---:|---:|---:|---:|---:|
| 1 | 22,256 | 33,804 | 32 | 176 | 256 |
| 2 | 44,252 | 65,480 | — | — | — |
| 4 | 88,865 | 130,322 | — | — | — |
| 8 | 171,029 | 122,901 | — | — | — |
| 16 | 339,835 | 163,214 | — | — | — |
| 32 | 678,231 | 162,117 | — | — | — |
| 64 | 1,356,634 | 180,370 | — | — | — |
| 128 | 2,723,170 | 182,950 | 3,356 | 18,462 | 18,654 |
| 256 | 4,584,126 | 185,454 | — | — | — |
| 512 | 5,052,522 | 186,972 | — | — | — |
| 1,024 | 6,908,578 | 178,798 | 22,415 | 86,779 | 122,861 |
| 4,096 | 7,840,108 | 185,867 | 26,490 | 129,638 | 297,779 |

## Small batches

First measured world count where anySim exceeded native MuJoCo. The exact crossover may lie between samples.

| Scene | Single-world anySim | Single-world CPU | First lead, fused | First lead, host step |
|---|---:|---:|---:|---:|
| Cart-pole | 29,022 | 177,509 | 32 | 128 |
| Two-link arm | 30,728 | 168,911 | 32 | 256 |
| Sphere drop | 71,188 | 167,200 | 16 | 128 |
| Five-box stack | 7,454 | 23,048 | 32 | 32 |
| Quadruped | 19,082 | 44,059 | 16 | 32 |
| Cart balance | 44,529 | 155,041 | 32 | — |
| Feedback gait | 22,256 | 33,804 | 8 | — |

## Scheduling at 4,096 worlds

The verifier requires identical sampled poses across every measured scheduling variant. The host step uses externally supplied commands and applies only to the five open-loop workloads.

| Scene | Full rollout | One dispatch per interval | Host step | Compact memory |
|---|---:|---:|---:|---:|
| Cart-pole | 59,563,535 | 50,495,411 | 11,293,353 | 59,380,526 |
| Two-link arm | 63,767,411 | 54,454,553 | 11,485,495 | 62,547,750 |
| Sphere drop | 153,043,007 | 108,982,727 | 36,562,880 | 150,574,915 |
| Five-box stack | 3,328,282 | 3,272,329 | 2,884,109 | 3,440,870 |
| Quadruped | 7,799,220 | 7,126,928 | 5,123,119 | 7,701,495 |
| Cart balance | 67,410,345 | 57,777,659 | — | 71,343,970 |
| Feedback gait | 7,840,108 | 7,444,863 | — | 7,973,839 |

## Parallel work in anySim

Primary 4,096-world runs only. The [batch scheduler](../../src/batch.blood) packs several worlds into a workgroup. Dispatch counts are reconstructed from the recorded grid size, fusion limit, interval count and work budget. Several dispatches can share a final host fence. Device times use Vulkan timestamps. The arena measures allocated simulation buffers and excludes the runtime and driver.

| Scene | Threads per group | Worlds per group | Groups | Steps per dispatch | Dispatches | Arena MiB | GPU ms | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cart-pole | 64 | 21 | 196 | 32 | 1 | 3.532 | 1.991 | 2.201 |
| Two-link arm | 64 | 21 | 196 | 32 | 1 | 3.532 | 1.884 | 2.055 |
| Sphere drop | 32 | 16 | 256 | 32 | 1 | 2.188 | 0.656 | 0.856 |
| Five-box stack | 128 | 8 | 512 | 16 | 2 | 5.564 | 39.162 | 39.381 |
| Quadruped | 128 | 7 | 586 | 16 | 2 | 12.948 | 16.612 | 16.806 |
| Cart balance | 64 | 21 | 196 | 64 | 2 | 1.860 | 7.418 | 7.778 |
| Feedback gait | 128 | 7 | 586 | 16 | 8 | 5.410 | 66.764 | 66.873 |

## Repeatability at 4,096 worlds

Each median comes from a separate nine-sample run. The main comparison uses the first run. The last two columns compare the sampled poses between runs of the same engine. The additional MJX experiments have their own [diagnostic records](run-notes.md).

| Scene and backend | First median | Second median | Relative change | Identical poses | RMS mm |
|---|---:|---:|---:|---:|---:|
| Cart-pole · anySim | 59,563,535 | 60,703,458 | +1.9% | yes | 0 |
| Cart-pole · MuJoCo CPU | 998,340 | 1,006,568 | +0.8% | yes | 0 |
| Cart-pole · Genesis GPU | 1,100,830 | 1,040,363 | -5.5% | yes | 0 |
| Cart-pole · Genesis perf. | 4,858,116 | 4,717,563 | -2.9% | yes | 0 |
| Two-link arm · anySim | 63,767,411 | 65,177,718 | +2.2% | yes | 0 |
| Two-link arm · MuJoCo CPU | 968,038 | 959,527 | -0.9% | yes | 0 |
| Two-link arm · Genesis GPU | 1,120,850 | 984,213 | -12.2% | yes | 0 |
| Two-link arm · Genesis perf. | 4,685,602 | 4,140,449 | -11.6% | yes | 0 |
| Sphere drop · anySim | 153,043,007 | 189,679,025 | +23.9% | yes | 0 |
| Sphere drop · MuJoCo CPU | 930,242 | 871,723 | -6.3% | yes | 0 |
| Sphere drop · Genesis GPU | 504,381 | 461,180 | -8.6% | yes | 0 |
| Sphere drop · Genesis perf. | 2,619,159 | 2,396,247 | -8.5% | yes | 0 |
| Five-box stack · anySim | 3,328,282 | 3,414,164 | +2.6% | yes | 0 |
| Five-box stack · MuJoCo CPU | 126,305 | 117,855 | -6.7% | yes | 0 |
| Five-box stack · Genesis GPU | 52,875 | 48,705 | -7.9% | yes | 0 |
| Five-box stack · Genesis perf. | 25,677 | 23,766 | -7.4% | yes | 0 |
| Quadruped · anySim | 7,799,220 | 7,821,094 | +0.3% | yes | 0 |
| Quadruped · MuJoCo CPU | 243,895 | 214,857 | -11.9% | yes | 0 |
| Quadruped · Genesis GPU | 157,813 | 143,536 | -9.0% | yes | 0 |
| Quadruped · Genesis perf. | 262,727 | 251,949 | -4.1% | yes | 0 |
| Cart balance · anySim | 67,410,345 | 71,681,467 | +6.3% | yes | 0 |
| Cart balance · MuJoCo CPU | 992,310 | 586,454 | -40.9% | yes | 0 |
| Cart balance · Genesis GPU | 1,075,026 | 1,036,504 | -3.6% | yes | 0 |
| Cart balance · Genesis perf. | 4,291,337 | 3,573,273 | -16.7% | yes | 0 |
| Feedback gait · anySim | 7,840,108 | 7,843,732 | +0.0% | yes | 0 |
| Feedback gait · MuJoCo CPU | 185,867 | 120,197 | -35.3% | yes | 0 |
| Feedback gait · Genesis GPU | 129,638 | 96,368 | -25.7% | yes | 0 |
| Feedback gait · Genesis perf. | 297,779 | 288,740 | -3.0% | yes | 0 |

## Feedback at 4,096 worlds

Returns sum 128 post-integration rewards, averaged across all 4,096 worlds. Movement is the mean across the 101 distinct trajectory probes. Forward is negative x.

| Scene and backend | Steps/s | Mean return | Terminations | Travel cm | Min height m |
|---|---:|---:|---:|---:|---:|
| Cart balance · anySim | 67,410,345 | 127.690222 | 0 | — | — |
| Feedback gait · anySim | 7,840,108 | 137.490295 | 0 | 15.901 | 0.558 |
| Cart balance · MuJoCo CPU | 992,310 | 127.690222 | 0 | — | — |
| Feedback gait · MuJoCo CPU | 185,867 | 139.846490 | 0 | 19.946 | 0.561 |
| Cart balance · MJX GPU† | 652,984 | 127.690223 | 0 | — | — |
| Feedback gait · MJX GPU† | 26,490 | 139.865471 | 0 | 19.979 | 0.561 |
| Cart balance · Genesis GPU | 1,075,026 | 127.690223 | 0 | — | — |
| Feedback gait · Genesis GPU | 129,638 | 139.846490 | 0 | 19.946 | 0.561 |
| Cart balance · Genesis perf. | 4,291,337 | 127.690223 | 0 | — | — |
| Feedback gait · Genesis perf. | 297,779 | 139.846750 | 0 | 19.946 | 0.561 |
| Cart balance · MuJoCo NumPy | 814,441 | 127.690222 | 0 | — | — |

## Motion differences at 4,096 worlds

The position and angle differences use native MuJoCo at four substeps. Each frame contributes one sample per moving body and world. Peak ground overlap is sampled at the end of a control interval. The joint gap excludes travel along a slider axis.

### Cart-pole motion

| Backend | RMS mm | p95 mm | Peak mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| anySim | 0.000553 | 0.001 | 0.002 | 7.56e-06 | 0.002 | — |
| MuJoCo CPU | 0 | 0 | 0 | 0 | 5.59e-14 | — |
| MJX GPU† | 5.86e-06 | 1.32e-05 | 4.42e-05 | 4.51e-07 | 5.59e-14 | — |
| Genesis GPU | 5.34e-06 | 1.2e-05 | 3.45e-05 | 3.47e-07 | 5.72e-14 | — |
| Genesis perf. | 5.21e-06 | 1.18e-05 | 3.39e-05 | 3.59e-07 | 5.72e-14 | — |

### Two-link arm motion

| Backend | RMS mm | p95 mm | Peak mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| anySim | 0.415 | 1.008 | 1.486 | 0.142 | 0.570 | — |
| MuJoCo CPU | 0 | 0 | 0 | 0 | 2.78e-13 | — |
| MJX GPU† | 3.44e-05 | 7.99e-05 | 0.000194 | 7.92e-06 | 2.79e-13 | — |
| Genesis GPU | 3.13e-05 | 7.19e-05 | 0.000249 | 7.18e-06 | 2.79e-13 | — |
| Genesis perf. | 3.25e-05 | 6.82e-05 | 0.000266 | 7.45e-06 | 2.79e-13 | — |

### Sphere drop motion

| Backend | RMS mm | p95 mm | Peak mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| anySim | 0.333 | 0.491 | 2.078 | 0 | — | 8.015 |
| MuJoCo CPU | 0 | 0 | 0 | 0 | — | 8.016 |
| MJX GPU† | 7.01e-05 | 0.000166 | 0.000288 | 0 | — | 8.015 |
| Genesis GPU | 8.39e-05 | 0.000196 | 0.000294 | 0 | — | 8.015 |
| Genesis perf. | 8.38e-05 | 0.000196 | 0.000294 | 0 | — | 8.015 |

### Five-box stack motion

| Backend | RMS mm | p95 mm | Peak mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| anySim | 0.210 | 0.351 | 3.596 | 0.005 | — | 1.131 |
| MuJoCo CPU | 0 | 0 | 0 | 0 | — | 1.306 |
| MJX GPU† | 0.000107 | 0.000235 | 0.000291 | 8.6e-16 | — | 1.306 |
| Genesis GPU | 0.128 | 0.261 | 0.655 | 0.003 | — | 1.306 |
| Genesis perf. | 0.125 | 0.258 | 0.617 | 0.003 | — | 1.306 |

### Quadruped motion

| Backend | RMS mm | p95 mm | Peak mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| anySim | 9.044 | 9.111 | 119.443 | 3.460 | 6.067 | 4.188 |
| MuJoCo CPU | 0 | 0 | 0 | 0 | 2.29e-13 | 2.704 |
| MJX GPU† | 0.037 | 0.000717 | 1.630 | 0.010 | 9.32e-13 | 2.704 |
| Genesis GPU | 1.606 | 3.432 | 11.816 | 0.472 | 9.02e-13 | 4.023 |
| Genesis perf. | 1.604 | 3.424 | 11.816 | 0.472 | 8.96e-13 | 3.835 |

### Cart balance motion

| Backend | RMS mm | p95 mm | Peak mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| anySim | 0.00054 | 0.001 | 0.002 | 1.31e-05 | 0.001 | — |
| MuJoCo CPU | 0 | 0 | 0 | 0 | 5.56e-14 | — |
| MJX GPU† | 2.44e-05 | 5.38e-05 | 0.000108 | 2.4e-07 | 2.78e-14 | — |
| Genesis GPU | 2.43e-05 | 5.14e-05 | 0.00013 | 2.4e-07 | 2.78e-14 | — |
| Genesis perf. | 2.22e-05 | 4.62e-05 | 0.000143 | 2.41e-07 | 2.78e-14 | — |

### Feedback gait motion

| Backend | RMS mm | p95 mm | Peak mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| anySim | 55.922 | 120.172 | 168.430 | 8.686 | 4.961 | 3.199 |
| MuJoCo CPU | 0 | 0 | 0 | 0 | 9.12e-13 | 3.993 |
| MJX GPU† | 1.165 | 0.593 | 29.388 | 0.170 | 3.82e-13 | 3.994 |
| Genesis GPU | 0.000407 | 0.000876 | 0.002 | 4.75e-05 | 3.61e-13 | 3.993 |
| Genesis perf. | 0.239 | 0.000815 | 15.527 | 0.050 | 3.65e-13 | 3.993 |

## Timestep refinement

Position RMS in mm against native MuJoCo with 64 substeps per control interval. The last column shows how far the 16-substep native trajectory differs from this reference. All other columns refer to the original four-substep results.

| Scene | anySim | MuJoCo CPU | MJX GPU† | Genesis GPU | Genesis perf. | Native 16 vs 64 |
|---|---:|---:|---:|---:|---:|---:|
| Cart-pole | 0.124 | 0.124 | 0.124 | 0.124 | 0.124 | 0.025 |
| Two-link arm | 0.624 | 0.838 | 0.838 | 0.838 | 0.838 | 0.169 |
| Sphere drop | 3.641 | 3.516 | 3.516 | 3.516 | 3.516 | 0.745 |
| Five-box stack | 0.655 | 0.636 | 0.636 | 0.645 | 0.644 | 0.130 |
| Quadruped | 10.382 | 3.566 | 3.566 | 3.988 | 3.988 | 1.038 |
| Cart balance | 0.212 | 0.212 | 0.212 | 0.212 | 0.212 | 0.043 |
| Feedback gait | 47.716 | 25.907 | 25.999 | 25.907 | 25.905 | 5.587 |

## anySim solver budgets

These additional trials vary substeps and solver sweeps with identical initial conditions and 60 Hz controls. They are separate from the matched comparison. The two RMS columns compare body positions with the four-substep and 64-substep MuJoCo references.

### Cart-pole budgets

| Substeps × sweeps | Steps/s | RMS vs 4 mm | RMS vs 64 mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 4 | 66,034,262 | 0.000525 | 0.124 | 6.26e-06 | 0.002 | — |
| 4 × 8 | 59,563,535 | 0.000553 | 0.124 | 7.56e-06 | 0.002 | — |
| 4 × 16 | 38,982,387 | 0.000553 | 0.124 | 7.54e-06 | 0.002 | — |
| 4 × 32 | 23,085,974 | 0.000553 | 0.124 | 7.61e-06 | 0.002 | — |
| 8 × 8 | 34,455,981 | 0.066 | 0.058 | 0.007 | 0.000635 | — |
| 8 × 16 | 21,051,861 | 0.066 | 0.058 | 0.007 | 0.000634 | — |
| 8 × 32 | 11,396,862 | 0.066 | 0.058 | 0.007 | 0.000634 | — |
| 16 × 8 | 17,762,850 | 0.099 | 0.025 | 0.010 | 0.00018 | — |
| 16 × 16 | 10,343,547 | 0.099 | 0.025 | 0.010 | 0.000179 | — |
| 16 × 32 | 5,910,853 | 0.099 | 0.025 | 0.010 | 0.000178 | — |

### Two-link arm budgets

| Substeps × sweeps | Steps/s | RMS vs 4 mm | RMS vs 64 mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 4 | 68,837,769 | 0.402 | 0.642 | 0.124 | 0.569 | — |
| 4 × 8 | 63,767,411 | 0.415 | 0.624 | 0.142 | 0.570 | — |
| 4 × 16 | 42,036,192 | 0.416 | 0.624 | 0.143 | 0.571 | — |
| 4 × 32 | 25,005,313 | 0.416 | 0.624 | 0.143 | 0.571 | — |
| 8 × 8 | 36,844,472 | 0.633 | 0.275 | 0.281 | 0.153 | — |
| 8 × 16 | 22,844,168 | 0.633 | 0.275 | 0.282 | 0.153 | — |
| 8 × 32 | 12,284,990 | 0.633 | 0.275 | 0.282 | 0.153 | — |
| 16 × 8 | 18,271,654 | 0.762 | 0.117 | 0.356 | 0.039 | — |
| 16 × 16 | 10,984,160 | 0.762 | 0.117 | 0.356 | 0.039 | — |
| 16 × 32 | 6,027,889 | 0.762 | 0.117 | 0.356 | 0.039 | — |

### Sphere drop budgets

| Substeps × sweeps | Steps/s | RMS vs 4 mm | RMS vs 64 mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 4 | 197,394,320 | 0.333 | 3.641 | 0 | — | 8.015 |
| 4 × 8 | 153,043,007 | 0.333 | 3.641 | 0 | — | 8.015 |
| 4 × 16 | 137,352,440 | 0.333 | 3.641 | 0 | — | 8.015 |
| 4 × 32 | 86,819,208 | 0.333 | 3.641 | 0 | — | 8.015 |
| 8 × 8 | 118,349,543 | 2.000 | 2.675 | 0 | — | 4.439 |
| 8 × 16 | 82,787,980 | 2.000 | 2.675 | 0 | — | 4.439 |
| 8 × 32 | 65,085,252 | 2.000 | 2.675 | 0 | — | 4.439 |
| 16 × 8 | 74,219,916 | 4.205 | 3.969 | 0 | — | 2.652 |
| 16 × 16 | 58,791,815 | 4.205 | 3.969 | 0 | — | 2.652 |
| 16 × 32 | 41,286,512 | 4.205 | 3.969 | 0 | — | 2.652 |

### Five-box stack budgets

| Substeps × sweeps | Steps/s | RMS vs 4 mm | RMS vs 64 mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 4 | 4,599,113 | 1.114 | 1.125 | 0.006 | — | 1.865 |
| 4 × 8 | 3,328,282 | 0.210 | 0.655 | 0.005 | — | 1.131 |
| 4 × 16 | 2,230,930 | 0.323 | 0.802 | 0.000798 | — | 1.131 |
| 4 × 32 | 1,211,959 | 0.458 | 0.891 | 0.005 | — | 1.131 |
| 8 × 8 | 1,612,873 | 0.612 | 1.002 | 0.001 | — | 0.672 |
| 8 × 16 | 1,047,505 | 0.700 | 1.074 | 0.000927 | — | 0.672 |
| 8 × 32 | 601,464 | 0.737 | 1.104 | 0.001 | — | 0.672 |
| 16 × 8 | 815,627 | 0.768 | 1.103 | 0.000353 | — | 0.303 |
| 16 × 16 | 516,251 | 0.795 | 1.128 | 0.000189 | — | 0.303 |
| 16 × 32 | 299,643 | 0.809 | 1.140 | 0.00055 | — | 0.303 |

### Quadruped budgets

| Substeps × sweeps | Steps/s | RMS vs 4 mm | RMS vs 64 mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 4 | 13,309,509 | 12.166 | 13.253 | 4.640 | 11.085 | 4.116 |
| 4 × 8 | 7,799,220 | 9.044 | 10.382 | 3.460 | 6.067 | 4.188 |
| 4 × 16 | 4,320,322 | 6.791 | 8.403 | 2.584 | 2.287 | 4.109 |
| 4 × 32 | 2,361,648 | 6.446 | 7.951 | 2.377 | 1.012 | 3.553 |
| 8 × 8 | 4,037,921 | 5.154 | 6.259 | 1.932 | 2.336 | 1.862 |
| 8 × 16 | 2,226,130 | 5.422 | 5.170 | 2.023 | 1.070 | 1.837 |
| 8 × 32 | 1,180,933 | 7.257 | 6.786 | 2.715 | 0.498 | 1.388 |
| 16 × 8 | 2,053,700 | 5.880 | 7.184 | 2.116 | 1.532 | 1.063 |
| 16 × 16 | 1,124,717 | 5.481 | 6.790 | 1.913 | 0.632 | 1.002 |
| 16 × 32 | 593,686 | 5.842 | 6.954 | 1.990 | 0.341 | 1.074 |

### Feedback gait budgets

| Substeps × sweeps | Steps/s | RMS vs 4 mm | RMS vs 64 mm | RMS ° | Joint gap mm | Ground overlap mm |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 4 | 12,878,504 | 82.524 | 64.043 | 4.308 | 5.087 | 2.995 |
| 4 × 8 | 7,840,108 | 55.922 | 47.716 | 8.686 | 4.961 | 3.199 |
| 4 × 16 | 4,473,207 | 26.809 | 12.051 | 2.014 | 2.575 | 3.431 |
| 4 × 32 | 2,411,538 | 14.676 | 21.673 | 1.772 | 1.252 | 3.489 |
| 8 × 8 | 4,050,301 | 19.021 | 18.164 | 1.943 | 1.716 | 1.715 |
| 8 × 16 | 2,294,646 | 10.530 | 26.349 | 1.394 | 0.757 | 1.715 |
| 8 × 32 | 1,221,300 | 7.626 | 25.096 | 0.994 | 0.363 | 1.915 |
| 16 × 8 | 2,075,017 | 8.314 | 20.766 | 1.022 | 0.489 | 0.979 |
| 16 × 16 | 1,154,000 | 13.882 | 28.204 | 1.121 | 0.218 | 0.836 |
| 16 × 32 | 605,317 | 52.817 | 52.263 | 3.886 | 0.117 | 0.850 |
