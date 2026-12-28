# Colab measurements on one Tesla T4

[Summary](../REPORT.md) · [Dashboard](../dashboard.html) · [Methods](../README.md) · [Raw timings](samples.json)

Each cell reports median world-steps per second. The last two scenes include on-device or native feedback, reward and terminal checks. All seven run at 60 Hz with four substeps and an iteration limit of eight.

## Matched comparison at 4,096 worlds

| Scene | anySim | MuJoCo CPU | MuJoCo Warp | Genesis | Genesis perf. | Fastest peer | anySim ÷ peer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cart-pole | 26,924,496 | 121,418 | 3,942,137 | 1,077,062 | 3,816,001 | MuJoCo Warp | 6.83× |
| Two-link arm | 38,496,071 | 117,852 | 4,700,525 | 1,152,145 | 3,936,823 | MuJoCo Warp | 8.19× |
| Sphere drop | 199,710,807 | 116,561 | 2,267,346 | 527,504 | 3,234,317 | Genesis perf. | 61.75× |
| Five-box stack | 2,657,177 | 13,664 | 109,058 | 63,129 | 68,671 | MuJoCo Warp | 24.36× |
| Quadruped | 5,060,301 | 31,128 | 181,510 | 199,401 | 317,075 | Genesis perf. | 15.96× |
| Cart balance | 27,382,173 | 128,686 | 4,239,751 | 1,016,892 | 1,986,035 | MuJoCo Warp | 6.46× |
| Feedback gait | 4,980,756 | 21,869 | 158,001 | 157,707 | 327,000 | Genesis perf. | 15.23× |

## anySim batch sizes

Only anySim was measured at the three smaller sizes on this GPU. Peer comparisons use 4,096 worlds.

| Scene | 1 | 128 | 1,024 | 4,096 |
|---|---:|---:|---:|---:|
| Cart-pole | 17,955 | 1,761,002 | 12,055,972 | 26,924,496 |
| Two-link arm | 20,482 | 2,529,619 | 16,554,662 | 38,496,071 |
| Sphere drop | 49,064 | 6,022,520 | 43,429,511 | 199,710,807 |
| Five-box stack | 3,957 | 475,591 | 1,802,659 | 2,657,177 |
| Quadruped | 10,944 | 1,353,744 | 4,753,175 | 5,060,301 |
| Cart balance | 23,572 | 2,987,975 | 23,373,663 | 27,382,173 |
| Feedback gait | 10,810 | 1,331,939 | 4,738,981 | 4,980,756 |

## MuJoCo Warp import settings

The MJCF requests a Newton tolerance of 1e−8. MuJoCo Warp raises this to 1e−6 on import. The matched results restore 1e−8 before graph capture. This separate check uses the default 1e−6. Both use an eight-iteration limit. The RMS column uses native MuJoCo as the reference.

| Scene | Steps/s 1e−8 | Steps/s 1e−6 | Default ÷ matched | Default RMS mm |
|---|---:|---:|---:|---:|
| Cart-pole | 3,942,137 | 4,239,373 | 1.08× | 5.63e-06 |
| Two-link arm | 4,700,525 | 4,705,236 | 1.00× | 3.52e-05 |
| Sphere drop | 2,267,346 | 2,268,162 | 1.00× | 8.38e-05 |
| Five-box stack | 109,058 | 109,411 | 1.00× | 0.022 |
| Quadruped | 181,510 | 181,678 | 1.00× | 0.037 |
| Cart balance | 4,239,751 | 4,234,720 | 1.00× | 2.42e-05 |
| Feedback gait | 158,001 | 159,954 | 1.01× | 0.239 |

## Cart slider limit capacity

Both cart scenes include slider limits at ±100 m and allocate one constraint row for the stops. An extra control uses zero rows for this inactive limit. Both profiles use the same 1e−8 tolerance. Only the one-row allocation enters the main comparison.

| Scene | Steps/s one row | Steps/s zero rows | Zero ÷ one |
|---|---:|---:|---:|
| Cart-pole | 3,942,137 | 4,582,379 | 1.16× |
| Cart balance | 4,239,751 | 4,586,490 | 1.08× |

## Motion at 4,096 worlds

Position differences in mm against native MuJoCo with four substeps. Rotation RMS in degrees. All 101 distinct input patterns are included.

### Cart-pole

| Backend | Steps/s | RMS 4 | Peak 4 | Angle | Peak joint gap | Peak overlap | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| anySim | 26,924,496 | 0.001 | 0.006 | 0.000174 | 0.002 | — | — |
| MuJoCo CPU | 121,418 | 0 | 0 | 0 | 5.59e-14 | — | — |
| MuJoCo Warp | 3,942,137 | 5.63e-06 | 4.05e-05 | 4.65e-07 | 5.59e-14 | — | — |
| Genesis | 1,077,062 | 5.35e-06 | 3.45e-05 | 3.62e-07 | 5.59e-14 | — | — |
| Genesis perf. | 3,816,001 | 5.25e-06 | 3.39e-05 | 3.64e-07 | 5.72e-14 | — | — |

### Two-link arm

| Backend | Steps/s | RMS 4 | Peak 4 | Angle | Peak joint gap | Peak overlap | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| anySim | 38,496,071 | 0.415 | 1.486 | 0.142 | 0.570 | — | — |
| MuJoCo CPU | 117,852 | 0 | 0 | 0 | 2.78e-13 | — | — |
| MuJoCo Warp | 4,700,525 | 3.52e-05 | 0.000276 | 8.58e-06 | 2.79e-13 | — | — |
| Genesis | 1,152,145 | 3.14e-05 | 0.000238 | 7.29e-06 | 2.78e-13 | — | — |
| Genesis perf. | 3,936,823 | 3.13e-05 | 0.000249 | 7.16e-06 | 2.79e-13 | — | — |

### Sphere drop

| Backend | Steps/s | RMS 4 | Peak 4 | Angle | Peak joint gap | Peak overlap | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| anySim | 199,710,807 | 0.333 | 2.078 | 0 | — | 8.015 | — |
| MuJoCo CPU | 116,561 | 0 | 0 | 0 | — | 8.016 | — |
| MuJoCo Warp | 2,267,346 | 8.38e-05 | 0.000294 | 0 | — | 8.015 | — |
| Genesis | 527,504 | 8.38e-05 | 0.000294 | 0 | — | 8.015 | — |
| Genesis perf. | 3,234,317 | 8.38e-05 | 0.000294 | 0 | — | 8.015 | — |

### Five-box stack

| Backend | Steps/s | RMS 4 | Peak 4 | Angle | Peak joint gap | Peak overlap | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| anySim | 2,657,177 | 0.209 | 3.596 | 0.004 | — | 1.131 | — |
| MuJoCo CPU | 13,664 | 0 | 0 | 0 | — | 1.306 | — |
| MuJoCo Warp | 109,058 | 0.022 | 1.722 | 2.02e-07 | — | 1.306 | — |
| Genesis | 63,129 | 0.126 | 0.631 | 0.003 | — | 1.306 | — |
| Genesis perf. | 68,671 | 0.126 | 0.631 | 0.003 | — | 1.306 | — |

### Quadruped

| Backend | Steps/s | RMS 4 | Peak 4 | Angle | Peak joint gap | Peak overlap | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| anySim | 5,060,301 | 9.049 | 119.383 | 3.462 | 6.073 | 4.177 | — |
| MuJoCo CPU | 31,128 | 0 | 0 | 0 | 2.29e-13 | 2.704 | — |
| MuJoCo Warp | 181,510 | 0.037 | 1.621 | 0.010 | 9.11e-13 | 2.704 | — |
| Genesis | 199,401 | 1.607 | 11.816 | 0.472 | 9.42e-13 | 3.835 | — |
| Genesis perf. | 317,075 | 1.607 | 11.816 | 0.472 | 8.82e-13 | 3.835 | — |

### Cart balance

| Backend | Steps/s | RMS 4 | Peak 4 | Angle | Peak joint gap | Peak overlap | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| anySim | 27,382,173 | 0.021 | 0.062 | 0.000345 | 0.001 | — | 127.690 |
| MuJoCo CPU | 128,686 | 0 | 0 | 0 | 5.56e-14 | — | 127.690 |
| MuJoCo Warp | 4,239,751 | 2.42e-05 | 0.000187 | 2.43e-07 | 5.55e-14 | — | 127.690 |
| Genesis | 1,016,892 | 2.29e-05 | 0.000143 | 2.27e-07 | 2.78e-14 | — | 127.690 |
| Genesis perf. | 1,986,035 | 2.22e-05 | 0.000143 | 2.26e-07 | 2.78e-14 | — | 127.690 |

### Feedback gait

| Backend | Steps/s | RMS 4 | Peak 4 | Angle | Peak joint gap | Peak overlap | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| anySim | 4,980,756 | 55.355 | 170.089 | 8.552 | 4.960 | 3.199 | 137.417 |
| MuJoCo CPU | 21,869 | 0 | 0 | 0 | 9.12e-13 | 3.993 | 139.846 |
| MuJoCo Warp | 158,001 | 0.000425 | 0.003 | 4.91e-05 | 3.61e-13 | 3.993 | 139.846 |
| Genesis | 157,707 | 0.000349 | 0.002 | 4.31e-05 | 3.25e-13 | 3.993 | 139.846 |
| Genesis perf. | 327,000 | 0.000345 | 0.003 | 4.41e-05 | 3.53e-13 | 3.993 | 139.846 |
