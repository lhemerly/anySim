# MuJoCo Warp with the default execution order

The main runs enable the engine’s determinism flags for the three scenes with multiple simultaneous contacts. Here the flags are off. The tolerance stays at 1e−8. These diagnostic trials are excluded from the main ratios.

Counts use all 4,096 worlds. A world is counted once when any of nine timed endpoints differs from the replay by at least 1e−4 in any component. Coordinates include angles, translations and quaternion entries. The full state adds velocities and accumulated reward. The RMS column compares one 101-world pose replay to native MuJoCo in millimeters.

| Scene | Tolerance | Steps/s | Positions | Full state | Peak coord. | Peak vel. | Peak score | RMS mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Five-box stack | 1e-08 | 219,072 | 3 | 5 | 0.000241 | 0.007 | 0 | 0.023 |
| Quadruped | 1e-08 | 752,089 | 200 | 561 | 0.008 | 0.032 | 0 | 0.042 |
| Feedback gait | 1e-08 | 441,933 | 81 | 3,675 | 0.030 | 1.026 | 0.033 | 0.239 |

[Samples](diagnostic-samples.json) · [CSV](diagnostics.csv) · [Matched comparison](../REPORT.md)
