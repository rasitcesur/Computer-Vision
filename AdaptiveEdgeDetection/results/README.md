# Current Windows results — 2026-11-30, run 20261130_095529_669502

120 successful configurations, 12,000 raw samples, all exact Java and frozen reference matches (20 Java self-comparisons). C# build: zero errors and warnings, .NET SDK 7.0.101, Roslyn 4.4.0-6.22580.4. This run supersedes all earlier benchmark values. The original `csharp-port-candidate-net7-roslyn` label is retained in `windows/report.json` for traceability; tested detector sources are unchanged. Private local paths in logs have been redacted. Photo numeric results and sanitized logs are public; private photo-derived binary and raster files are omitted. No baseline data is included.

## Median latency (ms)

| Image | Mode | Java | C++ | Python | Rust | Rust `no_std` | C# | Edge pixels |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| constant | adaptive | 3.80 | 1.48 | 1.19 | 0.77 | **0.68** | 2.23 | 0 |
| constant | global | 2.64 | 1.36 | 1.14 | 0.77 | **0.69** | 2.22 | 0 |
| constant | adaptive_ridge | 4.06 | 1.92 | 1.99 | 1.37 | **1.26** | 4.25 | 0 |
| constant | global_ridge | 4.39 | 2.28 | 2.21 | 1.42 | **1.40** | 4.60 | 0 |
| step | adaptive | 7.48 | 1.97 | 1.39 | 0.88 | **0.78** | 2.47 | 95 |
| step | global | 4.89 | 1.81 | 1.79 | 1.51 | **1.24** | 4.76 | 95 |
| step | adaptive_ridge | 9.05 | 3.18 | 2.70 | 2.29 | **1.38** | 5.78 | 95 |
| step | global_ridge | 9.79 | 3.35 | 4.88 | 2.15 | **1.59** | 5.59 | 95 |
| photo | adaptive | 84.42 | 69.34 | 102.23 | 52.30 | **48.00** | 125.51 | 20648 |
| photo | global | 77.09 | 58.78 | 71.81 | **48.30** | 49.39 | 108.86 | 11517 |
| photo | adaptive_ridge | 94.10 | 132.69 | 75.19 | **59.68** | 77.73 | 124.75 | 20649 |
| photo | global_ridge | 94.15 | 73.02 | 121.88 | **53.63** | 232.00 | 181.05 | 11656 |
| ridges | adaptive | 60.69 | 29.48 | 31.93 | 15.43 | **12.06** | 46.30 | 446 |
| ridges | global | 37.39 | 15.75 | 19.48 | 18.85 | **7.29** | 53.26 | 986 |
| ridges | adaptive_ridge | 30.21 | 22.14 | 19.71 | 10.58 | **7.92** | 30.93 | 446 |
| ridges | global_ridge | 24.94 | 14.54 | 11.14 | 7.81 | **7.41** | 23.87 | 986 |
| large_mixed | adaptive | 268.85 | 215.17 | 237.47 | **164.81** | 326.35 | 541.96 | 21687 |
| large_mixed | global | 315.14 | 214.21 | 239.01 | **165.62** | 169.44 | 442.67 | 5858 |
| large_mixed | adaptive_ridge | 435.78 | 293.16 | 290.65 | **241.16** | 277.42 | 484.44 | 21687 |
| large_mixed | global_ridge | 587.75 | 313.20 | 328.50 | 230.68 | **154.82** | 412.88 | 5858 |

Raw timing samples: [report.json](windows/report.json). [Benchmark CSV](windows/benchmark.csv) · [Parity CSV](windows/parity.csv).
