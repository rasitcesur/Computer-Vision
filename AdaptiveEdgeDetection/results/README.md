# Current Windows results — 2026-11-30

100 configurations, 10,000 raw samples, all exact Java matches. Java self-comparisons included. Public release: v1.0.0. The source report and build logs retain their actual internal candidate version labels; detector source is unchanged. Historical checks and unrelated rows were removed; private paths were redacted in logs. Photo numeric results and sanitized logs are public; optional image evidence is separate.

## Median latency (ms)

| Image | Mode | Java | C++ | Python | Rust | Rust `no_std` | Edge pixels |
|---|---|---:|---:|---:|---:|---:|---:|
| constant | adaptive | 2.34 | 1.24 | 1.26 | 0.82 | **0.79** | 0 |
| constant | global | 2.86 | 1.27 | 1.07 | **0.69** | 0.69 | 0 |
| constant | adaptive_ridge | 3.17 | 1.57 | 1.35 | 0.90 | **0.84** | 0 |
| constant | global_ridge | 2.44 | 1.49 | 1.27 | 0.81 | **0.79** | 0 |
| step | adaptive | 4.94 | 1.46 | 1.16 | 0.74 | **0.70** | 95 |
| step | global | 4.83 | 1.60 | 1.39 | **0.92** | 0.94 | 95 |
| step | adaptive_ridge | 6.56 | 2.14 | 1.80 | 1.19 | **1.12** | 95 |
| step | global_ridge | 6.77 | 2.30 | 1.78 | 1.18 | **1.10** | 95 |
| photo | adaptive | 70.75 | 59.48 | 58.94 | **41.98** | 43.39 | 20648 |
| photo | global | 71.06 | 46.23 | 46.00 | **35.96** | 49.91 | 11517 |
| photo | adaptive_ridge | 78.45 | 80.96 | 59.91 | **44.11** | 44.22 | 20649 |
| photo | global_ridge | 62.06 | 55.46 | 54.36 | **40.17** | 67.76 | 11656 |
| ridges | adaptive | 14.26 | 9.42 | 7.22 | 5.41 | **5.39** | 446 |
| ridges | global | 14.16 | 9.80 | 7.32 | **5.20** | 5.34 | 986 |
| ridges | adaptive_ridge | 24.82 | 18.45 | 10.60 | 6.32 | **6.13** | 446 |
| ridges | global_ridge | 14.75 | 11.58 | 9.13 | 6.41 | **6.36** | 986 |
| large_mixed | adaptive | 225.13 | 181.47 | 182.55 | **136.54** | 155.46 | 21687 |
| large_mixed | global | 238.54 | 169.03 | 176.44 | **120.19** | 120.97 | 5858 |
| large_mixed | adaptive_ridge | 278.61 | 215.11 | 211.10 | **149.19** | 151.86 | 21687 |
| large_mixed | global_ridge | 315.85 | 201.66 | 195.74 | 144.91 | **140.23** | 5858 |
