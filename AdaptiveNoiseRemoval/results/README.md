# Validation evidence

This directory contains the two latest submitted Windows sessions, not the superseded 87-case run. The sessions were recorded using the original v0.1.0 test kits. Version 1.0.0 retains their historical records and algorithm sources; it does not represent a new Windows benchmark run.

| Session | Engines | Cases | Measured calls declared | Raw timing samples retained |
|---|---|---:|---:|---:|
| `windows/20261130_124404_275477/` | Java, Python/Cython, Rust, C# | 116 | 11,600 | 0 |
| `windows/20261130_152441_172004/` | Native C++ | 29 | 2,900 | 2,900 |

Every output SHA-256 and shape was independently verified against the submitted benchmark and canonical fixtures. PSNR, whole-image channel-averaged global SSIM and MAE were recomputed using float64; the combined `benchmark.csv` uses recomputed quality metrics, portable output paths relative to the project root, and submitted medians. `parity_vs_java.csv` contains 116 non-reference comparisons. Per-session `audit.csv` files provide the same checks by session; `summary.json` includes aggregate metrics, source archive hashes, and the public-record redaction list. All 37 native C++ dataset file hashes and all 29 frozen Java reference hashes were checked. Native C++ timing statistics were checked against all 2,900 individual samples, including the upper-middle median and P95. The four-language archive does not contain individual timing samples or source/build hashes, so those cannot be independently established; its code is taken from the corresponding test kit and previously corrected repository package. The C++ submission includes its algorithm and runner sources, which were checked against the package (algorithm source identical, tested runner adopted).

Original per-session numerical tables, image outputs and diagnostic records are retained. Workstation user/project paths in C++ build logs and summary metadata have been replaced with placeholders for public distribution; no numerical data were changed. `compiler_version.log` can contain MSVC D8003 because `/Bv` was invoked without a source file to record version information; the actual `build_cpp.log` reports exit code 0. The separate sessions do not establish a controlled simultaneous comparison; only the native session contains hardware/compiler metadata. Timing scopes differ for the Python wrapper and the native/managed engines.

New runs are written under `results/runs/` and excluded from version control by default. Flower images and their denoised derivatives retain CC BY-SA 3.0; see [attribution](../dataset/real/ATTRIBUTION.md).
