# Adaptive Photometric Normalization (APN) v1.0.0

Deterministic-by-design, adaptive photometric image processing for computer vision research and visual dataset preparation. Implementations in Java, native C++17, Python/Cython, Rust and C#. Licensed under Apache 2.0, consistent with AdaptiveEdgeDetection (AED) and AdaptiveNoiseRemoval (ANR).

**Release status: research implementation.** All five engines completed the supplied Windows suite, but physical quality and strict numerical conformance are not established. Do not use the normalized images as verified physical ground truth or unsupervised metrology labels. The release preserves the tested algorithm; no quality issues have been silently fixed or excluded.

## Implemented scope

- RGB8/RGBA8 normalization with internal sRGB linearization, adaptive illuminant estimation, guided illumination and gain smoothing, SNR-aware shadow lift, highlight roll-off and heuristic virtual-polarizer glare processing.
- OKLab-based chromatic processing and local rollback blending; channel clipping, underexposure and validity diagnostics.
- Four FP32 diagnostic maps: illumination, transmission, gain and rollback alpha. The normalized RGB output remains 8-bit.
- The Python implementation wraps the same native C++ core. Source files retain their tested bytes; the public repository relocates the source directories and adjusts test runner paths only.

## Windows benchmark (2026-12-01)

52 cases per engine: 49 synthetic and 3 real. Five warmups and 20 timed calls per case, 260/260 basic contract checks passed; 5,200 raw timings; zero build/test errors. Source/input hashes (130 files) and all 2,302 original evidence file hashes were independently verified before public filtering. All 260 output PNG hashes, 208 RGB8 maximum error comparisons and timing medians were checked against the original archive.

| Engine | Synthetic median-of-medians (ms) | City (ms) | Forest (ms) | Glow outdoor (ms) | Java parity <= 1 U8 |
|---|---:|---:|---:|---:|---:|
| java | 200.82 | 13973.68 | 17646.48 | 7925.56 | Reference |
| cpp | 138.10 | 12662.36 | 9899.09 | 6663.93 | 44/52 |
| python | 123.92 | 11791.03 | 7045.17 | 5662.62 | 44/52 |
| rust | 114.65 | 16448.30 | 6744.30 | 5620.13 | 44/52 |
| csharp | 117.99 | 16497.69 | 7806.81 | 5618.21 | 44/52 |

System: Windows 11 x64, 8 logical CPUs, Intel Family 6 Model 140 Stepping 1; Python 3.14.4, NumPy 2.5.4, MSVC 14.34.31933. Timings include diagnostic API allocations; Python also includes native-to-NumPy copies. These are observed implementation timings, not language speed guarantees.

### Quality results and limitations

- Of 44 degraded synthetic Java cases, 27 improved in PSNR and 17 regressed; mean PSNR gain +1.674 dB (17.887 to 19.561 dB). Exact clean controls are excluded from this PSNR average because their input PSNR is infinite.
- Across all 49 synthetic Java cases, mean CIEDE2000 increased from 9.692 to 10.363; mean local SSIM increased from 0.86420 to 0.87295. These means weight each case equally.
- All five clean controls (including RGBA) changed in each engine; the geometry clean control reached mean CIEDE2000 12.269. This violates the intended identity behavior.
- Across 260 scenarios: 85 PSNR-regression flags, 25 clean-reference-change flags, 25 fully clipped RGB-change flags, and 20 new encoded-clipping flags. Flags may overlap. Fully clipped input pixels are marked invalid, but some are still altered.
- Java-referenced parity: 176/208 pairs within one U8 code value; 32 fail, zero exact image matches. All four non-Java engines have 44/52 passing comparisons; worst difference is 25 code values (forest). Float diagnostic maps and validity masks also show differences. See `results/parity_vs_java.csv` for details. No bit-identical or strict cross-language claim is made.
- The glare proxy is a difficult synthetic failure: geometry glare PSNR fell by 15.746 dB in Java. A physical diffuser experiment is still required.
- Current tests establish basic API behavior, not the proposed scientific targets. The current API does not implement calibrated RAW/HDR input, FP32 normalized RGB, complete physical uncertainty propagation, WLS reference solving or full AED/ANR integration. V1 is not implemented. Box-smoothed rollback may reintroduce locally rejected corrections; a final hard acceptance pass is not established.

Quality priorities for the next revision: clean-image identity gating, preservation of invalid clipped pixels, improved glare/illuminant estimation, final constraint verification after rollback smoothing, numerical conformance and physical paired diffuser reference validation. Keep original images and exclude unvalidated algorithmic pseudo-labels from trusted training targets.

## Requirements

- 64-bit Python (the recorded Windows benchmark used Python 3.14.4; use a version supported by the installed dependencies), NumPy, Pillow, Cython, setuptools and scikit-image (`python -m pip install -r requirements-test.txt`).
- Java JDK 11 or later (`java`, `javac` on PATH).
- Native C++17: VS 2022 MSVC x64 with Windows SDK, or GCC on Linux. Default Windows compiler is the previously used MSVC 14.34.31933; `--msvc-cl` overrides it. The script initializes `vcvars64.bat` and records the environment. The Python extension is built in an isolated directory.
- Rust stable (`rustc` on PATH), no third-party Rust dependencies.
- .NET SDK 7.0, C# 11 (no external NuGet dependencies). The project explicitly disables SDK default compile items, preventing NETSDK1022.
- A 64-bit machine with sufficient RAM and free disk space. Java heap defaults to 4g, configurable via `--java-heap 6g`. Full-size photo timings may be substantial. No SIMD feature requirement is added by this test kit.

## Windows commands

Extract the archive and open PowerShell in the top-level `AdaptivePhotometricNormalization` folder. Use a fresh extraction rather than overwriting prior test kits.

```powershell
python -m pip install -r requirements-test.txt
python run_all_tests.py --quick
python run_all_tests.py --runs 1 --warmup 0
python run_all_tests.py --runs 20 --warmup 5
```

The one-run full suite is recommended before a long benchmark. The last command executes all five engines over all available cases (52 with the optional city image; otherwise 51): up to 260 scenario combinations, 5,200 timed calls plus 1,300 warmups. For the AED/ANR 100-run protocol use `--runs 100 --warmup 30` (26,000 measurements and 7,800 warmups). That protocol can take considerably longer on full-resolution JPEGs. The batch file `run_all_tests.bat` accepts the same arguments. Linux defaults to `g++`.

Other examples:

```powershell
python run_all_tests.py --engines cpp --quick
python run_all_tests.py --engines csharp --runs 1 --warmup 0 --skip-real
python run_all_tests.py --real-only --runs 3 --warmup 1
python run_all_tests.py --case microstructure__partial_clipping --case forest --runs 1 --warmup 0
python run_all_tests.py --full-maps --runs 1 --warmup 0
```

`--quick` uses one synthetic clean control by default, one warmup and two timed calls. Explicit `--case` selects exact manifest IDs and can be repeated. `--skip-real` skips the three supplied photographs. `--timeout` controls per-case process timeout (default 7200 seconds). `--cpp-compiler` can select a different compiler. On Windows, the full MSVC `cl.exe` path can be passed via `--cpp-compiler` or `--msvc-cl` with `--cpp-compiler msvc`.

## Dataset

48 procedural synthetic RGB cases (4 reference scenes × 12 degradations) at 256×256, plus one RGBA alpha-preservation control. The 12 conditions are clean control, illumination gradient, hard shadow, soft shadow, color cast, mixed illuminants, vignetting, glare proxy, partial clipping, full clipping, low-light Poisson–Gaussian noise, and combined degradation. The four scenes are a synthetic color chart (not a calibrated physical ColorChecker), geometry with black/white surfaces, fine texture and 1–5-pixel microstructures. `generate_dataset.py` regenerates the synthetic fixtures with fixed seed 20261201. The synthetic clipping truth arrays distinguish pre-encoding saturation from observed RGB8 values. These are simplified stress tests, not a complete optical simulator or physical diffuser ground truth.

Two real JPEGs are included unchanged: forest (2048×1365) and glow_outdoor (1920×1275). City (2048×2048) was tested locally but is optional and omitted from public distribution pending license verification. They are processed at original supplied resolution; all engines receive the same decoded interleaved RGB bytes. No paired reference is available. JPEG is treated as sRGB; no claim is made that the inverse sRGB transfer function recovers raw scene radiance. See `dataset/real/ATTRIBUTION.md` for provenance and license verification limitations.

## Evidence and metrics

The orchestrator creates `APN_AllLanguages_TestResults_<timestamp>.zip` in the kit root, even when a supported build or test error occurs. The results include:

- Original case manifest, environment, source/input hashes, per-engine build and run logs, errors, and SHA-256 file manifest.
- PNG RGB/RGBA outputs, full-resolution uint8 status bitmasks and validity masks; estimated illuminant, airlight, noise, and polarizer strength.
- Four FP32 diagnostic maps (illumination, transmission, gain, rollback alpha) in losslessly compressed NumPy NPZ for synthetic cases. Real images retain explicitly labelled downsampled map previews unless `--full-maps` is supplied; statistics and parity are always computed on full maps before disposal. NPZ is a test evidence format, not the planned OpenEXR production format.
- Raw timing samples and benchmark CSV (median, mean, p95, min/max). Timed scope is the full diagnostic API, including output allocations. Python timing also includes Cython-to-NumPy map copies. File I/O and metric computation are excluded; each case uses a new process. These are implementation timings, not pure language speed rankings.
- PSNR, MAE, local-window SSIM, mean/p95 CIEDE2000 on synthetic references, and observable-region PSNR/color error. PSNR is null for exact matches (infinite). Global illuminant angular error is computed for the known uniform synthetic color cast only. Fixed-threshold gradient recall/precision, reversal and Laplacian energy ratios are explicitly labelled proxies, not AED or validated subpixel/microtexture metrology. Real JPEGs receive no-reference diagnostics, not fabricated PSNR or SSIM.
- Channel clipping flag checks against the supplied implementation thresholds (>=254 and all channels <=2 for underexposure), new encoded clipping, changes to fully clipped RGB, class distributions, alpha preservation, finite and range checks for maps.
- Java-referenced output conformance: exact output, maximum 8-bit channel error, fraction >1, mean absolute error, diagnostic map float tolerances and mask mismatches. No equivalence claim is made if Java is missing. A one-code-value RGB8 tolerance does not imply FP32 equivalence.

`contract_pass` only covers basic API/diagnostic invariants. It does **not** establish physical or perceptual quality; quality flags and the complete reference metrics must be examined separately. The test kit does not automatically reject results by the proposed scientific APN targets, which require a validated measurement protocol. A successful executable can still produce a poor image.


## Release packaging verification

After relocating the repository sources, a Linux smoke test rebuilt Java, GCC C++ and Python/Cython and passed all three basic contract checks for the color-chart clean control. Both non-Java outputs were within one U8 code value of Java. The known clean-control quality flag remained present in all three engines. Rust and C# were not rebuilt in the packaging environment; the Windows evidence predates the path-only adjustments.

## License and public evidence

Software: [Apache License 2.0](LICENSE). Photographs: see [attribution and CC0 terms](dataset/real/ATTRIBUTION.md). City image and its raster/map outputs are withheld pending license confirmation; its numerical benchmark records remain. Original local build/run logs are withheld for privacy. The original result hashes and omissions list are retained. All public files are covered by the new `SHA256SUMS`. See [results documentation](results/README.md).
