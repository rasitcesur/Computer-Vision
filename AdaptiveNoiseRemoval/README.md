# Adaptive Noise Removal (ANR)

**v1.0.0 — public research release** | Apache-2.0 (software) | Java · C++17 · Python/Cython · Rust · C#

ANR is a deterministic, structure-gated image denoising engine inspired by the Adaptive Edge Detection (AED) project's adaptive noise analysis and structural preservation. It combines selective impulse removal, multiscale noise estimation and directional heteroscedastic Wiener filtering with a residual-based rollback mechanism. It is intended for research and industrial machine vision, where preserving small geometric features can be as important as suppressing noise.

## Highlights

- 8-bit, 16-bit and normalized float32 image APIs; grayscale and RGB planar processing.
- Optional RGB/YCbCr conversion with stronger chroma smoothing.
- Laplacian-MAD noise estimation, multiscale correlation correction and a Poisson-Gaussian noise model.
- Structure tensor, orientation, coherence, edge, texture, ridge and impulse confidence maps.
- Selective adaptive median filtering, directional Wiener filtering and structure-gated fusion.
- Residual gradient/autocorrelation verification, local rollback and bounded iterations.
- Optional noise-aware CLAHE and adaptive sharpening, **disabled by default**.
- Reusable workspace buffers and SIMD paths in native implementations. Python wraps the C++ core rather than reimplementing it.

## Processing pipeline

```mermaid
flowchart TD
    A[RGB or grayscale input] --> B[Normalize and optionally convert to YCbCr]
    B --> C[Proxy pre-cleaning and noise estimation]
    C --> D[Structure tensor and confidence maps]
    D --> E[Selective adaptive median]
    E --> F[Directional heteroscedastic Wiener]
    F --> G[Structure-gated fusion]
    G --> H[Residual verification and local rollback]
    H --> I[Optional CLAHE and sharpening]
    I --> J[Denoised image and diagnostics]
```

The local noise model uses `variance = a * mean + b` for the Poisson-Gaussian component. The structure-gated fusion modifies a pre-cleaned pixel toward the filtered candidate with a locally varying weight. Residual verification reduces intervention when the removed signal appears structurally coherent. These are heuristic confidence scores, not calibrated probabilities. The shared analysis context is an integration interface; the current ANR package does not require the separate AED library.

## Validation status

Version 1.0.0 is a release and documentation update of the validated algorithm sources. The historical Windows test sessions were run with the original v0.1.0 test kits; the source algorithms, fixture bytes, measured results and historical session identifiers are preserved without relabeling those runs as new measurements.

The two submitted Windows sessions dated 2026-11-30 contain **145 completed cases (29 per implementation)**. Each case declares 30 warm-up calls and 100 measured calls: 4,350 warm-ups and 14,500 measured calls in total. Native C++ retains all 2,900 individual latency samples; the other four implementations retain case medians and diagnostic records, not individual samples. All 145 output hashes, shapes, quality metrics and cross-language differences were independently checked. The native C++ build log reports exit code 0; its submitted reproduction sources match the packaged C++ algorithm source byte-for-byte.

| Implementation | Windows cases | Within one 8-bit intensity level of Java |
|---|---:|---:|
| Java | 29/29 | 29/29 |
| Native C++ | 29/29 | 29/29 |
| Python/Cython | 29/29 | 29/29 |
| Rust | 29/29 | 29/29 |
| C# | 29/29 | 29/29 |

### Quality results — synthetic dataset

Arithmetic means across the same 28 clean/noisy pairs per implementation. All measurements refer to quantized 8-bit RGB output. Global SSIM is a whole-image, channel-averaged statistic, **not** the standard sliding-window SSIM implementation.

| Engine | Input PSNR | Output PSNR | Gain | Global SSIM before → after | Improved cases |
|---|---:|---:|---:|---:|---:|
| Java | 23.60 dB | 29.89 dB | +6.29 dB | 0.96788 → 0.99101 | 24/28 |
| Native C++ | 23.60 dB | 29.89 dB | +6.29 dB | 0.96788 → 0.99101 | 24/28 |
| C# | 23.60 dB | 29.89 dB | +6.29 dB | 0.96788 → 0.99101 | 24/28 |
| Python/Cython | 23.60 dB | 29.89 dB | +6.29 dB | 0.96788 → 0.99101 | 24/28 |
| Rust | 23.60 dB | 29.89 dB | +6.29 dB | 0.96788 → 0.99101 | 24/28 |

Mean absolute error decreases from approximately 8.779 to 4.939 intensity levels. Mean PSNR gain by noise model (Java):

| Noise model | Mean PSNR gain |
|---|---:|
| Salt-and-pepper (3% nominal) | +13.41 dB |
| Salt-and-pepper (1% nominal) | +12.47 dB |
| Mixed | +7.44 dB |
| Poisson-Gaussian | +4.36 dB |
| Gaussian (sigma 18) | +3.17 dB |
| Speckle | +2.62 dB |
| Gaussian (sigma 8) | +0.55 dB |

**Limitations:** the slanted-edge cases with low Gaussian, high Gaussian, low salt-and-pepper and speckle noise lose PSNR (approximately -8.71, -2.69, -0.58 and -3.78 dB). Strong structural preservation is a design objective, not a demonstrated guarantee. No clean-image, standard denoising dataset or external baseline comparison is available in this run. The flower image has no matched clean reference in the kit, so no ground-truth PSNR/SSIM is claimed for it.

### Cross-language agreement

| Comparison | Exact RGB equality | Maximum absolute channel difference | Maximum per-image MAE |
|---|---:|---:|---:|
| Native C++ vs. Java | 4/29 | 1 intensity level | 0.000966390 |
| Python/Cython vs. Java | 4/29 | 1 intensity level | 0.000961304 |
| Rust vs. Java | 4/29 | 1 intensity level | 0.000956217 |
| C# vs. Java | 6/29 | 1 intensity level | 0.000239054 |

All 116 non-reference comparisons meet a one-level tolerance on the 0–255 scale. This is near-equivalence of quantized RGB outputs, **not bitwise equivalence of FP32 buffers**. See [combined parity data](results/parity_vs_java.csv).

### Runtime — submitted Windows sessions

| Engine | Median of 28 synthetic case medians (256 × 256) | Flower (1365 × 2048) median |
|---|---:|---:|
| Rust | 54.38 ms | 2,312.91 ms |
| Python/Cython | 65.37 ms | 2,725.09 ms |
| Native C++ | 65.53 ms | 1,852.32 ms |
| C# | 92.31 ms | 4,344.26 ms |
| Java | 246.23 ms | 12,020.64 ms |

Rust has the lowest synthetic-suite median; native C++ has the lowest flower median. These are descriptive implementation timings, not general language-speed claims. Java, Rust, C# and native C++ use engine-internal diagnostic time; Python measures the wrapper call including output conversion. The four-language session and native C++ session were separate runs, and hardware/compilers were not recorded in the four-language archive. The native C++ session records Windows 11, Intel64 Family 6 Model 140 Stepping 1, MSVC 19.34.31937 x64, `/O2 /arch:AVX2`, and the upper-middle sample median convention. See [results](results/README.md) for provenance and measurement limitations.

## Repository layout

```text
AdaptiveNoiseRemoval/
├── C++/              # Native core
├── CSharp/           # Managed implementation
├── Java/             # Reference implementation
├── Python/           # Cython binding and C++ core
├── Rust/             # Native Rust implementation
├── dataset/          # Clean, noisy and real fixtures; manifest
├── tests/            # Executable language-specific runners
├── results/          # Latest Windows evidence and independent audit
├── reference/        # Hash-pinned Java output manifest
├── run_cpp_tests.py  # Native-only benchmark with raw timing samples
├── run_cpp_tests.bat
├── metrics.py
├── run_all_tests.py
├── run_all_tests.bat
├── README.md
├── LICENSE
├── VERSION
└── SHA256SUMS
```

## Build and test

Python 3.10+, JDK 11+ (`java`, `javac`), C++17 compiler, Rust/Cargo and .NET SDK 7 for the existing C# test target. The current C++ and Python build settings require x86-64 AVX2/FMA-capable hardware. C# has a runtime SIMD check. .NET 7 is out of support; it is retained here for compatibility with the existing test host, and migration to a supported .NET release should be validated separately.

```powershell
python -m pip install -r requirements-test.txt
python run_all_tests.py --quick --skip-real --cpp-compiler auto
```

On Windows, the harness can initialize the known Visual Studio 2022 Community MSVC 14.34.31933 x64 toolset automatically when present. To select it explicitly:

```powershell
python run_all_tests.py --engines cpp csharp --quick --skip-real --cpp-compiler msvc
```

To use another MSVC installation, supply `--msvc-cl "C:\path\to\cl.exe"`; the selected compiler path must end in `bin\Hostx64\x64\cl.exe`. C# uses the installed SDK compiler. For the full suite:

```powershell
python run_all_tests.py --warmup 30 --runs 100 --cpp-compiler auto
```

Use `--engines java python rust` to select a subset, `--synthetic-limit 1` for one synthetic case, or `--skip-real` to omit the large flower image. The updated runner records build and per-case logs, continues on ordinary build/case failures, creates a timestamped result ZIP in the project root and returns a nonzero exit code if any requested build or case fails. New evidence is stored separately under `results/runs/`.

### Native C++ only

The dedicated runner uses frozen Java outputs from the latest four-language session and records every measured latency. It does not require Java, Rust or .NET to be installed.

```powershell
python run_cpp_tests.py --quick
python run_cpp_tests.py --warmup 30 --runs 100
```

Use `--cpp-compiler g++` on Linux, or `--msvc-cl` to specify a different MSVC path on Windows. New archives and run directories are separate from the published evidence.

### Python example

From the repository root:

```bash
cd Python
python setup.py build_ext --inplace
```

```python
import numpy as np
from PIL import Image
from anr_wrapper import AdaptiveNoiseRemoval

image = np.asarray(Image.open('../dataset/real/flower_iso1600.ppm').convert('RGB'))
engine = AdaptiveNoiseRemoval(export_diagnostic_maps=True)
result = engine.process(image)
output = np.clip(np.rint(result['denoised'] * 255), 0, 255).astype(np.uint8)
Image.fromarray(output).save('denoised.png')
print(result['diagnostics'])
```

See the language-specific runners in `tests/` for native examples. Inputs should have valid dimensions and a supported channel count; this research release has not undergone exhaustive invalid-input or memory-safety testing.

## Research roadmap

- Extend validation beyond the completed default-mode Windows suite: deterministic repeatability, FP32 agreement, grayscale/16-bit/float input and optional enhancements.
- Investigate low-noise slanted-edge degradation and improve the structural rollback criterion.
- Add clean-image identity checks, standard local SSIM, edge localization error, noise variance and texture retention measures.
- Compare against median, bilateral, guided, NLM and BM3D baselines on independent datasets.
- Profile kernels, validate SIMD numerical tolerances and measure memory consumption and latency distributions.

## License and attribution

Software, project documentation, test scripts and synthetic fixtures are distributed under [Apache License 2.0](LICENSE), subject to the project owner's licensing rights. The third-party flower photograph and its denoised derivatives are separately licensed **CC BY-SA 3.0**, not Apache-2.0. Author: HuttyMcphoo; see [image attribution](dataset/real/ATTRIBUTION.md) for the source, modification description and license links. Keep these attribution and license notices when redistributing.

Contributions and reproducible benchmark reports are welcome. All five implementations have completed the current Windows benchmark suite. This remains a research release, not a production qualification.
