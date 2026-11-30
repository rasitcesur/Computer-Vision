# Adaptive Edge Detection (AED) — v1.0.0

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Version](https://img.shields.io/badge/version-1.0.0-blue)

A multi-channel, spatially adaptive, Canny-inspired edge detection algorithm for natural and industrial computer vision. AED combines image-dependent parameter estimation, occupancy-gated local signal-to-noise normalization, subpixel localization, multiscale support and topology-aware contour refinement. The project welcomes research and engineering contributions to improve accuracy, numerical consistency and execution efficiency.

## Features and architecture

- Automatic noise estimation and resolution-dependent Gaussian smoothing, with canonical resolution exponent 0.42.
- Multi-channel color gradients, interpolated non-maximum suppression, surround suppression, phase fusion and optional Steger-inspired ridge detection.
- Adaptive or global thresholding, angular hysteresis, gap linking, junction refinement and thinning.
- Flat binary maps, packed one-bit output and subpixel coordinates; reusable working buffers.
- Java reference implementation, native C++17, Python/Cython sharing the C++ core, a Rust library with standard and `no_std` math configurations, and an independent managed C# implementation (C# 11 / .NET 7). The Rust library uses `alloc`; `no_std` is not a claim of allocation-free or bare-metal operation.

```mermaid
flowchart TD
 A[RGB or grayscale input] --> B[Image statistics and Gaussian derivatives]
 B --> C[Color gradients and non-maximum suppression]
 C --> D[Multiscale support and optional ridges]
 D --> E[Adaptive SNR or global thresholding]
 E --> F[Hysteresis and topology refinement]
 F --> G[Binary map and subpixel coordinates]
```

## Validation

The current v1.0.0 source set includes the validated C# port. The Windows validation run `20261130_095529_669502` (2026-11-30) supersedes the earlier benchmark. All six configurations built successfully, and all 120 functional cases passed. The C# build reported zero warnings and zero errors. Independent offline verification of the uploaded binary maps confirmed identical outputs against both same-run Java and frozen Java references, including matching SHA-256, edge counts, and medians recomputed from the recorded raw samples. All comparisons had zero differing pixels and IoU 1.0 (including the empty-map convention). The total includes 20 Java self-comparisons and 100 comparisons of other configurations against Java.

| Implementation | Functional tests | Exact Java match |
|---|---:|---:|
| Java | 20/20 | Reference |
| C++17 / MSVC | 20/20 | 20/20 |
| Python / Cython | 20/20 | 20/20 |
| Rust | 20/20 | 20/20 |
| Rust `no_std` | 20/20 | 20/20 |
| C# / .NET 7 | 20/20 | 20/20 |

Five RGB fixtures (constant 129×95, step 129×95, storm 626×416, ridges 321×241, large mixed 1025×769), four modes (adaptive/global with ridge detection off/on), 30 warm-ups and 100 measured iterations each: 12,000 timing samples. Constant yields zero edges and step yields 95. The C# runner verifies deterministic output, packed/flat agreement, finite subpixel coordinates at edge pixels, row padding and agreement among packed RGB, RGB24 and padded RGB24 inputs. Exact binary parity does not establish equal subpixel coordinates or ground-truth accuracy.

### Same-host median latency (ms)

| Image | Mode | Java | C++ | Python | Rust | Rust `no_std` | C# | Edge pixels |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| photo | adaptive | 84.42 | 69.34 | 102.23 | 52.30 | **48.00** | 125.51 | 20648 |
| photo | global | 77.09 | 58.78 | 71.81 | **48.30** | 49.39 | 108.86 | 11517 |
| photo | adaptive_ridge | 94.10 | 132.69 | 75.19 | **59.68** | 77.73 | 124.75 | 20649 |
| photo | global_ridge | 94.15 | 73.02 | 121.88 | **53.63** | 232.00 | 181.05 | 11656 |
| large_mixed | adaptive | 268.85 | 215.17 | 237.47 | **164.81** | 326.35 | 541.96 | 21687 |
| large_mixed | global | 315.14 | 214.21 | 239.01 | **165.62** | 169.44 | 442.67 | 5858 |
| large_mixed | adaptive_ridge | 435.78 | 293.16 | 290.65 | **241.16** | 277.42 | 484.44 | 21687 |
| large_mixed | global_ridge | 587.75 | 313.20 | 328.50 | 230.68 | **154.82** | 412.88 | 5858 |

A Rust configuration had the lowest median in all 20 image/mode pairs: standard math in six and `no_std` in fourteen. C# is functionally equivalent in this suite but has higher latency than the fastest native implementation. These are host-specific observations, not universal language rankings. See [all results](results/README.md), [benchmark CSV](results/windows/benchmark.csv), [parity CSV](results/windows/parity.csv) and [raw samples](results/windows/report.json).

**Environment:** Windows 11 x64 build 26300, Intel64 Family 6 Model 140 Stepping 1, 8 logical CPUs, Python 3.14.4, NumPy 2.5.4, OpenCV 4.14.0 (test harness, one thread), MSVC 14.34.31933, .NET SDK 7.0.101 / runtime 7.0.1, Visual Studio Roslyn 4.4.0-6.22580.4, C# 11. See `results/windows/logs/` for Java and Rust toolchain versions. Rust release uses opt-level 3, fat LTO, one codegen unit and target-cpu=native. MSVC C++ uses /O2 /fp:strict; Python uses its Cython/MSVC build. C# uses Release optimization with DOTNET_TieredCompilation=0 and preconverted packed RGB int[] input. Timing measures detector calls, excluding file I/O, process startup and verification. Java uses BufferedImage, C++ and Rust native views, Python wrapper and output copy. Sequential runs, input adapters, JIT behavior, compiler flags and system load limit direct language-level conclusions.

### Example — synthetic ridges

| Input | Adaptive edges | Overlay |
|---|---|---|
| ![Input](images/ridges.png) | ![Edges](results/windows/cases/ridges/rust_adaptive.png) | ![Overlay](results/windows/cases/ridges/rust_adaptive_overlay.png) |

## Build and test

Install 64-bit Python, JDK 17+, stable Rust/Cargo, a C++17 compiler and a .NET SDK with the .NET 7 targeting pack/runtime for the tested C# configuration. .NET 7 is out of support; it is retained for benchmark reproducibility, not recommended for new production deployments. A supported target requires separate validation. Windows requires the Visual Studio C++ workload and Windows SDK for the Python extension. Linux requires g++.

```sh
python -m pip install -r requirements-test.txt
```

Windows quick check:

```powershell
python run_all_tests.py --quick --no-std --cpp-compiler msvc --warmup 3 --runs 5
```

Full public benchmark (four synthetic fixtures, four modes, six configurations; 96 cases):

```powershell
python run_all_tests.py --native --no-std --cpp-compiler msvc --warmup 30 --runs 100
```

The default Windows compiler is the tested VS 2022 Community MSVC 14.34.31933 x64 toolset. The runner initializes the matching SDK environment. Override with `--msvc-cl "C:\path\to\cl.exe"`. Linux: omit the compiler option or use `--cpp-compiler gcc`. Omit `--native` for portable builds. `run_all_tests.bat` provides the Windows full command. Use `--engines java csharp` for a C# parity run. The Windows C# default is VS 2022 Community Roslyn (`csc.exe`); override with `--csc-path` or use `--csharp-compiler sdk` for the SDK compiler. On Linux the SDK compiler is selected automatically. The public batch files skip the optional photo unless `--include-photo` is supplied. Each run writes a result ZIP containing logs, raw samples, maps, source snapshots and reports, normally even on build failure.

The storm photo and derivatives are excluded from public distribution because redistribution rights are unverified. Its current numeric results and sanitized logs are included. To repeat the full 120-case benchmark, merge the separately supplied private fixture/reference files and add `--include-photo` to the full command. The frozen Java maps are unchanged and were revalidated by the current run.

### Manual build and usage

Java (default package):

```sh
mkdir -p .build
javac -d .build Java/AdaptiveEdgeDetection.java tests/EdgeDetectionTest.java
java -cp .build EdgeDetectionTest 129 95 fixtures/step.rgb step-java.bin adaptive 3 5
```

C++ (GCC):

```sh
g++ -std=c++17 -O3 -ffp-contract=off -I C++ tests/test_cpp.cpp C++/AdaptiveEdgeDetection.cpp -o aed-cpp
./aed-cpp 129 95 fixtures/step.rgb step-cpp.bin adaptive 3 5
```

Python (in `Python/`, initialized MSVC environment on Windows):

```sh
python setup.py build_ext --inplace
```

```python
import numpy as np
from PIL import Image
from adaptive_edge import PyAdaptiveEdgeDetection
rgb = np.asarray(Image.open('../images/ridges.png').convert('RGB'))
edges = PyAdaptiveEdgeDetection().applyCanny(rgb, 'RGB', copy=True)
Image.fromarray(edges * 255).save('edges.png')
```

Rust (repository root):

```sh
cargo build --release --offline --manifest-path Rust/Cargo.toml
cargo build --release --offline --no-default-features --manifest-path Rust/Cargo.toml
cargo run --release --offline --manifest-path Rust/Cargo.toml -- 129 95 fixtures/step.rgb step-rust.bin adaptive 3 5
```

Both Rust math configurations use the same library source; the test executable uses std. See [Rust runner](Rust/src/main.rs) for ImageView usage. No external Cargo dependencies are required.

### C# (independent managed implementation)

```powershell
dotnet build CSharp/Aed.csproj -c Release
python run_all_tests.py --engines java csharp --quick --warmup 3 --runs 5
```

```csharp
using Aed;
// rgb24 is a byte[] with 3 bytes per pixel, in RGB order.
var detector = new AdaptiveEdgeDetection();
detector.setSpatialAdaptation(true);
detector.setRidgeDetection(false);
byte[] packed = detector.ApplyRgb24(rgb24, width, height).ToArray();
byte[] flat = detector.GetFlatEdgeMap().ToArray();
```

The library can also accept packed RGB `int[]` via `ApplyCanny`. Returned spans borrow internal storage; copy them before another detector call if persistent output is needed. See [C# source](CSharp/AdaptiveEdgeDetection.cs) and [test runner](tests/CSharp/Program.cs). No external NuGet dependencies are required. `NuGet.Config` clears package sources for the offline test build; the target framework pack must already be installed.

## Repository layout

- `Java/`, `C++/`, `Python/`, `Rust/`, `CSharp/`: current source code and build files.
- `tests/` (including `tests/CSharp/`): test runners and additional API/robustness tests.
- `fixtures/`, `images/`, `reference/`: synthetic RGB data, PNGs, current reference maps and integrity manifest.
- `results/`: current Windows measurements, logs, maps, overlays and comparison evidence.
- `run_all_tests.py`: reproducible build/test/report orchestration.

## Research and contributions

Current evidence establishes functional reproducibility and binary parity on these fixtures only. Further work includes labeled boundary benchmarks (BSDS500), subpixel localization error, noise/contrast stress tests, ablation studies, profiling, SIMD optimization and ARM/embedded validation. See [CONTRIBUTING.md](CONTRIBUTING.md). No universal accuracy or real-time deadline guarantee is claimed.

## License

[Apache License 2.0](LICENSE), SPDX `Apache-2.0`, permits commercial use, modification and redistribution subject to its terms, including patent and notice provisions. Third-party dependencies retain their own licenses. No rights are granted to the optional photograph or derivatives. Publication assumes the rights holder is authorized to license the source and project-authored assets.
