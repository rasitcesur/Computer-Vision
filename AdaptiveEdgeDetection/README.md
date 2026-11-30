# Adaptive Edge Detection (AED) — v1.0.0

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Version](https://img.shields.io/badge/version-1.0.0-blue)

A multi-channel, spatially adaptive, Canny-inspired edge detection algorithm for natural and industrial computer vision. AED combines image-dependent parameter estimation, occupancy-gated local signal-to-noise normalization, subpixel localization, multiscale support and topology-aware contour refinement. The project welcomes research and engineering contributions to improve accuracy, numerical consistency and execution efficiency.

## Features and architecture

- Automatic noise estimation and resolution-dependent Gaussian smoothing, with canonical resolution exponent 0.42.
- Multi-channel color gradients, interpolated non-maximum suppression, surround suppression, phase fusion and optional Steger-inspired ridge detection.
- Adaptive or global thresholding, angular hysteresis, gap linking, junction refinement and thinning.
- Flat binary maps, packed one-bit output and subpixel coordinates; reusable working buffers.
- Java reference implementation, native C++17, Python/Cython sharing the C++ core, and a Rust library with standard and `no_std` math configurations. The Rust library uses `alloc`; `no_std` is not a claim of allocation-free or bare-metal operation.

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

This initial public release (v1.0.0) uses only the current Windows validation run dated 2026-11-30. The validated source was tested under the internal candidate label `1.0.1-candidate`; original build identifiers are retained in the evidence. Only release metadata was renumbered; detector source and timing measurements are unchanged. All five configurations compiled and passed all 100 functional tests. The 100 binary outputs were independently checked for equality against the same-run Java outputs, matching recorded SHA-256 hashes, edge counts and raw-sample medians. All comparisons had zero differing pixels and IoU 1.0 (including the empty-map convention). Java self-comparisons account for 20 of the 100; 80 compare other configurations to Java.

| Implementation | Functional tests | Exact Java match |
|---|---:|---:|
| Java | 20/20 | Reference |
| C++17 / MSVC | 20/20 | 20/20 |
| Python / Cython | 20/20 | 20/20 |
| Rust | 20/20 | 20/20 |
| Rust `no_std` | 20/20 | 20/20 |

Five RGB fixtures (constant 129×95, step 129×95, storm 626×416, ridges 321×241, large mixed 1025×769), four modes (adaptive/global with ridge detection off/on), 30 warm-ups and 100 measured iterations each: 10,000 timing samples. Constant yields zero edges and step yields 95. The runners check deterministic output, packed/flat agreement and finite subpixel coordinates; exact binary parity does not establish equal subpixel coordinates or ground-truth accuracy.

### Same-host median latency (ms)

| Image | Mode | Java | C++ | Python | Rust | Rust `no_std` | Edge pixels |
|---|---|---:|---:|---:|---:|---:|---:|
| photo | adaptive | 70.75 | 59.48 | 58.94 | **41.98** | 43.39 | 20648 |
| photo | global | 71.06 | 46.23 | 46.00 | **35.96** | 49.91 | 11517 |
| photo | adaptive_ridge | 78.45 | 80.96 | 59.91 | **44.11** | 44.22 | 20649 |
| photo | global_ridge | 62.06 | 55.46 | 54.36 | **40.17** | 67.76 | 11656 |
| large_mixed | adaptive | 225.13 | 181.47 | 182.55 | **136.54** | 155.46 | 21687 |
| large_mixed | global | 238.54 | 169.03 | 176.44 | **120.19** | 120.97 | 5858 |
| large_mixed | adaptive_ridge | 278.61 | 215.11 | 211.10 | **149.19** | 151.86 | 21687 |
| large_mixed | global_ridge | 315.85 | 201.66 | 195.74 | 144.91 | **140.23** | 5858 |

A Rust configuration had the lowest median in every image/mode pair: standard math in ten and `no_std` in ten. This is a host-specific observation, not a universal language ranking. See [all results](results/README.md), [benchmark CSV](results/windows/benchmark.csv), [parity CSV](results/windows/parity.csv) and [raw samples](results/windows/report.json).

**Environment:** Windows 11 x64 build 26300, Intel64 Family 6 Model 140 Stepping 1, 8 logical CPUs, OpenJDK 17.0.12, MSVC 14.34.31933, Python 3.14.4, NumPy 2.5.4, OpenCV 4.14.0 (test harness, one thread), Rust/Cargo 1.98.1, LLVM 22.1.8. Rust release uses opt-level 3, fat LTO, one codegen unit, target-cpu=native. MSVC native C++ uses /O2 /fp:strict; Python uses its Cython/MSVC build including /O2 /Oi /Ot /fp:strict. Timing measures detector API calls, excluding file I/O, process startup and verification. Java uses BufferedImage, C++ and Rust native views, Python wrapper and output copy. Sequential runs and different compiler optimizations limit direct language-level conclusions.

### Example — synthetic ridges

| Input | Adaptive edges | Overlay |
|---|---|---|
| ![Input](images/ridges.png) | ![Edges](results/windows/cases/ridges/rust_adaptive.png) | ![Overlay](results/windows/cases/ridges/rust_adaptive_overlay.png) |

## Build and test

Install 64-bit Python, JDK 17+, stable Rust/Cargo and a C++17 compiler. Windows requires the Visual Studio C++ workload and Windows SDK for the Python extension. Linux requires g++.

```sh
python -m pip install -r requirements-test.txt
```

Windows quick check:

```powershell
python run_all_tests.py --quick --no-std --cpp-compiler msvc --warmup 3 --runs 5
```

Full public benchmark (four synthetic fixtures, four modes, five configurations; 80 cases):

```powershell
python run_all_tests.py --native --no-std --cpp-compiler msvc --warmup 30 --runs 100
```

The default Windows compiler is the tested VS 2022 Community MSVC 14.34.31933 x64 toolset. The runner initializes the matching SDK environment. Override with `--msvc-cl "C:\path\to\cl.exe"`. Linux: omit the compiler option or use `--cpp-compiler gcc`. Omit `--native` for portable builds. `run_all_tests.bat` provides the Windows full command. Use `--engines java cpp python` for a partial run. Each run writes a result ZIP containing logs, raw samples, maps, source snapshots and reports, normally even on build failure.

The storm photo and derivatives are excluded from public distribution because redistribution rights are unverified. Its current numeric results and sanitized logs are included. To repeat the full 100-case benchmark, merge the separately supplied private fixture/reference files and add `--include-photo` to the full command. Current Java maps, not earlier runs, are frozen as regression references.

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

## Repository layout

- `Java/`, `C++/`, `Python/`, `Rust/`: current source code and build files.
- `tests/`: test runners and additional API/robustness tests.
- `fixtures/`, `images/`, `reference/`: synthetic RGB data, PNGs, current reference maps and integrity manifest.
- `results/`: current Windows measurements, logs, maps, overlays and comparison evidence.
- `run_all_tests.py`: reproducible build/test/report orchestration.

## Research and contributions

Current evidence establishes functional reproducibility and binary parity on these fixtures only. Further work includes labeled boundary benchmarks (BSDS500), subpixel localization error, noise/contrast stress tests, ablation studies, profiling, SIMD optimization and ARM/embedded validation. See [CONTRIBUTING.md](CONTRIBUTING.md). No universal accuracy or real-time deadline guarantee is claimed.

## License

[Apache License 2.0](LICENSE), SPDX `Apache-2.0`, permits commercial use, modification and redistribution subject to its terms, including patent and notice provisions. Third-party dependencies retain their own licenses. No rights are granted to the optional photograph or derivatives. Publication assumes the rights holder is authorized to license the source and project-authored assets.
