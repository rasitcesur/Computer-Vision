# Test dataset

Four synthetic RGB references (256 × 256): color ramp, fine texture, geometric shapes, and slanted edge. Each has seven seeded noise variants (NumPy default_rng seed 42 in the original generation): Gaussian standard deviations 8 and 18 on the 0–255 scale; salt-and-pepper nominal sampling rates 1% and 3% (locations sampled with replacement); Poisson-Gaussian peak 35 and read sigma 6; multiplicative speckle sigma 0.08; mixed Gaussian sigma 10 plus 1.5% nominal impulse sampling. Values were clipped and quantized to uint8. `manifest.json` maps clean and noisy images. The stored PPM bytes are the canonical inputs.

The real ISO 1600 flower has no paired clean reference in this dataset. Do not calculate ground-truth PSNR/SSIM for it. See `real/ATTRIBUTION.md` for its separate license. Synthetic images and project-created test files are distributed under Apache-2.0.
