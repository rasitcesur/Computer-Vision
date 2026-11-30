#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace anr {

// ============================================================================
// 1. Memory and Image Data Structures (SIMD / SoA Friendly)
// ============================================================================

/// 64-byte (AVX-512 / cache-line) aligned contiguous float32 buffer.
struct AlignedBuffer {
    float* data = nullptr;
    std::size_t size = 0;
    std::size_t capacity = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(std::size_t count);
    ~AlignedBuffer();

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;

    void resize(std::size_t count);
    void zero();
};

/// Lightweight non-owning view over external raw image data.
template <typename T>
struct ImageView {
    const T* data = nullptr;
    int width = 0;
    int height = 0;
    int channels = 1;       // 1: Grayscale, 3: RGB
    int stride_elems = 0;   // Number of elements per row (0 means width * channels)
};

/// Internal [0.0, 1.0] normalized planar (SoA) image representation.
struct PlanarImage {
    int width = 0;
    int height = 0;
    int channels = 1;
    std::vector<AlignedBuffer> planes; // Grayscale: [Y], RGB: [Y, Cb, Cr] or [R, G, B]

    void allocate(int w, int h, int c);
};

// ============================================================================
// 2. Configuration Parameters (Suitable for Automatic Parameter-Free Operation)
// ============================================================================

struct NoiseEstimationConfig {
    bool enable_multiscale_correlation = true;  // Demosaicing correlation correction
    bool enable_poisson_gaussian = true;        // sigma_n^2(mu) = a * mu + b
    int local_window_radius = 2;                // 5x5 local window
};

struct StructuralConfig {
    bool use_proxy_preclean = true;             // Fast impulse pre-cleaning for the analysis branch
    float weight_edge = 1.0f;                   // w_e
    float weight_texture = 0.85f;               // w_t
    float weight_ridge = 1.0f;                  // w_r
};

struct RollbackConfig {
    bool enabled = true;
    int window_radius = 2;                      // O(1) box-filter radius (5x5)
    float tau_grad = 0.30f;                     // Gradient correlation threshold
    float tau_auto = 0.25f;                     // Autocorrelation threshold
    float c_grad = 0.5f;                        // Gradient noise floor coefficient
    float c_auto = 0.5f;                        // Autocorrelation noise floor coefficient
    float max_rollback_gamma = 0.85f;           // Maximum rollback ratio
    float sharpness_exp_p = 1.5f;               // Transition sharpness exponent (1.5 -> L * sqrt(L))
    int max_iterations = 2;                     // Maximum number of adaptive iterations
    float stop_leakage_ratio = 0.01f;           // Early stop criterion (1% pixel ratio)
};

struct EnhancementConfig {
    // Disabled by default for safety in industrial geometric measurement workflows.
    bool enable_noise_aware_clahe = false;
    float clahe_max_clip_limit = 3.0f;
    float clahe_noise_sensitivity_k = 4.0f;

    bool enable_adaptive_sharpening = false;
    float sharpening_max_gain = 0.60f;
    bool clamp_local_extrema = true;            // Prevent overshoot / halo artifacts
};

struct Config {
    bool process_in_ycbcr = true;               // Luminance / chrominance separation for RGB input
    float chroma_smoothing_boost = 1.25f;       // Additional smoothing multiplier for chrominance channels
    bool export_diagnostic_maps = false;        // Export N, E, T, R, and rollback diagnostic maps

    NoiseEstimationConfig noise;
    StructuralConfig structure;
    RollbackConfig rollback;
    EnhancementConfig enhancement;
};

// ============================================================================
// 3. Shared Analysis Core Reusable Between AED and ANR
// ============================================================================

struct ConfidenceMaps {
    AlignedBuffer noise;        // N(x,y) in [0, 1]
    AlignedBuffer edge;         // E(x,y) in [0, 1]
    AlignedBuffer texture;      // T(x,y) in [0, 1]
    AlignedBuffer ridge;        // R(x,y) in [0, 1]
    AlignedBuffer impulse_mask; // M_imp(x,y) in [0, 1]
};

struct StructureTensorMaps {
    AlignedBuffer grad_x;
    AlignedBuffer grad_y;
    AlignedBuffer orientation;  // Edge / structure orientation angle (radians)
    AlignedBuffer tangent_x;    // -sin(orientation), precomputed for the AVX2 hot path
    AlignedBuffer tangent_y;    //  cos(orientation), precomputed for the AVX2 hot path
    AlignedBuffer coherence;    // Anisotropy / directional coherence in [0, 1]
};

/// Shared intermediate context that prevents recomputation between AED and ANR.
struct ImageAnalysisCore {
    int width = 0;
    int height = 0;
    bool is_populated = false;

    AlignedBuffer local_mean;
    AlignedBuffer local_var;
    AlignedBuffer local_sigma_n2;   // Local noise variance (including Poisson-Gaussian model)

    StructureTensorMaps tensor;
    ConfidenceMaps confidence;

    // Noise model summaries
    float global_sigma_n = 0.0f;
    float poisson_a = 0.0f;         // Shot-noise slope
    float gaussian_b = 0.0f;        // Read-noise intercept
    float baseline_autocorr_rho0 = 0.0f;

    void allocate(int w, int h);
};

// ============================================================================
// 4. Output and Diagnostics Structures
// ============================================================================

struct Diagnostics {
    float estimated_global_sigma = 0.0f;
    float poisson_a = 0.0f;
    float gaussian_b = 0.0f;
    float baseline_autocorr_rho0 = 0.0f;
    float impulse_pixel_ratio = 0.0f;
    float rollback_pixel_ratio = 0.0f;
    int iterations_executed = 0;
    double elapsed_ms = 0.0;
};

struct Result {
    PlanarImage denoised;           // [0.0, 1.0] normalized output
    Diagnostics diagnostics;

    // Populated when Config::export_diagnostic_maps == true
    AlignedBuffer noise_map;
    AlignedBuffer rollback_beta_map;
    ConfidenceMaps confidence_maps;
};

// ============================================================================
// 5. Main Class: AdaptiveNoiseRemoval (ANR)
// ============================================================================

class AdaptiveNoiseRemoval {
public:
    explicit AdaptiveNoiseRemoval(const Config& config = Config{});
    ~AdaptiveNoiseRemoval();

    AdaptiveNoiseRemoval(const AdaptiveNoiseRemoval&) = delete;
    AdaptiveNoiseRemoval& operator=(const AdaptiveNoiseRemoval&) = delete;
    AdaptiveNoiseRemoval(AdaptiveNoiseRemoval&&) noexcept;
    AdaptiveNoiseRemoval& operator=(AdaptiveNoiseRemoval&&) noexcept;

    // --- Configuration ---
    void setConfig(const Config& config);
    [[nodiscard]] const Config& config() const noexcept;

    // --- Main Processing API (8-bit, 16-bit, and float32 inputs) ---
    [[nodiscard]] Result process(const ImageView<std::uint8_t>& input);
    [[nodiscard]] Result process(const ImageView<std::uint16_t>& input,
                                 std::uint16_t max_value = 65535);
    [[nodiscard]] Result process(const ImageView<float>& input);

    /// For shared computation reuse with AED:
    /// If `shared_core.is_populated == true`, gradient and structural analysis
    /// are not recomputed; otherwise ANR populates the core and leaves it ready for AED.
    [[nodiscard]] Result processWithCore(const ImageView<float>& input,
                                         ImageAnalysisCore& shared_core);

    /// Runs only the noise and structural analysis stage (no filtering).
    void analyzeOnly(const ImageView<float>& input, ImageAnalysisCore& core);

private:
    struct Workspace;
    Config config_;
    std::unique_ptr<Workspace> ws_;

    // --- 1. Input Preparation and Color Space ---
    void normalizeToPlanar(const ImageView<float>& input, PlanarImage& out);
    void convertRgbToYcbcr(PlanarImage& img);
    void convertYcbcrToRgb(PlanarImage& img);

    // --- 2. Proxy Pre-Cleaning for the Analysis Branch ---
    void buildAnalysisProxy(const AlignedBuffer& src_y, AlignedBuffer& proxy_y,
                            int w, int h);

    // --- 3. Adaptive Noise Estimation (Multiscale Laplacian-MAD + Poisson-Gaussian) ---
    void estimateNoiseStatistics(const AlignedBuffer& src_y,
                                 ImageAnalysisCore& core);
    void estimatePoissonGaussianParams(const AlignedBuffer& src_y,
                                       ImageAnalysisCore& core);

    // --- 4. AED-Based Structural Analysis and Confidence Maps (N, E, T, R) ---
    void computeStructuralConfidence(const AlignedBuffer& proxy_y,
                                     ImageAnalysisCore& core);

    // --- 5. Selective Adaptive Median (Impulse Removal) ---
    void detectAndFilterImpulse(const AlignedBuffer& src,
                                AlignedBuffer& impulse_filtered,
                                ImageAnalysisCore& core);

    // --- 6. Directional Adaptive Smoothing & Heteroscedastic Wiener (AVX2) ---
    void applyDirectionalWiener(const AlignedBuffer& src,
                                const ImageAnalysisCore& core,
                                AlignedBuffer& smoothed_out,
                                float strength_scale);

    // --- 7. Structure-Gated Fusion: I_out = I + lambda * (F - I) ---
    void applyStructureGatedFusion(const AlignedBuffer& orig,
                                   const AlignedBuffer& filtered,
                                   const ImageAnalysisCore& core,
                                   AlignedBuffer& lambda_map,
                                   AlignedBuffer& denoised_out,
                                   float strength_scale);

    // --- 8. Residual Noise Verification & O(1) Local Rollback ---
    float verifyAndRollback(const AlignedBuffer& orig,
                            const AlignedBuffer& denoised,
                            const ImageAnalysisCore& core,
                            AlignedBuffer& lambda_map,
                            AlignedBuffer& beta_map,
                            AlignedBuffer& out_final);

    // --- 9. Optional Enhancements ---
    void applyNoiseAwareClahe(AlignedBuffer& y_plane,
                              const ImageAnalysisCore& core);
    void applyAdaptiveSharpening(AlignedBuffer& y_plane,
                                 const ImageAnalysisCore& core);

    // --- Helper O(1) SIMD Kernels ---
    void boxSum2D(const AlignedBuffer& src, AlignedBuffer& tmp,
                  AlignedBuffer& dst, int w, int h, int radius);
};

} // namespace anr