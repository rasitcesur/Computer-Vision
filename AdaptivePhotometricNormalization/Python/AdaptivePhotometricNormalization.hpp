/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace zermind::apn {

// Physical status bitmask flags
constexpr uint8_t BIT_R_CLIPPED     = 1u << 0;
constexpr uint8_t BIT_G_CLIPPED     = 1u << 1;
constexpr uint8_t BIT_B_CLIPPED     = 1u << 2;
constexpr uint8_t BIT_UNDEREXPOSED  = 1u << 3;
constexpr uint8_t BIT_RECONSTRUCTED = 1u << 4;
constexpr uint8_t BIT_LOW_CONF      = 1u << 5;
constexpr uint8_t BIT_ROLLBACK      = 1u << 6;
constexpr uint8_t BIT_INVALID       = 1u << 7;

// Information Validity classes V0..V5
constexpr uint8_t V0_VALID_MEASURED = 0;
constexpr uint8_t V2_CORRECTED      = 2;
constexpr uint8_t V3_RECONSTRUCTED  = 3;
constexpr uint8_t V4_UNCERTAIN      = 4;
constexpr uint8_t V5_INVALID        = 5;

/**
 * Physical safety bounds for APN v1.0.0.
 * All scene-dependent thresholds are computed automatically per image.
 */
struct ApnConfig {
    /// Upper physical limit for shadow lift gain.
    float max_shadow_gain = 4.0f;
    /// Limited virtual polarizer strength [0..0.60] to gently reduce veiling glare.
    float max_polarizer_strength = 0.22f;
    /// Conservative minimum transmission floor to prevent noise/color blow-up.
    float min_transmission = 0.65f;
    /// Minimum linear target illumination floor for dark-dominant scenes.
    float min_target_linear_luminance = 0.14f;
    /// Gentle highlight attenuation strength in bright areas [0..0.5].
    float bright_attenuation_strength = 0.14f;
    /// Subtle local detail boost in bright non-clipped areas.
    float bright_detail_boost = 0.12f;
    /// Hue-invariant OKLab chroma damping in active glare transition zones [0..0.5].
    float transition_chroma_damping = 0.25f;
    /// Maximum allowed OKLab hue drift (degrees) before CGA rollback triggers.
    float max_hue_drift_deg = 12.0f;
    /// Number of RIBD-FGS separable tridiagonal iterations.
    int fgs_iterations = 3;
};

/**
 * Diagnostic container holding the normalized image buffer and physical maps.
 * Pixel layout is interleaved RGB (channels == 3) or RGBA (channels == 4), row-major.
 */
struct ApnResult {
    int width = 0;
    int height = 0;
    int channels = 3;

    std::vector<uint8_t> normalized_image;
    std::vector<float> illumination_map;
    std::vector<float> transmission_map;
    std::vector<float> gain_map;
    std::vector<float> rollback_alpha_map;
    std::vector<uint8_t> status_bitmask;
    std::vector<uint8_t> validity_class;

    float estimated_sigma = 0.0f;
    std::array<float, 3> estimated_illuminant = {1.0f, 1.0f, 1.0f};
    std::array<float, 3> estimated_airlight = {1.0f, 1.0f, 1.0f};
    float applied_polarizer_strength = 0.0f;
};

/**
 * Adaptive Photometric Normalization (APN) v1.0.0.
 *
 * Conservative, physics-aware photometric normalization featuring:
 * - Homogeneous-block texture-immune noise estimation
 * - Consensus-weighted BISR white balance with highlight-core fade
 * - Highlight-only limited virtual polarizer (Dark Channel + Guided Filter r=40)
 * - FP64 RIBD-FGS illumination solver
 * - C1-continuous shadow-to-highlight blending with channel-aware mid-tone dead-zone
 * - Wide guided gain smoothing (r=72) & extended OKLab chromatic mid-point blending (r=72)
 * - Constraint-Gated Acceptance (CGA) with box-smoothed rollback alpha (r=6)
 */
class AdaptivePhotometricNormalization {
public:
    explicit AdaptivePhotometricNormalization(const ApnConfig& config = ApnConfig()) noexcept;

    /**
     * Normalizes an interleaved 8-bit RGB or RGBA image buffer and writes to output_buf.
     * output_buf must be pre-allocated with size >= width * height * channels.
     * Safe to call inside Cython `nogil` blocks (no exceptions thrown on valid inputs).
     */
    void normalize(const uint8_t* input_buf,
                   uint8_t* output_buf,
                   int width,
                   int height,
                   int channels) const;

    /**
     * Convenience overload returning a newly allocated normalized image buffer.
     */
    std::vector<uint8_t> normalize(const uint8_t* input_buf,
                                   int width,
                                   int height,
                                   int channels) const;

    /**
     * Runs the full APN v1.0.0 pipeline and returns both the normalized image and physical maps.
     */
    ApnResult normalizeWithDiagnostics(const uint8_t* input_buf,
                                       int width,
                                       int height,
                                       int channels) const;

    /**
     * Prints a concise diagnostic summary of validity classes, bitmask ratios,
     * polarizer activity, and gain distribution to stdout.
     */
    static void printDiagnostics(const ApnResult& res);

    const ApnConfig& config() const noexcept { return config_; }

private:
    ApnConfig config_;

    // Internal pipeline helpers
    static float estimateHomogeneousBlockNoise(const float* y,
                                               const uint8_t* bitmask,
                                               int w, int h);

    static std::array<float, 3> estimateIlluminantBISR(const float* r,
                                                       const float* g,
                                                       const float* b,
                                                       const float* y,
                                                       const uint8_t* bitmask,
                                                       int w, int h);

    static void reconstructPartialHighlights(float* r, float* g, float* b,
                                             uint8_t* bitmask, uint8_t* validity,
                                             int w, int h);

    static float applyLimitedVirtualPolarizer(const float* r, const float* g, const float* b,
                                              const float* y, const uint8_t* bitmask,
                                              float* out_r, float* out_g, float* out_b, float* out_y,
                                              float* trans_out, std::array<float, 3>& airlight_out,
                                              float* scratch, float* acc_row,
                                              int w, int h, float max_omega, float t_min);

    static std::vector<float> solveRibdFgsIllumination(const float* log_lum,
                                                       const float* log_u,
                                                       const float* log_v,
                                                       float* reflectance_edge_out,
                                                       int w, int h,
                                                       float noise_floor,
                                                       int iterations);

    static float estimateAdaptiveTargetLogIllumination(const float* illum_log,
                                                       const uint8_t* bitmask,
                                                       int n,
                                                       float min_target_linear);

    static std::vector<float> applyConstraintGatedRollback(const float* safe_r,
                                                           const float* safe_g,
                                                           const float* safe_b,
                                                           const float* cand_r,
                                                           const float* cand_g,
                                                           const float* cand_b,
                                                           const float* reflectance_edge,
                                                           const float* local_var_y,
                                                           float residual_sigma,
                                                           float sigma_allowed,
                                                           float max_hue_drift_rad,
                                                           uint8_t* bitmask,
                                                           float* out_r,
                                                           float* out_g,
                                                           float* out_b,
                                                           int w, int h);

    // Spatial & color-space utilities
    static void computeLocalMeanVar(const float* src, float* mean_out, float* var_out,
                                    float* scratch, float* acc_row, int w, int h, int radius);
    static void boxSum2D(const float* src, float* tmp, float* acc_row, float* dst,
                         int w, int h, int radius);
    static void minFilter2D(const float* src, float* tmp, float* dst, int w, int h, int radius);
    static void guidedFilterGray(const float* guide, const float* src, float* dst,
                                 float* scratch, float* acc_row,
                                 int w, int h, int radius, float eps);

    static void linearRgbToOklab(float r, float g, float b, float out_lab[3]) noexcept;
    static void oklabToLinearRgb(float L, float a, float b, float out_rgb[3]) noexcept;
    static void mapToSrgbGamutOklab(float r, float g, float b, float out_rgb[3]) noexcept;
};

} // namespace zermind::apn