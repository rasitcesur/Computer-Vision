/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#include "AdaptivePhotometricNormalization.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace zermind::apn {

namespace {

constexpr float EPS_NUM = 1e-6f;
constexpr float NORM_LAP = 0.67449f * 4.472135955f; // 0.67449 * sqrt(20)
constexpr float PI_F = 3.14159265358979323846f;

inline float clampf(float v, float lo, float hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline int clampi(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float smoothstep(float edge0, float edge1, float x) noexcept {
    float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float srgbToLinear(float s) noexcept {
    return (s <= 0.04045f) ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
}

inline float linearToSrgb(float l) noexcept {
    return (l <= 0.0031308f) ? (l * 12.92f) : (1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f);
}

inline std::array<float, 3> normalizeVec3(float x, float y, float z) noexcept {
    float norm = std::sqrt(x * x + y * y + z * z) + EPS_NUM;
    return {x / norm, y / norm, z / norm};
}

inline double angularErrorDeg(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
    float dot = clampf(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0f, 1.0f);
    return std::acos(static_cast<double>(dot)) * (180.0 / 3.14159265358979323846);
}

} // namespace

// ============================================================================
// Public API
// ============================================================================

AdaptivePhotometricNormalization::AdaptivePhotometricNormalization(const ApnConfig& config) noexcept
    : config_(config) {}

void AdaptivePhotometricNormalization::normalize(const uint8_t* input_buf,
                                                 uint8_t* output_buf,
                                                 int width,
                                                 int height,
                                                 int channels) const {
    if (!input_buf || !output_buf || width <= 0 || height <= 0 || (channels != 3 && channels != 4)) {
        throw std::invalid_argument("Invalid image buffer or dimensions (expected RGB or RGBA).");
    }
    ApnResult res = normalizeWithDiagnostics(input_buf, width, height, channels);
    std::memcpy(output_buf, res.normalized_image.data(), res.normalized_image.size());
}

std::vector<uint8_t> AdaptivePhotometricNormalization::normalize(const uint8_t* input_buf,
                                                                 int width,
                                                                 int height,
                                                                 int channels) const {
    return normalizeWithDiagnostics(input_buf, width, height, channels).normalized_image;
}

ApnResult AdaptivePhotometricNormalization::normalizeWithDiagnostics(const uint8_t* input_buf,
                                                                     int width,
                                                                     int height,
                                                                     int channels) const {
    if (!input_buf || width <= 0 || height <= 0 || (channels != 3 && channels != 4)) {
        throw std::invalid_argument("Invalid image buffer or dimensions (expected RGB or RGBA).");
    }

    const int w = width;
    const int h = height;
    const int n = w * h;
    const bool has_alpha = (channels == 4);

    // ------------------------------------------------------------------------
    // 1. Radiometric Input Normalization (sRGB -> Linear FP32 + Clipping)
    // ------------------------------------------------------------------------
    std::vector<float> lin_r(n), lin_g(n), lin_b(n);
    std::vector<uint8_t> alpha_ch;
    if (has_alpha) alpha_ch.resize(n);
    std::vector<uint8_t> bitmask(n, 0);
    std::vector<uint8_t> validity(n, V0_VALID_MEASURED);

    // Precompute 8-bit sRGB -> Linear LUT
    float srgb_lut[256];
    for (int i = 0; i < 256; ++i) {
        srgb_lut[i] = srgbToLinear(static_cast<float>(i) / 255.0f);
    }

    for (int i = 0; i < n; ++i) {
        const int idx = i * channels;
        const uint8_t ir = input_buf[idx];
        const uint8_t ig = input_buf[idx + 1];
        const uint8_t ib = input_buf[idx + 2];
        if (has_alpha) alpha_ch[i] = input_buf[idx + 3];

        uint8_t mask = 0;
        if (ir >= 254) mask |= BIT_R_CLIPPED;
        if (ig >= 254) mask |= BIT_G_CLIPPED;
        if (ib >= 254) mask |= BIT_B_CLIPPED;
        if (ir <= 2 && ig <= 2 && ib <= 2) mask |= BIT_UNDEREXPOSED;
        if ((mask & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) ==
            (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) {
            mask |= BIT_INVALID;
            validity[i] = V5_INVALID;
        }
        bitmask[i] = mask;

        lin_r[i] = srgb_lut[ir];
        lin_g[i] = srgb_lut[ig];
        lin_b[i] = srgb_lut[ib];
    }

    std::vector<float> lum_y(n);
    for (int i = 0; i < n; ++i) {
        lum_y[i] = 0.2126f * lin_r[i] + 0.7152f * lin_g[i] + 0.0722f * lin_b[i];
    }

    // ------------------------------------------------------------------------
    // 2. Homogeneous-Block Noise Estimation & Local Statistics
    // ------------------------------------------------------------------------
    const float global_sigma = estimateHomogeneousBlockNoise(lum_y.data(), bitmask.data(), w, h);
    const float noise_floor = std::max(1e-4f, global_sigma);

    std::vector<float> local_mean_y(n), local_var_y(n), scratch(n), acc_row(w);
    computeLocalMeanVar(lum_y.data(), local_mean_y.data(), local_var_y.data(),
                        scratch.data(), acc_row.data(), w, h, 2);

    // ------------------------------------------------------------------------
    // 3. Consensus-Weighted BISR White Balance (with Highlight-Core Fade)
    // ------------------------------------------------------------------------
    const std::array<float, 3> illuminant =
        estimateIlluminantBISR(lin_r.data(), lin_g.data(), lin_b.data(), lum_y.data(), bitmask.data(), w, h);

    float wb_gain_r = 1.0f / std::max(0.25f, illuminant[0]);
    float wb_gain_g = 1.0f / std::max(0.25f, illuminant[1]);
    float wb_gain_b = 1.0f / std::max(0.25f, illuminant[2]);
    const float wb_norm = 0.2126f * wb_gain_r + 0.7152f * wb_gain_g + 0.0722f * wb_gain_b;
    wb_gain_r = clampf(wb_gain_r / wb_norm, 0.65f, 1.55f);
    wb_gain_g = clampf(wb_gain_g / wb_norm, 0.65f, 1.55f);
    wb_gain_b = clampf(wb_gain_b / wb_norm, 0.65f, 1.55f);

    std::vector<float> wb_r(n), wb_g(n), wb_b(n), wb_y(n);
    for (int i = 0; i < n; ++i) {
        const float min_c = std::min(lin_r[i], std::min(lin_g[i], lin_b[i]));
        const float wb_fade = 1.0f - smoothstep(0.85f, 0.99f, min_c);
        const float eff_r = 1.0f + wb_fade * (wb_gain_r - 1.0f);
        const float eff_g = 1.0f + wb_fade * (wb_gain_g - 1.0f);
        const float eff_b = 1.0f + wb_fade * (wb_gain_b - 1.0f);

        wb_r[i] = lin_r[i] * eff_r;
        wb_g[i] = lin_g[i] * eff_g;
        wb_b[i] = lin_b[i] * eff_b;
        wb_y[i] = 0.2126f * wb_r[i] + 0.7152f * wb_g[i] + 0.0722f * wb_b[i];
    }

    const float wb_noise_scale = std::max(wb_gain_r, std::max(wb_gain_g, wb_gain_b));
    const float residual_sigma = global_sigma * wb_noise_scale;

    // ------------------------------------------------------------------------
    // 4. Smooth Conditional Partial Highlight Reconstruction
    // ------------------------------------------------------------------------
    reconstructPartialHighlights(wb_r.data(), wb_g.data(), wb_b.data(),
                                 bitmask.data(), validity.data(), w, h);

    // ------------------------------------------------------------------------
    // 5. Highlight-Only Limited Virtual Polarizer (0.60 -> 0.90)
    // ------------------------------------------------------------------------
    std::array<float, 3> airlight = {1.0f, 1.0f, 1.0f};
    std::vector<float> transmission(n), pol_r(n), pol_g(n), pol_b(n), pol_y(n);

    const float applied_omega = applyLimitedVirtualPolarizer(
        wb_r.data(), wb_g.data(), wb_b.data(), wb_y.data(), bitmask.data(),
        pol_r.data(), pol_g.data(), pol_b.data(), pol_y.data(),
        transmission.data(), airlight, scratch.data(), acc_row.data(),
        w, h, config_.max_polarizer_strength, config_.min_transmission);

    // ------------------------------------------------------------------------
    // 6. RIBD-FGS Illumination Solver (FP64 Tridiagonal Thomas Passes)
    // ------------------------------------------------------------------------
    std::vector<float> log_lum(n), log_u(n), log_v(n);
    const float log_eps = std::max(1e-4f, 0.5f * noise_floor);
    for (int i = 0; i < n; ++i) {
        log_lum[i] = std::log(pol_y[i] + log_eps);
        log_u[i] = std::log((pol_r[i] + log_eps) / (pol_g[i] + log_eps));
        log_v[i] = std::log((pol_b[i] + log_eps) / (pol_g[i] + log_eps));
    }

    std::vector<float> reflectance_edge(n, 0.0f);
    std::vector<float> illumination_log = solveRibdFgsIllumination(
        log_lum.data(), log_u.data(), log_v.data(), reflectance_edge.data(),
        w, h, noise_floor, config_.fgs_iterations);

    const float target_log_illum = estimateAdaptiveTargetLogIllumination(
        illumination_log.data(), bitmask.data(), n, config_.min_target_linear_luminance);

    // ------------------------------------------------------------------------
    // 7. C1-Continuous Shadow-to-Highlight Blending + Wide Guided Gain
    //    Smoothing + Extended OKLab Chromatic Mid-Point Blending
    // ------------------------------------------------------------------------
    std::vector<float> raw_gain(n), gain_map(n), cand_r(n), cand_g(n), cand_b(n);
    const float sigma_allowed = std::max(0.025f, 3.0f * residual_sigma);

    // Pass 7a: Compute per-pixel base gain
    for (int i = 0; i < n; ++i) {
        const float t = transmission[i];
        const float local_sigma = residual_sigma / (t + EPS_NUM);
        const float local_var_floor = local_sigma * local_sigma;
        const float black_start = 2.0f * local_sigma;
        const float black_span = std::max(0.004f, 8.0f * local_sigma);

        const float delta_illum = target_log_illum - illumination_log[i];
        const float smooth_illum = std::exp(illumination_log[i]);

        // 1. Shadow lift gain with extended, channel-aware mid-tone fade (0.01 -> 0.40)
        float g_shadow = 1.0f;
        if (delta_illum > -0.25f) {
            const float g_target = std::exp(std::max(0.0f, delta_illum));
            const float snr_term = local_sigma / (pol_y[i] + log_eps);
            const float g_snr = 1.0f + (g_target - 1.0f) / (1.0f + 1.2f * snr_term);
            const float g_noise = sigma_allowed / (local_sigma + EPS_NUM);
            const float g_raw = std::max(1.0f, std::min(std::min(g_snr, g_noise), config_.max_shadow_gain));

            const float lum_weight = clampf((pol_y[i] - black_start) / black_span, 0.0f, 1.0f);
            const float texture_signal = std::max(0.0f, local_var_y[i] - 2.0f * local_var_floor);
            const float texture_weight = clampf(texture_signal / (6.0f * local_var_floor + 1e-6f), 0.0f, 1.0f);
            const float black_weight = std::max(lum_weight, texture_weight);

            g_shadow = 1.0f + black_weight * (g_raw - 1.0f);
            const float max_c = std::max(pol_r[i], std::max(pol_g[i], pol_b[i]));
            const float g_headroom = 0.98f / (max_c + EPS_NUM);
            g_shadow = std::min(g_shadow, std::max(1.0f, g_headroom));

            const float shadow_signal = std::max(smooth_illum, 0.65f * max_c);
            const float shadow_env = 1.0f - smoothstep(0.01f, 0.40f, shadow_signal);
            g_shadow = 1.0f + shadow_env * (g_shadow - 1.0f);
        }

        // 2. Highlight-only base attenuation (0.55 -> 0.85 on smooth_illum)
        float g_bright = 1.0f;
        if (delta_illum < 0.25f) {
            const float excess_log = std::max(0.0f, -delta_illum);
            const float min_c = std::min(lin_r[i], std::min(lin_g[i], lin_b[i]));
            const float core_fade = smoothstep(0.70f, 0.98f, min_c);

            const float glare_atten = std::exp(-config_.bright_attenuation_strength * clampf(excess_log, 0.0f, 1.4f));
            g_bright = clampf(glare_atten, 0.80f, 1.0f);
            g_bright = g_bright + core_fade * (1.0f - g_bright);

            const float bright_env = smoothstep(0.55f, 0.85f, smooth_illum);
            g_bright = 1.0f + bright_env * (g_bright - 1.0f);
        }

        const float bright_mix = smoothstep(-0.25f, 0.25f, -delta_illum);
        raw_gain[i] = g_shadow + bright_mix * (g_bright - g_shadow);
    }

    // Pass 7b: Wide-radius (72) edge-aware Guided Filter gain smoothing
    guidedFilterGray(pol_y.data(), raw_gain.data(), gain_map.data(),
                     scratch.data(), acc_row.data(), w, h, 72, 4e-2f);

    // Pass 7c: Apply smoothed gain, bright-area detail clarity, and collect OKLab channels
    std::vector<float> cand_l(n), cand_a(n), cand_b_ok(n);
    float lab_buf[3];
    float rgb_buf[3];

    for (int i = 0; i < n; ++i) {
        const float t = transmission[i];
        const float smooth_illum = std::exp(illumination_log[i]);
        float g_eff = clampf(gain_map[i], 0.78f, config_.max_shadow_gain);

        if (smooth_illum > 0.55f) {
            const float min_c = std::min(lin_r[i], std::min(lin_g[i], lin_b[i]));
            const float core_fade = smoothstep(0.70f, 0.98f, min_c);
            const float bright_env = smoothstep(0.55f, 0.85f, smooth_illum);
            const float detail_log = log_lum[i] - illumination_log[i];
            const float detail_clarity = std::exp(
                config_.bright_detail_boost * bright_env * (1.0f - core_fade) * clampf(detail_log, -0.5f, 0.5f));
            g_eff *= detail_clarity;
        }

        if (g_eff > 1.0f) {
            const float max_c = std::max(pol_r[i], std::max(pol_g[i], pol_b[i]));
            const float g_headroom = 0.98f / (max_c + EPS_NUM);
            g_eff = std::min(g_eff, std::max(1.0f, g_headroom));
        }

        const float nr = pol_r[i] * g_eff;
        const float ng = pol_g[i] * g_eff;
        const float nb = pol_b[i] * g_eff;

        linearRgbToOklab(std::max(0.0f, nr), std::max(0.0f, ng), std::max(0.0f, nb), lab_buf);

        const float glare_active = smoothstep(0.01f, 0.12f, 1.0f - t);
        const float total_gain = g_eff / (t + EPS_NUM);
        if (glare_active > 0.001f && total_gain > 1.15f && config_.transition_chroma_damping > 0.0f) {
            const float chroma = std::sqrt(lab_buf[1] * lab_buf[1] + lab_buf[2] * lab_buf[2]);
            const float chroma_weight = smoothstep(0.08f, 0.22f, chroma);
            if (chroma_weight > 0.001f) {
                const float gain_excess = clampf(total_gain - 1.15f, 0.0f, 2.5f);
                const float chroma_scale =
                    1.0f / (1.0f + config_.transition_chroma_damping * glare_active * gain_excess * chroma_weight);
                lab_buf[1] *= chroma_scale;
                lab_buf[2] *= chroma_scale;
            }
        }

        cand_l[i] = lab_buf[0];
        cand_a[i] = lab_buf[1];
        cand_b_ok[i] = lab_buf[2];
        gain_map[i] = g_eff;

        if ((std::abs(g_eff - 1.0f) > 0.05f || t < 0.94f) && validity[i] == V0_VALID_MEASURED) {
            validity[i] = V2_CORRECTED;
        }
    }

    // Pass 7d: Extended OKLab (a, b) Chromatic Mid-Point Blending (0.01 -> 0.50, r=72)
    std::vector<float> smooth_a(n), smooth_b(n);
    guidedFilterGray(cand_l.data(), cand_a.data(), smooth_a.data(),
                     scratch.data(), acc_row.data(), w, h, 72, 4e-2f);
    guidedFilterGray(cand_l.data(), cand_b_ok.data(), smooth_b.data(),
                     scratch.data(), acc_row.data(), w, h, 72, 4e-2f);

    for (int i = 0; i < n; ++i) {
        const float smooth_illum = std::exp(illumination_log[i]);
        const float u = smoothstep(0.01f, 0.50f, smooth_illum);
        const float trans_weight = 4.0f * u * (1.0f - u);
        const float chroma_blend = 0.85f * trans_weight;

        const float final_a = cand_a[i] + chroma_blend * (smooth_a[i] - cand_a[i]);
        const float final_b = cand_b_ok[i] + chroma_blend * (smooth_b[i] - cand_b_ok[i]);

        oklabToLinearRgb(cand_l[i], final_a, final_b, rgb_buf);
        float nr = rgb_buf[0], ng = rgb_buf[1], nb = rgb_buf[2];

        if (nr > 1.0f || ng > 1.0f || nb > 1.0f || nr < 0.0f || ng < 0.0f || nb < 0.0f) {
            mapToSrgbGamutOklab(nr, ng, nb, rgb_buf);
            nr = rgb_buf[0];
            ng = rgb_buf[1];
            nb = rgb_buf[2];
        }

        cand_r[i] = nr;
        cand_g[i] = ng;
        cand_b[i] = nb;
    }

    // ------------------------------------------------------------------------
    // 8. Constraint-Gated Acceptance (CGA) & Box-Smoothed Photometric Rollback
    // ------------------------------------------------------------------------
    std::vector<float> out_r(n), out_g(n), out_b(n);
    std::vector<float> alpha_map = applyConstraintGatedRollback(
        pol_r.data(), pol_g.data(), pol_b.data(),
        cand_r.data(), cand_g.data(), cand_b.data(),
        reflectance_edge.data(), local_var_y.data(),
        residual_sigma, sigma_allowed,
        config_.max_hue_drift_deg * (PI_F / 180.0f),
        bitmask.data(), out_r.data(), out_g.data(), out_b.data(), w, h);

    // ------------------------------------------------------------------------
    // 9. Linear FP32 -> sRGB Interleaved Buffer Output
    // ------------------------------------------------------------------------
    ApnResult res;
    res.width = w;
    res.height = h;
    res.channels = channels;
    res.normalized_image.resize(static_cast<size_t>(n) * channels);

    for (int i = 0; i < n; ++i) {
        const int idx = i * channels;
        res.normalized_image[idx]     = static_cast<uint8_t>(clampi(static_cast<int>(std::lround(linearToSrgb(clampf(out_r[i], 0.0f, 1.0f)) * 255.0f)), 0, 255));
        res.normalized_image[idx + 1] = static_cast<uint8_t>(clampi(static_cast<int>(std::lround(linearToSrgb(clampf(out_g[i], 0.0f, 1.0f)) * 255.0f)), 0, 255));
        res.normalized_image[idx + 2] = static_cast<uint8_t>(clampi(static_cast<int>(std::lround(linearToSrgb(clampf(out_b[i], 0.0f, 1.0f)) * 255.0f)), 0, 255));
        if (has_alpha) {
            res.normalized_image[idx + 3] = alpha_ch[i];
        }
    }

    res.illumination_map.resize(n);
    for (int i = 0; i < n; ++i) {
        res.illumination_map[i] = std::exp(illumination_log[i]);
    }
    res.transmission_map = std::move(transmission);
    res.gain_map = std::move(gain_map);
    res.rollback_alpha_map = std::move(alpha_map);
    res.status_bitmask = std::move(bitmask);
    res.validity_class = std::move(validity);
    res.estimated_sigma = global_sigma;
    res.estimated_illuminant = illuminant;
    res.estimated_airlight = airlight;
    res.applied_polarizer_strength = applied_omega;

    return res;
}

void AdaptivePhotometricNormalization::printDiagnostics(const ApnResult& res) {
    if (res.status_bitmask.empty()) {
        std::printf("ApnResult is empty.\n");
        return;
    }
    const size_t n = res.status_bitmask.size();
    size_t v0 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0;
    size_t rollback_cnt = 0, underexp_cnt = 0, clipped_any_cnt = 0, invalid_cnt = 0, lifted_cnt = 0;

    double gain_sum = 0.0, alpha_sum = 0.0, trans_sum = 0.0;
    float gain_min = std::numeric_limits<float>::max();
    float gain_max = -std::numeric_limits<float>::max();
    constexpr uint8_t clip_any_mask = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;

    for (size_t i = 0; i < n; ++i) {
        switch (res.validity_class[i]) {
            case V0_VALID_MEASURED: ++v0; break;
            case V2_CORRECTED:      ++v2; break;
            case V3_RECONSTRUCTED:  ++v3; break;
            case V4_UNCERTAIN:      ++v4; break;
            case V5_INVALID:        ++v5; break;
            default: break;
        }
        const uint8_t m = res.status_bitmask[i];
        if (m & BIT_ROLLBACK)     ++rollback_cnt;
        if (m & BIT_UNDEREXPOSED) ++underexp_cnt;
        if (m & clip_any_mask)    ++clipped_any_cnt;
        if (m & BIT_INVALID)      ++invalid_cnt;

        const float g = res.gain_map[i];
        gain_sum += g;
        if (g < gain_min) gain_min = g;
        if (g > gain_max) gain_max = g;
        if (g > 1.05f) ++lifted_cnt;

        alpha_sum += res.rollback_alpha_map[i];
        trans_sum += res.transmission_map[i];
    }

    const double pct = 100.0 / static_cast<double>(n);
    std::printf("================ APN v1.0.0 DIAGNOSTICS ================\n");
    std::printf("Resolution          : %d x %d (%zu px)\n", res.width, res.height, n);
    std::printf("Estimated Sigma     : %.5f\n", res.estimated_sigma);
    std::printf("Estimated Illuminant: [%.4f, %.4f, %.4f]\n",
                res.estimated_illuminant[0], res.estimated_illuminant[1], res.estimated_illuminant[2]);
    std::printf("Virtual Polarizer   : omega=%.3f, meanT=%.3f, Airlight=[%.3f, %.3f, %.3f]\n",
                res.applied_polarizer_strength, trans_sum / static_cast<double>(n),
                res.estimated_airlight[0], res.estimated_airlight[1], res.estimated_airlight[2]);
    std::printf("------------------------------------------------------\n");
    std::printf("V0 Valid Measured   : %6.2f%%\n", v0 * pct);
    std::printf("V2 Corrected        : %6.2f%%\n", v2 * pct);
    std::printf("V3 Reconstructed    : %6.2f%%\n", v3 * pct);
    std::printf("V4 Uncertain        : %6.2f%%\n", v4 * pct);
    std::printf("V5 Invalid (Clipped): %6.2f%%\n", v5 * pct);
    std::printf("------------------------------------------------------\n");
    std::printf("BIT_UNDEREXPOSED    : %6.2f%%\n", underexp_cnt * pct);
    std::printf("BIT_CLIPPED (any)   : %6.2f%%\n", clipped_any_cnt * pct);
    std::printf("BIT_INVALID (all 3) : %6.2f%%\n", invalid_cnt * pct);
    std::printf("BIT_ROLLBACK        : %6.2f%% (Mean alpha: %.3f)\n",
                rollback_cnt * pct, alpha_sum / static_cast<double>(n));
    std::printf("------------------------------------------------------\n");
    std::printf("Gain (min/avg/max)  : %.3fx / %.3fx / %.3fx\n",
                gain_min, gain_sum / static_cast<double>(n), gain_max);
    std::printf("Shadow Lifted (>1.05): %6.2f%%\n", lifted_cnt * pct);
    std::printf("======================================================\n");
}

// ============================================================================
// Internal Pipeline Helpers
// ============================================================================

float AdaptivePhotometricNormalization::estimateHomogeneousBlockNoise(
    const float* y, const uint8_t* bitmask, int w, int h) {
    constexpr int block = 16;
    if (w < block * 2 || h < block * 2) return 0.004f;

    const int max_blocks = (w / block) * (h / block);
    std::vector<float> block_var(max_blocks);
    std::vector<float> block_sigma(max_blocks);
    int valid_blocks = 0;
    std::vector<float> lap_buf((block - 2) * (block - 2));

    for (int by = 0; by + block <= h; by += block) {
        for (int bx = 0; bx + block <= w; bx += block) {
            double sum = 0.0, sum2 = 0.0;
            int valid_px = 0;
            for (int r = by; r < by + block; ++r) {
                const int row = r * w;
                for (int c = bx; c < bx + block; ++c) {
                    const int idx = row + c;
                    if (bitmask[idx] & (BIT_INVALID | BIT_UNDEREXPOSED)) continue;
                    const double v = y[idx];
                    sum += v;
                    sum2 += v * v;
                    ++valid_px;
                }
            }
            if (valid_px < (block * block) / 2) continue;
            const double mean = sum / valid_px;
            const double var = std::max(0.0, (sum2 / valid_px) - mean * mean);

            int l_cnt = 0;
            for (int r = by + 1; r < by + block - 1; ++r) {
                const int ru = (r - 1) * w, rc = r * w, rd = (r + 1) * w;
                for (int c = bx + 1; c < bx + block - 1; ++c) {
                    const float lap = y[ru + c] + y[rd + c] + y[rc + c - 1] + y[rc + c + 1] - 4.0f * y[rc + c];
                    lap_buf[l_cnt++] = std::abs(lap);
                }
            }
            std::nth_element(lap_buf.begin(), lap_buf.begin() + l_cnt / 2, lap_buf.begin() + l_cnt);
            block_var[valid_blocks] = static_cast<float>(var);
            block_sigma[valid_blocks] = lap_buf[l_cnt / 2] / NORM_LAP;
            ++valid_blocks;
        }
    }

    if (valid_blocks < 4) return 0.004f;

    std::vector<int> order(valid_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return block_var[a] < block_var[b];
    });

    const int keep = std::max(3, valid_blocks / 5);
    std::vector<float> hom_sigmas(keep);
    for (int i = 0; i < keep; ++i) {
        hom_sigmas[i] = block_sigma[order[i]];
    }
    std::nth_element(hom_sigmas.begin(), hom_sigmas.begin() + keep / 2, hom_sigmas.end());
    return clampf(hom_sigmas[keep / 2], 1e-4f, 0.05f);
}

std::array<float, 3> AdaptivePhotometricNormalization::estimateIlluminantBISR(
    const float* r, const float* g, const float* b,
    const float* y, const uint8_t* bitmask, int w, int h) {
    const int n = w * h;
    double gw_r = 0.0, gw_g = 0.0, gw_b = 0.0;
    double sg_r = 0.0, sg_g = 0.0, sg_b = 0.0;
    int valid_cnt = 0;

    for (int i = 0; i < n; ++i) {
        if (bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED | BIT_UNDEREXPOSED)) {
            continue;
        }
        const double rv = r[i], gv = g[i], bv = b[i];
        gw_r += rv; gw_g += gv; gw_b += bv;
        const double r2 = rv * rv, g2 = gv * gv, b2 = bv * bv;
        sg_r += r2 * r2; sg_g += g2 * g2; sg_b += b2 * b2;
        ++valid_cnt;
    }
    if (valid_cnt < 16) return {1.0f, 1.0f, 1.0f};

    const auto e_gw = normalizeVec3(static_cast<float>(gw_r / valid_cnt),
                                    static_cast<float>(gw_g / valid_cnt),
                                    static_cast<float>(gw_b / valid_cnt));
    const auto e_sg = normalizeVec3(static_cast<float>(std::pow(sg_r / valid_cnt, 0.25)),
                                    static_cast<float>(std::pow(sg_g / valid_cnt, 0.25)),
                                    static_cast<float>(std::pow(sg_b / valid_cnt, 0.25)));

    double ge_r = 0.0, ge_g = 0.0, ge_b = 0.0;
    int ge_cnt = 0;
    for (int row = 1; row < h - 1; row += 2) {
        const int off = row * w;
        for (int col = 1; col < w - 1; col += 2) {
            const int i = off + col;
            if (bitmask[i] & BIT_INVALID) continue;
            ge_r += std::abs(r[i + 1] - r[i - 1]) + std::abs(r[i + w] - r[i - w]);
            ge_g += std::abs(g[i + 1] - g[i - 1]) + std::abs(g[i + w] - g[i - w]);
            ge_b += std::abs(b[i + 1] - b[i - 1]) + std::abs(b[i + w] - b[i - w]);
            ++ge_cnt;
        }
    }
    const auto e_ge = (ge_cnt > 16)
        ? normalizeVec3(static_cast<float>(ge_r), static_cast<float>(ge_g), static_cast<float>(ge_b))
        : e_gw;

    const auto e1 = normalizeVec3(
        0.20f * e_gw[0] + 0.35f * e_sg[0] + 0.45f * e_ge[0],
        0.20f * e_gw[1] + 0.35f * e_sg[1] + 0.45f * e_ge[1],
        0.20f * e_gw[2] + 0.35f * e_sg[2] + 0.45f * e_ge[2]);

    const double spread_deg = std::max(angularErrorDeg(e_gw, e_ge), angularErrorDeg(e_sg, e_ge));
    const float consensus_conf = clampf(static_cast<float>(1.0 - (spread_deg - 3.0) / 12.0), 0.20f, 1.0f);

    const auto neutral = normalizeVec3(1.0f, 1.0f, 1.0f);
    const auto e_damped = normalizeVec3(
        neutral[0] + consensus_conf * (e1[0] - neutral[0]),
        neutral[1] + consensus_conf * (e1[1] - neutral[1]),
        neutral[2] + consensus_conf * (e1[2] - neutral[2]));

    double sp_r = 0.0, sp_g = 0.0, sp_b = 0.0;
    int sp_cnt = 0;
    for (int i = 0; i < n; ++i) {
        if (bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)) continue;
        if (y[i] > 0.72f) {
            sp_r += r[i]; sp_g += g[i]; sp_b += b[i];
            ++sp_cnt;
        }
    }
    if (sp_cnt >= 32) {
        const auto e_spec = normalizeVec3(static_cast<float>(sp_r), static_cast<float>(sp_g), static_cast<float>(sp_b));
        if (angularErrorDeg(e_damped, e_spec) <= 8.0) {
            return normalizeVec3(
                0.75f * e_damped[0] + 0.25f * e_spec[0],
                0.75f * e_damped[1] + 0.25f * e_spec[1],
                0.75f * e_damped[2] + 0.25f * e_spec[2]);
        }
    }
    return e_damped;
}

void AdaptivePhotometricNormalization::reconstructPartialHighlights(
    float* r, float* g, float* b, uint8_t* bitmask, uint8_t* validity, int w, int h) {
    constexpr uint8_t clip_all = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;
    for (int y = 1; y < h - 1; ++y) {
        const int off = y * w;
        for (int x = 1; x < w - 1; ++x) {
            const int i = off + x;
            const uint8_t m = bitmask[i];
            const uint8_t clip_bits = m & clip_all;
            if (clip_bits == 0 || clip_bits == clip_all) continue;

            float rho_r = 0.0f, rho_g = 0.0f, rho_b = 0.0f;
            int support = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int n_off = (y + dy) * w;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int ni = n_off + x + dx;
                    if ((bitmask[ni] & clip_all) == 0) {
                        const float sum = r[ni] + g[ni] + b[ni] + EPS_NUM;
                        rho_r += r[ni] / sum;
                        rho_g += g[ni] / sum;
                        rho_b += b[ni] / sum;
                        ++support;
                    }
                }
            }
            if (support < 3) {
                bitmask[i] = m | BIT_LOW_CONF;
                validity[i] = V4_UNCERTAIN;
                continue;
            }
            rho_r /= support; rho_g /= support; rho_b /= support;
            float num = 0.0f, den = EPS_NUM;
            if (!(clip_bits & BIT_R_CLIPPED)) { num += rho_r * r[i]; den += rho_r * rho_r; }
            if (!(clip_bits & BIT_G_CLIPPED)) { num += rho_g * g[i]; den += rho_g * rho_g; }
            if (!(clip_bits & BIT_B_CLIPPED)) { num += rho_b * b[i]; den += rho_b * rho_b; }
            const float k_hat = num / den;

            const float blend = clampf(0.5f + 0.5f * (static_cast<float>(support - 3) / 5.0f), 0.5f, 1.0f);
            if (clip_bits & BIT_R_CLIPPED) {
                const float est = std::max(r[i], k_hat * rho_r);
                r[i] = r[i] + blend * (est - r[i]);
            }
            if (clip_bits & BIT_G_CLIPPED) {
                const float est = std::max(g[i], k_hat * rho_g);
                g[i] = g[i] + blend * (est - g[i]);
            }
            if (clip_bits & BIT_B_CLIPPED) {
                const float est = std::max(b[i], k_hat * rho_b);
                b[i] = b[i] + blend * (est - b[i]);
            }

            bitmask[i] = m | BIT_RECONSTRUCTED;
            validity[i] = V3_RECONSTRUCTED;
        }
    }
}

float AdaptivePhotometricNormalization::applyLimitedVirtualPolarizer(
    const float* r, const float* g, const float* b, const float* y, const uint8_t* bitmask,
    float* out_r, float* out_g, float* out_b, float* out_y,
    float* trans_out, std::array<float, 3>& airlight_out,
    float* scratch, float* acc_row, int w, int h, float max_omega, float t_min) {
    const int n = w * h;
    const int step = std::max(1, n / 8192);

    std::vector<float> bright_samples;
    bright_samples.reserve((n + step - 1) / step);
    for (int i = 0; i < n; i += step) {
        if (!(bitmask[i] & BIT_INVALID)) {
            bright_samples.push_back(y[i]);
        }
    }

    float thresh_y = 0.70f;
    if (bright_samples.size() > 16) {
        const size_t idx96 = static_cast<size_t>(bright_samples.size() * 0.96);
        std::nth_element(bright_samples.begin(), bright_samples.begin() + idx96, bright_samples.end());
        thresh_y = std::max(0.50f, bright_samples[idx96]);
    }

    double a_r = 0.0, a_g = 0.0, a_b = 0.0;
    int a_cnt = 0;
    for (int i = 0; i < n; ++i) {
        if (!(bitmask[i] & BIT_INVALID) && y[i] >= thresh_y) {
            a_r += r[i]; a_g += g[i]; a_b += b[i];
            ++a_cnt;
        }
    }
    if (a_cnt < 32) {
        std::memcpy(out_r, r, sizeof(float) * n);
        std::memcpy(out_g, g, sizeof(float) * n);
        std::memcpy(out_b, b, sizeof(float) * n);
        std::memcpy(out_y, y, sizeof(float) * n);
        std::fill(trans_out, trans_out + n, 1.0f);
        return 0.0f;
    }

    const float air_r = clampf(static_cast<float>(a_r / a_cnt), 0.35f, 1.0f);
    const float air_g = clampf(static_cast<float>(a_g / a_cnt), 0.35f, 1.0f);
    const float air_b = clampf(static_cast<float>(a_b / a_cnt), 0.35f, 1.0f);
    airlight_out = {air_r, air_g, air_b};

    std::vector<float> min_norm(n);
    for (int i = 0; i < n; ++i) {
        const float nr = r[i] / (air_r + EPS_NUM);
        const float ng = g[i] / (air_g + EPS_NUM);
        const float nb = b[i] / (air_b + EPS_NUM);
        min_norm[i] = std::min(nr, std::min(ng, nb));
    }

    std::vector<float> dark_channel(n);
    minFilter2D(min_norm.data(), scratch, dark_channel.data(), w, h, 5);

    std::vector<float> dc_samples;
    dc_samples.reserve((n + step - 1) / step);
    for (int i = 0; i < n; i += step) {
        dc_samples.push_back(dark_channel[i]);
    }
    const size_t idx90 = static_cast<size_t>(dc_samples.size() * 0.90);
    std::nth_element(dc_samples.begin(), dc_samples.begin() + idx90, dc_samples.end());
    const float dc_p90 = dc_samples[idx90];

    const float glare_presence = smoothstep(0.18f, 0.55f, dc_p90);
    const float omega = max_omega * glare_presence;

    if (omega < 0.02f) {
        std::memcpy(out_r, r, sizeof(float) * n);
        std::memcpy(out_g, g, sizeof(float) * n);
        std::memcpy(out_b, b, sizeof(float) * n);
        std::memcpy(out_y, y, sizeof(float) * n);
        std::fill(trans_out, trans_out + n, 1.0f);
        return 0.0f;
    }

    std::vector<float> t_raw(n);
    for (int i = 0; i < n; ++i) {
        const float bright_mask = smoothstep(0.60f, 0.90f, y[i]);
        t_raw[i] = clampf(1.0f - omega * bright_mask * dark_channel[i], t_min, 1.0f);
    }
    guidedFilterGray(y, t_raw.data(), trans_out, scratch, acc_row, w, h, 40, 1e-2f);

    for (int i = 0; i < n; ++i) {
        const float t = clampf(trans_out[i], t_min, 1.0f);
        trans_out[i] = t;
        const float inv_t = 1.0f / t;
        const float min_c = std::min(r[i], std::min(g[i], b[i]));
        const float core_fade = smoothstep(0.70f, 0.98f, min_c);

        const float jr = std::max(0.0f, (r[i] - air_r) * inv_t + air_r);
        const float jg = std::max(0.0f, (g[i] - air_g) * inv_t + air_g);
        const float jb = std::max(0.0f, (b[i] - air_b) * inv_t + air_b);

        out_r[i] = jr + core_fade * (r[i] - jr);
        out_g[i] = jg + core_fade * (g[i] - jg);
        out_b[i] = jb + core_fade * (b[i] - jb);
        out_y[i] = 0.2126f * out_r[i] + 0.7152f * out_g[i] + 0.0722f * out_b[i];
    }
    return omega;
}

std::vector<float> AdaptivePhotometricNormalization::solveRibdFgsIllumination(
    const float* log_lum, const float* log_u, const float* log_v,
    float* reflectance_edge_out, int w, int h, float noise_floor, int iterations) {
    const int n = w * h;
    std::vector<double> ell(n);
    for (int i = 0; i < n; ++i) ell[i] = static_cast<double>(log_lum[i]);

    for (int y = 1; y < h - 1; ++y) {
        const int off = y * w;
        for (int x = 1; x < w - 1; ++x) {
            const int i = off + x;
            const float dux = log_u[i + 1] - log_u[i - 1], duy = log_u[i + w] - log_u[i - w];
            const float dvx = log_v[i + 1] - log_v[i - 1], dvy = log_v[i + w] - log_v[i - w];
            const float chroma_grad = std::sqrt(dux * dux + duy * duy + dvx * dvx + dvy * dvy);
            reflectance_edge_out[i] = clampf(chroma_grad / (0.18f + noise_floor), 0.0f, 1.0f);
        }
    }

    constexpr double lambda_base = 45.0;
    constexpr double sigma_chroma = 0.12;
    const int iters = std::max(1, iterations);
    const int max_dim = std::max(w, h);
    std::vector<double> c_prime(max_dim), d_prime(max_dim), w_edge(max_dim);

    for (int it = 0; it < iters; ++it) {
        const double lambda = 1.5 * lambda_base * std::pow(4.0, iters - 1 - it)
                              / (std::pow(4.0, iters) - 1.0);

        // Horizontal passes
        for (int y = 0; y < h; ++y) {
            const int off = y * w;
            for (int x = 0; x < w - 1; ++x) {
                const int i = off + x;
                const double d_chroma = std::abs(log_u[i + 1] - log_u[i]) + std::abs(log_v[i + 1] - log_v[i]);
                const double d_lum = std::abs(log_lum[i + 1] - log_lum[i]);
                const double shadow_prob = std::exp(-d_chroma / sigma_chroma) * (1.0 - std::exp(-d_lum / 0.25));
                w_edge[x] = lambda * (1.0 - 0.85 * shadow_prob);
            }
            for (int x = 0; x < w; ++x) {
                const double a = (x > 0) ? -w_edge[x - 1] : 0.0;
                const double c = (x < w - 1) ? -w_edge[x] : 0.0;
                const double b_diag = 1.0 - a - c;
                const double rhs = ell[off + x];
                if (x == 0) {
                    c_prime[0] = c / b_diag;
                    d_prime[0] = rhs / b_diag;
                } else {
                    const double denom = b_diag - a * c_prime[x - 1];
                    c_prime[x] = c / denom;
                    d_prime[x] = (rhs - a * d_prime[x - 1]) / denom;
                }
            }
            ell[off + w - 1] = d_prime[w - 1];
            for (int x = w - 2; x >= 0; --x) {
                ell[off + x] = d_prime[x] - c_prime[x] * ell[off + x + 1];
            }
        }

        // Vertical passes
        for (int x = 0; x < w; ++x) {
            for (int y = 0; y < h - 1; ++y) {
                const int i = y * w + x;
                const double d_chroma = std::abs(log_u[i + w] - log_u[i]) + std::abs(log_v[i + w] - log_v[i]);
                const double d_lum = std::abs(log_lum[i + w] - log_lum[i]);
                const double shadow_prob = std::exp(-d_chroma / sigma_chroma) * (1.0 - std::exp(-d_lum / 0.25));
                w_edge[y] = lambda * (1.0 - 0.85 * shadow_prob);
            }
            for (int y = 0; y < h; ++y) {
                const double a = (y > 0) ? -w_edge[y - 1] : 0.0;
                const double c = (y < h - 1) ? -w_edge[y] : 0.0;
                const double b_diag = 1.0 - a - c;
                const double rhs = ell[y * w + x];
                if (y == 0) {
                    c_prime[0] = c / b_diag;
                    d_prime[0] = rhs / b_diag;
                } else {
                    const double denom = b_diag - a * c_prime[y - 1];
                    c_prime[y] = c / denom;
                    d_prime[y] = (rhs - a * d_prime[y - 1]) / denom;
                }
            }
            ell[(h - 1) * w + x] = d_prime[h - 1];
            for (int y = h - 2; y >= 0; --y) {
                ell[y * w + x] = d_prime[y] - c_prime[y] * ell[(y + 1) * w + x];
            }
        }
    }

    std::vector<float> out(n);
    for (int i = 0; i < n; ++i) out[i] = static_cast<float>(ell[i]);
    return out;
}

float AdaptivePhotometricNormalization::estimateAdaptiveTargetLogIllumination(
    const float* illum_log, const uint8_t* bitmask, int n, float min_target_linear) {
    const int step = std::max(1, n / 4096);
    std::vector<float> samples;
    samples.reserve((n + step - 1) / step);
    for (int i = 0; i < n; i += step) {
        if (!(bitmask[i] & (BIT_INVALID | BIT_UNDEREXPOSED))) {
            samples.push_back(illum_log[i]);
        }
    }
    const float floor_log = std::log(std::max(0.05f, min_target_linear));
    if (samples.empty()) return floor_log;
    const size_t idx75 = static_cast<size_t>(samples.size() * 0.75);
    std::nth_element(samples.begin(), samples.begin() + idx75, samples.end());
    return std::max(samples[idx75], floor_log);
}

std::vector<float> AdaptivePhotometricNormalization::applyConstraintGatedRollback(
    const float* safe_r, const float* safe_g, const float* safe_b,
    const float* cand_r, const float* cand_g, const float* cand_b,
    const float* reflectance_edge, const float* local_var_y,
    float residual_sigma, float sigma_allowed, float max_hue_drift_rad,
    uint8_t* bitmask, float* out_r, float* out_g, float* out_b, int w, int h) {

    const int n = w * h;
    std::vector<float> safe_y(n), cand_y(n);
    for (int i = 0; i < n; ++i) {
        safe_y[i] = 0.2126f * safe_r[i] + 0.7152f * safe_g[i] + 0.0722f * safe_b[i];
        cand_y[i] = 0.2126f * cand_r[i] + 0.7152f * cand_g[i] + 0.0722f * cand_b[i];
    }

    constexpr float alpha_levels[5] = {1.0f, 0.5f, 0.25f, 0.125f, 0.0f};
    std::vector<float> alpha_raw(n);
    float lab_safe[3], lab_test[3];

    for (int y = 0; y < h; ++y) {
        const int off = y * w;
        for (int x = 0; x < w; ++x) {
            const int i = off + x;
            linearRgbToOklab(safe_r[i], safe_g[i], safe_b[i], lab_safe);
            const float chroma_safe = std::sqrt(lab_safe[1] * lab_safe[1] + lab_safe[2] * lab_safe[2]);
            const float hue_safe = std::atan2(lab_safe[2], lab_safe[1]);

            const bool check_grad = (x > 0 && x < w - 1 && y > 0 && y < h - 1 && reflectance_edge[i] > 0.35f);
            const float gsx = check_grad ? (safe_y[i + 1] - safe_y[i - 1]) : 0.0f;
            const float gsy = check_grad ? (safe_y[i + w] - safe_y[i - w]) : 0.0f;
            const float gs_norm = std::sqrt(gsx * gsx + gsy * gsy);

            float chosen_alpha = 0.0f;
            for (float a : alpha_levels) {
                const float tr = safe_r[i] + a * (cand_r[i] - safe_r[i]);
                const float tg = safe_g[i] + a * (cand_g[i] - safe_g[i]);
                const float tb = safe_b[i] + a * (cand_b[i] - safe_b[i]);
                bool passed = true;

                if (chroma_safe > 0.03f) {
                    linearRgbToOklab(tr, tg, tb, lab_test);
                    const float hue_test = std::atan2(lab_test[2], lab_test[1]);
                    const float dh = std::abs(std::atan2(std::sin(hue_test - hue_safe), std::cos(hue_test - hue_safe)));
                    if (dh > max_hue_drift_rad) passed = false;
                }
                if (passed && check_grad && gs_norm > 2.0f * residual_sigma) {
                    const float gtx = (safe_y[i + 1] + a * (cand_y[i + 1] - safe_y[i + 1]))
                                    - (safe_y[i - 1] + a * (cand_y[i - 1] - safe_y[i - 1]));
                    const float gty = (safe_y[i + w] + a * (cand_y[i + w] - safe_y[i + w]))
                                    - (safe_y[i - w] + a * (cand_y[i - w] - safe_y[i - w]));
                    if (gsx * gtx + gsy * gty < 0.0f) passed = false;
                }
                if (passed && local_var_y[i] < 4.0f * residual_sigma * residual_sigma) {
                    const float eff_gain = (0.2126f * tr + 0.7152f * tg + 0.0722f * tb) / (safe_y[i] + EPS_NUM);
                    if (eff_gain * residual_sigma > sigma_allowed * 1.05f) passed = false;
                }
                if (passed) {
                    chosen_alpha = a;
                    break;
                }
            }
            alpha_raw[i] = chosen_alpha;
        }
    }

    // Smooth 2D box filter (radius = 6) eliminates isolated single-pixel rollback speckle
    std::vector<float> alpha_smooth(n), alpha_tmp(n), alpha_acc(w);
    constexpr int a_rad = 6;
    constexpr float inv_area = 1.0f / static_cast<float>((2 * a_rad + 1) * (2 * a_rad + 1));
    boxSum2D(alpha_raw.data(), alpha_tmp.data(), alpha_acc.data(), alpha_smooth.data(), w, h, a_rad);

    for (int i = 0; i < n; ++i) {
        const float a_final = clampf(alpha_smooth[i] * inv_area, 0.0f, 1.0f);
        alpha_smooth[i] = a_final;
        out_r[i] = safe_r[i] + a_final * (cand_r[i] - safe_r[i]);
        out_g[i] = safe_g[i] + a_final * (cand_g[i] - safe_g[i]);
        out_b[i] = safe_b[i] + a_final * (cand_b[i] - safe_b[i]);
        if (a_final < 0.99f && !(bitmask[i] & BIT_INVALID)) {
            bitmask[i] |= BIT_ROLLBACK;
        }
    }
    return alpha_smooth;
}

// ============================================================================
// Spatial & Color-Space Utilities
// ============================================================================

void AdaptivePhotometricNormalization::computeLocalMeanVar(
    const float* src, float* mean_out, float* var_out,
    float* scratch, float* acc_row, int w, int h, int radius) {
    const int n = w * h;
    const float inv_n = 1.0f / static_cast<float>((2 * radius + 1) * (2 * radius + 1));
    boxSum2D(src, scratch, acc_row, mean_out, w, h, radius);
    std::vector<float> sq(n);
    for (int i = 0; i < n; ++i) {
        mean_out[i] *= inv_n;
        sq[i] = src[i] * src[i];
    }
    boxSum2D(sq.data(), scratch, acc_row, var_out, w, h, radius);
    for (int i = 0; i < n; ++i) {
        const float m = mean_out[i];
        var_out[i] = std::max(0.0f, var_out[i] * inv_n - m * m);
    }
}

void AdaptivePhotometricNormalization::boxSum2D(
    const float* src, float* tmp, float* acc_row, float* dst, int w, int h, int radius) {
    for (int y = 0; y < h; ++y) {
        const int row = y * w;
        double acc = 0.0;
        for (int k = -radius; k <= radius; ++k) {
            acc += src[row + clampi(k, 0, w - 1)];
        }
        tmp[row] = static_cast<float>(acc);
        for (int x = 1; x < w; ++x) {
            acc += src[row + std::min(x + radius, w - 1)] - src[row + std::max(x - radius - 1, 0)];
            tmp[row + x] = static_cast<float>(acc);
        }
    }
    std::fill(acc_row, acc_row + w, 0.0f);
    for (int k = -radius; k <= radius; ++k) {
        const int in_row = clampi(k, 0, h - 1) * w;
        for (int x = 0; x < w; ++x) acc_row[x] += tmp[in_row + x];
    }
    std::memcpy(dst, acc_row, sizeof(float) * w);
    for (int y = 1; y < h; ++y) {
        const int add_row = std::min(y + radius, h - 1) * w;
        const int sub_row = std::max(y - radius - 1, 0) * w;
        const int out_row = y * w;
        for (int x = 0; x < w; ++x) {
            acc_row[x] += tmp[add_row + x] - tmp[sub_row + x];
            dst[out_row + x] = acc_row[x];
        }
    }
}

void AdaptivePhotometricNormalization::minFilter2D(
    const float* src, float* tmp, float* dst, int w, int h, int radius) {
    for (int y = 0; y < h; ++y) {
        const int row = y * w;
        for (int x = 0; x < w; ++x) {
            float m = std::numeric_limits<float>::max();
            const int x0 = std::max(0, x - radius), x1 = std::min(w - 1, x + radius);
            for (int k = x0; k <= x1; ++k) {
                const float v = src[row + k];
                if (v < m) m = v;
            }
            tmp[row + x] = m;
        }
    }
    for (int y = 0; y < h; ++y) {
        const int y0 = std::max(0, y - radius), y1 = std::min(h - 1, y + radius);
        const int out_row = y * w;
        for (int x = 0; x < w; ++x) {
            float m = std::numeric_limits<float>::max();
            for (int k = y0; k <= y1; ++k) {
                const float v = tmp[k * w + x];
                if (v < m) m = v;
            }
            dst[out_row + x] = m;
        }
    }
}

void AdaptivePhotometricNormalization::guidedFilterGray(
    const float* guide, const float* src, float* dst,
    float* scratch, float* acc_row, int w, int h, int radius, float eps) {
    const int n = w * h;
    const float inv_n = 1.0f / static_cast<float>((2 * radius + 1) * (2 * radius + 1));

    std::vector<float> mean_i(n), mean_p(n), corr_ii(n), corr_ip(n);
    boxSum2D(guide, scratch, acc_row, mean_i.data(), w, h, radius);
    boxSum2D(src, scratch, acc_row, mean_p.data(), w, h, radius);

    std::vector<float> ii(n), ip(n);
    for (int i = 0; i < n; ++i) {
        mean_i[i] *= inv_n;
        mean_p[i] *= inv_n;
        ii[i] = guide[i] * guide[i];
        ip[i] = guide[i] * src[i];
    }
    boxSum2D(ii.data(), scratch, acc_row, corr_ii.data(), w, h, radius);
    boxSum2D(ip.data(), scratch, acc_row, corr_ip.data(), w, h, radius);

    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        const float var_i = std::max(0.0f, corr_ii[i] * inv_n - mean_i[i] * mean_i[i]);
        const float cov_ip = corr_ip[i] * inv_n - mean_i[i] * mean_p[i];
        a[i] = cov_ip / (var_i + eps);
        b[i] = mean_p[i] - a[i] * mean_i[i];
    }

    std::vector<float> mean_a(n), mean_b(n);
    boxSum2D(a.data(), scratch, acc_row, mean_a.data(), w, h, radius);
    boxSum2D(b.data(), scratch, acc_row, mean_b.data(), w, h, radius);

    for (int i = 0; i < n; ++i) {
        dst[i] = (mean_a[i] * inv_n) * guide[i] + (mean_b[i] * inv_n);
    }
}

void AdaptivePhotometricNormalization::linearRgbToOklab(
    float r, float g, float b, float out_lab[3]) noexcept {
    const float l = 0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b;
    const float m = 0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b;
    const float s = 0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b;
    const float l_ = std::cbrt(std::max(0.0f, l));
    const float m_ = std::cbrt(std::max(0.0f, m));
    const float s_ = std::cbrt(std::max(0.0f, s));
    out_lab[0] = 0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_;
    out_lab[1] = 1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_;
    out_lab[2] = 0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_;
}

void AdaptivePhotometricNormalization::oklabToLinearRgb(
    float L, float a, float b, float out_rgb[3]) noexcept {
    const float l_ = L + 0.3963377774f * a + 0.2158037573f * b;
    const float m_ = L - 0.1055613458f * a - 0.0638541728f * b;
    const float s_ = L - 0.0894841775f * a - 1.2914855480f * b;
    const float l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_;
    out_rgb[0] = +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s;
    out_rgb[1] = -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s;
    out_rgb[2] = -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s;
}

void AdaptivePhotometricNormalization::mapToSrgbGamutOklab(
    float r, float g, float b, float out_rgb[3]) noexcept {
    float lab[3];
    linearRgbToOklab(std::max(0.0f, r), std::max(0.0f, g), std::max(0.0f, b), lab);
    const float L = clampf(lab[0], 0.0f, 1.0f);
    float lo = 0.0f, hi = 1.0f;
    for (int it = 0; it < 6; ++it) {
        const float mid = 0.5f * (lo + hi);
        oklabToLinearRgb(L, lab[1] * mid, lab[2] * mid, out_rgb);
        if (out_rgb[0] >= 0.0f && out_rgb[0] <= 1.0f &&
            out_rgb[1] >= 0.0f && out_rgb[1] <= 1.0f &&
            out_rgb[2] >= 0.0f && out_rgb[2] <= 1.0f) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    oklabToLinearRgb(L, lab[1] * lo, lab[2] * lo, out_rgb);
    out_rgb[0] = clampf(out_rgb[0], 0.0f, 1.0f);
    out_rgb[1] = clampf(out_rgb[1], 0.0f, 1.0f);
    out_rgb[2] = clampf(out_rgb[2], 0.0f, 1.0f);
}

} // namespace zermind::apn