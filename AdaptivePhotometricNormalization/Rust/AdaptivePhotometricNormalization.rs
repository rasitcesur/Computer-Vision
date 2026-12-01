/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

use std::f32::consts::PI;

// Physical status bitmask flags
pub const BIT_R_CLIPPED: u8 = 1 << 0;
pub const BIT_G_CLIPPED: u8 = 1 << 1;
pub const BIT_B_CLIPPED: u8 = 1 << 2;
pub const BIT_UNDEREXPOSED: u8 = 1 << 3;
pub const BIT_RECONSTRUCTED: u8 = 1 << 4;
pub const BIT_LOW_CONF: u8 = 1 << 5;
pub const BIT_ROLLBACK: u8 = 1 << 6;
pub const BIT_INVALID: u8 = 1 << 7;

// Information Validity classes V0..V5
pub const V0_VALID_MEASURED: u8 = 0;
pub const V2_CORRECTED: u8 = 2;
pub const V3_RECONSTRUCTED: u8 = 3;
pub const V4_UNCERTAIN: u8 = 4;
pub const V5_INVALID: u8 = 5;

const EPS_NUM: f32 = 1e-6;
const NORM_LAP: f32 = 0.67449 * 4.472135955; // 0.67449 * sqrt(20)

/// Physical safety bounds for APN v1.0.0.
/// All scene-dependent thresholds are computed automatically per image.
#[derive(Debug, Clone, Copy)]
pub struct ApnConfig {
    /// Upper physical limit for shadow lift gain.
    pub max_shadow_gain: f32,
    /// Limited virtual polarizer strength [0..0.60] to gently reduce veiling glare.
    pub max_polarizer_strength: f32,
    /// Conservative minimum transmission floor to prevent noise/color blow-up.
    pub min_transmission: f32,
    /// Minimum linear target illumination floor for dark-dominant scenes.
    pub min_target_linear_luminance: f32,
    /// Gentle highlight attenuation strength in bright areas [0..0.5].
    pub bright_attenuation_strength: f32,
    /// Subtle local detail boost in bright non-clipped areas.
    pub bright_detail_boost: f32,
    /// Hue-invariant OKLab chroma damping in active glare transition zones [0..0.5].
    pub transition_chroma_damping: f32,
    /// Maximum allowed OKLab hue drift (degrees) before CGA rollback triggers.
    pub max_hue_drift_deg: f32,
    /// Number of RIBD-FGS separable tridiagonal iterations.
    pub fgs_iterations: usize,
}

impl Default for ApnConfig {
    fn default() -> Self {
        Self {
            max_shadow_gain: 4.0,
            max_polarizer_strength: 0.22,
            min_transmission: 0.65,
            min_target_linear_luminance: 0.14,
            bright_attenuation_strength: 0.14,
            bright_detail_boost: 0.12,
            transition_chroma_damping: 0.25,
            max_hue_drift_deg: 12.0,
            fgs_iterations: 3,
        }
    }
}

/// Diagnostic container holding the normalized image buffer and physical maps.
/// Pixel layout is interleaved RGB (`channels == 3`) or RGBA (`channels == 4`), row-major.
#[derive(Debug, Clone)]
pub struct ApnResult {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub normalized_image: Vec<u8>,
    pub illumination_map: Vec<f32>,
    pub transmission_map: Vec<f32>,
    pub gain_map: Vec<f32>,
    pub rollback_alpha_map: Vec<f32>,
    pub status_bitmask: Vec<u8>,
    pub validity_class: Vec<u8>,
    pub estimated_sigma: f32,
    pub estimated_illuminant: [f32; 3],
    pub estimated_airlight: [f32; 3],
    pub applied_polarizer_strength: f32,
}

/// Adaptive Photometric Normalization (APN) v1.0.0.
#[derive(Debug, Clone)]
pub struct AdaptivePhotometricNormalization {
    config: ApnConfig,
}

impl Default for AdaptivePhotometricNormalization {
    fn default() -> Self {
        Self::new(ApnConfig::default())
    }
}

impl AdaptivePhotometricNormalization {
    pub fn new(config: ApnConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &ApnConfig {
        &self.config
    }

    /// Normalizes an interleaved 8-bit RGB or RGBA image slice and returns the output buffer.
    pub fn normalize(
        &self,
        input: &[u8],
        width: usize,
        height: usize,
        channels: usize,
    ) -> Result<Vec<u8>, &'static str> {
        Ok(self
            .normalize_with_diagnostics(input, width, height, channels)?
            .normalized_image)
    }

    /// Runs the full APN v1.0.0 pipeline and returns both the normalized image and physical maps.
    pub fn normalize_with_diagnostics(
        &self,
        input: &[u8],
        width: usize,
        height: usize,
        channels: usize,
    ) -> Result<ApnResult, &'static str> {
        if width == 0 || height == 0 || (channels != 3 && channels != 4) {
            return Err("Invalid image dimensions or channel count (expected 3 or 4).");
        }
        let n = width * height;
        if input.len() < n * channels {
            return Err("Input buffer is smaller than width * height * channels.");
        }
        let has_alpha = channels == 4;

        // --------------------------------------------------------------------
        // 1. Radiometric Input Normalization (sRGB -> Linear FP32 + Clipping)
        // --------------------------------------------------------------------
        let mut srgb_lut = [0.0f32; 256];
        for (i, slot) in srgb_lut.iter_mut().enumerate() {
            *slot = srgb_to_linear(i as f32 / 255.0);
        }

        let mut lin_r = vec![0.0f32; n];
        let mut lin_g = vec![0.0f32; n];
        let mut lin_b = vec![0.0f32; n];
        let mut alpha_ch = if has_alpha { vec![0u8; n] } else { Vec::new() };
        let mut bitmask = vec![0u8; n];
        let mut validity = vec![V0_VALID_MEASURED; n];

        for i in 0..n {
            let idx = i * channels;
            let ir = input[idx];
            let ig = input[idx + 1];
            let ib = input[idx + 2];
            if has_alpha {
                alpha_ch[i] = input[idx + 3];
            }

            let mut mask = 0u8;
            if ir >= 254 {
                mask |= BIT_R_CLIPPED;
            }
            if ig >= 254 {
                mask |= BIT_G_CLIPPED;
            }
            if ib >= 254 {
                mask |= BIT_B_CLIPPED;
            }
            if ir <= 2 && ig <= 2 && ib <= 2 {
                mask |= BIT_UNDEREXPOSED;
            }
            if (mask & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED))
                == (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED)
            {
                mask |= BIT_INVALID;
                validity[i] = V5_INVALID;
            }
            bitmask[i] = mask;

            lin_r[i] = srgb_lut[ir as usize];
            lin_g[i] = srgb_lut[ig as usize];
            lin_b[i] = srgb_lut[ib as usize];
        }

        let mut lum_y = vec![0.0f32; n];
        for i in 0..n {
            lum_y[i] = 0.2126 * lin_r[i] + 0.7152 * lin_g[i] + 0.0722 * lin_b[i];
        }

        // --------------------------------------------------------------------
        // 2. Homogeneous-Block Noise Estimation & Local Statistics
        // --------------------------------------------------------------------
        let global_sigma = estimate_homogeneous_block_noise(&lum_y, &bitmask, width, height);
        let noise_floor = global_sigma.max(1e-4);

        let mut local_mean_y = vec![0.0f32; n];
        let mut local_var_y = vec![0.0f32; n];
        let mut scratch = vec![0.0f32; n];
        let mut acc_row = vec![0.0f32; width];
        compute_local_mean_var(
            &lum_y,
            &mut local_mean_y,
            &mut local_var_y,
            &mut scratch,
            &mut acc_row,
            width,
            height,
            2,
        );

        // --------------------------------------------------------------------
        // 3. Consensus-Weighted BISR White Balance (with Highlight-Core Fade)
        // --------------------------------------------------------------------
        let illuminant = estimate_illuminant_bisr(&lin_r, &lin_g, &lin_b, &lum_y, &bitmask, width, height);
        let mut wb_gain_r = 1.0 / illuminant[0].max(0.25);
        let mut wb_gain_g = 1.0 / illuminant[1].max(0.25);
        let mut wb_gain_b = 1.0 / illuminant[2].max(0.25);
        let wb_norm = 0.2126 * wb_gain_r + 0.7152 * wb_gain_g + 0.0722 * wb_gain_b;
        wb_gain_r = (wb_gain_r / wb_norm).clamp(0.65, 1.55);
        wb_gain_g = (wb_gain_g / wb_norm).clamp(0.65, 1.55);
        wb_gain_b = (wb_gain_b / wb_norm).clamp(0.65, 1.55);

        let mut wb_r = vec![0.0f32; n];
        let mut wb_g = vec![0.0f32; n];
        let mut wb_b = vec![0.0f32; n];
        let mut wb_y = vec![0.0f32; n];
        for i in 0..n {
            let min_c = lin_r[i].min(lin_g[i]).min(lin_b[i]);
            let wb_fade = 1.0 - smoothstep(0.85, 0.99, min_c);
            let eff_r = 1.0 + wb_fade * (wb_gain_r - 1.0);
            let eff_g = 1.0 + wb_fade * (wb_gain_g - 1.0);
            let eff_b = 1.0 + wb_fade * (wb_gain_b - 1.0);

            wb_r[i] = lin_r[i] * eff_r;
            wb_g[i] = lin_g[i] * eff_g;
            wb_b[i] = lin_b[i] * eff_b;
            wb_y[i] = 0.2126 * wb_r[i] + 0.7152 * wb_g[i] + 0.0722 * wb_b[i];
        }

        let wb_noise_scale = wb_gain_r.max(wb_gain_g).max(wb_gain_b);
        let residual_sigma = global_sigma * wb_noise_scale;

        // --------------------------------------------------------------------
        // 4. Smooth Conditional Partial Highlight Reconstruction
        // --------------------------------------------------------------------
        reconstruct_partial_highlights(&mut wb_r, &mut wb_g, &mut wb_b, &mut bitmask, &mut validity, width, height);

        // --------------------------------------------------------------------
        // 5. Highlight-Only Limited Virtual Polarizer (0.60 -> 0.90)
        // --------------------------------------------------------------------
        let mut airlight = [1.0f32; 3];
        let mut transmission = vec![1.0f32; n];
        let mut pol_r = vec![0.0f32; n];
        let mut pol_g = vec![0.0f32; n];
        let mut pol_b = vec![0.0f32; n];
        let mut pol_y = vec![0.0f32; n];

        let applied_omega = apply_limited_virtual_polarizer(
            &wb_r,
            &wb_g,
            &wb_b,
            &wb_y,
            &bitmask,
            &mut pol_r,
            &mut pol_g,
            &mut pol_b,
            &mut pol_y,
            &mut transmission,
            &mut airlight,
            &mut scratch,
            &mut acc_row,
            width,
            height,
            self.config.max_polarizer_strength,
            self.config.min_transmission,
        );

        // --------------------------------------------------------------------
        // 6. RIBD-FGS Illumination Solver (FP64 Tridiagonal Thomas Passes)
        // --------------------------------------------------------------------
        let log_eps = (0.5 * noise_floor).max(1e-4);
        let mut log_lum = vec![0.0f32; n];
        let mut log_u = vec![0.0f32; n];
        let mut log_v = vec![0.0f32; n];
        for i in 0..n {
            log_lum[i] = (pol_y[i] + log_eps).ln();
            log_u[i] = ((pol_r[i] + log_eps) / (pol_g[i] + log_eps)).ln();
            log_v[i] = ((pol_b[i] + log_eps) / (pol_g[i] + log_eps)).ln();
        }

        let mut reflectance_edge = vec![0.0f32; n];
        let illumination_log = solve_ribd_fgs_illumination(
            &log_lum,
            &log_u,
            &log_v,
            &mut reflectance_edge,
            width,
            height,
            noise_floor,
            self.config.fgs_iterations,
        );

        let target_log_illum = estimate_adaptive_target_log_illumination(
            &illumination_log,
            &bitmask,
            self.config.min_target_linear_luminance,
        );

        // --------------------------------------------------------------------
        // 7. C1-Continuous Shadow-to-Highlight Blending + Wide Guided Gain
        //    Smoothing + Extended OKLab Chromatic Mid-Point Blending
        // --------------------------------------------------------------------
        let mut raw_gain = vec![1.0f32; n];
        let mut gain_map = vec![1.0f32; n];
        let mut cand_r = vec![0.0f32; n];
        let mut cand_g = vec![0.0f32; n];
        let mut cand_b = vec![0.0f32; n];

        let sigma_allowed = (3.0 * residual_sigma).max(0.025);

        // Pass 7a: Compute per-pixel base gain
        for i in 0..n {
            let t = transmission[i];
            let local_sigma = residual_sigma / (t + EPS_NUM);
            let local_var_floor = local_sigma * local_sigma;
            let black_start = 2.0 * local_sigma;
            let black_span = (8.0 * local_sigma).max(0.004);

            let delta_illum = target_log_illum - illumination_log[i];
            let smooth_illum = illumination_log[i].exp();

            // 1. Shadow lift gain with extended, channel-aware mid-tone fade (0.01 -> 0.40)
            let mut g_shadow = 1.0f32;
            if delta_illum > -0.25 {
                let g_target = delta_illum.max(0.0).exp();
                let snr_term = local_sigma / (pol_y[i] + log_eps);
                let g_snr = 1.0 + (g_target - 1.0) / (1.0 + 1.2 * snr_term);
                let g_noise = sigma_allowed / (local_sigma + EPS_NUM);
                let g_raw = g_snr.min(g_noise).min(self.config.max_shadow_gain).max(1.0);

                let lum_weight = ((pol_y[i] - black_start) / black_span).clamp(0.0, 1.0);
                let texture_signal = (local_var_y[i] - 2.0 * local_var_floor).max(0.0);
                let texture_weight = (texture_signal / (6.0 * local_var_floor + 1e-6)).clamp(0.0, 1.0);
                let black_weight = lum_weight.max(texture_weight);

                g_shadow = 1.0 + black_weight * (g_raw - 1.0);
                let max_c = pol_r[i].max(pol_g[i]).max(pol_b[i]);
                let g_headroom = 0.98 / (max_c + EPS_NUM);
                g_shadow = g_shadow.min(g_headroom.max(1.0));

                let shadow_signal = smooth_illum.max(0.65 * max_c);
                let shadow_env = 1.0 - smoothstep(0.01, 0.40, shadow_signal);
                g_shadow = 1.0 + shadow_env * (g_shadow - 1.0);
            }

            // 2. Highlight-only base attenuation (0.55 -> 0.85 on smooth_illum)
            let mut g_bright = 1.0f32;
            if delta_illum < 0.25 {
                let excess_log = (-delta_illum).max(0.0);
                let min_c = lin_r[i].min(lin_g[i]).min(lin_b[i]);
                let core_fade = smoothstep(0.70, 0.98, min_c);

                let glare_atten = (-self.config.bright_attenuation_strength * excess_log.clamp(0.0, 1.4)).exp();
                g_bright = glare_atten.clamp(0.80, 1.0);
                g_bright = g_bright + core_fade * (1.0 - g_bright);

                let bright_env = smoothstep(0.55, 0.85, smooth_illum);
                g_bright = 1.0 + bright_env * (g_bright - 1.0);
            }

            let bright_mix = smoothstep(-0.25, 0.25, -delta_illum);
            raw_gain[i] = g_shadow + bright_mix * (g_bright - g_shadow);
        }

        // Pass 7b: Wide-radius (72) edge-aware Guided Filter gain smoothing
        guided_filter_gray(&pol_y, &raw_gain, &mut gain_map, &mut scratch, &mut acc_row, width, height, 72, 4e-2);

        // Pass 7c: Apply smoothed gain, bright-area detail clarity, and collect OKLab channels
        let mut cand_l = vec![0.0f32; n];
        let mut cand_a = vec![0.0f32; n];
        let mut cand_b_ok = vec![0.0f32; n];

        for i in 0..n {
            let t = transmission[i];
            let smooth_illum = illumination_log[i].exp();
            let mut g_eff = gain_map[i].clamp(0.78, self.config.max_shadow_gain);

            if smooth_illum > 0.55 {
                let min_c = lin_r[i].min(lin_g[i]).min(lin_b[i]);
                let core_fade = smoothstep(0.70, 0.98, min_c);
                let bright_env = smoothstep(0.55, 0.85, smooth_illum);
                let detail_log = log_lum[i] - illumination_log[i];
                let detail_clarity = (self.config.bright_detail_boost
                    * bright_env
                    * (1.0 - core_fade)
                    * detail_log.clamp(-0.5, 0.5))
                .exp();
                g_eff *= detail_clarity;
            }

            if g_eff > 1.0 {
                let max_c = pol_r[i].max(pol_g[i]).max(pol_b[i]);
                let g_headroom = 0.98 / (max_c + EPS_NUM);
                g_eff = g_eff.min(g_headroom.max(1.0));
            }

            let nr = pol_r[i] * g_eff;
            let ng = pol_g[i] * g_eff;
            let nb = pol_b[i] * g_eff;

            let mut lab = linear_rgb_to_oklab(nr.max(0.0), ng.max(0.0), nb.max(0.0));

            let glare_active = smoothstep(0.01, 0.12, 1.0 - t);
            let total_gain = g_eff / (t + EPS_NUM);
            if glare_active > 0.001 && total_gain > 1.15 && self.config.transition_chroma_damping > 0.0 {
                let chroma = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
                let chroma_weight = smoothstep(0.08, 0.22, chroma);
                if chroma_weight > 0.001 {
                    let gain_excess = (total_gain - 1.15).clamp(0.0, 2.5);
                    let chroma_scale =
                        1.0 / (1.0 + self.config.transition_chroma_damping * glare_active * gain_excess * chroma_weight);
                    lab[1] *= chroma_scale;
                    lab[2] *= chroma_scale;
                }
            }

            cand_l[i] = lab[0];
            cand_a[i] = lab[1];
            cand_b_ok[i] = lab[2];
            gain_map[i] = g_eff;

            if ((g_eff - 1.0).abs() > 0.05 || t < 0.94) && validity[i] == V0_VALID_MEASURED {
                validity[i] = V2_CORRECTED;
            }
        }

        // Pass 7d: Extended OKLab (a, b) Chromatic Mid-Point Blending (0.01 -> 0.50, r=72)
        let mut smooth_a = vec![0.0f32; n];
        let mut smooth_b = vec![0.0f32; n];
        guided_filter_gray(&cand_l, &cand_a, &mut smooth_a, &mut scratch, &mut acc_row, width, height, 72, 4e-2);
        guided_filter_gray(&cand_l, &cand_b_ok, &mut smooth_b, &mut scratch, &mut acc_row, width, height, 72, 4e-2);

        for i in 0..n {
            let smooth_illum = illumination_log[i].exp();
            let u = smoothstep(0.01, 0.50, smooth_illum);
            let trans_weight = 4.0 * u * (1.0 - u);
            let chroma_blend = 0.85 * trans_weight;

            let final_a = cand_a[i] + chroma_blend * (smooth_a[i] - cand_a[i]);
            let final_b = cand_b_ok[i] + chroma_blend * (smooth_b[i] - cand_b_ok[i]);

            let mut rgb = oklab_to_linear_rgb(cand_l[i], final_a, final_b);
            if rgb[0] > 1.0 || rgb[1] > 1.0 || rgb[2] > 1.0 || rgb[0] < 0.0 || rgb[1] < 0.0 || rgb[2] < 0.0 {
                rgb = map_to_srgb_gamut_oklab(rgb[0], rgb[1], rgb[2]);
            }

            cand_r[i] = rgb[0];
            cand_g[i] = rgb[1];
            cand_b[i] = rgb[2];
        }

        // --------------------------------------------------------------------
        // 8. Constraint-Gated Acceptance (CGA) & Box-Smoothed Photometric Rollback
        // --------------------------------------------------------------------
        let mut out_r = vec![0.0f32; n];
        let mut out_g = vec![0.0f32; n];
        let mut out_b = vec![0.0f32; n];
        let alpha_map = apply_constraint_gated_rollback(
            &pol_r,
            &pol_g,
            &pol_b,
            &cand_r,
            &cand_g,
            &cand_b,
            &reflectance_edge,
            &local_var_y,
            residual_sigma,
            sigma_allowed,
            self.config.max_hue_drift_deg * (PI / 180.0),
            &mut bitmask,
            &mut out_r,
            &mut out_g,
            &mut out_b,
            width,
            height,
        );

        // --------------------------------------------------------------------
        // 9. Linear FP32 -> sRGB Interleaved Buffer Output
        // --------------------------------------------------------------------
        let mut normalized_image = vec![0u8; n * channels];
        for i in 0..n {
            let idx = i * channels;
            normalized_image[idx] = (linear_to_srgb(out_r[i].clamp(0.0, 1.0)) * 255.0).round().clamp(0.0, 255.0) as u8;
            normalized_image[idx + 1] = (linear_to_srgb(out_g[i].clamp(0.0, 1.0)) * 255.0).round().clamp(0.0, 255.0) as u8;
            normalized_image[idx + 2] = (linear_to_srgb(out_b[i].clamp(0.0, 1.0)) * 255.0).round().clamp(0.0, 255.0) as u8;
            if has_alpha {
                normalized_image[idx + 3] = alpha_ch[i];
            }
        }

        let illumination_map = illumination_log.into_iter().map(f32::exp).collect();

        Ok(ApnResult {
            width,
            height,
            channels,
            normalized_image,
            illumination_map,
            transmission_map: transmission,
            gain_map,
            rollback_alpha_map: alpha_map,
            status_bitmask: bitmask,
            validity_class: validity,
            estimated_sigma: global_sigma,
            estimated_illuminant: illuminant,
            estimated_airlight: airlight,
            applied_polarizer_strength: applied_omega,
        })
    }

    pub fn print_diagnostics(res: &ApnResult) {
        let n = res.status_bitmask.len();
        if n == 0 {
            println!("ApnResult is empty.");
            return;
        }
        let (mut v0, mut v2, mut v3, mut v4, mut v5) = (0usize, 0, 0, 0, 0);
        let (mut rollback_cnt, mut underexp_cnt, mut clipped_any_cnt, mut invalid_cnt, mut lifted_cnt) = (0usize, 0, 0, 0, 0);
        let (mut gain_sum, mut alpha_sum, mut trans_sum) = (0.0f64, 0.0f64, 0.0f64);
        let (mut gain_min, mut gain_max) = (f32::MAX, f32::MIN);
        let clip_any = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;

        for i in 0..n {
            match res.validity_class[i] {
                V0_VALID_MEASURED => v0 += 1,
                V2_CORRECTED => v2 += 1,
                V3_RECONSTRUCTED => v3 += 1,
                V4_UNCERTAIN => v4 += 1,
                V5_INVALID => v5 += 1,
                _ => {}
            }
            let m = res.status_bitmask[i];
            if m & BIT_ROLLBACK != 0 { rollback_cnt += 1; }
            if m & BIT_UNDEREXPOSED != 0 { underexp_cnt += 1; }
            if m & clip_any != 0 { clipped_any_cnt += 1; }
            if m & BIT_INVALID != 0 { invalid_cnt += 1; }

            let g = res.gain_map[i];
            gain_sum += g as f64;
            gain_min = gain_min.min(g);
            gain_max = gain_max.max(g);
            if g > 1.05 { lifted_cnt += 1; }

            alpha_sum += res.rollback_alpha_map[i] as f64;
            trans_sum += res.transmission_map[i] as f64;
        }

        let pct = 100.0 / n as f64;
        println!("================ APN v1.0.0 DIAGNOSTICS ================");
        println!("Resolution          : {} x {} ({} px)", res.width, res.height, n);
        println!("Estimated Sigma     : {:.5}", res.estimated_sigma);
        println!("Estimated Illuminant: [{:.4}, {:.4}, {:.4}]",
                 res.estimated_illuminant[0], res.estimated_illuminant[1], res.estimated_illuminant[2]);
        println!("Virtual Polarizer   : omega={:.3}, meanT={:.3}, Airlight=[{:.3}, {:.3}, {:.3}]",
                 res.applied_polarizer_strength, trans_sum / n as f64,
                 res.estimated_airlight[0], res.estimated_airlight[1], res.estimated_airlight[2]);
        println!("------------------------------------------------------");
        println!("V0 Valid Measured   : {:6.2}%", v0 as f64 * pct);
        println!("V2 Corrected        : {:6.2}%", v2 as f64 * pct);
        println!("V3 Reconstructed    : {:6.2}%", v3 as f64 * pct);
        println!("V4 Uncertain        : {:6.2}%", v4 as f64 * pct);
        println!("V5 Invalid (Clipped): {:6.2}%", v5 as f64 * pct);
        println!("------------------------------------------------------");
        println!("BIT_UNDEREXPOSED    : {:6.2}%", underexp_cnt as f64 * pct);
        println!("BIT_CLIPPED (any)   : {:6.2}%", clipped_any_cnt as f64 * pct);
        println!("BIT_INVALID (all 3) : {:6.2}%", invalid_cnt as f64 * pct);
        println!("BIT_ROLLBACK        : {:6.2}% (Mean alpha: {:.3})",
                 rollback_cnt as f64 * pct, alpha_sum / n as f64);
        println!("------------------------------------------------------");
        println!("Gain (min/avg/max)  : {:.3}x / {:.3}x / {:.3}x",
                 gain_min, gain_sum / n as f64, gain_max);
        println!("Shadow Lifted (>1.05): {:6.2}%", lifted_cnt as f64 * pct);
        println!("======================================================");
    }
}

// ============================================================================
// Internal Pipeline Helpers
// ============================================================================

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn srgb_to_linear(s: f32) -> f32 {
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(l: f32) -> f32 {
    if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn normalize_vec3(x: f32, y: f32, z: f32) -> [f32; 3] {
    let norm = (x * x + y * y + z * z).sqrt() + EPS_NUM;
    [x / norm, y / norm, z / norm]
}

#[inline]
fn angular_error_deg(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0) as f64;
    dot.acos().to_degrees()
}

fn estimate_homogeneous_block_noise(y: &[f32], bitmask: &[u8], w: usize, h: usize) -> f32 {
    const BLOCK: usize = 16;
    if w < BLOCK * 2 || h < BLOCK * 2 {
        return 0.004;
    }

    let mut block_var = Vec::with_capacity((w / BLOCK) * (h / BLOCK));
    let mut block_sigma = Vec::with_capacity((w / BLOCK) * (h / BLOCK));
    let mut lap_buf = vec![0.0f32; (BLOCK - 2) * (BLOCK - 2)];

    for by in (0..=h - BLOCK).step_by(BLOCK) {
        for bx in (0..=w - BLOCK).step_by(BLOCK) {
            let (mut sum, mut sum2, mut valid_px) = (0.0f64, 0.0f64, 0usize);
            for r in by..by + BLOCK {
                let row = r * w;
                for c in bx..bx + BLOCK {
                    let idx = row + c;
                    if bitmask[idx] & (BIT_INVALID | BIT_UNDEREXPOSED) != 0 {
                        continue;
                    }
                    let v = y[idx] as f64;
                    sum += v;
                    sum2 += v * v;
                    valid_px += 1;
                }
            }
            if valid_px < (BLOCK * BLOCK) / 2 {
                continue;
            }
            let mean = sum / valid_px as f64;
            let var = ((sum2 / valid_px as f64) - mean * mean).max(0.0);

            let mut l_cnt = 0;
            for r in by + 1..by + BLOCK - 1 {
                let (ru, rc, rd) = ((r - 1) * w, r * w, (r + 1) * w);
                for c in bx + 1..bx + BLOCK - 1 {
                    let lap = y[ru + c] + y[rd + c] + y[rc + c - 1] + y[rc + c + 1] - 4.0 * y[rc + c];
                    lap_buf[l_cnt] = lap.abs();
                    l_cnt += 1;
                }
            }
            let mid = l_cnt / 2;
            lap_buf[..l_cnt].select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            block_var.push(var as f32);
            block_sigma.push(lap_buf[mid] / NORM_LAP);
        }
    }

    let valid_blocks = block_var.len();
    if valid_blocks < 4 {
        return 0.004;
    }

    let mut order: Vec<usize> = (0..valid_blocks).collect();
    order.sort_unstable_by(|&a, &b| block_var[a].total_cmp(&block_var[b]));

    let keep = (valid_blocks / 5).max(3);
    let mut hom_sigmas: Vec<f32> = order[..keep].iter().map(|&idx| block_sigma[idx]).collect();
    let mid = keep / 2;
    hom_sigmas.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    hom_sigmas[mid].clamp(1e-4, 0.05)
}

fn estimate_illuminant_bisr(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    y: &[f32],
    bitmask: &[u8],
    w: usize,
    h: usize,
) -> [f32; 3] {
    let n = w * h;
    let (mut gw_r, mut gw_g, mut gw_b) = (0.0f64, 0.0f64, 0.0f64);
    let (mut sg_r, mut sg_g, mut sg_b) = (0.0f64, 0.0f64, 0.0f64);
    let mut valid_cnt = 0usize;

    for i in 0..n {
        if bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED | BIT_UNDEREXPOSED) != 0 {
            continue;
        }
        let (rv, gv, bv) = (r[i] as f64, g[i] as f64, b[i] as f64);
        gw_r += rv;
        gw_g += gv;
        gw_b += bv;
        let (r2, g2, b2) = (rv * rv, gv * gv, bv * bv);
        sg_r += r2 * r2;
        sg_g += g2 * g2;
        sg_b += b2 * b2;
        valid_cnt += 1;
    }
    if valid_cnt < 16 {
        return [1.0, 1.0, 1.0];
    }

    let vc = valid_cnt as f64;
    let e_gw = normalize_vec3((gw_r / vc) as f32, (gw_g / vc) as f32, (gw_b / vc) as f32);
    let e_sg = normalize_vec3(
        (sg_r / vc).powf(0.25) as f32,
        (sg_g / vc).powf(0.25) as f32,
        (sg_b / vc).powf(0.25) as f32,
    );

    let (mut ge_r, mut ge_g, mut ge_b, mut ge_cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for row in (1..h.saturating_sub(1)).step_by(2) {
        let off = row * w;
        for col in (1..w.saturating_sub(1)).step_by(2) {
            let i = off + col;
            if bitmask[i] & BIT_INVALID != 0 {
                continue;
            }
            ge_r += ((r[i + 1] - r[i - 1]).abs() + (r[i + w] - r[i - w]).abs()) as f64;
            ge_g += ((g[i + 1] - g[i - 1]).abs() + (g[i + w] - g[i - w]).abs()) as f64;
            ge_b += ((b[i + 1] - b[i - 1]).abs() + (b[i + w] - b[i - w]).abs()) as f64;
            ge_cnt += 1;
        }
    }
    let e_ge = if ge_cnt > 16 {
        normalize_vec3(ge_r as f32, ge_g as f32, ge_b as f32)
    } else {
        e_gw
    };

    let e1 = normalize_vec3(
        0.20 * e_gw[0] + 0.35 * e_sg[0] + 0.45 * e_ge[0],
        0.20 * e_gw[1] + 0.35 * e_sg[1] + 0.45 * e_ge[1],
        0.20 * e_gw[2] + 0.35 * e_sg[2] + 0.45 * e_ge[2],
    );

    let spread_deg = angular_error_deg(e_gw, e_ge).max(angular_error_deg(e_sg, e_ge));
    let consensus_conf = (1.0 - (spread_deg - 3.0) / 12.0).clamp(0.20, 1.0) as f32;

    let neutral = normalize_vec3(1.0, 1.0, 1.0);
    let e_damped = normalize_vec3(
        neutral[0] + consensus_conf * (e1[0] - neutral[0]),
        neutral[1] + consensus_conf * (e1[1] - neutral[1]),
        neutral[2] + consensus_conf * (e1[2] - neutral[2]),
    );

    let (mut sp_r, mut sp_g, mut sp_b, mut sp_cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for i in 0..n {
        if bitmask[i] & (BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED) != 0 {
            continue;
        }
        if y[i] > 0.72 {
            sp_r += r[i] as f64;
            sp_g += g[i] as f64;
            sp_b += b[i] as f64;
            sp_cnt += 1;
        }
    }
    if sp_cnt >= 32 {
        let e_spec = normalize_vec3(sp_r as f32, sp_g as f32, sp_b as f32);
        if angular_error_deg(e_damped, e_spec) <= 8.0 {
            return normalize_vec3(
                0.75 * e_damped[0] + 0.25 * e_spec[0],
                0.75 * e_damped[1] + 0.25 * e_spec[1],
                0.75 * e_damped[2] + 0.25 * e_spec[2],
            );
        }
    }
    e_damped
}

fn reconstruct_partial_highlights(
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    bitmask: &mut [u8],
    validity: &mut [u8],
    w: usize,
    h: usize,
) {
    let clip_all = BIT_R_CLIPPED | BIT_G_CLIPPED | BIT_B_CLIPPED;
    for y in 1..h.saturating_sub(1) {
        let off = y * w;
        for x in 1..w.saturating_sub(1) {
            let i = off + x;
            let m = bitmask[i];
            let clip_bits = m & clip_all;
            if clip_bits == 0 || clip_bits == clip_all {
                continue;
            }

            let (mut rho_r, mut rho_g, mut rho_b, mut support) = (0.0f32, 0.0f32, 0.0f32, 0usize);
            for dy in 0..3 {
                let n_off = (y + dy - 1) * w;
                for dx in 0..3 {
                    let ni = n_off + x + dx - 1;
                    if (bitmask[ni] & clip_all) == 0 {
                        let sum = r[ni] + g[ni] + b[ni] + EPS_NUM;
                        rho_r += r[ni] / sum;
                        rho_g += g[ni] / sum;
                        rho_b += b[ni] / sum;
                        support += 1;
                    }
                }
            }
            if support < 3 {
                bitmask[i] = m | BIT_LOW_CONF;
                validity[i] = V4_UNCERTAIN;
                continue;
            }
            let sup_f = support as f32;
            rho_r /= sup_f;
            rho_g /= sup_f;
            rho_b /= sup_f;

            let (mut num, mut den) = (0.0f32, EPS_NUM);
            if clip_bits & BIT_R_CLIPPED == 0 { num += rho_r * r[i]; den += rho_r * rho_r; }
            if clip_bits & BIT_G_CLIPPED == 0 { num += rho_g * g[i]; den += rho_g * rho_g; }
            if clip_bits & BIT_B_CLIPPED == 0 { num += rho_b * b[i]; den += rho_b * rho_b; }
            let k_hat = num / den;

            let blend = (0.5 + 0.5 * ((support - 3) as f32 / 5.0)).clamp(0.5, 1.0);
            if clip_bits & BIT_R_CLIPPED != 0 {
                let est = r[i].max(k_hat * rho_r);
                r[i] += blend * (est - r[i]);
            }
            if clip_bits & BIT_G_CLIPPED != 0 {
                let est = g[i].max(k_hat * rho_g);
                g[i] += blend * (est - g[i]);
            }
            if clip_bits & BIT_B_CLIPPED != 0 {
                let est = b[i].max(k_hat * rho_b);
                b[i] += blend * (est - b[i]);
            }

            bitmask[i] = m | BIT_RECONSTRUCTED;
            validity[i] = V3_RECONSTRUCTED;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_limited_virtual_polarizer(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    y: &[f32],
    bitmask: &[u8],
    out_r: &mut [f32],
    out_g: &mut [f32],
    out_b: &mut [f32],
    out_y: &mut [f32],
    trans_out: &mut [f32],
    airlight_out: &mut [f32; 3],
    scratch: &mut [f32],
    acc_row: &mut [f32],
    w: usize,
    h: usize,
    max_omega: f32,
    t_min: f32,
) -> f32 {
    let n = w * h;
    let step = (n / 8192).max(1);

    let mut bright_samples: Vec<f32> = (0..n)
        .step_by(step)
        .filter(|&i| bitmask[i] & BIT_INVALID == 0)
        .map(|i| y[i])
        .collect();

    let mut thresh_y = 0.70f32;
    if bright_samples.len() > 16 {
        let idx96 = (bright_samples.len() as f64 * 0.96) as usize;
        bright_samples.select_nth_unstable_by(idx96, |a, b| a.total_cmp(b));
        thresh_y = bright_samples[idx96].max(0.50);
    }

    let (mut a_r, mut a_g, mut a_b, mut a_cnt) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for i in 0..n {
        if bitmask[i] & BIT_INVALID == 0 && y[i] >= thresh_y {
            a_r += r[i] as f64;
            a_g += g[i] as f64;
            a_b += b[i] as f64;
            a_cnt += 1;
        }
    }
    if a_cnt < 32 {
        out_r.copy_from_slice(r);
        out_g.copy_from_slice(g);
        out_b.copy_from_slice(b);
        out_y.copy_from_slice(y);
        trans_out.fill(1.0);
        return 0.0;
    }

    let air_r = (a_r / a_cnt as f64).clamp(0.35, 1.0) as f32;
    let air_g = (a_g / a_cnt as f64).clamp(0.35, 1.0) as f32;
    let air_b = (a_b / a_cnt as f64).clamp(0.35, 1.0) as f32;
    *airlight_out = [air_r, air_g, air_b];

    let mut min_norm = vec![0.0f32; n];
    for i in 0..n {
        let nr = r[i] / (air_r + EPS_NUM);
        let ng = g[i] / (air_g + EPS_NUM);
        let nb = b[i] / (air_b + EPS_NUM);
        min_norm[i] = nr.min(ng).min(nb);
    }

    let mut dark_channel = vec![0.0f32; n];
    min_filter_2d(&min_norm, scratch, &mut dark_channel, w, h, 5);

    let mut dc_samples: Vec<f32> = (0..n).step_by(step).map(|i| dark_channel[i]).collect();
    let idx90 = (dc_samples.len() as f64 * 0.90) as usize;
    dc_samples.select_nth_unstable_by(idx90, |a, b| a.total_cmp(b));
    let dc_p90 = dc_samples[idx90];

    let glare_presence = smoothstep(0.18, 0.55, dc_p90);
    let omega = max_omega * glare_presence;
    if omega < 0.02 {
        out_r.copy_from_slice(r);
        out_g.copy_from_slice(g);
        out_b.copy_from_slice(b);
        out_y.copy_from_slice(y);
        trans_out.fill(1.0);
        return 0.0;
    }

    let mut t_raw = vec![0.0f32; n];
    for i in 0..n {
        let bright_mask = smoothstep(0.60, 0.90, y[i]);
        t_raw[i] = (1.0 - omega * bright_mask * dark_channel[i]).clamp(t_min, 1.0);
    }
    guided_filter_gray(y, &t_raw, trans_out, scratch, acc_row, w, h, 40, 1e-2);

    for i in 0..n {
        let t = trans_out[i].clamp(t_min, 1.0);
        trans_out[i] = t;
        let inv_t = 1.0 / t;
        let min_c = r[i].min(g[i]).min(b[i]);
        let core_fade = smoothstep(0.70, 0.98, min_c);

        let jr = ((r[i] - air_r) * inv_t + air_r).max(0.0);
        let jg = ((g[i] - air_g) * inv_t + air_g).max(0.0);
        let jb = ((b[i] - air_b) * inv_t + air_b).max(0.0);

        out_r[i] = jr + core_fade * (r[i] - jr);
        out_g[i] = jg + core_fade * (g[i] - jg);
        out_b[i] = jb + core_fade * (b[i] - jb);
        out_y[i] = 0.2126 * out_r[i] + 0.7152 * out_g[i] + 0.0722 * out_b[i];
    }
    omega
}

#[allow(clippy::too_many_arguments)]
fn solve_ribd_fgs_illumination(
    log_lum: &[f32],
    log_u: &[f32],
    log_v: &[f32],
    reflectance_edge_out: &mut [f32],
    w: usize,
    h: usize,
    noise_floor: f32,
    iterations: usize,
) -> Vec<f32> {
    let n = w * h;
    let mut ell: Vec<f64> = log_lum.iter().map(|&v| v as f64).collect();

    for y in 1..h.saturating_sub(1) {
        let off = y * w;
        for x in 1..w.saturating_sub(1) {
            let i = off + x;
            let dux = log_u[i + 1] - log_u[i - 1];
            let duy = log_u[i + w] - log_u[i - w];
            let dvx = log_v[i + 1] - log_v[i - 1];
            let dvy = log_v[i + w] - log_v[i - w];
            let chroma_grad = (dux * dux + duy * duy + dvx * dvx + dvy * dvy).sqrt();
            reflectance_edge_out[i] = (chroma_grad / (0.18 + noise_floor)).clamp(0.0, 1.0);
        }
    }

    const LAMBDA_BASE: f64 = 45.0;
    const SIGMA_CHROMA: f64 = 0.12;
    let iters = iterations.max(1);
    let max_dim = w.max(h);
    let mut c_prime = vec![0.0f64; max_dim];
    let mut d_prime = vec![0.0f64; max_dim];
    let mut w_edge = vec![0.0f64; max_dim];

    for it in 0..iters {
        let lambda = 1.5 * LAMBDA_BASE * 4.0f64.powi((iters - 1 - it) as i32)
            / (4.0f64.powi(iters as i32) - 1.0);

        for y in 0..h {
            let off = y * w;
            for x in 0..w - 1 {
                let i = off + x;
                let d_chroma = ((log_u[i + 1] - log_u[i]).abs() + (log_v[i + 1] - log_v[i]).abs()) as f64;
                let d_lum = (log_lum[i + 1] - log_lum[i]).abs() as f64;
                let shadow_prob = (-d_chroma / SIGMA_CHROMA).exp() * (1.0 - (-d_lum / 0.25).exp());
                w_edge[x] = lambda * (1.0 - 0.85 * shadow_prob);
            }
            for x in 0..w {
                let a = if x > 0 { -w_edge[x - 1] } else { 0.0 };
                let c = if x < w - 1 { -w_edge[x] } else { 0.0 };
                let b_diag = 1.0 - a - c;
                let rhs = ell[off + x];
                if x == 0 {
                    c_prime[0] = c / b_diag;
                    d_prime[0] = rhs / b_diag;
                } else {
                    let denom = b_diag - a * c_prime[x - 1];
                    c_prime[x] = c / denom;
                    d_prime[x] = (rhs - a * d_prime[x - 1]) / denom;
                }
            }
            ell[off + w - 1] = d_prime[w - 1];
            for x in (0..w - 1).rev() {
                ell[off + x] = d_prime[x] - c_prime[x] * ell[off + x + 1];
            }
        }

        for x in 0..w {
            for y in 0..h - 1 {
                let i = y * w + x;
                let d_chroma = ((log_u[i + w] - log_u[i]).abs() + (log_v[i + w] - log_v[i]).abs()) as f64;
                let d_lum = (log_lum[i + w] - log_lum[i]).abs() as f64;
                let shadow_prob = (-d_chroma / SIGMA_CHROMA).exp() * (1.0 - (-d_lum / 0.25).exp());
                w_edge[y] = lambda * (1.0 - 0.85 * shadow_prob);
            }
            for y in 0..h {
                let a = if y > 0 { -w_edge[y - 1] } else { 0.0 };
                let c = if y < h - 1 { -w_edge[y] } else { 0.0 };
                let b_diag = 1.0 - a - c;
                let rhs = ell[y * w + x];
                if y == 0 {
                    c_prime[0] = c / b_diag;
                    d_prime[0] = rhs / b_diag;
                } else {
                    let denom = b_diag - a * c_prime[y - 1];
                    c_prime[y] = c / denom;
                    d_prime[y] = (rhs - a * d_prime[y - 1]) / denom;
                }
            }
            ell[(h - 1) * w + x] = d_prime[h - 1];
            for y in (0..h - 1).rev() {
                ell[y * w + x] = d_prime[y] - c_prime[y] * ell[(y + 1) * w + x];
            }
        }
    }

    ell.into_iter().map(|v| v as f32).collect()
}

fn estimate_adaptive_target_log_illumination(
    illum_log: &[f32],
    bitmask: &[u8],
    min_target_linear: f32,
) -> f32 {
    let n = illum_log.len();
    let step = (n / 4096).max(1);
    let mut samples: Vec<f32> = (0..n)
        .step_by(step)
        .filter(|&i| bitmask[i] & (BIT_INVALID | BIT_UNDEREXPOSED) == 0)
        .map(|i| illum_log[i])
        .collect();
    let floor_log = min_target_linear.max(0.05).ln();
    if samples.is_empty() {
        return floor_log;
    }
    let idx75 = (samples.len() as f64 * 0.75) as usize;
    samples.select_nth_unstable_by(idx75, |a, b| a.total_cmp(b));
    samples[idx75].max(floor_log)
}

#[allow(clippy::too_many_arguments)]
fn apply_constraint_gated_rollback(
    safe_r: &[f32],
    safe_g: &[f32],
    safe_b: &[f32],
    cand_r: &[f32],
    cand_g: &[f32],
    cand_b: &[f32],
    reflectance_edge: &[f32],
    local_var_y: &[f32],
    residual_sigma: f32,
    sigma_allowed: f32,
    max_hue_drift_rad: f32,
    bitmask: &mut [u8],
    out_r: &mut [f32],
    out_g: &mut [f32],
    out_b: &mut [f32],
    w: usize,
    h: usize,
) -> Vec<f32> {
    let n = w * h;
    let mut safe_y = vec![0.0f32; n];
    let mut cand_y = vec![0.0f32; n];
    for i in 0..n {
        safe_y[i] = 0.2126 * safe_r[i] + 0.7152 * safe_g[i] + 0.0722 * safe_b[i];
        cand_y[i] = 0.2126 * cand_r[i] + 0.7152 * cand_g[i] + 0.0722 * cand_b[i];
    }

    const ALPHA_LEVELS: [f32; 5] = [1.0, 0.5, 0.25, 0.125, 0.0];
    let mut alpha_raw = vec![0.0f32; n];

    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            let i = off + x;
            let lab_safe = linear_rgb_to_oklab(safe_r[i], safe_g[i], safe_b[i]);
            let chroma_safe = (lab_safe[1] * lab_safe[1] + lab_safe[2] * lab_safe[2]).sqrt();
            let hue_safe = lab_safe[2].atan2(lab_safe[1]);

            let check_grad = x > 0 && x < w - 1 && y > 0 && y < h - 1 && reflectance_edge[i] > 0.35;
            let gsx = if check_grad { safe_y[i + 1] - safe_y[i - 1] } else { 0.0 };
            let gsy = if check_grad { safe_y[i + w] - safe_y[i - w] } else { 0.0 };
            let gs_norm = (gsx * gsx + gsy * gsy).sqrt();

            let mut chosen_alpha = 0.0f32;
            for &a in &ALPHA_LEVELS {
                let tr = safe_r[i] + a * (cand_r[i] - safe_r[i]);
                let tg = safe_g[i] + a * (cand_g[i] - safe_g[i]);
                let tb = safe_b[i] + a * (cand_b[i] - safe_b[i]);
                let mut passed = true;

                if chroma_safe > 0.03 {
                    let lab_test = linear_rgb_to_oklab(tr, tg, tb);
                    let hue_test = lab_test[2].atan2(lab_test[1]);
                    let dh = (hue_test - hue_safe).sin().atan2((hue_test - hue_safe).cos()).abs();
                    if dh > max_hue_drift_rad {
                        passed = false;
                    }
                }
                if passed && check_grad && gs_norm > 2.0 * residual_sigma {
                    let gtx = (safe_y[i + 1] + a * (cand_y[i + 1] - safe_y[i + 1]))
                        - (safe_y[i - 1] + a * (cand_y[i - 1] - safe_y[i - 1]));
                    let gty = (safe_y[i + w] + a * (cand_y[i + w] - safe_y[i + w]))
                        - (safe_y[i - w] + a * (cand_y[i - w] - safe_y[i - w]));
                    if gsx * gtx + gsy * gty < 0.0 {
                        passed = false;
                    }
                }
                if passed && local_var_y[i] < 4.0 * residual_sigma * residual_sigma {
                    let eff_gain = (0.2126 * tr + 0.7152 * tg + 0.0722 * tb) / (safe_y[i] + EPS_NUM);
                    if eff_gain * residual_sigma > sigma_allowed * 1.05 {
                        passed = false;
                    }
                }
                if passed {
                    chosen_alpha = a;
                    break;
                }
            }
            alpha_raw[i] = chosen_alpha;
        }
    }

    const A_RAD: usize = 6;
    const INV_AREA: f32 = 1.0 / ((2 * A_RAD + 1) * (2 * A_RAD + 1)) as f32;
    let mut alpha_smooth = vec![0.0f32; n];
    let mut alpha_tmp = vec![0.0f32; n];
    let mut alpha_acc = vec![0.0f32; w];
    box_sum_2d(&alpha_raw, &mut alpha_tmp, &mut alpha_acc, &mut alpha_smooth, w, h, A_RAD);

    for i in 0..n {
        let a_final = (alpha_smooth[i] * INV_AREA).clamp(0.0, 1.0);
        alpha_smooth[i] = a_final;
        out_r[i] = safe_r[i] + a_final * (cand_r[i] - safe_r[i]);
        out_g[i] = safe_g[i] + a_final * (cand_g[i] - safe_g[i]);
        out_b[i] = safe_b[i] + a_final * (cand_b[i] - safe_b[i]);
        if a_final < 0.99 && (bitmask[i] & BIT_INVALID) == 0 {
            bitmask[i] |= BIT_ROLLBACK;
        }
    }
    alpha_smooth
}

// ============================================================================
// Spatial & Color-Space Utilities
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn compute_local_mean_var(
    src: &[f32],
    mean_out: &mut [f32],
    var_out: &mut [f32],
    scratch: &mut [f32],
    acc_row: &mut [f32],
    w: usize,
    h: usize,
    radius: usize,
) {
    let n = w * h;
    let inv_n = 1.0 / ((2 * radius + 1) * (2 * radius + 1)) as f32;
    box_sum_2d(src, scratch, acc_row, mean_out, w, h, radius);
    let mut sq = vec![0.0f32; n];
    for i in 0..n {
        mean_out[i] *= inv_n;
        sq[i] = src[i] * src[i];
    }
    box_sum_2d(&sq, scratch, acc_row, var_out, w, h, radius);
    for i in 0..n {
        let m = mean_out[i];
        var_out[i] = (var_out[i] * inv_n - m * m).max(0.0);
    }
}

fn box_sum_2d(
    src: &[f32],
    tmp: &mut [f32],
    acc_row: &mut [f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    radius: usize,
) {
    let r_i = radius as isize;
    let w_i = w as isize;
    let h_i = h as isize;

    for y in 0..h {
        let row = y * w;
        let mut acc = 0.0f64;
        for k in -r_i..=r_i {
            acc += src[row + k.clamp(0, w_i - 1) as usize] as f64;
        }
        tmp[row] = acc as f32;
        for x in 1..w {
            let add_x = (x + radius).min(w - 1);
            let sub_x = x.saturating_sub(radius + 1);
            acc += (src[row + add_x] - src[row + sub_x]) as f64;
            tmp[row + x] = acc as f32;
        }
    }

    acc_row.fill(0.0);
    for k in -r_i..=r_i {
        let in_row = k.clamp(0, h_i - 1) as usize * w;
        for x in 0..w {
            acc_row[x] += tmp[in_row + x];
        }
    }
    dst[..w].copy_from_slice(acc_row);

    for y in 1..h {
        let add_row = (y + radius).min(h - 1) * w;
        let sub_row = y.saturating_sub(radius + 1) * w;
        let out_row = y * w;
        for x in 0..w {
            acc_row[x] += tmp[add_row + x] - tmp[sub_row + x];
            dst[out_row + x] = acc_row[x];
        }
    }
}

fn min_filter_2d(src: &[f32], tmp: &mut [f32], dst: &mut [f32], w: usize, h: usize, radius: usize) {
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut m = f32::MAX;
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            for k in x0..=x1 {
                let v = src[row + k];
                if v < m { m = v; }
            }
            tmp[row + x] = m;
        }
    }
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        let out_row = y * w;
        for x in 0..w {
            let mut m = f32::MAX;
            for k in y0..=y1 {
                let v = tmp[k * w + x];
                if v < m { m = v; }
            }
            dst[out_row + x] = m;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn guided_filter_gray(
    guide: &[f32],
    src: &[f32],
    dst: &mut [f32],
    scratch: &mut [f32],
    acc_row: &mut [f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) {
    let n = w * h;
    let inv_n = 1.0 / ((2 * radius + 1) * (2 * radius + 1)) as f32;

    let mut mean_i = vec![0.0f32; n];
    let mut mean_p = vec![0.0f32; n];
    let mut corr_ii = vec![0.0f32; n];
    let mut corr_ip = vec![0.0f32; n];

    box_sum_2d(guide, scratch, acc_row, &mut mean_i, w, h, radius);
    box_sum_2d(src, scratch, acc_row, &mut mean_p, w, h, radius);

    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for i in 0..n {
        mean_i[i] *= inv_n;
        mean_p[i] *= inv_n;
        ii[i] = guide[i] * guide[i];
        ip[i] = guide[i] * src[i];
    }
    box_sum_2d(&ii, scratch, acc_row, &mut corr_ii, w, h, radius);
    box_sum_2d(&ip, scratch, acc_row, &mut corr_ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for i in 0..n {
        let var_i = (corr_ii[i] * inv_n - mean_i[i] * mean_i[i]).max(0.0);
        let cov_ip = corr_ip[i] * inv_n - mean_i[i] * mean_p[i];
        a[i] = cov_ip / (var_i + eps);
        b[i] = mean_p[i] - a[i] * mean_i[i];
    }

    let mut mean_a = vec![0.0f32; n];
    let mut mean_b = vec![0.0f32; n];
    box_sum_2d(&a, scratch, acc_row, &mut mean_a, w, h, radius);
    box_sum_2d(&b, scratch, acc_row, &mut mean_b, w, h, radius);

    for i in 0..n {
        dst[i] = (mean_a[i] * inv_n) * guide[i] + (mean_b[i] * inv_n);
    }
}

#[inline]
fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    let l_ = l.max(0.0).cbrt();
    let m_ = m.max(0.0).cbrt();
    let s_ = s.max(0.0).cbrt();
    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

#[inline]
fn oklab_to_linear_rgb(l_ok: f32, a: f32, b: f32) -> [f32; 3] {
    let l_ = l_ok + 0.3963377774 * a + 0.2158037573 * b;
    let m_ = l_ok - 0.1055613458 * a - 0.0638541728 * b;
    let s_ = l_ok - 0.0894841775 * a - 1.2914855480 * b;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

fn map_to_srgb_gamut_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let lab = linear_rgb_to_oklab(r.max(0.0), g.max(0.0), b.max(0.0));
    let l_ok = lab[0].clamp(0.0, 1.0);
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..6 {
        let mid = 0.5 * (lo + hi);
        let rgb = oklab_to_linear_rgb(l_ok, lab[1] * mid, lab[2] * mid);
        if (0.0..=1.0).contains(&rgb[0]) && (0.0..=1.0).contains(&rgb[1]) && (0.0..=1.0).contains(&rgb[2]) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let rgb = oklab_to_linear_rgb(l_ok, lab[1] * lo, lab[2] * lo);
    [rgb[0].clamp(0.0, 1.0), rgb[1].clamp(0.0, 1.0), rgb[2].clamp(0.0, 1.0)]
}