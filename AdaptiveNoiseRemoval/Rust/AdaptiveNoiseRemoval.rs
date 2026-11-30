use std::alloc::{alloc, alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::cmp::Ordering;
use std::ptr::{self, NonNull};
use std::slice;
use std::time::Instant;

const ALIGNMENT: usize = 64;
const EPS: f32 = 1e-12;

// ============================================================================
// 1. Memory and Image Data Structures (64-Byte Aligned, SoA / SIMD Friendly)
// ============================================================================

/// 64-byte (AVX-512 / cache-line) aligned contiguous f32 buffer.
pub struct AlignedBuffer {
    ptr: NonNull<f32>,
    len: usize,
    cap: usize,
}

unsafe impl Send for AlignedBuffer {}
unsafe impl Sync for AlignedBuffer {}

impl AlignedBuffer {
    pub fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }

    pub fn with_len(len: usize) -> Self {
        let mut buf = Self::new();
        buf.resize(len);
        buf
    }

    #[inline]
    fn layout_for(cap: usize) -> Layout {
        let bytes = cap
            .checked_mul(std::mem::size_of::<f32>())
            .expect("Buffer size overflow");
        let padded = (bytes + ALIGNMENT - 1) & !(ALIGNMENT - 1);
        Layout::from_size_align(padded.max(ALIGNMENT), ALIGNMENT).expect("Invalid layout")
    }

    pub fn resize(&mut self, new_len: usize) {
        if new_len > self.cap {
            self.deallocate();
            let layout = Self::layout_for(new_len);
            // SAFETY: layout size > 0 and align is power of two.
            let raw = unsafe { alloc_zeroed(layout) as *mut f32 };
            match NonNull::new(raw) {
                Some(p) => {
                    self.ptr = p;
                    self.cap = new_len;
                }
                None => handle_alloc_error(layout),
            }
        }
        self.len = new_len;
    }

    pub fn zero(&mut self) {
        if self.len > 0 {
            // SAFETY: ptr is valid for self.len f32 elements.
            unsafe {
                ptr::write_bytes(self.ptr.as_ptr(), 0, self.len);
            }
        }
    }

    pub fn clone_from_buf(&mut self, other: &AlignedBuffer) {
        self.resize(other.len);
        if self.len > 0 {
            self.as_mut_slice().copy_from_slice(other.as_slice());
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    fn deallocate(&mut self) {
        if self.cap > 0 {
            let layout = Self::layout_for(self.cap);
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
            self.ptr = NonNull::dangling();
            self.cap = 0;
            self.len = 0;
        }
    }
}

impl Default for AlignedBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        self.deallocate();
    }
}

/// Non-owning view over external raw image data.
#[derive(Clone, Copy)]
pub struct ImageView<'a, T> {
    pub data: &'a [T],
    pub width: usize,
    pub height: usize,
    pub channels: usize,     // 1: Grayscale, 3: RGB
    pub stride_elems: usize, // 0 means width * channels
}

/// Internal [0.0, 1.0] normalized planar (SoA) image representation.
#[derive(Default)]
pub struct PlanarImage {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub planes: Vec<AlignedBuffer>,
}

impl PlanarImage {
    pub fn allocate(&mut self, w: usize, h: usize, c: usize) {
        self.width = w;
        self.height = h;
        self.channels = c;
        self.planes.resize_with(c, AlignedBuffer::new);
        let n = w * h;
        for p in &mut self.planes {
            p.resize(n);
        }
    }
}

// ============================================================================
// 2. Configuration Parameters
// ============================================================================

#[derive(Clone, Debug)]
pub struct NoiseEstimationConfig {
    pub enable_multiscale_correlation: bool,
    pub enable_poisson_gaussian: bool,
    pub local_window_radius: usize,
}

impl Default for NoiseEstimationConfig {
    fn default() -> Self {
        Self {
            enable_multiscale_correlation: true,
            enable_poisson_gaussian: true,
            local_window_radius: 2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StructuralConfig {
    pub use_proxy_preclean: bool,
    pub weight_edge: f32,
    pub weight_texture: f32,
    pub weight_ridge: f32,
}

impl Default for StructuralConfig {
    fn default() -> Self {
        Self {
            use_proxy_preclean: true,
            weight_edge: 1.0,
            weight_texture: 0.85,
            weight_ridge: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RollbackConfig {
    pub enabled: bool,
    pub window_radius: usize,
    pub tau_grad: f32,
    pub tau_auto: f32,
    pub c_grad: f32,
    pub c_auto: f32,
    pub max_rollback_gamma: f32,
    pub sharpness_exp_p: f32,
    pub max_iterations: usize,
    pub stop_leakage_ratio: f32,
}

impl Default for RollbackConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            window_radius: 2,
            tau_grad: 0.30,
            tau_auto: 0.25,
            c_grad: 0.5,
            c_auto: 0.5,
            max_rollback_gamma: 0.85,
            sharpness_exp_p: 1.5,
            max_iterations: 2,
            stop_leakage_ratio: 0.01,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EnhancementConfig {
    pub enable_noise_aware_clahe: bool,
    pub clahe_max_clip_limit: f32,
    pub clahe_noise_sensitivity_k: f32,
    pub enable_adaptive_sharpening: bool,
    pub sharpening_max_gain: f32,
    pub clamp_local_extrema: bool,
}

impl Default for EnhancementConfig {
    fn default() -> Self {
        Self {
            enable_noise_aware_clahe: false,
            clahe_max_clip_limit: 3.0,
            clahe_noise_sensitivity_k: 4.0,
            enable_adaptive_sharpening: false,
            sharpening_max_gain: 0.60,
            clamp_local_extrema: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub process_in_ycbcr: bool,
    pub chroma_smoothing_boost: f32,
    pub export_diagnostic_maps: bool,
    pub noise: NoiseEstimationConfig,
    pub structure: StructuralConfig,
    pub rollback: RollbackConfig,
    pub enhancement: EnhancementConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            process_in_ycbcr: true,
            chroma_smoothing_boost: 1.25,
            export_diagnostic_maps: false,
            noise: NoiseEstimationConfig::default(),
            structure: StructuralConfig::default(),
            rollback: RollbackConfig::default(),
            enhancement: EnhancementConfig::default(),
        }
    }
}

// ============================================================================
// 3. Shared Analysis Core Reusable Between AED and ANR (ImageAnalysisCore)
// ============================================================================

#[derive(Default)]
pub struct ConfidenceMaps {
    pub noise: AlignedBuffer,
    pub edge: AlignedBuffer,
    pub texture: AlignedBuffer,
    pub ridge: AlignedBuffer,
    pub impulse_mask: AlignedBuffer,
}

#[derive(Default)]
pub struct StructureTensorMaps {
    pub grad_x: AlignedBuffer,
    pub grad_y: AlignedBuffer,
    pub orientation: AlignedBuffer,
    pub tangent_x: AlignedBuffer,
    pub tangent_y: AlignedBuffer,
    pub coherence: AlignedBuffer,
}

#[derive(Default)]
pub struct ImageAnalysisCore {
    pub width: usize,
    pub height: usize,
    pub is_populated: bool,
    pub local_mean: AlignedBuffer,
    pub local_var: AlignedBuffer,
    pub local_sigma_n2: AlignedBuffer,
    pub tensor: StructureTensorMaps,
    pub confidence: ConfidenceMaps,
    pub global_sigma_n: f32,
    pub poisson_a: f32,
    pub gaussian_b: f32,
    pub baseline_autocorr_rho0: f32,
}

impl ImageAnalysisCore {
    pub fn allocate(&mut self, w: usize, h: usize) {
        self.width = w;
        self.height = h;
        let n = w * h;
        self.local_mean.resize(n);
        self.local_var.resize(n);
        self.local_sigma_n2.resize(n);

        self.tensor.grad_x.resize(n);
        self.tensor.grad_y.resize(n);
        self.tensor.orientation.resize(n);
        self.tensor.tangent_x.resize(n);
        self.tensor.tangent_y.resize(n);
        self.tensor.coherence.resize(n);

        self.confidence.noise.resize(n);
        self.confidence.edge.resize(n);
        self.confidence.texture.resize(n);
        self.confidence.ridge.resize(n);
        self.confidence.impulse_mask.resize(n);
    }
}

// ============================================================================
// 4. Output and Diagnostics Structures
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct Diagnostics {
    pub estimated_global_sigma: f32,
    pub poisson_a: f32,
    pub gaussian_b: f32,
    pub baseline_autocorr_rho0: f32,
    pub impulse_pixel_ratio: f32,
    pub rollback_pixel_ratio: f32,
    pub iterations_executed: usize,
    pub elapsed_ms: f64,
}

#[derive(Default)]
pub struct AnrResult {
    pub denoised: PlanarImage,
    pub diagnostics: Diagnostics,
    pub noise_map: AlignedBuffer,
    pub rollback_beta_map: AlignedBuffer,
    pub confidence_maps: ConfidenceMaps,
}

// ============================================================================
// 5. Zero-Allocation Working Buffers (Workspace)
// ============================================================================

#[derive(Default)]
struct Workspace {
    width: usize,
    height: usize,

    proxy_y: AlignedBuffer,
    orig_copy: AlignedBuffer,
    impulse_out: AlignedBuffer,
    wiener_out: AlignedBuffer,
    denoised_tmp: AlignedBuffer,
    lambda_map: AlignedBuffer,
    beta_map: AlignedBuffer,

    scratch: AlignedBuffer,
    acc_row: AlignedBuffer,
    r_buf: AlignedBuffer,
    sum_r: AlignedBuffer,
    r_tilde: AlignedBuffer,
    dot_rd: AlignedBuffer,
    nrm_r2: AlignedBuffer,
    nrm_d2: AlignedBuffer,
    sum_dot: AlignedBuffer,
    sum_nr2: AlignedBuffer,
    sum_nd2: AlignedBuffer,
    r2: AlignedBuffer,
    sum_r2: AlignedBuffer,
    prod_shift: AlignedBuffer,
    sum_cov: AlignedBuffer,
    max_abs_cov: AlignedBuffer,

    jxx: AlignedBuffer,
    jxy: AlignedBuffer,
    jyy: AlignedBuffer,
    s_jxx: AlignedBuffer,
    s_jxy: AlignedBuffer,
    s_jyy: AlignedBuffer,

    convert_buf: Vec<f32>,
}

impl Workspace {
    fn ensure(&mut self, w: usize, h: usize) {
        if self.width == w && self.height == h {
            return;
        }
        self.width = w;
        self.height = h;
        let n = w * h;

        self.proxy_y.resize(n);
        self.orig_copy.resize(n);
        self.impulse_out.resize(n);
        self.wiener_out.resize(n);
        self.denoised_tmp.resize(n);
        self.lambda_map.resize(n);
        self.beta_map.resize(n);

        self.scratch.resize(n);
        self.acc_row.resize(w);
        self.r_buf.resize(n);
        self.sum_r.resize(n);
        self.r_tilde.resize(n);
        self.dot_rd.resize(n);
        self.nrm_r2.resize(n);
        self.nrm_d2.resize(n);
        self.sum_dot.resize(n);
        self.sum_nr2.resize(n);
        self.sum_nd2.resize(n);
        self.r2.resize(n);
        self.sum_r2.resize(n);
        self.prod_shift.resize(n);
        self.sum_cov.resize(n);
        self.max_abs_cov.resize(n);

        self.jxx.resize(n);
        self.jxy.resize(n);
        self.jyy.resize(n);
        self.s_jxx.resize(n);
        self.s_jxy.resize(n);
        self.s_jyy.resize(n);
    }
}

// ============================================================================
// 6. Main Class: AdaptiveNoiseRemoval
// ============================================================================

pub struct AdaptiveNoiseRemoval {
    config: Config,
    ws: Workspace,
    internal_core: ImageAnalysisCore,
}

impl AdaptiveNoiseRemoval {
    pub fn new(config: Config) -> Self {
        Self {
            config,
            ws: Workspace::default(),
            internal_core: ImageAnalysisCore::default(),
        }
    }

    pub fn set_config(&mut self, config: Config) {
        self.config = config;
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn process_u8(&mut self, input: ImageView<'_, u8>) -> AnrResult {
        let stride = if input.stride_elems > 0 {
            input.stride_elems
        } else {
            input.width * input.channels
        };
        let row_elems = input.width * input.channels;
        self.ws.convert_buf.resize(row_elems * input.height, 0.0);

        const INV255: f32 = 1.0 / 255.0;
        for y in 0..input.height {
            let src = &input.data[y * stride..y * stride + row_elems];
            let dst = &mut self.ws.convert_buf[y * row_elems..(y + 1) * row_elems];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = (s as f32) * INV255;
            }
        }

        // Temporarily move ownership to avoid borrow conflicts
        let buf = std::mem::take(&mut self.ws.convert_buf);
        let view = ImageView {
            data: &buf,
            width: input.width,
            height: input.height,
            channels: input.channels,
            stride_elems: 0,
        };
        let res = self.process_f32(view);
        self.ws.convert_buf = buf;
        res
    }

    pub fn process_u16(&mut self, input: ImageView<'_, u16>, max_value: u16) -> AnrResult {
        let stride = if input.stride_elems > 0 {
            input.stride_elems
        } else {
            input.width * input.channels
        };
        let row_elems = input.width * input.channels;
        self.ws.convert_buf.resize(row_elems * input.height, 0.0);

        let inv_max = if max_value > 0 {
            1.0 / (max_value as f32)
        } else {
            1.0 / 65535.0
        };
        for y in 0..input.height {
            let src = &input.data[y * stride..y * stride + row_elems];
            let dst = &mut self.ws.convert_buf[y * row_elems..(y + 1) * row_elems];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = ((s as f32) * inv_max).clamp(0.0, 1.0);
            }
        }

        let buf = std::mem::take(&mut self.ws.convert_buf);
        let view = ImageView {
            data: &buf,
            width: input.width,
            height: input.height,
            channels: input.channels,
            stride_elems: 0,
        };
        let res = self.process_f32(view);
        self.ws.convert_buf = buf;
        res
    }

    pub fn process_f32(&mut self, input: ImageView<'_, f32>) -> AnrResult {
        let mut core = std::mem::take(&mut self.internal_core);
        core.is_populated = false;
        let res = self.process_with_core(input, &mut core);
        self.internal_core = core;
        res
    }

    pub fn analyze_only(&mut self, input: ImageView<'_, f32>, core: &mut ImageAnalysisCore) {
        let (w, h) = (input.width, input.height);
        if w == 0 || h == 0 || input.data.is_empty() {
            return;
        }
        self.ws.ensure(w, h);
        core.allocate(w, h);

        let mut planar = PlanarImage::default();
        normalize_to_planar(input, &mut planar);
        if planar.channels == 3 && self.config.process_in_ycbcr {
            convert_rgb_to_ycbcr(&mut planar);
        }

        let y_plane = &planar.planes[0];
        if self.config.structure.use_proxy_preclean {
            build_analysis_proxy(y_plane.as_slice(), self.ws.proxy_y.as_mut_slice(), w, h);
        } else {
            self.ws.proxy_y.clone_from_buf(y_plane);
        }

        estimate_noise_statistics(y_plane, core, &self.config, &mut self.ws);
        if self.config.noise.enable_poisson_gaussian {
            estimate_poisson_gaussian_params(y_plane.as_slice(), core);
        }
        compute_structural_confidence(core, &mut self.ws);
        core.is_populated = true;
    }

    pub fn process_with_core(
        &mut self,
        input: ImageView<'_, f32>,
        shared_core: &mut ImageAnalysisCore,
    ) -> AnrResult {
        let t_start = Instant::now();
        let mut res = AnrResult::default();
        let (w, h) = (input.width, input.height);
        if w == 0 || h == 0 || input.data.is_empty() {
            return res;
        }

        self.ws.ensure(w, h);
        res.denoised.allocate(w, h, input.channels);
        normalize_to_planar(input, &mut res.denoised);

        let use_ycbcr = input.channels == 3 && self.config.process_in_ycbcr;
        if use_ycbcr {
            convert_rgb_to_ycbcr(&mut res.denoised);
        }

        // 1. Analysis Core
        if !shared_core.is_populated || shared_core.width != w || shared_core.height != h {
            shared_core.allocate(w, h);
            let y_plane = &res.denoised.planes[0];
            if self.config.structure.use_proxy_preclean {
                build_analysis_proxy(y_plane.as_slice(), self.ws.proxy_y.as_mut_slice(), w, h);
            } else {
                self.ws.proxy_y.clone_from_buf(y_plane);
            }
            estimate_noise_statistics(y_plane, shared_core, &self.config, &mut self.ws);
            if self.config.noise.enable_poisson_gaussian {
                estimate_poisson_gaussian_params(y_plane.as_slice(), shared_core);
            }
            compute_structural_confidence(shared_core, &mut self.ws);
            shared_core.is_populated = true;
        }

        let n = w * h;
        let mut final_rollback_ratio = 0.0f32;
        let mut executed_iters = 0usize;

        // 2. Per-Channel Filtering
        for ch in 0..res.denoised.channels {
            let strength_scale = if use_ycbcr && ch > 0 {
                self.config.chroma_smoothing_boost
            } else {
                1.0
            };

            let plane = &mut res.denoised.planes[ch];
            self.ws.orig_copy.clone_from_buf(plane);

            // A. Selective Adaptive Median (Impulse Suppression)
            detect_and_filter_impulse(
                self.ws.orig_copy.as_slice(),
                self.ws.impulse_out.as_mut_slice(),
                shared_core,
            );

            // B. Directional Adaptive Wiener Smoothing (AVX2 + FMA)
            apply_directional_wiener(
                self.ws.impulse_out.as_slice(),
                shared_core,
                self.ws.wiener_out.as_mut_slice(),
                strength_scale,
            );

            // C. Structure-Gated Fusion + Adaptive Residual Rollback Loop
            let max_it = if self.config.rollback.enabled {
                self.config.rollback.max_iterations.max(1)
            } else {
                1
            };

            for it in 0..max_it {
                if it == 0 {
                    apply_structure_gated_fusion(
                        self.ws.impulse_out.as_slice(),
                        self.ws.wiener_out.as_slice(),
                        shared_core,
                        &self.config,
                        self.ws.lambda_map.as_mut_slice(),
                        self.ws.denoised_tmp.as_mut_slice(),
                        strength_scale,
                    );
                } else {
                    let imp = self.ws.impulse_out.as_slice();
                    let wie = self.ws.wiener_out.as_slice();
                    let lam = self.ws.lambda_map.as_slice();
                    let tmp = self.ws.denoised_tmp.as_mut_slice();
                    for i in 0..n {
                        tmp[i] = imp[i] + lam[i] * (wie[i] - imp[i]);
                    }
                }

                if self.config.rollback.enabled && ch == 0 {
                    final_rollback_ratio = verify_and_rollback(
                        shared_core,
                        &self.config,
                        &mut self.ws,
                        plane.as_mut_slice(),
                    );
                    executed_iters = it + 1;
                    if final_rollback_ratio <= self.config.rollback.stop_leakage_ratio {
                        break;
                    }
                } else {
                    plane.clone_from_buf(&self.ws.denoised_tmp);
                    if ch == 0 {
                        executed_iters = 1;
                    }
                    break;
                }
            }
        }

        // 3. Optional Enhancements
        if self.config.enhancement.enable_noise_aware_clahe {
            apply_noise_aware_clahe(&mut res.denoised.planes[0], shared_core, &self.config);
        }
        if self.config.enhancement.enable_adaptive_sharpening {
            apply_adaptive_sharpening(
                &mut res.denoised.planes[0],
                shared_core,
                &self.config,
                &mut self.ws,
            );
        }

        if use_ycbcr {
            convert_ycbcr_to_rgb(&mut res.denoised);
        }

        // 4. Diagnostics and Map Export
        let impulse_cnt = shared_core
            .confidence
            .impulse_mask
            .as_slice()
            .iter()
            .filter(|&&v| v > 0.5)
            .count();

        res.diagnostics = Diagnostics {
            estimated_global_sigma: shared_core.global_sigma_n,
            poisson_a: shared_core.poisson_a,
            gaussian_b: shared_core.gaussian_b,
            baseline_autocorr_rho0: shared_core.baseline_autocorr_rho0,
            impulse_pixel_ratio: (impulse_cnt as f32) / (n as f32),
            rollback_pixel_ratio: final_rollback_ratio,
            iterations_executed: executed_iters,
            elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        };

        if self.config.export_diagnostic_maps {
            res.noise_map.clone_from_buf(&shared_core.local_sigma_n2);
            res.rollback_beta_map.clone_from_buf(&self.ws.beta_map);
            res.confidence_maps.noise.clone_from_buf(&shared_core.confidence.noise);
            res.confidence_maps.edge.clone_from_buf(&shared_core.confidence.edge);
            res.confidence_maps.texture.clone_from_buf(&shared_core.confidence.texture);
            res.confidence_maps.ridge.clone_from_buf(&shared_core.confidence.ridge);
            res.confidence_maps
                .impulse_mask
                .clone_from_buf(&shared_core.confidence.impulse_mask);
        }

        res
    }
}

// ============================================================================
// 7. Helper Math and Statistics Functions
// ============================================================================

#[inline]
fn clamp_isize(v: isize, hi: usize) -> usize {
    if v < 0 {
        0
    } else if (v as usize) >= hi {
        hi - 1
    } else {
        v as usize
    }
}

#[inline]
fn f32_cmp(a: &f32, b: &f32) -> Ordering {
    a.total_cmp(b)
}

fn compute_median(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mid = vals.len() / 2;
    *vals.select_nth_unstable_by(mid, f32_cmp).1
}

#[inline]
fn median9(a: &mut [f32; 9]) -> f32 {
    *a.select_nth_unstable_by(4, f32_cmp).1
}

#[inline]
fn median25(a: &mut [f32; 25]) -> f32 {
    *a.select_nth_unstable_by(12, f32_cmp).1
}

// ============================================================================
// 8. Input Preparation and Color Space Conversions
// ============================================================================

fn normalize_to_planar(input: ImageView<'_, f32>, out: &mut PlanarImage) {
    let (w, h, c) = (input.width, input.height, input.channels);
    let stride = if input.stride_elems > 0 {
        input.stride_elems
    } else {
        w * c
    };
    out.allocate(w, h, c);

    if c == 1 {
        let p0 = out.planes[0].as_mut_slice();
        for y in 0..h {
            let src = &input.data[y * stride..y * stride + w];
            let dst = &mut p0[y * w..(y + 1) * w];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s.clamp(0.0, 1.0);
            }
        }
    } else if c == 3 {
        let (p0, rest) = out.planes.split_at_mut(1);
        let (p1, p2) = rest.split_at_mut(1);
        let (s0, s1, s2) = (p0[0].as_mut_slice(), p1[0].as_mut_slice(), p2[0].as_mut_slice());
        for y in 0..h {
            let src = &input.data[y * stride..y * stride + w * 3];
            let off = y * w;
            for x in 0..w {
                s0[off + x] = src[3 * x].clamp(0.0, 1.0);
                s1[off + x] = src[3 * x + 1].clamp(0.0, 1.0);
                s2[off + x] = src[3 * x + 2].clamp(0.0, 1.0);
            }
        }
    }
}

fn convert_rgb_to_ycbcr(img: &mut PlanarImage) {
    if img.channels != 3 {
        return;
    }
    let (p0, rest) = img.planes.split_at_mut(1);
    let (p1, p2) = rest.split_at_mut(1);
    let (r, g, b) = (p0[0].as_mut_slice(), p1[0].as_mut_slice(), p2[0].as_mut_slice());

    for i in 0..r.len() {
        let (rv, gv, bv) = (r[i], g[i], b[i]);
        r[i] = 0.299 * rv + 0.587 * gv + 0.114 * bv;
        g[i] = -0.168736 * rv - 0.331264 * gv + 0.5 * bv + 0.5;
        b[i] = 0.5 * rv - 0.418688 * gv - 0.081312 * bv + 0.5;
    }
}

fn convert_ycbcr_to_rgb(img: &mut PlanarImage) {
    if img.channels != 3 {
        return;
    }
    let (p0, rest) = img.planes.split_at_mut(1);
    let (p1, p2) = rest.split_at_mut(1);
    let (y_p, cb_p, cr_p) = (p0[0].as_mut_slice(), p1[0].as_mut_slice(), p2[0].as_mut_slice());

    for i in 0..y_p.len() {
        let y = y_p[i];
        let cb = cb_p[i] - 0.5;
        let cr = cr_p[i] - 0.5;
        y_p[i] = (y + 1.402 * cr).clamp(0.0, 1.0);
        cb_p[i] = (y - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 1.0);
        cr_p[i] = (y + 1.772 * cb).clamp(0.0, 1.0);
    }
}

// ============================================================================
// 9. Proxy Pre-Cleaning, Noise Estimation, and Structural Confidence Maps
// ============================================================================

fn build_analysis_proxy(src: &[f32], dst: &mut [f32], w: usize, h: usize) {
    let mut win = [0.0f32; 9];
    for y in 0..h {
        let y0 = clamp_isize(y as isize - 1, h);
        let y2 = clamp_isize(y as isize + 1, h);
        let r0 = &src[y0 * w..(y0 + 1) * w];
        let r1 = &src[y * w..(y + 1) * w];
        let r2 = &src[y2 * w..(y2 + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            let x0 = clamp_isize(x as isize - 1, w);
            let x2 = clamp_isize(x as isize + 1, w);
            win = [r0[x0], r0[x], r0[x2], r1[x0], r1[x], r1[x2], r2[x0], r2[x], r2[x2]];
            out[x] = median9(&mut win);
        }
    }
}

fn estimate_noise_statistics(
    src_y: &AlignedBuffer,
    core: &mut ImageAnalysisCore,
    cfg: &Config,
    ws: &mut Workspace,
) {
    let (w, h) = (core.width, core.height);
    let n = w * h;
    let r = cfg.noise.local_window_radius;
    let inv_n = 1.0 / (((2 * r + 1) * (2 * r + 1)) as f32);

    box_sum_2d(
        src_y.as_slice(),
        ws.scratch.as_mut_slice(),
        ws.acc_row.as_mut_slice(),
        core.local_mean.as_mut_slice(),
        w,
        h,
        r,
    );
    {
        let s = src_y.as_slice();
        let lm = core.local_mean.as_mut_slice();
        let r2 = ws.r2.as_mut_slice();
        for i in 0..n {
            lm[i] *= inv_n;
            r2[i] = s[i] * s[i];
        }
    }
    box_sum_2d(
        ws.r2.as_slice(),
        ws.scratch.as_mut_slice(),
        ws.acc_row.as_mut_slice(),
        core.local_var.as_mut_slice(),
        w,
        h,
        r,
    );
    {
        let lm = core.local_mean.as_slice();
        let lv = core.local_var.as_mut_slice();
        for i in 0..n {
            lv[i] = (lv[i] * inv_n - lm[i] * lm[i]).max(0.0);
        }
    }

    let s = src_y.as_slice();
    let mut abs_lap = Vec::with_capacity(n / 4);
    for y in (1..h.saturating_sub(1)).step_by(2) {
        let ru = &s[(y - 1) * w..y * w];
        let rc = &s[y * w..(y + 1) * w];
        let rd = &s[(y + 1) * w..(y + 2) * w];
        for x in (1..w.saturating_sub(1)).step_by(2) {
            let lap = ru[x] + rd[x] + rc[x - 1] + rc[x + 1] - 4.0 * rc[x];
            abs_lap.push(lap.abs());
        }
    }

    const NORM_LAP: f32 = 0.67449 * 4.472135955; // 0.67449 * sqrt(20)
    let sigma_s1 = compute_median(&mut abs_lap) / NORM_LAP;

    let mut corr_factor = 1.0f32;
    if cfg.noise.enable_multiscale_correlation && w >= 16 && h >= 16 {
        let mut abs_lap_s2 = Vec::with_capacity(n / 16);
        for y in (2..h - 2).step_by(4) {
            let ru = &s[(y - 2) * w..(y - 1) * w];
            let rc = &s[y * w..(y + 1) * w];
            let rd = &s[(y + 2) * w..(y + 3) * w];
            for x in (2..w - 2).step_by(4) {
                let lap = ru[x] + rd[x] + rc[x - 2] + rc[x + 2] - 4.0 * rc[x];
                abs_lap_s2.push(lap.abs());
            }
        }
        let sigma_s2 = compute_median(&mut abs_lap_s2) / NORM_LAP;
        if sigma_s1 > 1e-6 && sigma_s2 > sigma_s1 {
            corr_factor = (sigma_s2 / sigma_s1).clamp(1.0, 2.0);
            core.baseline_autocorr_rho0 = (1.0 - (sigma_s1 / sigma_s2)).clamp(0.0, 0.4);
        } else {
            core.baseline_autocorr_rho0 = 0.0;
        }
    }

    core.global_sigma_n = sigma_s1 * corr_factor;
    core.poisson_a = 0.0;
    core.gaussian_b = core.global_sigma_n * core.global_sigma_n;
    core.local_sigma_n2.as_mut_slice().fill(core.gaussian_b);
}

fn estimate_poisson_gaussian_params(src_y: &[f32], core: &mut ImageAnalysisCore) {
    let (w, h) = (core.width, core.height);
    let block = 16usize;
    if w < block * 2 || h < block * 2 {
        return;
    }

    let mut stats: Vec<(f32, f32)> = Vec::with_capacity((w / block) * (h / block));
    let inv = 1.0 / ((block * block) as f64);

    for by in (0..=h - block).step_by(block) {
        for bx in (0..=w - block).step_by(block) {
            let (mut sum, mut sum2) = (0.0f64, 0.0f64);
            for y in by..by + block {
                let row = &src_y[y * w..(y + 1) * w];
                for &val in &row[bx..bx + block] {
                    let v = val as f64;
                    sum += v;
                    sum2 += v * v;
                }
            }
            let m = (sum * inv) as f32;
            let v = (sum2 * inv - (m as f64) * (m as f64)).max(0.0) as f32;
            if m > 0.03 && m < 0.97 {
                stats.push((m, v));
            }
        }
    }

    if stats.len() < 12 {
        return;
    }

    stats.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    let keep = (stats.len() * 30 / 100).max(8);
    stats.truncate(keep);

    let mut slopes = Vec::with_capacity(keep * (keep - 1) / 2);
    for i in 0..keep {
        for j in (i + 1)..keep {
            let dm = stats[j].0 - stats[i].0;
            if dm.abs() > 0.05 {
                slopes.push((stats[j].1 - stats[i].1) / dm);
            }
        }
    }
    if slopes.is_empty() {
        return;
    }

    let a_est = compute_median(&mut slopes).max(0.0);
    let mut intercepts: Vec<f32> = stats.iter().map(|&(m, v)| v - a_est * m).collect();
    let b_est = compute_median(&mut intercepts).max(1e-7);

    core.poisson_a = a_est;
    core.gaussian_b = b_est;

    let lm = core.local_mean.as_slice();
    let sn2 = core.local_sigma_n2.as_mut_slice();
    for i in 0..sn2.len() {
        sn2[i] = (a_est * lm[i] + b_est).max(1e-7);
    }
}

fn compute_structural_confidence(core: &mut ImageAnalysisCore, ws: &mut Workspace) {
    let (w, h) = (core.width, core.height);
    core.tensor.grad_x.zero();
    core.tensor.grad_y.zero();
    ws.jxx.zero();
    ws.jxy.zero();
    ws.jyy.zero();

    {
        let py = ws.proxy_y.as_slice();
        let gxs = core.tensor.grad_x.as_mut_slice();
        let gys = core.tensor.grad_y.as_mut_slice();
        let jxx = ws.jxx.as_mut_slice();
        let jxy = ws.jxy.as_mut_slice();
        let jyy = ws.jyy.as_mut_slice();

        for y in 1..h.saturating_sub(1) {
            let ru = &py[(y - 1) * w..y * w];
            let rc = &py[y * w..(y + 1) * w];
            let rd = &py[(y + 1) * w..(y + 2) * w];
            let off = y * w;
            for x in 1..w.saturating_sub(1) {
                let gx = 0.125
                    * ((ru[x + 1] + 2.0 * rc[x + 1] + rd[x + 1])
                        - (ru[x - 1] + 2.0 * rc[x - 1] + rd[x - 1]));
                let gy = 0.125
                    * ((rd[x - 1] + 2.0 * rd[x] + rd[x + 1])
                        - (ru[x - 1] + 2.0 * ru[x] + ru[x + 1]));
                gxs[off + x] = gx;
                gys[off + x] = gy;
                jxx[off + x] = gx * gx;
                jxy[off + x] = gx * gy;
                jyy[off + x] = gy * gy;
            }
        }
    }

    box_sum_2d(ws.jxx.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.s_jxx.as_mut_slice(), w, h, 2);
    box_sum_2d(ws.jxy.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.s_jxy.as_mut_slice(), w, h, 2);
    box_sum_2d(ws.jyy.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.s_jyy.as_mut_slice(), w, h, 2);

    const INV25: f32 = 1.0 / 25.0;
    let py = ws.proxy_y.as_slice();
    let sjxx = ws.s_jxx.as_slice();
    let sjxy = ws.s_jxy.as_slice();
    let sjyy = ws.s_jyy.as_slice();

    for y in 0..h {
        let yu = clamp_isize(y as isize - 1, h);
        let yd = clamp_isize(y as isize + 1, h);
        let off = y * w;
        for x in 0..w {
            let i = off + x;
            let jxx = sjxx[i] * INV25;
            let jxy = sjxy[i] * INV25;
            let jyy = sjyy[i] * INV25;

            let trace = jxx + jyy;
            let diff = jxx - jyy;
            let disc = (diff * diff + 4.0 * jxy * jxy).sqrt();
            let lam1 = 0.5 * (trace + disc);
            let lam2 = (0.5 * (trace - disc)).max(0.0);

            let coherence = if lam1 + lam2 > EPS {
                (lam1 - lam2) / (lam1 + lam2 + EPS)
            } else {
                0.0
            };
            let theta = 0.5 * (2.0 * jxy).atan2(diff);

            core.tensor.coherence.as_mut_slice()[i] = coherence;
            core.tensor.orientation.as_mut_slice()[i] = theta;
            core.tensor.tangent_x.as_mut_slice()[i] = -theta.sin();
            core.tensor.tangent_y.as_mut_slice()[i] = theta.cos();

            let sig_n2 = core.local_sigma_n2.as_slice()[i];
            let sigma_n = (sig_n2 + EPS).sqrt();

            let gx = core.tensor.grad_x.as_slice()[i];
            let gy = core.tensor.grad_y.as_slice()[i];
            let gmag = (gx * gx + gy * gy).sqrt();
            let snr_edge = gmag / (2.5 * sigma_n + 1e-4);
            let e_conf = ((snr_edge - 0.5) * (0.4 + 0.6 * coherence)).clamp(0.0, 1.0);

            let xl = clamp_isize(x as isize - 1, w);
            let xr = clamp_isize(x as isize + 1, w);
            let c_val = py[i];
            let dxx = py[off + xl] + py[off + xr] - 2.0 * c_val;
            let dyy = py[yu * w + x] + py[yd * w + x] - 2.0 * c_val;
            let ridge_resp = dxx.abs().max(dyy.abs());
            let r_conf = ((ridge_resp / (3.0 * sigma_n + 1e-4) - 0.6) * coherence).clamp(0.0, 1.0);

            let lv = core.local_var.as_slice()[i];
            let var_ratio = lv / (sig_n2 + EPS);
            let t_conf = ((var_ratio - 2.0) * 0.25 * (1.0 - coherence)).clamp(0.0, 1.0);
            let n_conf = (sig_n2 / (lv + sig_n2 + EPS) * 1.4).clamp(0.0, 1.0);

            core.confidence.edge.as_mut_slice()[i] = e_conf;
            core.confidence.ridge.as_mut_slice()[i] = r_conf;
            core.confidence.texture.as_mut_slice()[i] = t_conf;
            core.confidence.noise.as_mut_slice()[i] = n_conf;
        }
    }
}

// ============================================================================
// 10. Selective Adaptive Median (Impulse Removal)
// ============================================================================

fn detect_and_filter_impulse(src: &[f32], out: &mut [f32], core: &mut ImageAnalysisCore) {
    let (w, h) = (core.width, core.height);
    let mut win3 = [0.0f32; 9];
    let mut abs_dev3 = [0.0f32; 9];
    let mut win5 = [0.0f32; 25];

    let ridge = core.confidence.ridge.as_slice();
    let imp_mask = core.confidence.impulse_mask.as_mut_slice();

    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            let i = off + x;
            let val = src[i];

            let mut idx = 0;
            for dy in -1isize..=1 {
                let yy = clamp_isize(y as isize + dy, h);
                let row = &src[yy * w..(yy + 1) * w];
                for dx in -1isize..=1 {
                    win3[idx] = row[clamp_isize(x as isize + dx, w)];
                    idx += 1;
                }
            }

            let med3 = median9(&mut win3);
            for k in 0..9 {
                abs_dev3[k] = (win3[k] - med3).abs();
            }
            let mad3 = median9(&mut abs_dev3);
            let z_m = (val - med3).abs() / (1.4826 * mad3 + 1e-4);

            let impulse_thresh = 3.5 * (1.0 + 1.5 * ridge[i]);
            if z_m > impulse_thresh {
                imp_mask[i] = ((z_m - impulse_thresh) / 3.0).clamp(0.0, 1.0);
                if med3 <= 0.01 || med3 >= 0.99 {
                    let mut idx5 = 0;
                    for dy in -2isize..=2 {
                        let yy = clamp_isize(y as isize + dy, h);
                        let row = &src[yy * w..(yy + 1) * w];
                        for dx in -2isize..=2 {
                            win5[idx5] = row[clamp_isize(x as isize + dx, w)];
                            idx5 += 1;
                        }
                    }
                    out[i] = median25(&mut win5);
                } else {
                    out[i] = med3;
                }
            } else {
                imp_mask[i] = 0.0;
                out[i] = val;
            }
        }
    }
}

// ============================================================================
// 11. Directional Adaptive Wiener Smoothing (Runtime AVX2 + FMA & Scalar Fallback)
// ============================================================================

#[inline]
fn directional_wiener_pixel_scalar(
    src: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    coh: f32,
    tx: f32,
    ty: f32,
    sig_n2_base: f32,
    strength_scale: f32,
) -> f32 {
    let sig_par = 1.6 * strength_scale;
    let sig_perp = (1.6 * (1.0 - 0.78 * coh) * strength_scale).max(0.35);
    let inv_2par2 = 0.5 / (sig_par * sig_par);
    let inv_2perp2 = 0.5 / (sig_perp * sig_perp);

    let (mut w_sum, mut mean_acc, mut sq_acc) = (0.0f32, 0.0f32, 0.0f32);
    for dy in -2isize..=2 {
        let yy = clamp_isize(y as isize + dy, h);
        let row = &src[yy * w..(yy + 1) * w];
        for dx in -2isize..=2 {
            let (fdx, fdy) = (dx as f32, dy as f32);
            let u_par = fdx * tx + fdy * ty;
            let u_perp = -fdx * ty + fdy * tx;
            let wt = (-(u_par * u_par * inv_2par2 + u_perp * u_perp * inv_2perp2)).exp();
            let v = row[clamp_isize(x as isize + dx, w)];
            w_sum += wt;
            mean_acc += wt * v;
            sq_acc += wt * v * v;
        }
    }

    let mu = mean_acc / (w_sum + EPS);
    let local_v = ((sq_acc / (w_sum + EPS)) - mu * mu).max(0.0);
    let sig_n2 = sig_n2_base * strength_scale;
    let gain = (local_v - sig_n2).max(0.0) / (local_v + EPS);
    mu + gain * (src[y * w + x] - mu)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fast_exp_neg_avx2(mut x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let min_x = _mm256_set1_ps(-87.0);
    let log2e = _mm256_set1_ps(1.4426950408889634);
    let ln2 = _mm256_set1_ps(0.6931471805599453);
    let c1 = _mm256_set1_ps(1.0);
    let c2 = _mm256_set1_ps(0.5);
    let c3 = _mm256_set1_ps(0.16666667);
    let c4 = _mm256_set1_ps(0.04166667);

    x = _mm256_max_ps(x, min_x);
    let n = _mm256_round_ps(
        _mm256_mul_ps(x, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(n, ln2, x);

    let mut p = _mm256_fmadd_ps(r, c4, c3);
    p = _mm256_fmadd_ps(r, p, c2);
    p = _mm256_fmadd_ps(r, p, c1);
    p = _mm256_fmadd_ps(r, p, c1);

    let mut ni = _mm256_cvtps_epi32(n);
    ni = _mm256_add_epi32(ni, _mm256_set1_epi32(127));
    ni = _mm256_slli_epi32(ni, 23);
    let pow2n = _mm256_castsi256_ps(ni);

    _mm256_mul_ps(pow2n, p)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn apply_directional_wiener_avx2(
    src: &[f32],
    core: &ImageAnalysisCore,
    dst: &mut [f32],
    strength_scale: f32,
) {
    use std::arch::x86_64::*;
    let (w, h) = (core.width, core.height);
    let coh_p = core.tensor.coherence.as_slice();
    let tx_p = core.tensor.tangent_x.as_slice();
    let ty_p = core.tensor.tangent_y.as_slice();
    let sn2_p = core.local_sigma_n2.as_slice();

    let sig_par = 1.6 * strength_scale;
    let v_inv_2par2 = _mm256_set1_ps(0.5 / (sig_par * sig_par));
    let v_scale = _mm256_set1_ps(strength_scale);
    let v_1p6_scale = _mm256_set1_ps(1.6 * strength_scale);
    let v_0p78 = _mm256_set1_ps(0.78);
    let v_min_perp = _mm256_set1_ps(0.35);
    let v_half = _mm256_set1_ps(0.5);
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_setzero_ps();
    let v_eps = _mm256_set1_ps(EPS);

    for y in 0..h {
        let off = y * w;
        if y < 2 || y >= h - 2 || w < 12 {
            for x in 0..w {
                let i = off + x;
                dst[i] = directional_wiener_pixel_scalar(
                    src, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale,
                );
            }
            continue;
        }

        for x in 0..2 {
            let i = off + x;
            dst[i] = directional_wiener_pixel_scalar(
                src, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale,
            );
        }

        let mut x = 2usize;
        let x_vec_end = w - 2 - 7;
        while x < x_vec_end {
            let idx = off + x;
            let v_tx = _mm256_loadu_ps(tx_p.as_ptr().add(idx));
            let v_ty = _mm256_loadu_ps(ty_p.as_ptr().add(idx));
            let v_coh = _mm256_loadu_ps(coh_p.as_ptr().add(idx));

            let v_sig_perp = _mm256_max_ps(
                v_min_perp,
                _mm256_mul_ps(v_1p6_scale, _mm256_fnmadd_ps(v_0p78, v_coh, v_one)),
            );
            let v_inv_2perp2 = _mm256_div_ps(v_half, _mm256_mul_ps(v_sig_perp, v_sig_perp));

            let mut v_wsum = v_zero;
            let mut v_macc = v_zero;
            let mut v_sqacc = v_zero;

            for dy in -2isize..=2 {
                let row_ptr = src.as_ptr().add(((y as isize + dy) as usize) * w + x);
                let v_dy = _mm256_set1_ps(dy as f32);
                let v_dy_ty = _mm256_mul_ps(v_dy, v_ty);
                let v_dy_tx = _mm256_mul_ps(v_dy, v_tx);

                for dx in -2isize..=2 {
                    let v_dx = _mm256_set1_ps(dx as f32);
                    let u_par = _mm256_fmadd_ps(v_dx, v_tx, v_dy_ty);
                    let u_perp = _mm256_fnmadd_ps(v_dx, v_ty, v_dy_tx);

                    let dist2 = _mm256_fmadd_ps(
                        _mm256_mul_ps(u_par, u_par),
                        v_inv_2par2,
                        _mm256_mul_ps(_mm256_mul_ps(u_perp, u_perp), v_inv_2perp2),
                    );
                    let wt = fast_exp_neg_avx2(_mm256_sub_ps(v_zero, dist2));
                    let v = _mm256_loadu_ps(row_ptr.offset(dx));

                    v_wsum = _mm256_add_ps(v_wsum, wt);
                    v_macc = _mm256_fmadd_ps(wt, v, v_macc);
                    v_sqacc = _mm256_fmadd_ps(wt, _mm256_mul_ps(v, v), v_sqacc);
                }
            }

            let inv_w = _mm256_div_ps(v_one, _mm256_add_ps(v_wsum, v_eps));
            let mu = _mm256_mul_ps(v_macc, inv_w);
            let local_v = _mm256_max_ps(
                v_zero,
                _mm256_fnmadd_ps(mu, mu, _mm256_mul_ps(v_sqacc, inv_w)),
            );

            let sig_n2 = _mm256_mul_ps(_mm256_loadu_ps(sn2_p.as_ptr().add(idx)), v_scale);
            let gain = _mm256_div_ps(
                _mm256_max_ps(v_zero, _mm256_sub_ps(local_v, sig_n2)),
                _mm256_add_ps(local_v, v_eps),
            );

            let v_src = _mm256_loadu_ps(src.as_ptr().add(idx));
            let v_out = _mm256_fmadd_ps(gain, _mm256_sub_ps(v_src, mu), mu);
            _mm256_storeu_ps(dst.as_mut_ptr().add(idx), v_out);
            x += 8;
        }

        while x < w {
            let i = off + x;
            dst[i] = directional_wiener_pixel_scalar(
                src, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale,
            );
            x += 1;
        }
    }
}

fn apply_directional_wiener(
    src: &[f32],
    core: &ImageAnalysisCore,
    dst: &mut [f32],
    strength_scale: f32,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                apply_directional_wiener_avx2(src, core, dst, strength_scale);
            }
            return;
        }
    }

    let (w, h) = (core.width, core.height);
    let coh_p = core.tensor.coherence.as_slice();
    let tx_p = core.tensor.tangent_x.as_slice();
    let ty_p = core.tensor.tangent_y.as_slice();
    let sn2_p = core.local_sigma_n2.as_slice();

    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            let i = off + x;
            dst[i] = directional_wiener_pixel_scalar(
                src, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale,
            );
        }
    }
}

// ============================================================================
// 12. Structure-Gated Fusion & O(1) Residual Rollback
// ============================================================================

fn apply_structure_gated_fusion(
    orig: &[f32],
    filtered: &[f32],
    core: &ImageAnalysisCore,
    cfg: &Config,
    lambda_map: &mut [f32],
    denoised_out: &mut [f32],
    strength_scale: f32,
) {
    let we = cfg.structure.weight_edge;
    let wt = cfg.structure.weight_texture;
    let wr = cfg.structure.weight_ridge;
    let e = core.confidence.edge.as_slice();
    let t = core.confidence.texture.as_slice();
    let r = core.confidence.ridge.as_slice();
    let n_conf = core.confidence.noise.as_slice();

    for i in 0..orig.len() {
        let p = (we * e[i]).max(wt * t[i]).max(wr * r[i]).clamp(0.0, 1.0);
        let lam = (n_conf[i] * (1.0 - p) * strength_scale).clamp(0.0, 1.0);
        lambda_map[i] = lam;
        denoised_out[i] = orig[i] + lam * (filtered[i] - orig[i]);
    }
}

fn verify_and_rollback(
    core: &ImageAnalysisCore,
    cfg: &Config,
    ws: &mut Workspace,
    out_final: &mut [f32],
) -> f32 {
    let (w, h) = (core.width, core.height);
    let n = w * h;
    let p = &cfg.rollback;
    let n_area = (2 * p.window_radius + 1) * (2 * p.window_radius + 1);
    let inv_n = 1.0 / (n_area as f32);
    let inv_tg = 1.0 / (1.0 - p.tau_grad).max(1e-4);
    let inv_ta = 1.0 / (1.0 - p.tau_auto).max(1e-4);

    // 1. R and R_tilde
    {
        let orig = ws.orig_copy.as_slice();
        let den = ws.denoised_tmp.as_slice();
        let r_buf = ws.r_buf.as_mut_slice();
        for i in 0..n {
            r_buf[i] = orig[i] - den[i];
        }
    }
    box_sum_2d(
        ws.r_buf.as_slice(),
        ws.scratch.as_mut_slice(),
        ws.acc_row.as_mut_slice(),
        ws.sum_r.as_mut_slice(),
        w,
        h,
        p.window_radius,
    );
    {
        let r_buf = ws.r_buf.as_slice();
        let sr = ws.sum_r.as_slice();
        let rt = ws.r_tilde.as_mut_slice();
        for i in 0..n {
            rt[i] = r_buf[i] - sr[i] * inv_n;
        }
    }

    // 2. Gradyan Korelasyonu (S_grad)
    ws.dot_rd.zero();
    ws.nrm_r2.zero();
    ws.nrm_d2.zero();
    {
        let r_buf = ws.r_buf.as_slice();
        let den = ws.denoised_tmp.as_slice();
        let dot = ws.dot_rd.as_mut_slice();
        let nr2 = ws.nrm_r2.as_mut_slice();
        let nd2 = ws.nrm_d2.as_mut_slice();

        for y in 1..h.saturating_sub(1) {
            let (ru, rc, rd) = ((y - 1) * w, y * w, (y + 1) * w);
            for x in 1..w.saturating_sub(1) {
                let idx = rc + x;
                let gx_r = r_buf[idx + 1] - r_buf[idx - 1];
                let gy_r = r_buf[rd + x] - r_buf[ru + x];
                let gx_d = den[idx + 1] - den[idx - 1];
                let gy_d = den[rd + x] - den[ru + x];

                dot[idx] = gx_r * gx_d + gy_r * gy_d;
                nr2[idx] = gx_r * gx_r + gy_r * gy_r;
                nd2[idx] = gx_d * gx_d + gy_d * gy_d;
            }
        }
    }
    box_sum_2d(ws.dot_rd.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.sum_dot.as_mut_slice(), w, h, p.window_radius);
    box_sum_2d(ws.nrm_r2.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.sum_nr2.as_mut_slice(), w, h, p.window_radius);
    box_sum_2d(ws.nrm_d2.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.sum_nd2.as_mut_slice(), w, h, p.window_radius);

    // 3. Yerel Otokorelasyon (S_auto)
    {
        let rt = ws.r_tilde.as_slice();
        let r2 = ws.r2.as_mut_slice();
        for i in 0..n {
            r2[i] = rt[i] * rt[i];
        }
    }
    box_sum_2d(ws.r2.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.sum_r2.as_mut_slice(), w, h, p.window_radius);

    ws.max_abs_cov.zero();
    let shifts: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
    for &(dx, dy) in &shifts {
        let y_start = (-dy).max(0) as usize;
        let y_end = ((h as isize - 1).min(h as isize - 1 - dy)).max(0) as usize;
        let x_start = (-dx).max(0) as usize;
        let x_end = ((w as isize - 1).min(w as isize - 1 - dx)).max(0) as usize;

        ws.prod_shift.zero();
        {
            let rt = ws.r_tilde.as_slice();
            let ps = ws.prod_shift.as_mut_slice();
            for y in y_start..=y_end {
                let ra = y * w;
                let rb = ((y as isize + dy) as usize) * w;
                for x in x_start..=x_end {
                    let xb = (x as isize + dx) as usize;
                    ps[ra + x] = rt[ra + x] * rt[rb + xb];
                }
            }
        }
        box_sum_2d(ws.prod_shift.as_slice(), ws.scratch.as_mut_slice(), ws.acc_row.as_mut_slice(), ws.sum_cov.as_mut_slice(), w, h, p.window_radius);
        let sc = ws.sum_cov.as_slice();
        let mc = ws.max_abs_cov.as_mut_slice();
        for i in 0..n {
            mc[i] = mc[i].max(sc[i].abs());
        }
    }

    // 4. Combined leakage score L, rollback beta, and output
    let mut rollback_pixels = 0usize;
    let rho0 = core.baseline_autocorr_rho0;
    let fast_p15 = (p.sharpness_exp_p - 1.5).abs() < 1e-3;

    let sn2 = core.local_sigma_n2.as_slice();
    let imp = core.confidence.impulse_mask.as_slice();
    let s_dot = ws.sum_dot.as_slice();
    let s_nr2 = ws.sum_nr2.as_slice();
    let s_nd2 = ws.sum_nd2.as_slice();
    let s_r2 = ws.sum_r2.as_slice();
    let mc = ws.max_abs_cov.as_slice();
    let den = ws.denoised_tmp.as_slice();
    let r_buf = ws.r_buf.as_slice();
    let lam = ws.lambda_map.as_mut_slice();
    let beta_map = ws.beta_map.as_mut_slice();

    for i in 0..n {
        let eps_g = p.c_grad * (n_area as f32) * sn2[i] + EPS;
        let eps_a = p.c_auto * (n_area as f32) * sn2[i] + EPS;

        let denom_g = ((s_nr2[i] + eps_g) * (s_nd2[i] + eps_g)).sqrt();
        let s_grad = s_dot[i].max(0.0) / denom_g;

        let s_auto = mc[i] / (s_r2[i] + eps_a);
        let s_auto_adj = (s_auto - rho0).max(0.0);

        let l_g = ((s_grad - p.tau_grad) * inv_tg).clamp(0.0, 1.0);
        let l_a = ((s_auto_adj - p.tau_auto) * inv_ta).clamp(0.0, 1.0);
        let l = l_g.max(l_a);

        if l > 0.0 {
            rollback_pixels += 1;
        }

        let l_pow = if fast_p15 {
            l * l.sqrt()
        } else {
            l.powf(p.sharpness_exp_p)
        };
        let beta = p.max_rollback_gamma * l_pow * (1.0 - imp[i]);

        beta_map[i] = beta;
        lam[i] *= 1.0 - beta;
        out_final[i] = (den[i] + beta * r_buf[i]).clamp(0.0, 1.0);
    }

    (rollback_pixels as f32) / (n as f32)
}

// ============================================================================
// 13. Optional Enhancements & O(1) Separable Box Sum
// ============================================================================

fn apply_noise_aware_clahe(y_plane: &mut AlignedBuffer, core: &ImageAnalysisCore, cfg: &Config) {
    let (w, h) = (core.width, core.height);
    let tile_w = (w / 8).max(32);
    let tile_h = (h / 8).max(32);
    let mut hist = [0.0f32; 256];
    let mut cdf = [0.0f32; 256];

    let noise = core.confidence.noise.as_slice();
    let yp = y_plane.as_mut_slice();

    let mut ty = 0;
    while ty < h {
        let y_end = (ty + tile_h).min(h);
        let mut tx = 0;
        while tx < w {
            let x_end = (tx + tile_w).min(w);
            hist.fill(0.0);

            let mut avg_noise = 0.0f32;
            let mut count = 0usize;
            for y in ty..y_end {
                let off = y * w;
                for x in tx..x_end {
                    let b = ((yp[off + x] * 255.0 + 0.5) as isize).clamp(0, 255) as usize;
                    hist[b] += 1.0;
                    avg_noise += noise[off + x];
                    count += 1;
                }
            }
            if count > 0 {
                avg_noise /= count as f32;
                let c_limit = 1.0
                    + (cfg.enhancement.clahe_max_clip_limit - 1.0)
                        / (1.0 + cfg.enhancement.clahe_noise_sensitivity_k * avg_noise);
                let clip_val = c_limit * ((count as f32) / 256.0);

                let mut excess = 0.0f32;
                for h_bin in &mut hist {
                    if *h_bin > clip_val {
                        excess += *h_bin - clip_val;
                        *h_bin = clip_val;
                    }
                }
                let redist = excess / 256.0;
                let mut run_sum = 0.0f32;
                for b in 0..256 {
                    run_sum += hist[b] + redist;
                    cdf[b] = run_sum / (count as f32);
                }

                for y in ty..y_end {
                    let off = y * w;
                    for x in tx..x_end {
                        let v = yp[off + x];
                        if v <= 0.01 || v >= 0.99 {
                            continue;
                        }
                        let b = ((v * 255.0 + 0.5) as isize).clamp(0, 255) as usize;
                        yp[off + x] = cdf[b].clamp(0.0, 1.0);
                    }
                }
            }
            tx += tile_w;
        }
        ty += tile_h;
    }
}

fn apply_adaptive_sharpening(
    y_plane: &mut AlignedBuffer,
    core: &ImageAnalysisCore,
    cfg: &Config,
    ws: &mut Workspace,
) {
    let (w, h) = (core.width, core.height);
    box_sum_2d(
        y_plane.as_slice(),
        ws.scratch.as_mut_slice(),
        ws.acc_row.as_mut_slice(),
        ws.sum_r.as_mut_slice(),
        w,
        h,
        1,
    );
    ws.denoised_tmp.clone_from_buf(y_plane);

    const INV9: f32 = 1.0 / 9.0;
    let k_max = cfg.enhancement.sharpening_max_gain;
    let (we, wt, wr) = (
        cfg.structure.weight_edge,
        cfg.structure.weight_texture,
        cfg.structure.weight_ridge,
    );

    let e = core.confidence.edge.as_slice();
    let t = core.confidence.texture.as_slice();
    let r = core.confidence.ridge.as_slice();
    let n_conf = core.confidence.noise.as_slice();
    let orig = ws.denoised_tmp.as_slice();
    let blur = ws.sum_r.as_slice();
    let yp = y_plane.as_mut_slice();

    for y in 0..h {
        let off = y * w;
        for x in 0..w {
            let i = off + x;
            let p = (we * e[i]).max(wt * t[i]).max(wr * r[i]).clamp(0.0, 1.0);
            let k_xy = k_max * p * (1.0 - n_conf[i]);
            let hf = orig[i] - blur[i] * INV9;
            let mut sh = orig[i] + k_xy * hf;

            if cfg.enhancement.clamp_local_extrema {
                let (mut lo, mut hi) = (1.0f32, 0.0f32);
                for dy in -1isize..=1 {
                    let yy = clamp_isize(y as isize + dy, h);
                    let row = &orig[yy * w..(yy + 1) * w];
                    for dx in -1isize..=1 {
                        let v = row[clamp_isize(x as isize + dx, w)];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                sh = sh.clamp(lo, hi);
            }
            yp[i] = sh.clamp(0.0, 1.0);
        }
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
    let r = radius as isize;
    // 1. Horizontal pass (f64 accumulators reduce floating-point drift)
    for y in 0..h {
        let row_in = &src[y * w..(y + 1) * w];
        let row_out = &mut tmp[y * w..(y + 1) * w];

        let mut acc = 0.0f64;
        for k in -r..=r {
            acc += row_in[clamp_isize(k, w)] as f64;
        }
        row_out[0] = acc as f32;

        for x in 1..w {
            let add_idx = (x + radius).min(w - 1);
            let sub_idx = x.saturating_sub(radius + 1);
            acc += (row_in[add_idx] as f64) - (row_in[sub_idx] as f64);
            row_out[x] = acc as f32;
        }
    }

    // 2. Vertical pass (row-wise contiguous memory -> auto-vectorization / AVX2)
    acc_row.fill(0.0);
    for k in -r..=r {
        let in_row = &tmp[clamp_isize(k, h) * w..(clamp_isize(k, h) + 1) * w];
        for x in 0..w {
            acc_row[x] += in_row[x];
        }
    }
    dst[0..w].copy_from_slice(acc_row);

    for y in 1..h {
        let add_y = (y + radius).min(h - 1);
        let sub_y = y.saturating_sub(radius + 1);
        let add_row = &tmp[add_y * w..(add_y + 1) * w];
        let sub_row = &tmp[sub_y * w..(sub_y + 1) * w];
        let out_row = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            acc_row[x] += add_row[x] - sub_row[x];
            out_row[x] = acc_row[x];
        }
    }
}