#![no_std]
#![allow(clippy::too_many_arguments)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

use alloc::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use core::ptr::{self, NonNull};
use core::slice;

/// Supported zero-copy input pixel layouts.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum PixelFormat {
    Gray8,
    Rgb24,
    Bgr24,
    Argb32,
    Abgr32,
    Rgba32,
    Bgra32,
}

/// Non-owning zero-copy view over a 1D or strided input image buffer.
#[derive(Copy, Clone)]
pub struct ImageView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride_bytes: usize,
    pub format: PixelFormat,
}

/// Non-owning zero-copy view over a 1-bit MSB-first packed binary edge image.
#[derive(Copy, Clone)]
pub struct BitImageView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub row_bytes: usize,
}

/// Cache-line aligned (64-byte) RAII buffer for zero-allocation reuse across frames.
pub struct AlignedBuffer<T: Copy> {
    ptr: NonNull<T>,
    capacity: usize,
}

impl<T: Copy> Default for AlignedBuffer<T> {
    fn default() -> Self {
        Self {
            ptr: NonNull::dangling(),
            capacity: 0,
        }
    }
}

impl<T: Copy> AlignedBuffer<T> {
    const ALIGN: usize = 64;

    pub fn ensure_capacity(&mut self, required: usize) {
        if self.capacity >= required || required == 0 {
            return;
        }
        self.release();
        let bytes = required * core::mem::size_of::<T>();
        let aligned_bytes = (bytes + Self::ALIGN - 1) & !(Self::ALIGN - 1);
        let layout = Layout::from_size_align(aligned_bytes, Self::ALIGN).expect("invalid layout");
        let raw = unsafe { alloc(layout) } as *mut T;
        if let Some(nn) = NonNull::new(raw) {
            self.ptr = nn;
            self.capacity = required;
        } else { handle_alloc_error(layout); }
    }

    pub fn grow_preserve(&mut self, required: usize, active: usize) {
        if self.capacity >= required {
            return;
        }
        let mut next = Self::default();
        next.ensure_capacity(required);
        if active > 0 && self.capacity > 0 && next.capacity >= active {
            unsafe {
                ptr::copy_nonoverlapping(self.ptr.as_ptr(), next.ptr.as_ptr(), active);
            }
        }
        *self = next;
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline(always)]
    pub fn zero_bytes(&mut self, count: usize) {
        if count > 0 && self.capacity >= count {
            unsafe {
                ptr::write_bytes(self.ptr.as_ptr(), 0, count);
            }
        }
    }

    fn release(&mut self) {
        if self.capacity > 0 {
            let bytes = self.capacity * core::mem::size_of::<T>();
            let aligned_bytes = (bytes + Self::ALIGN - 1) & !(Self::ALIGN - 1);
            let layout = Layout::from_size_align(aligned_bytes, Self::ALIGN).unwrap();
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
            self.ptr = NonNull::dangling();
            self.capacity = 0;
        }
    }
}

impl<T: Copy> Drop for AlignedBuffer<T> {
    fn drop(&mut self) {
        self.release();
    }
}

// ============================================================================
// Bare-metal math helpers (no_std, zero external crate dependencies)
// ============================================================================

// Java-compatible float arithmetic: promote only the transcendental argument.
#[inline(always)]
fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 { return 0.0; }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::{_mm_cvtss_f32, _mm_set_ss, _mm_sqrt_ss};
        return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
    }
    #[cfg(not(target_arch = "x86_64"))]
    { sqrt_f64(x as f64) as f32 }
}

#[inline]
fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    { x.sqrt() }
    #[cfg(not(feature = "std"))]
    {
        if x == 0.0 { return 0.0; }
        let mut y = f64::from_bits((x.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
        for _ in 0..6 { y = 0.5 * (y + x / y); }
        y
    }
}

#[inline]
fn exp_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    { x.exp() }
    #[cfg(not(feature = "std"))]
    {
        // Gaussian calls need only the f32 result; values below -104 round to zero.
        if x < -104.0 { return 0.0; }
        let z = x * core::f64::consts::LOG2_E;
        let k = (z + if z >= 0.0 { 0.5 } else { -0.5 }) as i32;
        let r = (x - (k as f64) * 0.6931471803691238) - (k as f64) * 1.9082149292705877e-10;
        let mut term = 1.0;
        let mut sum = 1.0;
        for n in 1..=18 { term *= r / (n as f64); sum += term; }
        sum * f64::from_bits(((k + 1023) as u64) << 52)
    }
}

#[inline]
fn resolution_sigma(w: usize, h: usize) -> f32 {
    let wf = w as f64;
    let hf = h as f64;
    let x = sqrt_f64(wf * wf + hf * hf) / 1000.0;
    #[cfg(feature = "std")]
    let value = x.powf(0.42);
    #[cfg(not(feature = "std"))]
    let value = {
        // Outside this interval the Java clamp is already saturated.
        if x <= 0.67 { return 0.85; }
        if x >= 5.3 { return 2.0; }
        let mut m = x;
        let mut e = 0i32;
        while m >= 1.4142135623730951 { m *= 0.5; e += 1; }
        while m < 0.7071067811865476 { m *= 2.0; e -= 1; }
        let z = (m - 1.0) / (m + 1.0);
        let z2 = z * z;
        let mut term = z;
        let mut log = z;
        for n in 1..=18 { term *= z2; log += term / ((2*n+1) as f64); }
        exp_f64(0.42 * (2.0 * log + (e as f64) * core::f64::consts::LN_2))
    };
    clamp_f32(value as f32, 0.85, 2.00)
}

// Java Math.round(float) for scalar radius/threshold decisions. Keep the
// original fast_round only where the Java source also uses fastRound.
#[inline(always)]
fn java_round(v: f32) -> i32 {
    let x = v as f64 + 0.5;
    let i = x as i32;
    if x < i as f64 && i > i32::MIN { i - 1 } else { i }
}

#[inline(always)]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
fn fast_round(v: f32) -> i32 {
    ((v + 16384.5) as i32) - 16384
}

#[inline(always)]
fn mirror_index(idx: isize, len: usize) -> usize {
    if idx < 0 {
        let reflected = (-idx) as usize;
        if reflected < len { reflected } else { len - 1 }
    } else if (idx as usize) >= len {
        let reflected = (2 * len as isize - 2) - idx;
        if reflected >= 0 { reflected as usize } else { 0 }
    } else {
        idx as usize
    }
}

#[inline(always)]
fn gaussian(x: f32, sigma: f32) -> f32 {
    exp_f64((-(x * x) / (2.0 * sigma * sigma)) as f64) as f32
}

#[inline(always)]
unsafe fn rect_sum_f32(
    integral: *const f32,
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> f32 {
    *integral.add(y1 * stride + x1)
        - *integral.add(y0 * stride + x1)
        - *integral.add(y1 * stride + x0)
        + *integral.add(y0 * stride + x0)
}

#[inline(always)]
unsafe fn rect_sum_i32(
    integral: *const i32,
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> i32 {
    *integral.add(y1 * stride + x1)
        - *integral.add(y0 * stride + x1)
        - *integral.add(y1 * stride + x0)
        + *integral.add(y0 * stride + x0)
}

#[inline(always)]
unsafe fn rect_sum_i64(
    integral: *const i64,
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> i64 {
    *integral.add(y1 * stride + x1)
        - *integral.add(y0 * stride + x1)
        - *integral.add(y1 * stride + x0)
        + *integral.add(y0 * stride + x0)
}

/// Zero-copy, zero-allocation, bare-metal multi-channel adaptive edge detector.
pub struct AdaptiveEdgeDetection {
    width: usize,
    height: usize,
    picsize: usize,
    bitset_words: usize,

    pub threshold1: i32,
    pub threshold2: i32,
    pub wid_gaussian_kernel: usize,
    pub sigma: f32,

    pub auto_sigma: bool,
    pub auto_threshold: bool,
    pub auto_high_percentile: bool,
    pub use_otsu_threshold: bool,
    pub spatial_adaptation: bool,
    pub color_edges: bool,
    pub speckle_filter: bool,
    pub gap_linking: bool,

    pub t_junction_snapping: bool,
    pub topological_thinning: bool,
    pub coarse_misty_support: bool,
    pub ridge_detection: bool,
    pub angular_hysteresis: bool,
    pub phase_congruency_fusion: bool,
    pub surround_suppression: bool,

    pub angular_cos_threshold: f32,
    pub surround_strength: f32,
    pub phase_blend_weight: f32,

    pub max_gap_length: usize,
    pub min_edge_length: usize,
    pub high_percentile: f32,
    pub low_to_high_ratio: f32,

    last_noise_std: f32,
    last_edge_density: f32,
    last_effective_sigma: f32,
    last_effective_high_percentile: f32,
    last_filter_noise_gain: f32,

    lazy_core_r: usize,
    lazy_local_r: usize,
    lazy_occ_r: usize,
    lazy_noise_floor_sq: f32,
    lazy_spatial_active: bool,

    allocated_size: usize,
    allocated_integral_size: usize,
    allocated_bit_bytes: usize,
    coarse_buffers_allocated: bool,
    ridge_buffers_allocated: bool,

    fallback_pixel_buf: AlignedBuffer<u32>,
    lum_buf: AlignedBuffer<i32>,
    channel_buf: AlignedBuffer<i32>,
    stack_buf: AlignedBuffer<u32>,
    comp_buf: AlignedBuffer<usize>,
    flat_map_buf: AlignedBuffer<u8>,
    visited_buf: AlignedBuffer<u8>,
    edge_bitset_buf: AlignedBuffer<u64>,
    bit_image_buf: AlignedBuffer<u8>,

    dir_x_buf: AlignedBuffer<f32>,
    dir_y_buf: AlignedBuffer<f32>,
    raw_mag_buf: AlignedBuffer<f32>,
    nms_mag_buf: AlignedBuffer<f32>,
    sub_pix_offset_buf: AlignedBuffer<f32>,
    work_buf_a: AlignedBuffer<f32>,
    work_buf_b: AlignedBuffer<f32>,
    phase_buf: AlignedBuffer<f32>,

    ridge_smooth_buf: AlignedBuffer<f32>,
    ridge_rx_buf: AlignedBuffer<f32>,
    ridge_ry_buf: AlignedBuffer<f32>,
    ridge_rxx_buf: AlignedBuffer<f32>,
    ridge_ryy_buf: AlignedBuffer<f32>,
    ridge_rxy_buf: AlignedBuffer<f32>,
    coarse_dir_x_buf: AlignedBuffer<f32>,
    coarse_dir_y_buf: AlignedBuffer<f32>,
    coarse_nms_buf: AlignedBuffer<f32>,

    lum_integral_buf: AlignedBuffer<i64>,
    energy_integral_a: AlignedBuffer<f32>,
    energy_integral_clipped: AlignedBuffer<f32>,
    energy_integral_b: AlignedBuffer<f32>,
    energy_integral_c: AlignedBuffer<f32>,
    active_count_integral: AlignedBuffer<i32>,

    g_kernel_buf: [f32; 64],
    d1_kernel_buf: [f32; 64],
    d2_kernel_buf: [f32; 64],
    coarse_g_kernel_buf: [f32; 64],
    coarse_d1_kernel_buf: [f32; 64],
    coarse_d2_dummy_buf: [f32; 64],

    lap_hist_buf: [i32; 2049],
    grad_hist_buf: [i32; 512],
    otsu_hist_1024: [i32; 1024],

    end_x_buf: AlignedBuffer<i32>,
    end_y_buf: AlignedBuffer<i32>,
    back_x_buf: AlignedBuffer<i32>,
    back_y_buf: AlignedBuffer<i32>,
    end_dir_x_buf: AlignedBuffer<i32>,
    end_dir_y_buf: AlignedBuffer<i32>,
    bridge_pixels_buf: AlignedBuffer<usize>,
}

impl Default for AdaptiveEdgeDetection {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveEdgeDetection {
    const INV_SQRT3: f32 = 0.57735026;
    const EPSILON: f32 = 1e-6;
    const TILE_ROWS: usize = 64;
    const PC_RADII: [usize; 4] = [1, 2, 4, 7];

    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            picsize: 0,
            bitset_words: 0,
            threshold1: 50,
            threshold2: 230,
            wid_gaussian_kernel: 31,
            sigma: 1.0,
            auto_sigma: true,
            auto_threshold: true,
            auto_high_percentile: true,
            use_otsu_threshold: true,
            spatial_adaptation: true,
            color_edges: true,
            speckle_filter: true,
            gap_linking: true,
            t_junction_snapping: true,
            topological_thinning: true,
            coarse_misty_support: true,
            ridge_detection: false,
            angular_hysteresis: true,
            phase_congruency_fusion: true,
            surround_suppression: true,
            angular_cos_threshold: 0.45,
            surround_strength: 0.24,
            phase_blend_weight: 0.28,
            max_gap_length: 3,
            min_edge_length: 0,
            high_percentile: 0.85,
            low_to_high_ratio: 0.36,
            last_noise_std: 0.0,
            last_edge_density: 0.0,
            last_effective_sigma: 1.0,
            last_effective_high_percentile: 0.85,
            last_filter_noise_gain: 0.5,
            lazy_core_r: 0,
            lazy_local_r: 0,
            lazy_occ_r: 0,
            lazy_noise_floor_sq: 0.0,
            lazy_spatial_active: false,
            allocated_size: 0,
            allocated_integral_size: 0,
            allocated_bit_bytes: 0,
            coarse_buffers_allocated: false,
            ridge_buffers_allocated: false,
            fallback_pixel_buf: AlignedBuffer::default(),
            lum_buf: AlignedBuffer::default(),
            channel_buf: AlignedBuffer::default(),
            stack_buf: AlignedBuffer::default(),
            comp_buf: AlignedBuffer::default(),
            flat_map_buf: AlignedBuffer::default(),
            visited_buf: AlignedBuffer::default(),
            edge_bitset_buf: AlignedBuffer::default(),
            bit_image_buf: AlignedBuffer::default(),
            dir_x_buf: AlignedBuffer::default(),
            dir_y_buf: AlignedBuffer::default(),
            raw_mag_buf: AlignedBuffer::default(),
            nms_mag_buf: AlignedBuffer::default(),
            sub_pix_offset_buf: AlignedBuffer::default(),
            work_buf_a: AlignedBuffer::default(),
            work_buf_b: AlignedBuffer::default(),
            phase_buf: AlignedBuffer::default(),
            ridge_smooth_buf: AlignedBuffer::default(),
            ridge_rx_buf: AlignedBuffer::default(),
            ridge_ry_buf: AlignedBuffer::default(),
            ridge_rxx_buf: AlignedBuffer::default(),
            ridge_ryy_buf: AlignedBuffer::default(),
            ridge_rxy_buf: AlignedBuffer::default(),
            coarse_dir_x_buf: AlignedBuffer::default(),
            coarse_dir_y_buf: AlignedBuffer::default(),
            coarse_nms_buf: AlignedBuffer::default(),
            lum_integral_buf: AlignedBuffer::default(),
            energy_integral_a: AlignedBuffer::default(),
            energy_integral_clipped: AlignedBuffer::default(),
            energy_integral_b: AlignedBuffer::default(),
            energy_integral_c: AlignedBuffer::default(),
            active_count_integral: AlignedBuffer::default(),
            g_kernel_buf: [0.0; 64],
            d1_kernel_buf: [0.0; 64],
            d2_kernel_buf: [0.0; 64],
            coarse_g_kernel_buf: [0.0; 64],
            coarse_d1_kernel_buf: [0.0; 64],
            coarse_d2_dummy_buf: [0.0; 64],
            lap_hist_buf: [0; 2049],
            grad_hist_buf: [0; 512],
            otsu_hist_1024: [0; 1024],
            end_x_buf: AlignedBuffer::default(),
            end_y_buf: AlignedBuffer::default(),
            back_x_buf: AlignedBuffer::default(),
            back_y_buf: AlignedBuffer::default(),
            end_dir_x_buf: AlignedBuffer::default(),
            end_dir_y_buf: AlignedBuffer::default(),
            bridge_pixels_buf: AlignedBuffer::default(),
        }
    }

    /// Executes the complete adaptive edge detection pipeline and returns a zero-copy 1-bit view.
    pub fn apply_canny<'a>(&'a mut self, source: &ImageView<'_>) -> Option<BitImageView<'a>> {
        if source.data.is_empty() || source.width == 0 || source.height == 0 {
            return None;
        }
        let bpp = match source.format { PixelFormat::Gray8 => 1, PixelFormat::Rgb24 | PixelFormat::Bgr24 => 3, _ => 4 };
        let row = source.width.checked_mul(bpp)?;
        let stride = if source.stride_bytes == 0 { row } else { source.stride_bytes };
        if stride < row || source.height.checked_sub(1)?.checked_mul(stride)?.checked_add(row)? > source.data.len() { return None; }
        if source.width.checked_mul(source.height)? > i32::MAX as usize { return None; }
        if !self.process_image(source) {
            return None;
        }
        Some(self.pack_to_zero_copy_bit_image())
    }

    /// Returns the Devernay sub-pixel refined X coordinate for a detected edge pixel.
    #[inline(always)]
    pub fn get_sub_pixel_x(&self, x: usize, y: usize) -> f32 {
        if x >= self.width || y >= self.height || self.sub_pix_offset_buf.capacity() == 0 {
            return x as f32;
        }
        let idx = y * self.width + x;
        unsafe {
            x as f32 + *self.sub_pix_offset_buf.as_ptr().add(idx) * *self.dir_x_buf.as_ptr().add(idx)
        }
    }

    /// Returns the Devernay sub-pixel refined Y coordinate for a detected edge pixel.
    #[inline(always)]
    pub fn get_sub_pixel_y(&self, x: usize, y: usize) -> f32 {
        if x >= self.width || y >= self.height || self.sub_pix_offset_buf.capacity() == 0 {
            return y as f32;
        }
        let idx = y * self.width + x;
        unsafe {
            y as f32 + *self.sub_pix_offset_buf.as_ptr().add(idx) * *self.dir_y_buf.as_ptr().add(idx)
        }
    }

    /// Exposes the reusable 1D flat edge map (0 or 1 per pixel) for zero-copy consumers.
    #[inline(always)]
    pub fn flat_edge_map(&self) -> &[u8] {
        if self.picsize == 0 {
            return &[];
        }
        unsafe { slice::from_raw_parts(self.flat_map_buf.as_ptr(), self.picsize) }
    }

    fn process_image(&mut self, source: &ImageView<'_>) -> bool {
        if self.wid_gaussian_kernel < 3 || self.wid_gaussian_kernel > 60 {
            return false;
        }
        if !self.auto_sigma && (self.sigma < 0.1 || self.sigma > 10.0) {
            return false;
        }

        self.width = source.width;
        self.height = source.height;
        self.picsize = self.width * self.height;
        self.bitset_words = (self.picsize + 63) >> 6;

        self.ensure_capacity(self.width, self.height);
        self.flat_map_buf.zero_bytes(self.picsize);
        self.edge_bitset_buf.zero_bytes(self.bitset_words);

        let (rgb_ptr, is_color) = self.ingest_image(source);

        self.infer_image_statistics();

        let effective_sigma = if self.auto_sigma {
            self.last_effective_sigma
        } else {
            self.sigma
        };
        let effective_pct = if self.auto_high_percentile {
            self.last_effective_high_percentile
        } else {
            self.high_percentile
        };

        self.compute_step_response(rgb_ptr, is_color, effective_sigma, self.wid_gaussian_kernel);

        let grad_noise_std = self.last_noise_std.max(0.5) * self.last_filter_noise_gain;
        let raw_noise_floor = (3.3 * grad_noise_std).max(3.4);
        let bg_clip_cap = raw_noise_floor * 3.1;
        let active_gate = raw_noise_floor * 0.92;

        self.build_all_gradient_integrals(raw_noise_floor * 0.45, bg_clip_cap, active_gate);

        if self.surround_suppression && self.width >= 16 && self.height >= 16 {
            self.apply_coherence_gated_surround_suppression(effective_sigma);
        }

        if self.coarse_misty_support && self.width >= 24 && self.height >= 24 {
            self.fuse_coarse_misty_spines(effective_sigma, raw_noise_floor);
        }

        if self.phase_congruency_fusion && self.width >= 16 && self.height >= 16 {
            self.compute_multi_scale_phase_congruency(grad_noise_std);
        }

        let effective_min_len = if self.speckle_filter {
            if self.min_edge_length > 0 {
                self.min_edge_length
            } else {
                (java_round(effective_sigma * 5.2).max(6)) as usize
            }
        } else {
            1
        };

        if self.spatial_adaptation && self.auto_threshold && self.width >= 16 && self.height >= 16 {
            self.lazy_spatial_active = true;
            self.run_occupancy_gated_adaptive_pipeline(
                effective_sigma,
                raw_noise_floor,
                effective_pct,
                effective_min_len,
            );
        } else {
            self.lazy_spatial_active = false;
            self.run_global_pipeline(grad_noise_std, raw_noise_floor, effective_pct, effective_min_len);
        }

        true
    }

    fn ensure_capacity(&mut self, w: usize, h: usize) {
        let size = w * h;
        let words = (size + 63) >> 6;

        if self.allocated_size < size {
            self.fallback_pixel_buf.ensure_capacity(size);
            self.lum_buf.ensure_capacity(size);
            self.channel_buf.ensure_capacity(size);
            self.stack_buf.ensure_capacity(size);
            self.comp_buf.ensure_capacity(size);
            self.flat_map_buf.ensure_capacity(size);
            self.visited_buf.ensure_capacity(size);
            self.edge_bitset_buf.ensure_capacity(words);

            self.dir_x_buf.ensure_capacity(size);
            self.dir_y_buf.ensure_capacity(size);
            self.raw_mag_buf.ensure_capacity(size);
            self.nms_mag_buf.ensure_capacity(size);
            self.sub_pix_offset_buf.ensure_capacity(size);
            self.work_buf_a.ensure_capacity(size);
            self.work_buf_b.ensure_capacity(size);
            self.phase_buf.ensure_capacity(size);

            let ep_cap = size / 3 + 32;
            self.end_x_buf.ensure_capacity(ep_cap);
            self.end_y_buf.ensure_capacity(ep_cap);
            self.back_x_buf.ensure_capacity(ep_cap);
            self.back_y_buf.ensure_capacity(ep_cap);
            self.end_dir_x_buf.ensure_capacity(ep_cap);
            self.end_dir_y_buf.ensure_capacity(ep_cap);
            self.bridge_pixels_buf.ensure_capacity(ep_cap * 10);

            self.allocated_size = size;
            self.coarse_buffers_allocated = false;
            self.ridge_buffers_allocated = false;
        }

        let row_bytes = (w + 7) >> 3;
        let req_bit_bytes = h * row_bytes + 8;
        if self.allocated_bit_bytes < req_bit_bytes {
            self.bit_image_buf.ensure_capacity(req_bit_bytes);
            self.allocated_bit_bytes = req_bit_bytes;
        }

        let int_size = (w + 1) * (h + 1);
        if self.allocated_integral_size < int_size {
            self.lum_integral_buf.ensure_capacity(int_size);
            self.energy_integral_a.ensure_capacity(int_size);
            self.energy_integral_clipped.ensure_capacity(int_size);
            self.energy_integral_b.ensure_capacity(int_size);
            self.energy_integral_c.ensure_capacity(int_size);
            self.active_count_integral.ensure_capacity(int_size);
            self.allocated_integral_size = int_size;
        }

        if self.coarse_misty_support && !self.coarse_buffers_allocated {
            self.coarse_dir_x_buf.ensure_capacity(self.allocated_size);
            self.coarse_dir_y_buf.ensure_capacity(self.allocated_size);
            self.coarse_nms_buf.ensure_capacity(self.allocated_size);
            self.coarse_buffers_allocated = true;
        }
        if self.ridge_detection && !self.ridge_buffers_allocated {
            self.ridge_smooth_buf.ensure_capacity(self.allocated_size);
            self.ridge_rx_buf.ensure_capacity(self.allocated_size);
            self.ridge_ry_buf.ensure_capacity(self.allocated_size);
            self.ridge_rxx_buf.ensure_capacity(self.allocated_size);
            self.ridge_ryy_buf.ensure_capacity(self.allocated_size);
            self.ridge_rxy_buf.ensure_capacity(self.allocated_size);
            self.ridge_buffers_allocated = true;
        }
    }

    #[inline(always)]
    fn set_edge_pixel(&mut self, idx: usize) {
        unsafe {
            *self.flat_map_buf.as_mut_ptr().add(idx) = 1;
            *self.edge_bitset_buf.as_mut_ptr().add(idx >> 6) |= 1u64 << (idx & 63);
        }
    }

    #[inline(always)]
    fn clear_edge_pixel(&mut self, idx: usize) {
        unsafe {
            *self.flat_map_buf.as_mut_ptr().add(idx) = 0;
            *self.edge_bitset_buf.as_mut_ptr().add(idx >> 6) &= !(1u64 << (idx & 63));
        }
    }

    fn ingest_image(&mut self, source: &ImageView<'_>) -> (*const u32, bool) {
        let w = self.width;
        let h = self.height;
        let stride = w + 1;
        let lum = self.lum_buf.as_mut_ptr();
        let lum_int = self.lum_integral_buf.as_mut_ptr();
        let packed = self.fallback_pixel_buf.as_mut_ptr();

        self.lum_integral_buf.zero_bytes(stride);
        let src_base = source.data.as_ptr();

        unsafe {
            if source.format == PixelFormat::Gray8 {
                let row_stride = if source.stride_bytes > 0 { source.stride_bytes } else { w };
                for y in 0..h {
                    let mut row_sum: i64 = 0;
                    let src_row = src_base.add(y * row_stride);
                    let dst_pix = y * w;
                    let dst_int = (y + 1) * stride;
                    let prev_int = y * stride;
                    *lum_int.add(dst_int) = 0;

                    for x in 0..w {
                        let l = *src_row.add(x) as i32;
                        *lum.add(dst_pix + x) = l;
                        row_sum += l as i64;
                        *lum_int.add(dst_int + x + 1) = *lum_int.add(prev_int + x + 1) + row_sum;
                    }
                }
                return (ptr::null(), false);
            }

            let mut color_mask: u32 = 0;

            if source.format == PixelFormat::Bgr24 || source.format == PixelFormat::Rgb24 {
                let row_stride = if source.stride_bytes > 0 { source.stride_bytes } else { w * 3 };
                let is_bgr = source.format == PixelFormat::Bgr24;

                for y in 0..h {
                    let mut row_sum: i64 = 0;
                    let src_row = src_base.add(y * row_stride);
                    let dst_pix = y * w;
                    let dst_int = (y + 1) * stride;
                    let prev_int = y * stride;
                    *lum_int.add(dst_int) = 0;

                    for x in 0..w {
                        let p3 = x * 3;
                        let c0 = *src_row.add(p3) as u32;
                        let c1 = *src_row.add(p3 + 1) as u32;
                        let c2 = *src_row.add(p3 + 2) as u32;
                        let (r, g, b) = if is_bgr { (c2, c1, c0) } else { (c0, c1, c2) };

                        color_mask |= (r ^ g) | (g ^ b);
                        *packed.add(dst_pix + x) = (r << 16) | (g << 8) | b;
                        let l = ((r * 77 + g * 150 + b * 29) >> 8) as i32;
                        *lum.add(dst_pix + x) = l;
                        row_sum += l as i64;
                        *lum_int.add(dst_int + x + 1) = *lum_int.add(prev_int + x + 1) + row_sum;
                    }
                }
                return (packed, color_mask != 0);
            }

            let row_stride = if source.stride_bytes > 0 { source.stride_bytes } else { w * 4 };
            for y in 0..h {
                let mut row_sum: i64 = 0;
                let src_row = src_base.add(y * row_stride);
                let dst_pix = y * w;
                let dst_int = (y + 1) * stride;
                let prev_int = y * stride;
                *lum_int.add(dst_int) = 0;

                for x in 0..w {
                    let word = ptr::read_unaligned(src_row.add(x << 2) as *const u32);
                    let (r, g, b) = match source.format {
                        PixelFormat::Argb32 => ((word >> 16) & 0xFF, (word >> 8) & 0xFF, word & 0xFF),
                        PixelFormat::Abgr32 => ((word >> 24) & 0xFF, (word >> 16) & 0xFF, (word >> 8) & 0xFF),
                        PixelFormat::Rgba32 => (word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF),
                        _ => ((word >> 16) & 0xFF, (word >> 8) & 0xFF, word & 0xFF),
                    };
                    color_mask |= (r ^ g) | (g ^ b);
                    *packed.add(dst_pix + x) = (r << 16) | (g << 8) | b;
                    let l = ((r * 77 + g * 150 + b * 29) >> 8) as i32;
                    *lum.add(dst_pix + x) = l;
                    row_sum += l as i64;
                    *lum_int.add(dst_int + x + 1) = *lum_int.add(prev_int + x + 1) + row_sum;
                }
            }
            (packed, color_mask != 0)
        }
    }

    fn pack_to_zero_copy_bit_image<'a>(&'a mut self) -> BitImageView<'a> {
        let w = self.width;
        let h = self.height;
        let row_bytes = (w + 7) >> 3;
        let total_bytes = h * row_bytes;

        self.bit_image_buf.zero_bytes(total_bytes);
        let out_bytes = self.bit_image_buf.as_mut_ptr();
        let flat_map = self.flat_map_buf.as_ptr();

        let full_longs = w >> 6;
        let tail_start_x = full_longs << 6;

        unsafe {
            for y in 0..h {
                let src_row_off = y * w;
                let dst_row_off = y * row_bytes;

                for lw in 0..full_longs {
                    let src = flat_map.add(src_row_off + (lw << 6));
                    let mut packed: u64 = 0;
                    for b in 0..64 {
                        packed = (packed << 1) | ((*src.add(b) & 1) as u64);
                    }
                    ptr::write_unaligned(
                        out_bytes.add(dst_row_off + (lw << 3)) as *mut u64,
                        packed.to_be(),
                    );
                }

                let mut x = tail_start_x;
                let mut byte_cursor = dst_row_off + (full_longs << 3);
                while x < w {
                    let mut b_val: u8 = 0;
                    let limit = (w - x).min(8);
                    for bit in 0..limit {
                        b_val |= (*flat_map.add(src_row_off + x + bit) & 1) << (7 - bit);
                    }
                    *out_bytes.add(byte_cursor) = b_val;
                    byte_cursor += 1;
                    x += 8;
                }
            }
        }

        BitImageView {
            data: unsafe { slice::from_raw_parts(self.bit_image_buf.as_ptr(), total_bytes) },
            width: w,
            height: h,
            row_bytes,
        }
    }

    fn infer_image_statistics(&mut self) {
        let w = self.width;
        let h = self.height;
        if w < 3 || h < 3 {
            self.last_noise_std = 0.5;
            self.last_edge_density = 0.05;
            self.last_effective_sigma = self.sigma;
            self.last_effective_high_percentile = self.high_percentile;
            return;
        }

        let step = (w.min(h) / 256).max(1);
        self.lap_hist_buf.fill(0);
        self.grad_hist_buf.fill(0);
        let lum = self.lum_buf.as_ptr();
        let mut sample_count: i32 = 0;

        unsafe {
            let mut y = 1;
            while y < h - 1 {
                let r_prev = (y - 1) * w;
                let r_curr = y * w;
                let r_next = (y + 1) * w;
                let mut x = 1;
                while x < w - 1 {
                    let nw = *lum.add(r_prev + x - 1);
                    let n = *lum.add(r_prev + x);
                    let ne = *lum.add(r_prev + x + 1);
                    let west = *lum.add(r_curr + x - 1);
                    let c = *lum.add(r_curr + x);
                    let east = *lum.add(r_curr + x + 1);
                    let sw = *lum.add(r_next + x - 1);
                    let s = *lum.add(r_next + x);
                    let se = *lum.add(r_next + x + 1);

                    let lap = (nw + ne + sw + se + 4 * c - 2 * (n + s + west + east)).abs() as usize;
                    self.lap_hist_buf[lap] += 1;

                    let gx = east - west;
                    let gy = s - n;
                    let mag = (sqrt_f32((gx * gx + gy * gy) as f32) * 0.5) as usize;
                    self.grad_hist_buf[mag.min(511)] += 1;
                    sample_count += 1;
                    x += step;
                }
                y += step;
            }
        }

        if sample_count == 0 {
            self.last_noise_std = 0.5;
            self.last_edge_density = 0.05;
            self.last_effective_sigma = 1.0;
            self.last_effective_high_percentile = 0.85;
            return;
        }

        let half = sample_count >> 1;
        let mut cum = 0;
        let mut median_lap = 0;
        for (i, &count) in self.lap_hist_buf.iter().enumerate() {
            cum += count;
            if cum >= half {
                median_lap = i;
                break;
            }
        }
        self.last_noise_std = (median_lap as f32) / 4.04694;

        let res_sigma = resolution_sigma(w, h);
        let noise_boost = if self.last_noise_std > 2.0 {
            (self.last_noise_std - 2.0) * 0.14
        } else {
            0.0
        };
        self.last_effective_sigma = clamp_f32(res_sigma + noise_boost, 0.85, 2.80);

        let noise_gate = (java_round(self.last_noise_std * 4.5).clamp(10, 510)) as usize;
        let mut strong = 0;
        for b in (noise_gate + 1)..self.grad_hist_buf.len() {
            strong += self.grad_hist_buf[b];
        }

        self.last_edge_density = (strong as f32) / (sample_count as f32);
        self.last_effective_high_percentile =
            clamp_f32(0.85 - self.last_edge_density * 0.62, 0.63, 0.87);
    }

    fn build_derivative_kernels(
        sigma_val: f32,
        max_k_width: usize,
        g_kernel: &mut [f32; 64],
        d1_kernel: &mut [f32; 64],
        d2_kernel: &mut [f32; 64],
    ) -> (usize, f32) {
        let mut k_width = 0usize;
        let inv_sigma_sq = 1.0 / (sigma_val * sigma_val);

        while k_width < max_k_width {
            let kf = k_width as f32;
            let g1 = gaussian(kf, sigma_val);
            if g1 <= 0.001 && k_width >= 2 {
                break;
            }
            let g2 = gaussian(kf - 0.5, sigma_val);
            let g3 = gaussian(kf + 0.5, sigma_val);
            g_kernel[k_width] = (g1 + g2 + g3) / 3.0;
            d1_kernel[k_width] = g3 - g2;
            d2_kernel[k_width] = ((kf * kf * inv_sigma_sq) - 1.0) * inv_sigma_sq * g1;
            k_width += 1;
        }

        let mut g_sum = g_kernel[0];
        let mut d1_abs_sum = 0.0f32;
        let mut d2_mean = d2_kernel[0];
        for k in 1..k_width {
            g_sum += 2.0 * g_kernel[k];
            d1_abs_sum += abs_f32(d1_kernel[k]);
            d2_mean += 2.0 * d2_kernel[k];
        }

        if g_sum > 0.0 {
            let d2_zero_shift = d2_mean / ((2 * k_width - 1) as f32);
            for k in 0..k_width {
                g_kernel[k] /= g_sum;
                d2_kernel[k] = (d2_kernel[k] - d2_zero_shift) / g_sum;
            }
        }
        if d1_abs_sum > 0.0 {
            for k in 1..k_width {
                d1_kernel[k] /= d1_abs_sum;
            }
        }

        let mut g_norm_sq = g_kernel[0] * g_kernel[0];
        let mut d_norm_sq = 0.0f32;
        for k in 1..k_width {
            g_norm_sq += 2.0 * g_kernel[k] * g_kernel[k];
            d_norm_sq += 2.0 * d1_kernel[k] * d1_kernel[k];
        }
        (k_width, sqrt_f32(g_norm_sq * d_norm_sq))
    }

    fn compute_step_response(
        &mut self,
        rgb_pixels: *const u32,
        is_color: bool,
        sigma_val: f32,
        max_k_width: usize,
    ) {
        let (k_width, noise_gain) = Self::build_derivative_kernels(
            sigma_val,
            max_k_width,
            &mut self.g_kernel_buf,
            &mut self.d1_kernel_buf,
            &mut self.d2_kernel_buf,
        );
        self.last_filter_noise_gain = noise_gain;
        let early_gate = (self.last_noise_std * noise_gain * 0.40).max(0.4);
        let size = self.picsize;

        if self.color_edges && is_color && !rgb_pixels.is_null() {
            self.raw_mag_buf.zero_bytes(size);
            self.nms_mag_buf.zero_bytes(size);
            self.phase_buf.zero_bytes(size);

            for shift in [16u32, 8u32, 0u32] {
                let ch = self.channel_buf.as_mut_ptr();
                unsafe {
                    for i in 0..size {
                        *ch.add(i) = ((*rgb_pixels.add(i) >> shift) & 0xFF) as i32;
                    }
                }
                Self::convolve_vertical_i32_to_f32(
                    self.channel_buf.as_ptr(),
                    self.work_buf_a.as_mut_ptr(),
                    &self.g_kernel_buf,
                    k_width,
                    self.width,
                    self.height,
                );
                Self::convolve_horizontal_i32_to_f32(
                    self.channel_buf.as_ptr(),
                    self.work_buf_b.as_mut_ptr(),
                    &self.g_kernel_buf,
                    k_width,
                    self.width,
                    self.height,
                );
                self.accumulate_tensor_derivatives_tiled(k_width);
            }

            let gxx = self.raw_mag_buf.as_mut_ptr();
            let gyy = self.nms_mag_buf.as_ptr();
            let gxy = self.phase_buf.as_ptr();
            let dir_x = self.dir_x_buf.as_mut_ptr();
            let dir_y = self.dir_y_buf.as_mut_ptr();

            unsafe {
                for i in 0..size {
                    let xx = *gxx.add(i);
                    let yy = *gyy.add(i);
                    let xy = *gxy.add(i);
                    if xx + yy <= Self::EPSILON {
                        *gxx.add(i) = 0.0;
                        *dir_x.add(i) = 0.0;
                        *dir_y.add(i) = 0.0;
                        continue;
                    }
                    let diff = xx - yy;
                    let delta = sqrt_f32(diff * diff + 4.0 * xy * xy);
                    let lambda_max = 0.5 * (xx + yy + delta);
                    *gxx.add(i) = sqrt_f32(lambda_max) * Self::INV_SQRT3;

                    let (vx, vy) = if diff >= 0.0 {
                        let vx0 = 0.5 * (diff + delta);
                        if vx0 == 0.0 && xy == 0.0 { (1.0, 0.0) } else { (vx0, xy) }
                    } else {
                        (xy, 0.5 * (-diff + delta))
                    };
                    let inv_norm = 1.0 / sqrt_f32(vx * vx + vy * vy + Self::EPSILON);
                    *dir_x.add(i) = vx * inv_norm;
                    *dir_y.add(i) = vy * inv_norm;
                }
            }
        } else {
            Self::convolve_vertical_i32_to_f32(
                self.lum_buf.as_ptr(),
                self.work_buf_a.as_mut_ptr(),
                &self.g_kernel_buf,
                k_width,
                self.width,
                self.height,
            );
            Self::convolve_horizontal_i32_to_f32(
                self.lum_buf.as_ptr(),
                self.work_buf_b.as_mut_ptr(),
                &self.g_kernel_buf,
                k_width,
                self.width,
                self.height,
            );
            Self::convolve_horizontal_diff_f32(
                self.work_buf_a.as_ptr(),
                self.dir_x_buf.as_mut_ptr(),
                &self.d1_kernel_buf,
                k_width,
                self.width,
                self.height,
            );
            Self::convolve_vertical_diff_f32(
                self.work_buf_b.as_ptr(),
                self.dir_y_buf.as_mut_ptr(),
                &self.d1_kernel_buf,
                k_width,
                self.width,
                self.height,
            );

            let dir_x = self.dir_x_buf.as_mut_ptr();
            let dir_y = self.dir_y_buf.as_mut_ptr();
            let raw_mag = self.raw_mag_buf.as_mut_ptr();

            unsafe {
                for i in 0..size {
                    let gx = *dir_x.add(i);
                    let gy = *dir_y.add(i);
                    let mag_sq = gx * gx + gy * gy;
                    if mag_sq <= Self::EPSILON {
                        *raw_mag.add(i) = 0.0;
                        *dir_x.add(i) = 0.0;
                        *dir_y.add(i) = 0.0;
                    } else {
                        let mag = sqrt_f32(mag_sq);
                        let inv = 1.0 / mag;
                        *raw_mag.add(i) = mag;
                        *dir_x.add(i) = gx * inv;
                        *dir_y.add(i) = gy * inv;
                    }
                }
            }
        }

        Self::non_max_suppression_devernay(
            self.dir_x_buf.as_ptr(),
            self.dir_y_buf.as_ptr(),
            self.raw_mag_buf.as_ptr(),
            self.nms_mag_buf.as_mut_ptr(),
            self.sub_pix_offset_buf.as_mut_ptr(),
            early_gate,
            self.width,
            self.height,
        );
        if self.ridge_detection && self.width > 6 && self.height > 6 {
            if self.color_edges && is_color && !rgb_pixels.is_null() {
                Self::convolve_vertical_i32_to_f32(self.lum_buf.as_ptr(), self.work_buf_a.as_mut_ptr(), &self.g_kernel_buf, k_width, self.width, self.height);
            }
            self.fuse_steger_ridges(k_width, sigma_val);
        }
    }

    // Non-destructive Steger fusion, same operation order and gates as Java.
    fn fuse_steger_ridges(&mut self, k: usize, sigma: f32) {
        let (w, h) = (self.width, self.height);
        Self::convolve_horizontal_symmetric_f32(self.work_buf_a.as_ptr(), self.ridge_smooth_buf.as_mut_ptr(), &self.g_kernel_buf, k, w, h);
        let smooth = self.ridge_smooth_buf.as_ptr();
        Self::convolve_horizontal_diff_f32(smooth, self.ridge_rx_buf.as_mut_ptr(), &self.d1_kernel_buf, k, w, h);
        Self::convolve_vertical_diff_f32(smooth, self.ridge_ry_buf.as_mut_ptr(), &self.d1_kernel_buf, k, w, h);
        Self::convolve_horizontal_symmetric_f32(smooth, self.ridge_rxx_buf.as_mut_ptr(), &self.d2_kernel_buf, k, w, h);
        Self::convolve_vertical_symmetric_f32(smooth, self.ridge_ryy_buf.as_mut_ptr(), &self.d2_kernel_buf, k, w, h);
        Self::convolve_vertical_diff_f32(self.ridge_rx_buf.as_ptr(), self.ridge_rxy_buf.as_mut_ptr(), &self.d1_kernel_buf, k, w, h);
        let (rx, ry, rxx, ryy, rxy) = (self.ridge_rx_buf.as_ptr(), self.ridge_ry_buf.as_ptr(), self.ridge_rxx_buf.as_ptr(), self.ridge_ryy_buf.as_ptr(), self.ridge_rxy_buf.as_ptr());
        let (nms, raw, dx, dy, sub) = (self.nms_mag_buf.as_mut_ptr(), self.raw_mag_buf.as_mut_ptr(), self.dir_x_buf.as_mut_ptr(), self.dir_y_buf.as_mut_ptr(), self.sub_pix_offset_buf.as_mut_ptr());
        let scale = 0.55 * sigma;
        unsafe {
            for y in 2..h-2 {
                for x in 2..w-2 {
                    let i = y*w+x;
                    if *nms.add(i) > 0.0 { continue; }
                    let (hxx,hyy,hxy) = (*rxx.add(i),*ryy.add(i),*rxy.add(i));
                    if abs_f32(hxx)+abs_f32(hyy)+2.0*abs_f32(hxy) < 6.0 { continue; }
                    if *nms.add(i-1)>0.0 || *nms.add(i+1)>0.0 || *nms.add(i-w)>0.0 || *nms.add(i+w)>0.0 { continue; }
                    let diff = hxx-hyy;
                    let delta = sqrt_f32(diff*diff+4.0*hxy*hxy);
                    let e1 = 0.5*(hxx+hyy+delta);
                    let e2 = 0.5*(hxx+hyy-delta);
                    let first = abs_f32(e1)>=abs_f32(e2);
                    let (dom,ortho) = if first {(e1,e2)} else {(e2,e1)};
                    let abs_dom = abs_f32(dom);
                    if abs_dom < 4.5 || abs_f32(ortho)>abs_dom*0.40 { continue; }
                    let (mut nx, mut ny) = if first {
                        if diff>=0.0 {(0.5*(diff+delta),hxy)} else {(hxy,0.5*(-diff+delta))}
                    } else {
                        if diff>=0.0 {(-hxy,0.5*(diff+delta))} else {(0.5*(-diff+delta),-hxy)}
                    };
                    let inv = 1.0/sqrt_f32(nx*nx+ny*ny+Self::EPSILON);
                    nx *= inv; ny *= inv;
                    let t = -(*rx.add(i)*nx+*ry.add(i)*ny)/dom;
                    if abs_f32(t*nx)<=0.52 && abs_f32(t*ny)<=0.52 {
                        let strength=abs_dom*scale;
                        if strength>*raw.add(i) {
                            *nms.add(i)=strength; *raw.add(i)=strength; *dx.add(i)=nx; *dy.add(i)=ny; *sub.add(i)=t;
                        }
                    }
                }
            }
        }
    }

    pub fn last_effective_sigma(&self) -> f32 { self.last_effective_sigma }
    pub fn last_noise_std(&self) -> f32 { self.last_noise_std }

    fn build_all_gradient_integrals(&mut self, orient_gate: f32, bg_clip: f32, active_gate: f32) {
        let w = self.width;
        let h = self.height;
        let stride = w + 1;

        self.energy_integral_a.zero_bytes(stride);
        self.energy_integral_clipped.zero_bytes(stride);
        self.energy_integral_b.zero_bytes(stride);
        self.energy_integral_c.zero_bytes(stride);
        self.active_count_integral.zero_bytes(stride);

        let raw_mag = self.raw_mag_buf.as_ptr();
        let dir_x = self.dir_x_buf.as_ptr();
        let dir_y = self.dir_y_buf.as_ptr();
        let int_a = self.energy_integral_a.as_mut_ptr();
        let int_clip = self.energy_integral_clipped.as_mut_ptr();
        let int_b = self.energy_integral_b.as_mut_ptr();
        let int_c = self.energy_integral_c.as_mut_ptr();
        let act_int = self.active_count_integral.as_mut_ptr();

        unsafe {
            for y in 0..h {
                let mut sum_m = 0.0f32;
                let mut sum_clip = 0.0f32;
                let mut sum_c = 0.0f32;
                let mut sum_s = 0.0f32;
                let mut sum_act = 0i32;

                let src_off = y * w;
                let dst_off = (y + 1) * stride;
                let prev_off = y * stride;

                *int_a.add(dst_off) = 0.0;
                *int_clip.add(dst_off) = 0.0;
                *int_b.add(dst_off) = 0.0;
                *int_c.add(dst_off) = 0.0;
                *act_int.add(dst_off) = 0;

                for x in 0..w {
                    let idx = src_off + x;
                    let m = *raw_mag.add(idx);
                    sum_m += m;
                    sum_clip += if m < bg_clip { m } else { bg_clip };
                    if m > active_gate {
                        sum_act += 1;
                    }
                    if m > orient_gate {
                        let dx = *dir_x.add(idx);
                        let dy = *dir_y.add(idx);
                        sum_c += m * (dx * dx - dy * dy);
                        sum_s += m * (2.0 * dx * dy);
                    }
                    let out_idx = dst_off + x + 1;
                    let up_idx = prev_off + x + 1;
                    *int_a.add(out_idx) = *int_a.add(up_idx) + sum_m;
                    *int_clip.add(out_idx) = *int_clip.add(up_idx) + sum_clip;
                    *int_b.add(out_idx) = *int_b.add(up_idx) + sum_c;
                    *int_c.add(out_idx) = *int_c.add(up_idx) + sum_s;
                    *act_int.add(out_idx) = *act_int.add(up_idx) + sum_act;
                }
            }
        }
    }

    fn apply_coherence_gated_surround_suppression(&mut self, sigma_val: f32) {
        let w = self.width;
        let h = self.height;
        let stride = w + 1;
        let inner_r = (java_round(sigma_val * 1.6).max(2)) as usize;
        let outer_r = (java_round(sigma_val * 4.5).max((inner_r + 3) as i32)) as usize;

        let nms_mag = self.nms_mag_buf.as_mut_ptr();
        let int_a = self.energy_integral_a.as_ptr();
        let int_b = self.energy_integral_b.as_ptr();
        let int_c = self.energy_integral_c.as_ptr();
        let dir_x = self.dir_x_buf.as_ptr();
        let dir_y = self.dir_y_buf.as_ptr();
        let strength = self.surround_strength;

        unsafe {
            for y in 0..h {
                let row_off = y * w;
                let oy0 = y.saturating_sub(outer_r);
                let oy1 = (y + outer_r + 1).min(h);
                let iy0 = y.saturating_sub(inner_r);
                let iy1 = (y + inner_r + 1).min(h);

                for x in 0..w {
                    let idx = row_off + x;
                    let nms = *nms_mag.add(idx);
                    if nms == 0.0 {
                        continue;
                    }
                    let ox0 = x.saturating_sub(outer_r);
                    let ox1 = (x + outer_r + 1).min(w);
                    let ix0 = x.saturating_sub(inner_r);
                    let ix1 = (x + inner_r + 1).min(w);

                    let ring_area = ((ox1 - ox0) * (oy1 - oy0))
                        .saturating_sub((ix1 - ix0) * (iy1 - iy0))
                        .max(1) as f32;

                    let ring_m = rect_sum_f32(int_a, stride, ox0, oy0, ox1, oy1)
                        - rect_sum_f32(int_a, stride, ix0, iy0, ix1, iy1);
                    if ring_m <= Self::EPSILON {
                        continue;
                    }
                    let ring_c = rect_sum_f32(int_b, stride, ox0, oy0, ox1, oy1)
                        - rect_sum_f32(int_b, stride, ix0, iy0, ix1, iy1);
                    let ring_s = rect_sum_f32(int_c, stride, ox0, oy0, ox1, oy1)
                        - rect_sum_f32(int_c, stride, ix0, iy0, ix1, iy1);

                    let coherence = sqrt_f32(ring_c * ring_c + ring_s * ring_s) / (ring_m + Self::EPSILON);
                    let disorder = 1.0 - coherence;
                    if disorder > 0.38 {
                        let dx = *dir_x.add(idx);
                        let dy = *dir_y.add(idx);
                        let cos2 = dx * dx - dy * dy;
                        let sin2 = 2.0 * dx * dy;
                        let non_collinear = 0.5 * (ring_m - cos2 * ring_c - sin2 * ring_s) / ring_area;
                        if non_collinear > 0.0 {
                            let suppressed = nms - strength * disorder * non_collinear;
                            let min_ret = nms * 0.58;
                            *nms_mag.add(idx) = if suppressed > min_ret { suppressed } else { min_ret };
                        }
                    }
                }
            }
        }
    }

    fn fuse_coarse_misty_spines(&mut self, base_sigma: f32, raw_noise_floor: f32) {
        let w = self.width;
        let h = self.height;
        let size = self.picsize;
        let coarse_sigma = clamp_f32(base_sigma * 2.45, 2.1, 4.0);
        let max_kw = self.wid_gaussian_kernel.min(64);
        let (ck_width, coarse_gain) = Self::build_derivative_kernels(
            coarse_sigma,
            max_kw,
            &mut self.coarse_g_kernel_buf,
            &mut self.coarse_d1_kernel_buf,
            &mut self.coarse_d2_dummy_buf,
        );
        let coarse_floor = (3.2 * self.last_noise_std.max(0.5) * coarse_gain).max(1.85);

        Self::convolve_vertical_i32_to_f32(
            self.lum_buf.as_ptr(),
            self.work_buf_a.as_mut_ptr(),
            &self.coarse_g_kernel_buf,
            ck_width,
            w,
            h,
        );
        Self::convolve_horizontal_i32_to_f32(
            self.lum_buf.as_ptr(),
            self.work_buf_b.as_mut_ptr(),
            &self.coarse_g_kernel_buf,
            ck_width,
            w,
            h,
        );
        Self::convolve_horizontal_diff_f32(
            self.work_buf_a.as_ptr(),
            self.coarse_dir_x_buf.as_mut_ptr(),
            &self.coarse_d1_kernel_buf,
            ck_width,
            w,
            h,
        );
        Self::convolve_vertical_diff_f32(
            self.work_buf_b.as_ptr(),
            self.coarse_dir_y_buf.as_mut_ptr(),
            &self.coarse_d1_kernel_buf,
            ck_width,
            w,
            h,
        );

        let coarse_raw = self.work_buf_a.as_mut_ptr();
        let coarse_sub = self.work_buf_b.as_mut_ptr();
        let c_dir_x = self.coarse_dir_x_buf.as_mut_ptr();
        let c_dir_y = self.coarse_dir_y_buf.as_mut_ptr();

        unsafe {
            for i in 0..size {
                let gx = *c_dir_x.add(i);
                let gy = *c_dir_y.add(i);
                let mag_sq = gx * gx + gy * gy;
                if mag_sq <= Self::EPSILON {
                    *coarse_raw.add(i) = 0.0;
                    *c_dir_x.add(i) = 0.0;
                    *c_dir_y.add(i) = 0.0;
                } else {
                    let mag = sqrt_f32(mag_sq);
                    let inv = 1.0 / mag;
                    *coarse_raw.add(i) = mag;
                    *c_dir_x.add(i) = gx * inv;
                    *c_dir_y.add(i) = gy * inv;
                }
            }
        }

        Self::non_max_suppression_devernay(
            self.coarse_dir_x_buf.as_ptr(),
            self.coarse_dir_y_buf.as_ptr(),
            coarse_raw,
            self.coarse_nms_buf.as_mut_ptr(),
            coarse_sub,
            coarse_floor * 0.55,
            w,
            h,
        );

        let nms_mag = self.nms_mag_buf.as_mut_ptr();
        let raw_mag = self.raw_mag_buf.as_mut_ptr();
        let dir_x = self.dir_x_buf.as_mut_ptr();
        let dir_y = self.dir_y_buf.as_mut_ptr();
        let sub_pix = self.sub_pix_offset_buf.as_mut_ptr();
        let c_nms_arr = self.coarse_nms_buf.as_ptr();
        let int_a = self.energy_integral_a.as_ptr();
        let int_clip = self.energy_integral_clipped.as_ptr();

        let stride = w + 1;
        let check_r = 6usize;
        let margin = 6usize;
        let min_coarse_peak = coarse_floor * 1.75;
        let fine_excl_gate = raw_noise_floor * 0.78;

        unsafe {
            for y in margin..(h - margin) {
                let row_off = y * w;
                let ry0 = y - check_r;
                let ry1 = y + check_r + 1;

                for x in margin..(w - margin) {
                    let idx = row_off + x;
                    let c_nms = *c_nms_arr.add(idx);
                    if c_nms < min_coarse_peak || *nms_mag.add(idx) > 0.0 {
                        continue;
                    }

                    let cdx = *c_dir_x.add(idx);
                    let cdy = *c_dir_y.add(idx);
                    let dx5 = fast_round(cdx * 5.0) as isize;
                    let dy5 = fast_round(cdy * 5.0) as isize;
                    let flank_mean = 0.5
                        * (*coarse_raw.add(((y as isize + dy5) as usize) * w + (x as isize + dx5) as usize)
                            + *coarse_raw.add(((y as isize - dy5) as usize) * w + (x as isize - dx5) as usize));
                    if c_nms < flank_mean * 1.30 {
                        continue;
                    }

                    let mut near_fine = false;
                    for r in -3..=3 {
                        let nx = (x as isize + fast_round(cdx * r as f32) as isize) as usize;
                        let ny = (y as isize + fast_round(cdy * r as f32) as isize) as usize;
                        if *nms_mag.add(ny * w + nx) >= fine_excl_gate {
                            near_fine = true;
                            break;
                        }
                    }
                    if near_fine {
                        continue;
                    }

                    let rx0 = x - check_r;
                    let rx1 = x + check_r + 1;
                    let inv_area = 1.0 / (((rx1 - rx0) * (ry1 - ry0)) as f32);
                    let unclipped = rect_sum_f32(int_a, stride, rx0, ry0, rx1, ry1) * inv_area;
                    let clipped = rect_sum_f32(int_clip, stride, rx0, ry0, rx1, ry1) * inv_area;
                    if unclipped > clipped * 1.24 + raw_noise_floor * 0.40 {
                        continue;
                    }

                    let equiv = (c_nms * 1.08).max(raw_noise_floor * 1.38);
                    *nms_mag.add(idx) = equiv;
                    if equiv > *raw_mag.add(idx) {
                        *raw_mag.add(idx) = equiv;
                    }
                    *dir_x.add(idx) = cdx;
                    *dir_y.add(idx) = cdy;
                    *sub_pix.add(idx) = *coarse_sub.add(idx);
                }
            }
        }
    }

    fn compute_multi_scale_phase_congruency(&mut self, noise_floor: f32) {
        let w = self.width;
        let h = self.height;
        let stride = w + 1;
        let lum_int = self.lum_integral_buf.as_ptr();
        let nms_mag = self.nms_mag_buf.as_ptr();
        let phase = self.phase_buf.as_mut_ptr();
        self.phase_buf.zero_bytes(self.picsize);

        let max_r = Self::PC_RADII[3];
        let pc_noise_thresh = (noise_floor * 1.25).max(2.2) * 4.0;
        let mut inv_side = [0.0f32; 4];
        let mut inv_center = [0.0f32; 4];
        for s in 0..4 {
            let r = Self::PC_RADII[s];
            let hr = r >> 1;
            inv_side[s] = 1.0 / ((r * (2 * r + 1)) as f32);
            inv_center[s] = 1.0 / (((2 * hr + 1) * (2 * hr + 1)) as f32);
        }

        unsafe {
            for y in 0..h {
                let row_off = y * w;
                let y_inner = y >= max_r && y < h - max_r - 1;
                for x in 0..w {
                    let idx = row_off + x;
                    if *nms_mag.add(idx) == 0.0 {
                        continue;
                    }
                    let safe_interior = y_inner && x >= max_r && x < w - max_r - 1;
                    let mut sum_odd_x = 0.0f32;
                    let mut sum_odd_y = 0.0f32;
                    let mut sum_even = 0.0f32;
                    let mut sum_amp = 0.0f32;

                    for s in 0..4 {
                        let r = Self::PC_RADII[s];
                        let hr = r >> 1;
                        let (l_m, r_m, t_m, b_m, c_m) = if safe_interior {
                            let inv_s = inv_side[s];
                            (
                                rect_sum_i64(lum_int, stride, x - r, y - r, x, y + r + 1) as f32 * inv_s,
                                rect_sum_i64(lum_int, stride, x + 1, y - r, x + r + 1, y + r + 1) as f32 * inv_s,
                                rect_sum_i64(lum_int, stride, x - r, y - r, x + r + 1, y) as f32 * inv_s,
                                rect_sum_i64(lum_int, stride, x - r, y + 1, x + r + 1, y + r + 1) as f32 * inv_s,
                                rect_sum_i64(lum_int, stride, x - hr, y - hr, x + hr + 1, y + hr + 1) as f32
                                    * inv_center[s],
                            )
                        } else {
                            let xi = x as isize;
                            let yi = y as isize;
                            let ri = r as isize;
                            let hri = hr as isize;
                            (
                                self.mean_clamped_i64(lum_int, stride, xi - ri, yi - ri, xi, yi + ri + 1),
                                self.mean_clamped_i64(lum_int, stride, xi + 1, yi - ri, xi + ri + 1, yi + ri + 1),
                                self.mean_clamped_i64(lum_int, stride, xi - ri, yi - ri, xi + ri + 1, yi),
                                self.mean_clamped_i64(lum_int, stride, xi - ri, yi + 1, xi + ri + 1, yi + ri + 1),
                                self.mean_clamped_i64(lum_int, stride, xi - hri, yi - hri, xi + hri + 1, yi + hri + 1),
                            )
                        };

                        let odd_x = r_m - l_m;
                        let odd_y = b_m - t_m;
                        let even = (c_m - 0.25 * (l_m + r_m + t_m + b_m)) * 1.414;
                        let amp = sqrt_f32(odd_x * odd_x + odd_y * odd_y + even * even);
                        sum_odd_x += odd_x;
                        sum_odd_y += odd_y;
                        sum_even += even;
                        sum_amp += amp;
                    }

                    let total_e = sqrt_f32(sum_odd_x * sum_odd_x + sum_odd_y * sum_odd_y + sum_even * sum_even);
                    let net_e = total_e - pc_noise_thresh;
                    if net_e > 0.0 && sum_amp > Self::EPSILON {
                        let pc = net_e / (sum_amp + 2.0);
                        *phase.add(idx) = if pc > 1.0 { 1.0 } else { pc };
                    }
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn mean_clamped_i64(
        &self,
        integral: *const i64,
        stride: usize,
        x0: isize,
        y0: isize,
        x1: isize,
        y1: isize,
    ) -> f32 {
        let cx0 = x0.clamp(0, (self.width - 1) as isize) as usize;
        let cy0 = y0.clamp(0, (self.height - 1) as isize) as usize;
        let cx1 = x1.clamp((cx0 + 1) as isize, self.width as isize) as usize;
        let cy1 = y1.clamp((cy0 + 1) as isize, self.height as isize) as usize;
        let sum = rect_sum_i64(integral, stride, cx0, cy0, cx1, cy1);
        (sum as f32) / (((cx1 - cx0) * (cy1 - cy0)) as f32)
    }

    fn run_occupancy_gated_adaptive_pipeline(
        &mut self,
        sigma_val: f32,
        raw_noise_floor: f32,
        effective_pct: f32,
        min_len: usize,
    ) {
        let w = self.width;
        let h = self.height;
        let stride = w + 1;
        let core_r = (java_round(sigma_val * 1.3).max(1)) as usize;
        let local_r = (java_round(sigma_val * 6.2).max((core_r + 4) as i32)) as usize;
        let occ_r = (java_round(sigma_val * 9.5).max(8)) as usize;
        let sharp_r = 3usize;

        self.lazy_core_r = core_r;
        self.lazy_local_r = local_r;
        self.lazy_occ_r = occ_r;
        self.lazy_noise_floor_sq = raw_noise_floor * raw_noise_floor;

        self.work_buf_a.zero_bytes(self.picsize);

        let int_a = self.energy_integral_a.as_ptr();
        let int_clip = self.energy_integral_clipped.as_ptr();
        let act_int = self.active_count_integral.as_ptr();
        let nms_mag = self.nms_mag_buf.as_ptr();
        let phase = self.phase_buf.as_ptr();
        let snr_nms = self.work_buf_a.as_mut_ptr();

        let total_mean_grad = unsafe { *int_a.add(h * stride + w) } / (self.picsize.max(1) as f32);
        let global_ref_l1 = (total_mean_grad * 1.2533).max(raw_noise_floor * 1.15);
        let noise_floor_sq = self.lazy_noise_floor_sq;
        let global_ref_denom = sqrt_f32(global_ref_l1 * global_ref_l1 + noise_floor_sq);
        let min_detail_raw = (raw_noise_floor * 1.42).max(5.0);
        let use_phase = self.phase_congruency_fusion;
        let phase_w = self.phase_blend_weight;

        let mut max_norm = 0.0f32;

        unsafe {
            for y in 0..h {
                let row_off = y * w;
                let ly0 = y.saturating_sub(local_r);
                let ly1 = (y + local_r + 1).min(h);
                let cy0 = y.saturating_sub(core_r);
                let cy1 = (y + core_r + 1).min(h);
                let oy0 = y.saturating_sub(occ_r);
                let oy1 = (y + occ_r + 1).min(h);
                let sy0 = y.saturating_sub(sharp_r);
                let sy1 = (y + sharp_r + 1).min(h);

                for x in 0..w {
                    let idx = row_off + x;
                    let n_val = *nms_mag.add(idx);
                    if n_val == 0.0 {
                        continue;
                    }

                    let lx0 = x.saturating_sub(local_r);
                    let lx1 = (x + local_r + 1).min(w);
                    let cx0 = x.saturating_sub(core_r);
                    let cx1 = (x + core_r + 1).min(w);
                    let ring_area = ((lx1 - lx0) * (ly1 - ly0))
                        .saturating_sub((cx1 - cx0) * (cy1 - cy0))
                        .max(1) as f32;
                    let inv_ring = 1.2533 / ring_area;

                    let unclipped_l1 = (rect_sum_f32(int_a, stride, lx0, ly0, lx1, ly1)
                        - rect_sum_f32(int_a, stride, cx0, cy0, cx1, cy1))
                        * inv_ring;
                    let clipped_l1 = (rect_sum_f32(int_clip, stride, lx0, ly0, lx1, ly1)
                        - rect_sum_f32(int_clip, stride, cx0, cy0, cx1, cy1))
                        * inv_ring;

                    let ox0 = x.saturating_sub(occ_r);
                    let ox1 = (x + occ_r + 1).min(w);
                    let occ_area = ((ox1 - ox0) * (oy1 - oy0)).max(1) as f32;
                    let occupancy = (rect_sum_i32(act_int, stride, ox0, oy0, ox1, oy1) as f32) / occ_area;

                    let clutter_w = clamp_f32((occupancy - 0.18) / 0.22, 0.0, 1.0);
                    let blended_l1 = clipped_l1 + clutter_w * (unclipped_l1 - clipped_l1);
                    let denom = sqrt_f32(blended_l1 * blended_l1 + noise_floor_sq);

                    let sx0 = x.saturating_sub(sharp_r);
                    let sx1 = (x + sharp_r + 1).min(w);
                    let mean_7x7 = rect_sum_f32(int_a, stride, sx0, sy0, sx1, sy1)
                        / (((sx1 - sx0) * (sy1 - sy0)).max(1) as f32);
                    let sharpness = n_val / (mean_7x7 + Self::EPSILON);

                    let halo_excess = (unclipped_l1 / (clipped_l1 + raw_noise_floor * 0.35)) - 1.22;
                    let mut halo_w = 1.0f32;
                    if halo_excess > 0.0 && sharpness < 1.28 && n_val < unclipped_l1 * 0.90 {
                        let hs = clamp_f32(halo_excess / 0.85, 0.0, 1.0);
                        let rs = clamp_f32((1.28 - sharpness) / 0.35, 0.0, 1.0);
                        halo_w = 1.0 - 0.70 * hs * rs;
                    }

                    let mut eff_denom = denom;
                    let mut base_snr = n_val / eff_denom;
                    let mut interior_gain = 1.0f32;

                    if n_val >= min_detail_raw && clutter_w < 0.65 && sharpness > 1.60 {
                        let sparse_p = 1.0 - (clutter_w / 0.65);
                        let sharp_p = clamp_f32((sharpness - 1.60) / 1.10, 0.0, 1.0);
                        let motif_conf = sparse_p * sharp_p;
                        if eff_denom > global_ref_denom {
                            eff_denom -= motif_conf * (eff_denom - global_ref_denom);
                            base_snr = n_val / eff_denom;
                        }
                        if base_snr < 3.2 {
                            interior_gain = 1.0 + 0.36 * motif_conf * ((3.2 - base_snr) / 3.2);
                        }
                    }

                    let mut snr = base_snr * halo_w * interior_gain;
                    if use_phase {
                        snr += *phase.add(idx) * 1.75 * phase_w * halo_w;
                    }
                    *snr_nms.add(idx) = snr;
                    if snr > max_norm {
                        max_norm = snr;
                    }
                }
            }
        }

        let snr_floor = 1.10f32;
        if max_norm < snr_floor {
            return;
        }

        let high_snr = self.compute_unified_snr_threshold(snr_nms, max_norm, effective_pct, snr_floor);
        let low_snr = (high_snr * self.low_to_high_ratio).max(snr_floor * 0.64);

        self.hysteresis_tracker_initial(snr_nms, high_snr, low_snr, min_len > 1);
        if self.gap_linking && self.max_gap_length > 0 {
            self.link_endpoint_gaps_and_junctions(low_snr * 0.44, self.max_gap_length);
        }
        if min_len > 1 {
            self.prune_weak_short_components(snr_nms, high_snr, low_snr, min_len);
        }
        if self.topological_thinning {
            self.thin_diagonal_staircases(snr_nms);
        }
    }

    fn run_global_pipeline(
        &mut self,
        grad_noise_std: f32,
        noise_floor: f32,
        effective_pct: f32,
        effective_min_len: usize,
    ) {
        let nms_mag = self.nms_mag_buf.as_mut_ptr();
        let phase = self.phase_buf.as_ptr();
        let mut max_mag = 0.0f32;

        unsafe {
            for i in 0..self.picsize {
                let mut v = *nms_mag.add(i);
                if self.phase_congruency_fusion && v > 0.0 {
                    v += *phase.add(i) * noise_floor * 1.65 * self.phase_blend_weight;
                    *nms_mag.add(i) = v;
                }
                if v > max_mag {
                    max_mag = v;
                }
            }
        }

        if max_mag <= 0.0 || (self.auto_threshold && max_mag < noise_floor) {
            return;
        }

        let (high_t, low_t) = if self.auto_threshold {
            let ht = self.compute_unified_snr_threshold(nms_mag, max_mag, effective_pct, noise_floor);
            (ht, (ht * self.low_to_high_ratio).max(noise_floor * 0.55))
        } else {
            let low = self.threshold1.min(self.threshold2) as f32;
            let high = self.threshold1.max(self.threshold2) as f32;
            let scale = max_mag / 255.0;
            (high * scale, low * scale)
        };

        self.hysteresis_tracker_initial(nms_mag, high_t, low_t, effective_min_len > 1);
        if self.gap_linking && self.max_gap_length > 0 {
            self.link_endpoint_gaps_and_junctions(
                (low_t * 0.38).min(grad_noise_std * 1.5),
                self.max_gap_length,
            );
        }
        if effective_min_len > 1 {
            self.prune_weak_short_components(nms_mag, high_t, low_t, effective_min_len);
        }
        if self.topological_thinning {
            self.thin_diagonal_staircases(nms_mag);
        }
    }

    fn compute_unified_snr_threshold(
        &mut self,
        mag: *const f32,
        max_val: f32,
        percentile: f32,
        floor_val: f32,
    ) -> f32 {
        self.otsu_hist_1024.fill(0);
        let mut total = 0i32;
        let gate = floor_val * 0.65;
        let scale = 1023.0 / max_val;

        unsafe {
            for i in 0..self.picsize {
                let m = *mag.add(i);
                if m >= gate {
                    let bin = ((m * scale) as usize).min(1023);
                    self.otsu_hist_1024[bin] += 1;
                    total += 1;
                }
            }
        }
        if total == 0 {
            return floor_val;
        }

        let target = ((total as f32) * percentile) as i32;
        let mut cum = 0;
        let mut pct_high = 1023.0 / scale;
        for b in 0..1024 {
            cum += self.otsu_hist_1024[b];
            if cum >= target {
                pct_high = (b as f32) / scale;
                break;
            }
        }

        if !self.use_otsu_threshold {
            return pct_high.max(floor_val * 1.15);
        }

        let mut sum_all = 0.0f64;
        for b in 0..1024 {
            sum_all += (b as f64) * (self.otsu_hist_1024[b] as f64);
        }
        let mut sum_bg = 0.0f64;
        let mut w_bg = 0i32;
        let mut max_var = -1.0f64;
        let mut best_start = 0usize;
        let mut best_end = 0usize;

        for b in 0..1024 {
            w_bg += self.otsu_hist_1024[b];
            if w_bg == 0 {
                continue;
            }
            let w_fg = total - w_bg;
            if w_fg == 0 {
                break;
            }
            sum_bg += (b as f64) * (self.otsu_hist_1024[b] as f64);
            let diff = ((sum_all - sum_bg) / (w_fg as f64)) - (sum_bg / (w_bg as f64));
            let var = (w_bg as f64) * (w_fg as f64) * diff * diff;
            if var > max_var + 1e-9 {
                max_var = var;
                best_start = b;
                best_end = b;
            } else if (var - max_var).abs() <= 1e-9 {
                best_end = b;
            }
        }
        let otsu_high = (0.5 * ((best_start + best_end) as f32)) / scale;
        (0.40 * otsu_high + 0.60 * pct_high).max(floor_val * 1.15)
    }

    fn hysteresis_tracker_initial(
        &mut self,
        magnitude: *mut f32,
        high_thresh: f32,
        low_thresh: f32,
        filter_tiny_dust: bool,
    ) {
        let w = self.width;
        let h = self.height;
        let mid_thresh = 0.5 * (low_thresh + high_thresh);
        let use_ang = self.angular_hysteresis;
        let cos_thresh = self.angular_cos_threshold;

        unsafe {
            for y in 0..h {
                let row_off = y * w;
                for x in 0..w {
                    let idx = row_off + x;
                    if *magnitude.add(idx) < high_thresh || *self.flat_map_buf.as_ptr().add(idx) != 0 {
                        continue;
                    }

                    let mut stack_top = 0usize;
                    let mut comp_size = 0usize;
                    let mut min_bx = x;
                    let mut max_bx = x;
                    let mut min_by = y;
                    let mut max_by = y;

                    self.set_edge_pixel(idx);
                    *self.stack_buf.as_mut_ptr().add(stack_top) = ((y as u32) << 16) | (x as u32);
                    stack_top += 1;
                    if filter_tiny_dust {
                        *self.comp_buf.as_mut_ptr().add(comp_size) = idx;
                        comp_size += 1;
                    }

                    while stack_top > 0 {
                        stack_top -= 1;
                        let packed = *self.stack_buf.as_ptr().add(stack_top);
                        let cx = (packed & 0xFFFF) as usize;
                        let cy = (packed >> 16) as usize;
                        let curr = cy * w + cx;
                        let gcx = *self.dir_x_buf.as_ptr().add(curr);
                        let gcy = *self.dir_y_buf.as_ptr().add(curr);

                        if cx < min_bx { min_bx = cx; }
                        if cx > max_bx { max_bx = cx; }
                        if cy < min_by { min_by = cy; }
                        if cy > max_by { max_by = cy; }

                        let ny0 = cy.saturating_sub(1);
                        let ny1 = (cy + 1).min(h - 1);
                        let nx0 = cx.saturating_sub(1);
                        let nx1 = (cx + 1).min(w - 1);

                        for ny in ny0..=ny1 {
                            let n_row = ny * w;
                            for nx in nx0..=nx1 {
                                let n_idx = n_row + nx;
                                if *self.flat_map_buf.as_ptr().add(n_idx) == 0 {
                                    let n_val = *magnitude.add(n_idx);
                                    if n_val >= low_thresh {
                                        if use_ang && n_val < mid_thresh {
                                            let dot = abs_f32(
                                                gcx * *self.dir_x_buf.as_ptr().add(n_idx)
                                                    + gcy * *self.dir_y_buf.as_ptr().add(n_idx),
                                            );
                                            if dot < cos_thresh {
                                                continue;
                                            }
                                        }
                                        self.set_edge_pixel(n_idx);
                                        *self.stack_buf.as_mut_ptr().add(stack_top) =
                                            ((ny as u32) << 16) | (nx as u32);
                                        stack_top += 1;
                                        if filter_tiny_dust {
                                            *self.comp_buf.as_mut_ptr().add(comp_size) = n_idx;
                                            comp_size += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if filter_tiny_dust {
                        let max_span = (max_bx - min_bx + 1).max(max_by - min_by + 1);
                        if comp_size < 4 || max_span < 3 {
                            for k in 0..comp_size {
                                let c_idx = *self.comp_buf.as_ptr().add(k);
                                self.clear_edge_pixel(c_idx);
                                *magnitude.add(c_idx) = 0.0;
                            }
                        }
                    }
                }
            }
        }
    }

    fn evaluate_lazy_raw_snr(&self, x: usize, y: usize) -> f32 {
        let idx = y * self.width + x;
        let r_val = unsafe { *self.raw_mag_buf.as_ptr().add(idx) };
        if !self.lazy_spatial_active || r_val == 0.0 {
            return r_val;
        }
        let w = self.width;
        let h = self.height;
        let stride = w + 1;
        let lx0 = x.saturating_sub(self.lazy_local_r);
        let lx1 = (x + self.lazy_local_r + 1).min(w);
        let ly0 = y.saturating_sub(self.lazy_local_r);
        let ly1 = (y + self.lazy_local_r + 1).min(h);
        let cx0 = x.saturating_sub(self.lazy_core_r);
        let cx1 = (x + self.lazy_core_r + 1).min(w);
        let cy0 = y.saturating_sub(self.lazy_core_r);
        let cy1 = (y + self.lazy_core_r + 1).min(h);

        let ring_area = ((lx1 - lx0) * (ly1 - ly0))
            .saturating_sub((cx1 - cx0) * (cy1 - cy0))
            .max(1) as f32;
        let inv_ring = 1.2533 / ring_area;

        unsafe {
            let unclipped_l1 = (rect_sum_f32(self.energy_integral_a.as_ptr(), stride, lx0, ly0, lx1, ly1)
                - rect_sum_f32(self.energy_integral_a.as_ptr(), stride, cx0, cy0, cx1, cy1))
                * inv_ring;
            let clipped_l1 = (rect_sum_f32(self.energy_integral_clipped.as_ptr(), stride, lx0, ly0, lx1, ly1)
                - rect_sum_f32(self.energy_integral_clipped.as_ptr(), stride, cx0, cy0, cx1, cy1))
                * inv_ring;

            let ox0 = x.saturating_sub(self.lazy_occ_r);
            let ox1 = (x + self.lazy_occ_r + 1).min(w);
            let oy0 = y.saturating_sub(self.lazy_occ_r);
            let oy1 = (y + self.lazy_occ_r + 1).min(h);
            let occ_area = ((ox1 - ox0) * (oy1 - oy0)).max(1) as f32;
            let occ = (rect_sum_i32(self.active_count_integral.as_ptr(), stride, ox0, oy0, ox1, oy1) as f32)
                / occ_area;

            let cw = clamp_f32((occ - 0.18) / 0.22, 0.0, 1.0);
            let blended = clipped_l1 + cw * (unclipped_l1 - clipped_l1);
            r_val / sqrt_f32(blended * blended + self.lazy_noise_floor_sq)
        }
    }

    fn link_endpoint_gaps_and_junctions(&mut self, min_bridge_val: f32, max_gap: usize) {
        let w = self.width;
        let h = self.height;
        if w < 5 || h < 5 {
            return;
        }
        let mut ep_count = 0usize;

        unsafe {
            for word_idx in 0..self.bitset_words {
                let mut word = *self.edge_bitset_buf.as_ptr().add(word_idx);
                if word == 0 {
                    continue;
                }
                let base_idx = word_idx << 6;
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let idx = base_idx + bit;
                    if idx < w || idx >= self.picsize - w || *self.flat_map_buf.as_ptr().add(idx) == 0 {
                        continue;
                    }
                    let y = idx / w;
                    let x = idx - y * w;
                    if x == 0 || x == w - 1 {
                        continue;
                    }

                    let mut n_count = 0i32;
                    let mut sum_nx = 0i32;
                    let mut sum_ny = 0i32;
                    for dy in -1isize..=1 {
                        let r_off = ((y as isize + dy) as usize) * w;
                        for dx in -1isize..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            if *self.flat_map_buf.as_ptr().add(r_off + (x as isize + dx) as usize) != 0 {
                                n_count += 1;
                                sum_nx += dx as i32;
                                sum_ny += dy as i32;
                            }
                        }
                    }

                    if !(n_count == 1 || (n_count == 2 && (sum_nx.abs() + sum_ny.abs() >= 3))) {
                        continue;
                    }

                    let imm_bx = x as i32 + if n_count == 1 { sum_nx } else { sum_nx.signum() };
                    let imm_by = y as i32 + if n_count == 1 { sum_ny } else { sum_ny.signum() };
                    let (mut prev_x, mut prev_y) = (x as i32, y as i32);
                    let (mut curr_bx, mut curr_by) = (imm_bx, imm_by);

                    for _ in 0..3 {
                        let mut next_bx = -1;
                        let mut next_by = -1;
                        'search: for dy in -1..=1 {
                            let ny = curr_by + dy;
                            if ny < 0 || ny >= h as i32 {
                                continue;
                            }
                            let ny_off = (ny as usize) * w;
                            for dx in -1..=1 {
                                let nx = curr_bx + dx;
                                if nx < 0 || nx >= w as i32 {
                                    continue;
                                }
                                if (nx == curr_bx && ny == curr_by) || (nx == prev_x && ny == prev_y) {
                                    continue;
                                }
                                if *self.flat_map_buf.as_ptr().add(ny_off + nx as usize) != 0 {
                                    next_bx = nx;
                                    next_by = ny;
                                    break 'search;
                                }
                            }
                        }
                        if next_bx != -1 {
                            prev_x = curr_bx;
                            prev_y = curr_by;
                            curr_bx = next_bx;
                            curr_by = next_by;
                        } else {
                            break;
                        }
                    }

                    let vx = x as i32 - curr_bx;
                    let vy = y as i32 - curr_by;
                    if vx == 0 && vy == 0 {
                        continue;
                    }

                    if ep_count >= self.end_x_buf.capacity() {
                        let new_cap = self.end_x_buf.capacity() * 2;
                        self.end_x_buf.grow_preserve(new_cap, ep_count);
                        self.end_y_buf.grow_preserve(new_cap, ep_count);
                        self.back_x_buf.grow_preserve(new_cap, ep_count);
                        self.back_y_buf.grow_preserve(new_cap, ep_count);
                        self.end_dir_x_buf.grow_preserve(new_cap, ep_count);
                        self.end_dir_y_buf.grow_preserve(new_cap, ep_count);
                        self.bridge_pixels_buf.ensure_capacity(new_cap * 10);
                    }

                    *self.end_x_buf.as_mut_ptr().add(ep_count) = x as i32;
                    *self.end_y_buf.as_mut_ptr().add(ep_count) = y as i32;
                    *self.back_x_buf.as_mut_ptr().add(ep_count) = imm_bx;
                    *self.back_y_buf.as_mut_ptr().add(ep_count) = imm_by;
                    *self.end_dir_x_buf.as_mut_ptr().add(ep_count) = vx;
                    *self.end_dir_y_buf.as_mut_ptr().add(ep_count) = vy;
                    ep_count += 1;
                }
            }

            if ep_count == 0 {
                return;
            }

            let mut bridge_count = 0usize;
            let base_r = max_gap + 1;
            let max_r = if self.t_junction_snapping { max_gap + 2 } else { base_r };

            for i in 0..ep_count {
                let ex = *self.end_x_buf.as_ptr().add(i);
                let ey = *self.end_y_buf.as_ptr().add(i);
                let bx = *self.back_x_buf.as_ptr().add(i);
                let by = *self.back_y_buf.as_ptr().add(i);
                let mut vx = *self.end_dir_x_buf.as_ptr().add(i) as f32;
                let mut vy = *self.end_dir_y_buf.as_ptr().add(i) as f32;
                let inv_n = 1.0 / sqrt_f32(vx * vx + vy * vy);
                vx *= inv_n;
                vy *= inv_n;

                let mut best_tx = -1;
                let mut best_ty = -1;
                let mut best_score = -1.0f32;

                let min_y = (ey as usize).saturating_sub(max_r);
                let max_y = ((ey as usize) + max_r).min(h - 1);
                let min_x = (ex as usize).saturating_sub(max_r);
                let max_x = ((ex as usize) + max_r).min(w - 1);

                for ty in min_y..=max_y {
                    let ty_off = ty * w;
                    for tx in min_x..=max_x {
                        if *self.flat_map_buf.as_ptr().add(ty_off + tx) == 0 {
                            continue;
                        }
                        let dx = tx as i32 - ex;
                        let dy = ty as i32 - ey;
                        let cheb = dx.abs().max(dy.abs()) as usize;
                        if cheb < 2 || cheb > max_r {
                            continue;
                        }
                        let dist = sqrt_f32((dx * dx + dy * dy) as f32);
                        let cos_a = (dx as f32 * vx + dy as f32 * vy) / dist;
                        let t_idx = ty_off + tx;
                        let wall_align = abs_f32(
                            vx * *self.dir_x_buf.as_ptr().add(t_idx)
                                + vy * *self.dir_y_buf.as_ptr().add(t_idx),
                        );
                        let is_t = self.t_junction_snapping && cos_a >= 0.78 && wall_align >= 0.65;
                        if (cheb > base_r && !is_t) || cos_a < 0.35 {
                            continue;
                        }
                        if !self.is_valid_bridge(ex, ey, bx, by, tx as i32, ty as i32, min_bridge_val, is_t) {
                            continue;
                        }
                        let mid_val = self.evaluate_lazy_raw_snr(((ex + tx as i32) >> 1) as usize, ((ey + ty as i32) >> 1) as usize);
                        let j_bonus = if is_t { 0.35 * wall_align } else { 0.0 };
                        let score = (cos_a * 2.0 + j_bonus) / dist + mid_val * 0.08;
                        if score > best_score {
                            best_score = score;
                            best_tx = tx as i32;
                            best_ty = ty as i32;
                        }
                    }
                }

                if best_tx != -1 {
                    bridge_count = self.collect_bresenham_inner(ex, ey, best_tx, best_ty, bridge_count);
                }
            }

            for i in 0..bridge_count {
                let idx = *self.bridge_pixels_buf.as_ptr().add(i);
                self.set_edge_pixel(idx);
            }
        }
    }

    fn is_valid_bridge(
        &self,
        x0: i32,
        y0: i32,
        back_x: i32,
        back_y: i32,
        x1: i32,
        y1: i32,
        min_val: f32,
        is_t: bool,
    ) -> bool {
        let w = self.width;
        let h = self.height;
        let flat_map = self.flat_map_buf.as_ptr();

        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx - dy;
        let (mut cx, mut cy) = (x0, y0);
        let mut inner_count = 0i32;
        let mut val_sum = 0.0f32;

        unsafe {
            loop {
                let e2 = 2 * err;
                if e2 > -dy { err -= dy; cx += sx; }
                if e2 < dx { err += dx; cy += sy; }
                if cx == x1 && cy == y1 { break; }

                let c_idx = (cy as usize) * w + (cx as usize);
                if *flat_map.add(c_idx) != 0 {
                    return false;
                }
                if inner_count == 0 && (cx - back_x).abs() <= 1 && (cy - back_y).abs() <= 1 {
                    return false;
                }
                let near_target = (cx - x1).abs() <= 1 && (cy - y1).abs() <= 1;
                if !near_target {
                    if (cx > 0 && *flat_map.add(c_idx - 1) != 0 && !(cx - 1 == x0 && cy == y0))
                        || ((cx as usize) < w - 1 && *flat_map.add(c_idx + 1) != 0 && !(cx + 1 == x0 && cy == y0))
                        || (cy > 0 && *flat_map.add(c_idx - w) != 0 && !(cx == x0 && cy - 1 == y0))
                        || ((cy as usize) < h - 1 && *flat_map.add(c_idx + w) != 0 && !(cx == x0 && cy + 1 == y0))
                    {
                        return false;
                    }
                }
                val_sum += self.evaluate_lazy_raw_snr(cx as usize, cy as usize);
                inner_count += 1;
            }
        }
        if inner_count == 0 {
            return false;
        }
        let req = if is_t { min_val * 0.52 } else { min_val };
        (val_sum / (inner_count as f32)) >= req
    }

    fn collect_bresenham_inner(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        mut count: usize,
    ) -> usize {
        let w = self.width;
        let max_cap = self.bridge_pixels_buf.capacity();
        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx - dy;
        let (mut cx, mut cy) = (x0, y0);

        unsafe {
            loop {
                let e2 = 2 * err;
                if e2 > -dy { err -= dy; cx += sx; }
                if e2 < dx { err += dx; cy += sy; }
                if cx == x1 && cy == y1 { break; }
                if count < max_cap {
                    *self.bridge_pixels_buf.as_mut_ptr().add(count) = (cy as usize) * w + (cx as usize);
                    count += 1;
                }
            }
        }
        count
    }

    fn prune_weak_short_components(
        &mut self,
        snr_field: *const f32,
        high_thresh: f32,
        low_thresh: f32,
        min_len: usize,
    ) {
        let w = self.width;
        let h = self.height;
        self.visited_buf.zero_bytes(self.picsize);
        let strong_motif = high_thresh * 1.18;

        unsafe {
            for word_idx in 0..self.bitset_words {
                let mut word = *self.edge_bitset_buf.as_ptr().add(word_idx);
                if word == 0 {
                    continue;
                }
                let base_idx = word_idx << 6;
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let start_idx = base_idx + bit;
                    if start_idx >= self.picsize
                        || *self.visited_buf.as_ptr().add(start_idx) != 0
                        || *self.flat_map_buf.as_ptr().add(start_idx) == 0
                    {
                        continue;
                    }

                    let sy = start_idx / w;
                    let sx = start_idx - sy * w;
                    let (mut stack_top, mut comp_size) = (0usize, 0usize);
                    let (mut min_bx, mut max_bx, mut min_by, mut max_by) = (sx, sx, sy, sy);
                    let (mut peak_snr, mut sum_snr) = (0.0f32, 0.0f32);

                    *self.visited_buf.as_mut_ptr().add(start_idx) = 1;
                    *self.stack_buf.as_mut_ptr().add(stack_top) = ((sy as u32) << 16) | (sx as u32);
                    stack_top += 1;
                    *self.comp_buf.as_mut_ptr().add(comp_size) = start_idx;
                    comp_size += 1;

                    while stack_top > 0 {
                        stack_top -= 1;
                        let packed = *self.stack_buf.as_ptr().add(stack_top);
                        let cx = (packed & 0xFFFF) as usize;
                        let cy = (packed >> 16) as usize;
                        let s_val = *snr_field.add(cy * w + cx);
                        sum_snr += s_val;
                        if s_val > peak_snr { peak_snr = s_val; }
                        if cx < min_bx { min_bx = cx; }
                        if cx > max_bx { max_bx = cx; }
                        if cy < min_by { min_by = cy; }
                        if cy > max_by { max_by = cy; }

                        let ny0 = cy.saturating_sub(1);
                        let ny1 = (cy + 1).min(h - 1);
                        let nx0 = cx.saturating_sub(1);
                        let nx1 = (cx + 1).min(w - 1);
                        for ny in ny0..=ny1 {
                            let n_row = ny * w;
                            for nx in nx0..=nx1 {
                                let n_idx = n_row + nx;
                                if *self.flat_map_buf.as_ptr().add(n_idx) != 0
                                    && *self.visited_buf.as_ptr().add(n_idx) == 0
                                {
                                    *self.visited_buf.as_mut_ptr().add(n_idx) = 1;
                                    *self.stack_buf.as_mut_ptr().add(stack_top) =
                                        ((ny as u32) << 16) | (nx as u32);
                                    stack_top += 1;
                                    *self.comp_buf.as_mut_ptr().add(comp_size) = n_idx;
                                    comp_size += 1;
                                }
                            }
                        }
                    }

                    if comp_size >= min_len {
                        continue;
                    }

                    let span_x = max_bx - min_bx + 1;
                    let span_y = max_by - min_by + 1;
                    let max_span = span_x.max(span_y);

                    let mut keep = false;
                    if comp_size >= 4 && max_span >= 3 {
                        let free_ends = self.count_component_endpoints(comp_size);
                        let is_closed = free_ends == 0 && span_x >= 3 && span_y >= 3;
                        let is_crisp = peak_snr >= strong_motif && max_span >= 4;
                        let mean_snr = sum_snr / (comp_size as f32);
                        let is_arc = max_span >= 4
                            && (max_span as f32) >= (comp_size as f32) * 0.72
                            && mean_snr >= low_thresh * 1.18;
                        keep = is_closed || is_crisp || is_arc;
                    }

                    if !keep {
                        for k in 0..comp_size {
                            let c_idx = *self.comp_buf.as_ptr().add(k);
                            self.clear_edge_pixel(c_idx);
                        }
                    }
                }
            }
        }
    }

    unsafe fn count_component_endpoints(&self, comp_size: usize) -> usize {
        let w = self.width;
        let h = self.height;
        let flat_map = self.flat_map_buf.as_ptr();
        let comp = self.comp_buf.as_ptr();
        let mut endpoints = 0usize;

        for k in 0..comp_size {
            let idx = *comp.add(k);
            let cy = idx / w;
            let cx = idx - cy * w;
            let mut neighbors = 0usize;
            for ny in cy.saturating_sub(1)..=(cy + 1).min(h - 1) {
                let row = ny * w;
                for nx in cx.saturating_sub(1)..=(cx + 1).min(w - 1) {
                    if (nx != cx || ny != cy) && *flat_map.add(row + nx) != 0 {
                        neighbors += 1;
                    }
                }
            }
            if neighbors <= 1 {
                endpoints += 1;
            }
        }
        endpoints
    }

    fn thin_diagonal_staircases(&mut self, snr_field: *const f32) {
        let w = self.width;
        let h = self.height;
        if w < 3 || h < 3 {
            return;
        }

        unsafe {
            for pass in 0..2 {
                let prefer_strong = pass == 0;
                for word_idx in 0..self.bitset_words {
                    let mut word = *self.edge_bitset_buf.as_ptr().add(word_idx);
                    if word == 0 {
                        continue;
                    }
                    let base_idx = word_idx << 6;
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        word &= word - 1;
                        let idx = base_idx + bit;
                        if idx < w || idx >= self.picsize - w || *self.flat_map_buf.as_ptr().add(idx) == 0 {
                            continue;
                        }
                        let x = idx % w;
                        if x == 0 || x == w - 1 {
                            continue;
                        }

                        let fm = self.flat_map_buf.as_ptr();
                        let n = *fm.add(idx - w) != 0;
                        let s = *fm.add(idx + w) != 0;
                        let west = *fm.add(idx - 1) != 0;
                        let east = *fm.add(idx + 1) != 0;

                        let (ortho_a, ortho_b, twin) = if n && east && !s && !west && *fm.add(idx + w - 1) == 0 {
                            (idx - w, idx + 1, if *fm.add(idx - w + 1) != 0 { Some(idx - w + 1) } else { None })
                        } else if east && s && !west && !n && *fm.add(idx - w - 1) == 0 {
                            (idx + 1, idx + w, if *fm.add(idx + w + 1) != 0 { Some(idx + w + 1) } else { None })
                        } else if s && west && !n && !east && *fm.add(idx - w + 1) == 0 {
                            (idx + w, idx - 1, if *fm.add(idx + w - 1) != 0 { Some(idx + w - 1) } else { None })
                        } else if west && n && !east && !s && *fm.add(idx + w + 1) == 0 {
                            (idx - 1, idx - w, if *fm.add(idx - w - 1) != 0 { Some(idx - w - 1) } else { None })
                        } else {
                            continue;
                        };

                        let dot = abs_f32(
                            *self.dir_x_buf.as_ptr().add(ortho_a) * *self.dir_x_buf.as_ptr().add(ortho_b)
                                + *self.dir_y_buf.as_ptr().add(ortho_a) * *self.dir_y_buf.as_ptr().add(ortho_b),
                        );
                        if dot < 0.52 {
                            continue;
                        }
                        if prefer_strong {
                            if let Some(t_idx) = twin {
                                if *snr_field.add(idx) > *snr_field.add(t_idx) {
                                    continue;
                                }
                            }
                        }
                        self.clear_edge_pixel(idx);
                    }
                }
            }
        }
    }

    fn non_max_suppression_devernay(
        dir_x: *const f32,
        dir_y: *const f32,
        raw_mag: *const f32,
        nms_mag: *mut f32,
        sub_pix: *mut f32,
        early_gate: f32,
        w: usize,
        h: usize,
    ) {
        let size = w * h;
        unsafe {
            ptr::write_bytes(nms_mag, 0, size);
            ptr::write_bytes(sub_pix, 0, size);

            for y in 0..h {
                let y_off = y * w;
                let north_off = (if y > 0 { y - 1 } else if h > 1 { 1 } else { 0 }) * w;
                let south_off = (if y < h - 1 { y + 1 } else if h > 1 { h - 2 } else { 0 }) * w;

                for x in 0..w {
                    let idx = y_off + x;
                    let m00 = *raw_mag.add(idx);
                    if m00 <= early_gate {
                        continue;
                    }
                    let gx = *dir_x.add(idx);
                    let gy = *dir_y.add(idx);
                    let ax = abs_f32(gx);
                    let ay = abs_f32(gy);

                    let west_x = if x > 0 { x - 1 } else if w > 1 { 1 } else { 0 };
                    let east_x = if x < w - 1 { x + 1 } else if w > 1 { w - 2 } else { 0 };
                    let step_x = if gx >= 0.0 { east_x } else { west_x };
                    let back_x = if gx >= 0.0 { west_x } else { east_x };
                    let step_y_off = if gy >= 0.0 { south_off } else { north_off };
                    let back_y_off = if gy >= 0.0 { north_off } else { south_off };

                    let m_diag_fwd = *raw_mag.add(step_y_off + step_x);
                    let m_diag_bwd = *raw_mag.add(back_y_off + back_x);

                    let (w_major, w_minor, m_card_fwd, m_card_bwd) = if ax >= ay {
                        (ax, ay, *raw_mag.add(y_off + step_x), *raw_mag.add(y_off + back_x))
                    } else {
                        (ay, ax, *raw_mag.add(step_y_off + x), *raw_mag.add(back_y_off + x))
                    };
                    if w_major <= Self::EPSILON {
                        continue;
                    }

                    let lhs = w_major * m00;
                    let interp_fwd = w_minor * m_diag_fwd + (w_major - w_minor) * m_card_fwd;
                    let interp_bwd = w_minor * m_diag_bwd + (w_major - w_minor) * m_card_bwd;

                    if lhs >= interp_fwd && lhs > interp_bwd {
                        let inv_major = 1.0 / w_major;
                        let m_plus = interp_fwd * inv_major;
                        let m_minus = interp_bwd * inv_major;
                        let quad_denom = 2.0 * (m_minus - 2.0 * m00 + m_plus);

                        let mut eta = 0.0f32;
                        let mut peak = m00;
                        if abs_f32(quad_denom) > Self::EPSILON {
                            eta = clamp_f32((m_minus - m_plus) / quad_denom, -0.5, 0.5);
                            let refined = m00 - 0.25 * (m_minus - m_plus) * eta;
                            if refined > m00 {
                                peak = refined;
                            }
                        }
                        *nms_mag.add(idx) = peak;
                        *sub_pix.add(idx) = eta * inv_major;
                    }
                }
            }
        }
    }

    fn convolve_vertical_i32_to_f32(
        src: *const i32,
        dst: *mut f32,
        g_kernel: &[f32; 64],
        k_width: usize,
        w: usize,
        h: usize,
    ) {
        let g0 = g_kernel[0];
        unsafe {
            for y in 0..h {
                let row_off = y * w;
                let src_row = src.add(row_off);
                let dst_row = dst.add(row_off);
                for x in 0..w {
                    *dst_row.add(x) = (*src_row.add(x) as f32) * g0;
                }
                for k in 1..k_width {
                    let weight = g_kernel[k];
                    let top_row = src.add(mirror_index(y as isize - k as isize, h) * w);
                    let bot_row = src.add(mirror_index(y as isize + k as isize, h) * w);
                    for x in 0..w {
                        *dst_row.add(x) += weight * ((*top_row.add(x) + *bot_row.add(x)) as f32);
                    }
                }
            }
        }
    }

    fn convolve_vertical_symmetric_f32(
        src: *const f32,
        dst: *mut f32,
        g_kernel: &[f32; 64],
        k_width: usize,
        w: usize,
        h: usize,
    ) {
        let g0 = g_kernel[0];
        unsafe {
            for y in 0..h {
                let row_off = y * w;
                let src_row = src.add(row_off);
                let dst_row = dst.add(row_off);
                for x in 0..w {
                    *dst_row.add(x) = *src_row.add(x) * g0;
                }
                for k in 1..k_width {
                    let weight = g_kernel[k];
                    let top_row = src.add(mirror_index(y as isize - k as isize, h) * w);
                    let bot_row = src.add(mirror_index(y as isize + k as isize, h) * w);
                    for x in 0..w {
                        *dst_row.add(x) += weight * ((*top_row.add(x) + *bot_row.add(x)));
                    }
                }
            }
        }
    }


    fn convolve_horizontal_i32_to_f32(
        src: *const i32,
        dst: *mut f32,
        g_kernel: &[f32; 64],
        k_width: usize,
        w: usize,
        h: usize,
    ) {
        let g0 = g_kernel[0];
        let wide_enough = w > 2 * k_width;
        let right_start = w.saturating_sub(k_width);
        unsafe {
            for y in 0..h {
                let row_off = y * w;
                let src_row = src.add(row_off);
                let dst_row = dst.add(row_off);
                if wide_enough {
                    for x in 0..k_width {
                        let mut sum = (*src_row.add(x) as f32) * g0;
                        for k in 1..k_width {
                            sum += g_kernel[k]
                                * ((*src_row.add(mirror_index(x as isize - k as isize, w))
                                    + *src_row.add(x + k)) as f32);
                        }
                        *dst_row.add(x) = sum;
                    }
                    for x in k_width..right_start {
                        *dst_row.add(x) = (*src_row.add(x) as f32) * g0;
                    }
                    for k in 1..k_width {
                        let weight = g_kernel[k];
                        for x in k_width..right_start {
                            *dst_row.add(x) += weight * ((*src_row.add(x - k) + *src_row.add(x + k)) as f32);
                        }
                    }
                    for x in right_start..w {
                        let mut sum = (*src_row.add(x) as f32) * g0;
                        for k in 1..k_width {
                            sum += g_kernel[k]
                                * ((*src_row.add(x - k)
                                    + *src_row.add(mirror_index(x as isize + k as isize, w))) as f32);
                        }
                        *dst_row.add(x) = sum;
                    }
                } else {
                    for x in 0..w {
                        let mut sum = (*src_row.add(x) as f32) * g0;
                        for k in 1..k_width {
                            sum += g_kernel[k]
                                * ((*src_row.add(mirror_index(x as isize - k as isize, w))
                                    + *src_row.add(mirror_index(x as isize + k as isize, w))) as f32);
                        }
                        *dst_row.add(x) = sum;
                    }
                }
            }
        }
    }

    fn convolve_horizontal_symmetric_f32(
        src: *const f32,
        dst: *mut f32,
        g_kernel: &[f32; 64],
        k_width: usize,
        w: usize,
        h: usize,
    ) {
        let g0 = g_kernel[0];
        let wide_enough = w > 2 * k_width;
        let right_start = w.saturating_sub(k_width);
        unsafe {
            for y in 0..h {
                let row_off = y * w;
                let src_row = src.add(row_off);
                let dst_row = dst.add(row_off);
                if wide_enough {
                    for x in 0..k_width {
                        let mut sum = *src_row.add(x) * g0;
                        for k in 1..k_width {
                            sum += g_kernel[k]
                                * ((*src_row.add(mirror_index(x as isize - k as isize, w))
                                    + *src_row.add(x + k)));
                        }
                        *dst_row.add(x) = sum;
                    }
                    for x in k_width..right_start {
                        *dst_row.add(x) = *src_row.add(x) * g0;
                    }
                    for k in 1..k_width {
                        let weight = g_kernel[k];
                        for x in k_width..right_start {
                            *dst_row.add(x) += weight * ((*src_row.add(x - k) + *src_row.add(x + k)));
                        }
                    }
                    for x in right_start..w {
                        let mut sum = *src_row.add(x) * g0;
                        for k in 1..k_width {
                            sum += g_kernel[k]
                                * ((*src_row.add(x - k)
                                    + *src_row.add(mirror_index(x as isize + k as isize, w))));
                        }
                        *dst_row.add(x) = sum;
                    }
                } else {
                    for x in 0..w {
                        let mut sum = *src_row.add(x) * g0;
                        for k in 1..k_width {
                            sum += g_kernel[k]
                                * ((*src_row.add(mirror_index(x as isize - k as isize, w))
                                    + *src_row.add(mirror_index(x as isize + k as isize, w))));
                        }
                        *dst_row.add(x) = sum;
                    }
                }
            }
        }
    }


    fn accumulate_tensor_derivatives_tiled(&mut self, k_width: usize) {
        let w = self.width;
        let h = self.height;
        let wide_enough = w > 2 * k_width;
        let right_start = w.saturating_sub(k_width);

        let smooth_y = self.work_buf_a.as_ptr();
        let smooth_x = self.work_buf_b.as_ptr();
        let gxx = self.raw_mag_buf.as_mut_ptr();
        let gyy = self.nms_mag_buf.as_mut_ptr();
        let gxy = self.phase_buf.as_mut_ptr();
        let row_dx = self.dir_x_buf.as_mut_ptr();
        let row_dy = self.dir_y_buf.as_mut_ptr();
        let d_kernel = &self.d1_kernel_buf;

        unsafe {
            let mut tile_y = 0;
            while tile_y < h {
                let tile_end = (tile_y + Self::TILE_ROWS).min(h);
                for y in tile_y..tile_end {
                    let row_off = y * w;
                    let sy_row = smooth_y.add(row_off);

                    if wide_enough {
                        for x in 0..k_width {
                            let mut dx = 0.0f32;
                            for k in 1..k_width {
                                dx += d_kernel[k]
                                    * (*sy_row.add(mirror_index(x as isize - k as isize, w)) - *sy_row.add(x + k));
                            }
                            *row_dx.add(x) = dx;
                        }
                        ptr::write_bytes(row_dx.add(k_width), 0, right_start - k_width);
                        for k in 1..k_width {
                            let dk = d_kernel[k];
                            for x in k_width..right_start {
                                *row_dx.add(x) += dk * (*sy_row.add(x - k) - *sy_row.add(x + k));
                            }
                        }
                        for x in right_start..w {
                            let mut dx = 0.0f32;
                            for k in 1..k_width {
                                dx += d_kernel[k]
                                    * (*sy_row.add(x - k) - *sy_row.add(mirror_index(x as isize + k as isize, w)));
                            }
                            *row_dx.add(x) = dx;
                        }
                    } else {
                        for x in 0..w {
                            let mut dx = 0.0f32;
                            for k in 1..k_width {
                                dx += d_kernel[k]
                                    * (*sy_row.add(mirror_index(x as isize - k as isize, w))
                                        - *sy_row.add(mirror_index(x as isize + k as isize, w)));
                            }
                            *row_dx.add(x) = dx;
                        }
                    }

                    ptr::write_bytes(row_dy, 0, w);
                    for k in 1..k_width {
                        let dk = d_kernel[k];
                        let top_row = smooth_x.add(mirror_index(y as isize - k as isize, h) * w);
                        let bot_row = smooth_x.add(mirror_index(y as isize + k as isize, h) * w);
                        for x in 0..w {
                            *row_dy.add(x) += dk * (*top_row.add(x) - *bot_row.add(x));
                        }
                    }

                    let gxx_row = gxx.add(row_off);
                    let gyy_row = gyy.add(row_off);
                    let gxy_row = gxy.add(row_off);
                    for x in 0..w {
                        let dx = *row_dx.add(x);
                        let dy = *row_dy.add(x);
                        *gxx_row.add(x) += dx * dx;
                        *gyy_row.add(x) += dy * dy;
                        *gxy_row.add(x) += dx * dy;
                    }
                }
                tile_y += Self::TILE_ROWS;
            }
        }
    }

    fn convolve_horizontal_diff_f32(
        src: *const f32,
        dst: *mut f32,
        d1_kernel: &[f32; 64],
        k_width: usize,
        w: usize,
        h: usize,
    ) {
        let wide_enough = w > 2 * k_width;
        let right_start = w.saturating_sub(k_width);
        unsafe {
            for y in 0..h {
                let y_off = y * w;
                let src_row = src.add(y_off);
                let dst_row = dst.add(y_off);
                if wide_enough {
                    for x in 0..k_width {
                        let mut sum = 0.0f32;
                        for k in 1..k_width {
                            sum += d1_kernel[k]
                                * (*src_row.add(mirror_index(x as isize - k as isize, w)) - *src_row.add(x + k));
                        }
                        *dst_row.add(x) = sum;
                    }
                    ptr::write_bytes(dst_row.add(k_width), 0, right_start - k_width);
                    for k in 1..k_width {
                        let dk = d1_kernel[k];
                        for x in k_width..right_start {
                            *dst_row.add(x) += dk * (*src_row.add(x - k) - *src_row.add(x + k));
                        }
                    }
                    for x in right_start..w {
                        let mut sum = 0.0f32;
                        for k in 1..k_width {
                            sum += d1_kernel[k]
                                * (*src_row.add(x - k) - *src_row.add(mirror_index(x as isize + k as isize, w)));
                        }
                        *dst_row.add(x) = sum;
                    }
                } else {
                    for x in 0..w {
                        let mut sum = 0.0f32;
                        for k in 1..k_width {
                            sum += d1_kernel[k]
                                * (*src_row.add(mirror_index(x as isize - k as isize, w))
                                    - *src_row.add(mirror_index(x as isize + k as isize, w)));
                        }
                        *dst_row.add(x) = sum;
                    }
                }
            }
        }
    }

    fn convolve_vertical_diff_f32(
        src: *const f32,
        dst: *mut f32,
        d1_kernel: &[f32; 64],
        k_width: usize,
        w: usize,
        h: usize,
    ) {
        unsafe {
            for y in 0..h {
                let dst_row = dst.add(y * w);
                ptr::write_bytes(dst_row, 0, w);
                for k in 1..k_width {
                    let dk = d1_kernel[k];
                    let top_row = src.add(mirror_index(y as isize - k as isize, h) * w);
                    let bot_row = src.add(mirror_index(y as isize + k as isize, h) * w);
                    for x in 0..w {
                        *dst_row.add(x) += dk * (*top_row.add(x) - *bot_row.add(x));
                    }
                }
            }
        }
    }
}