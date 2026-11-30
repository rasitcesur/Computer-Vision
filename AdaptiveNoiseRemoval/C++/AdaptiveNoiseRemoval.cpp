#include "AdaptiveNoiseRemoval.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace anr {

namespace {

constexpr std::size_t kAlignment = 64;
constexpr float kEps = 1e-12f;

inline float clampf(float v, float lo, float hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline int clampi(int v, int lo, int hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float* alignedAllocFloat(std::size_t count) {
    if (count == 0) return nullptr;
    const std::size_t bytes = ((count * sizeof(float) + kAlignment - 1) / kAlignment) * kAlignment;
#if defined(_MSC_VER)
    return static_cast<float*>(_aligned_malloc(bytes, kAlignment));
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kAlignment, bytes) != 0) return nullptr;
    return static_cast<float*>(ptr);
#endif
}

inline void alignedFreeFloat(float* ptr) noexcept {
    if (!ptr) return;
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline float computeMedian(std::vector<float>& vals) {
    if (vals.empty()) return 0.0f;
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    return vals[mid];
}

inline float median9(std::array<float, 9>& a) noexcept {
    std::nth_element(a.begin(), a.begin() + 4, a.end());
    return a[4];
}

inline float median25(std::array<float, 25>& a) noexcept {
    std::nth_element(a.begin(), a.begin() + 12, a.end());
    return a[12];
}

#if defined(__AVX2__)

inline __m256 fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

inline __m256 fnmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fnmadd_ps(a, b, c);
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}

// Fast AVX2 approximation of exp(x) for negative arguments (x <= 0) (~3e-6 relative error)
inline __m256 fastExpNegAvx2(__m256 x) noexcept {
    const __m256 min_x = _mm256_set1_ps(-87.0f);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2   = _mm256_set1_ps(0.6931471805599453f);
    const __m256 c1    = _mm256_set1_ps(1.0f);
    const __m256 c2    = _mm256_set1_ps(0.5f);
    const __m256 c3    = _mm256_set1_ps(0.16666667f);
    const __m256 c4    = _mm256_set1_ps(0.04166667f);

    x = _mm256_max_ps(x, min_x);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = fnmadd_ps(n, ln2, x);

    __m256 p = fmadd_ps(r, c4, c3);
    p = fmadd_ps(r, p, c2);
    p = fmadd_ps(r, p, c1);
    p = fmadd_ps(r, p, c1);

    __m256i ni = _mm256_cvtps_epi32(n);
    ni = _mm256_add_epi32(ni, _mm256_set1_epi32(127));
    ni = _mm256_slli_epi32(ni, 23);
    __m256 pow2n = _mm256_castsi256_ps(ni);

    return _mm256_mul_ps(pow2n, p);
}

#endif // defined(__AVX2__)

inline float directionalWienerPixelScalar(const float* src, int w, int h,
                                          int x, int y,
                                          float coh, float tx, float ty,
                                          float sig_n2_base,
                                          float strength_scale) noexcept {
    constexpr int r = 2;
    const float sig_par  = 1.6f * strength_scale;
    const float sig_perp = std::max(0.35f, (1.6f * (1.0f - 0.78f * coh)) * strength_scale);
    const float inv_2par2  = 0.5f / (sig_par * sig_par);
    const float inv_2perp2 = 0.5f / (sig_perp * sig_perp);

    float w_sum = 0.0f, mean_acc = 0.0f, sq_acc = 0.0f;
    for (int dy = -r; dy <= r; ++dy) {
        const int yy = clampi(y + dy, 0, h - 1);
        const float* row = src + static_cast<std::size_t>(yy) * w;
        for (int dx = -r; dx <= r; ++dx) {
            const float u_par  =  static_cast<float>(dx) * tx + static_cast<float>(dy) * ty;
            const float u_perp = -static_cast<float>(dx) * ty + static_cast<float>(dy) * tx;
            const float wt = std::exp(-(u_par * u_par * inv_2par2 + u_perp * u_perp * inv_2perp2));
            const float v  = row[clampi(x + dx, 0, w - 1)];
            w_sum    += wt;
            mean_acc += wt * v;
            sq_acc   += wt * v * v;
        }
    }

    const float mu = mean_acc / (w_sum + kEps);
    const float local_v = std::max(0.0f, (sq_acc / (w_sum + kEps)) - mu * mu);
    const float sig_n2  = sig_n2_base * strength_scale;
    const float gain    = std::max(local_v - sig_n2, 0.0f) / (local_v + kEps);
    return mu + gain * (src[static_cast<std::size_t>(y) * w + x] - mu);
}

} // namespace

// ============================================================================
// 1. AlignedBuffer, PlanarImage, and ImageAnalysisCore Implementations
// ============================================================================

AlignedBuffer::AlignedBuffer(std::size_t count) {
    resize(count);
}

AlignedBuffer::~AlignedBuffer() {
    alignedFreeFloat(data);
    data = nullptr;
    size = 0;
    capacity = 0;
}

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : data(other.data), size(other.size), capacity(other.capacity) {
    other.data = nullptr;
    other.size = 0;
    other.capacity = 0;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        alignedFreeFloat(data);
        data = other.data;
        size = other.size;
        capacity = other.capacity;
        other.data = nullptr;
        other.size = 0;
        other.capacity = 0;
    }
    return *this;
}

void AlignedBuffer::resize(std::size_t count) {
    if (count > capacity) {
        alignedFreeFloat(data);
        data = alignedAllocFloat(count);
        capacity = data ? count : 0;
    }
    size = data ? count : 0;
}

void AlignedBuffer::zero() {
    if (data && size > 0) {
        std::memset(data, 0, size * sizeof(float));
    }
}

void PlanarImage::allocate(int w, int h, int c) {
    width = w;
    height = h;
    channels = c;
    planes.resize(static_cast<std::size_t>(c));
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    for (int i = 0; i < c; ++i) {
        planes[static_cast<std::size_t>(i)].resize(n);
    }
}

void ImageAnalysisCore::allocate(int w, int h) {
    width = w;
    height = h;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    local_mean.resize(n);
    local_var.resize(n);
    local_sigma_n2.resize(n);

    tensor.grad_x.resize(n);
    tensor.grad_y.resize(n);
    tensor.orientation.resize(n);
    tensor.tangent_x.resize(n);
    tensor.tangent_y.resize(n);
    tensor.coherence.resize(n);

    confidence.noise.resize(n);
    confidence.edge.resize(n);
    confidence.texture.resize(n);
    confidence.ridge.resize(n);
    confidence.impulse_mask.resize(n);
}

// ============================================================================
// 2. PIMPL Workspace (Zero-Allocation Reusable Memory Pool)
// ============================================================================

struct AdaptiveNoiseRemoval::Workspace {
    int width = 0;
    int height = 0;

    AlignedBuffer proxy_y;
    AlignedBuffer orig_copy;
    AlignedBuffer impulse_out;
    AlignedBuffer wiener_out;
    AlignedBuffer denoised_tmp;
    AlignedBuffer lambda_map;
    AlignedBuffer beta_map;

    // O(1) box-filter and residual verification buffers
    AlignedBuffer scratch;
    AlignedBuffer acc_row;
    AlignedBuffer R;
    AlignedBuffer sum_R;
    AlignedBuffer R_tilde;
    AlignedBuffer dot_RD;
    AlignedBuffer nrm_R2;
    AlignedBuffer nrm_D2;
    AlignedBuffer sum_dot;
    AlignedBuffer sum_nR2;
    AlignedBuffer sum_nD2;
    AlignedBuffer R2;
    AlignedBuffer sum_R2;
    AlignedBuffer prod_shift;
    AlignedBuffer sum_cov;
    AlignedBuffer max_abs_cov;

    // Structure tensor intermediate buffers
    AlignedBuffer jxx, jxy, jyy;
    AlignedBuffer s_jxx, s_jxy, s_jyy;

    std::vector<float> convert_buf;
    ImageAnalysisCore internal_core;

    void ensure(int w, int h) {
        if (width == w && height == h) return;
        width = w;
        height = h;
        const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);

        proxy_y.resize(n);
        orig_copy.resize(n);
        impulse_out.resize(n);
        wiener_out.resize(n);
        denoised_tmp.resize(n);
        lambda_map.resize(n);
        beta_map.resize(n);

        scratch.resize(n);
        acc_row.resize(static_cast<std::size_t>(w));
        R.resize(n);
        sum_R.resize(n);
        R_tilde.resize(n);
        dot_RD.resize(n);
        nrm_R2.resize(n);
        nrm_D2.resize(n);
        sum_dot.resize(n);
        sum_nR2.resize(n);
        sum_nD2.resize(n);
        R2.resize(n);
        sum_R2.resize(n);
        prod_shift.resize(n);
        sum_cov.resize(n);
        max_abs_cov.resize(n);

        jxx.resize(n);
        jxy.resize(n);
        jyy.resize(n);
        s_jxx.resize(n);
        s_jxy.resize(n);
        s_jyy.resize(n);
    }
};

// ============================================================================
// 3. Lifecycle and Configuration
// ============================================================================

AdaptiveNoiseRemoval::AdaptiveNoiseRemoval(const Config& config)
    : config_(config), ws_(std::make_unique<Workspace>()) {}

AdaptiveNoiseRemoval::~AdaptiveNoiseRemoval() = default;
AdaptiveNoiseRemoval::AdaptiveNoiseRemoval(AdaptiveNoiseRemoval&&) noexcept = default;
AdaptiveNoiseRemoval& AdaptiveNoiseRemoval::operator=(AdaptiveNoiseRemoval&&) noexcept = default;

void AdaptiveNoiseRemoval::setConfig(const Config& config) {
    config_ = config;
}

const Config& AdaptiveNoiseRemoval::config() const noexcept {
    return config_;
}

// ============================================================================
// 4. Main Processing API
// ============================================================================

Result AdaptiveNoiseRemoval::process(const ImageView<std::uint8_t>& input) {
    const int stride = (input.stride_elems > 0) ? input.stride_elems : (input.width * input.channels);
    const std::size_t total = static_cast<std::size_t>(input.width) * input.height * input.channels;
    ws_->convert_buf.resize(total);

    constexpr float inv255 = 1.0f / 255.0f;
    for (int y = 0; y < input.height; ++y) {
        const std::uint8_t* src_row = input.data + static_cast<std::size_t>(y) * stride;
        float* dst_row = ws_->convert_buf.data() + static_cast<std::size_t>(y) * input.width * input.channels;
        const int row_elems = input.width * input.channels;
        for (int i = 0; i < row_elems; ++i) {
            dst_row[i] = static_cast<float>(src_row[i]) * inv255;
        }
    }

    ImageView<float> fview{ws_->convert_buf.data(), input.width, input.height, input.channels, 0};
    return process(fview);
}

Result AdaptiveNoiseRemoval::process(const ImageView<std::uint16_t>& input, std::uint16_t max_value) {
    const int stride = (input.stride_elems > 0) ? input.stride_elems : (input.width * input.channels);
    const std::size_t total = static_cast<std::size_t>(input.width) * input.height * input.channels;
    ws_->convert_buf.resize(total);

    const float inv_max = (max_value > 0) ? (1.0f / static_cast<float>(max_value)) : (1.0f / 65535.0f);
    for (int y = 0; y < input.height; ++y) {
        const std::uint16_t* src_row = input.data + static_cast<std::size_t>(y) * stride;
        float* dst_row = ws_->convert_buf.data() + static_cast<std::size_t>(y) * input.width * input.channels;
        const int row_elems = input.width * input.channels;
        for (int i = 0; i < row_elems; ++i) {
            dst_row[i] = clampf(static_cast<float>(src_row[i]) * inv_max, 0.0f, 1.0f);
        }
    }

    ImageView<float> fview{ws_->convert_buf.data(), input.width, input.height, input.channels, 0};
    return process(fview);
}

Result AdaptiveNoiseRemoval::process(const ImageView<float>& input) {
    ws_->internal_core.is_populated = false;
    return processWithCore(input, ws_->internal_core);
}

void AdaptiveNoiseRemoval::analyzeOnly(const ImageView<float>& input, ImageAnalysisCore& core) {
    const int w = input.width;
    const int h = input.height;
    if (w <= 0 || h <= 0 || !input.data) return;

    ws_->ensure(w, h);
    core.allocate(w, h);

    PlanarImage planar;
    normalizeToPlanar(input, planar);
    if (planar.channels == 3 && config_.process_in_ycbcr) {
        convertRgbToYcbcr(planar);
    }

    const AlignedBuffer& y_plane = planar.planes[0];
    if (config_.structure.use_proxy_preclean) {
        buildAnalysisProxy(y_plane, ws_->proxy_y, w, h);
    } else {
        std::memcpy(ws_->proxy_y.data, y_plane.data, y_plane.size * sizeof(float));
    }

    estimateNoiseStatistics(y_plane, core);
    if (config_.noise.enable_poisson_gaussian) {
        estimatePoissonGaussianParams(y_plane, core);
    }
    computeStructuralConfidence(ws_->proxy_y, core);
    core.is_populated = true;
}

Result AdaptiveNoiseRemoval::processWithCore(const ImageView<float>& input,
                                             ImageAnalysisCore& shared_core) {
    const auto t_start = std::chrono::steady_clock::now();
    Result res;
    const int w = input.width;
    const int h = input.height;
    if (w <= 0 || h <= 0 || !input.data) return res;

    ws_->ensure(w, h);
    res.denoised.allocate(w, h, input.channels);
    normalizeToPlanar(input, res.denoised);

    const bool use_ycbcr = (input.channels == 3 && config_.process_in_ycbcr);
    if (use_ycbcr) {
        convertRgbToYcbcr(res.denoised);
    }

    // 1. Analysis Core (populate if not already shared with AED or if empty)
    if (!shared_core.is_populated || shared_core.width != w || shared_core.height != h) {
        shared_core.allocate(w, h);
        const AlignedBuffer& y_plane = res.denoised.planes[0];
        if (config_.structure.use_proxy_preclean) {
            buildAnalysisProxy(y_plane, ws_->proxy_y, w, h);
        } else {
            std::memcpy(ws_->proxy_y.data, y_plane.data, y_plane.size * sizeof(float));
        }
        estimateNoiseStatistics(y_plane, shared_core);
        if (config_.noise.enable_poisson_gaussian) {
            estimatePoissonGaussianParams(y_plane, shared_core);
        }
        computeStructuralConfidence(ws_->proxy_y, shared_core);
        shared_core.is_populated = true;
    }

    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    float final_rollback_ratio = 0.0f;
    int executed_iters = 0;

    // 2. Per-Channel Filtering
    for (int ch = 0; ch < res.denoised.channels; ++ch) {
        AlignedBuffer& plane = res.denoised.planes[static_cast<std::size_t>(ch)];
        const float strength_scale = (use_ycbcr && ch > 0) ? config_.chroma_smoothing_boost : 1.0f;

        std::memcpy(ws_->orig_copy.data, plane.data, n * sizeof(float));

        // A. Selective Adaptive Median (Impulse Suppression)
        detectAndFilterImpulse(ws_->orig_copy, ws_->impulse_out, shared_core);

        // B. Directional Adaptive Wiener Smoothing (AVX2)
        applyDirectionalWiener(ws_->impulse_out, shared_core, ws_->wiener_out, strength_scale);

        // C. Structure-Gated Fusion + Adaptive Residual Rollback Loop
        const int max_it = config_.rollback.enabled ? std::max(1, config_.rollback.max_iterations) : 1;
        for (int it = 0; it < max_it; ++it) {
            if (it == 0) {
                applyStructureGatedFusion(ws_->impulse_out, ws_->wiener_out, shared_core,
                                          ws_->lambda_map, ws_->denoised_tmp, strength_scale);
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    ws_->denoised_tmp.data[i] = ws_->impulse_out.data[i] +
                        ws_->lambda_map.data[i] * (ws_->wiener_out.data[i] - ws_->impulse_out.data[i]);
                }
            }

            if (config_.rollback.enabled && ch == 0) {
                final_rollback_ratio = verifyAndRollback(ws_->orig_copy, ws_->denoised_tmp, shared_core,
                                                         ws_->lambda_map, ws_->beta_map, plane);
                executed_iters = it + 1;
                if (final_rollback_ratio <= config_.rollback.stop_leakage_ratio) {
                    break;
                }
            } else {
                std::memcpy(plane.data, ws_->denoised_tmp.data, n * sizeof(float));
                if (ch == 0) executed_iters = 1;
                break;
            }
        }
    }

    // 3. Optional Enhancements (on the luminance / Y channel only)
    if (config_.enhancement.enable_noise_aware_clahe) {
        applyNoiseAwareClahe(res.denoised.planes[0], shared_core);
    }
    if (config_.enhancement.enable_adaptive_sharpening) {
        applyAdaptiveSharpening(res.denoised.planes[0], shared_core);
    }

    if (use_ycbcr) {
        convertYcbcrToRgb(res.denoised);
    }

    // 4. Diagnostics and Optional Map Export
    std::size_t impulse_cnt = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (shared_core.confidence.impulse_mask.data[i] > 0.5f) ++impulse_cnt;
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.diagnostics.estimated_global_sigma = shared_core.global_sigma_n;
    res.diagnostics.poisson_a = shared_core.poisson_a;
    res.diagnostics.gaussian_b = shared_core.gaussian_b;
    res.diagnostics.baseline_autocorr_rho0 = shared_core.baseline_autocorr_rho0;
    res.diagnostics.impulse_pixel_ratio = static_cast<float>(impulse_cnt) / static_cast<float>(n);
    res.diagnostics.rollback_pixel_ratio = final_rollback_ratio;
    res.diagnostics.iterations_executed = executed_iters;
    res.diagnostics.elapsed_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (config_.export_diagnostic_maps) {
        res.noise_map.resize(n);
        std::memcpy(res.noise_map.data, shared_core.local_sigma_n2.data, n * sizeof(float));
        res.rollback_beta_map.resize(n);
        std::memcpy(res.rollback_beta_map.data, ws_->beta_map.data, n * sizeof(float));

        res.confidence_maps.noise.resize(n);
        res.confidence_maps.edge.resize(n);
        res.confidence_maps.texture.resize(n);
        res.confidence_maps.ridge.resize(n);
        res.confidence_maps.impulse_mask.resize(n);
        std::memcpy(res.confidence_maps.noise.data, shared_core.confidence.noise.data, n * sizeof(float));
        std::memcpy(res.confidence_maps.edge.data, shared_core.confidence.edge.data, n * sizeof(float));
        std::memcpy(res.confidence_maps.texture.data, shared_core.confidence.texture.data, n * sizeof(float));
        std::memcpy(res.confidence_maps.ridge.data, shared_core.confidence.ridge.data, n * sizeof(float));
        std::memcpy(res.confidence_maps.impulse_mask.data, shared_core.confidence.impulse_mask.data, n * sizeof(float));
    }

    return res;
}

// ============================================================================
// 5. Input Preparation and Color Space Conversions
// ============================================================================

void AdaptiveNoiseRemoval::normalizeToPlanar(const ImageView<float>& input, PlanarImage& out) {
    const int w = input.width;
    const int h = input.height;
    const int c = input.channels;
    const int stride = (input.stride_elems > 0) ? input.stride_elems : (w * c);

    out.allocate(w, h, c);
    for (int y = 0; y < h; ++y) {
        const float* row = input.data + static_cast<std::size_t>(y) * stride;
        const std::size_t row_off = static_cast<std::size_t>(y) * w;
        if (c == 1) {
            float* p0 = out.planes[0].data + row_off;
            for (int x = 0; x < w; ++x) {
                p0[x] = clampf(row[x], 0.0f, 1.0f);
            }
        } else if (c == 3) {
            float* p0 = out.planes[0].data + row_off;
            float* p1 = out.planes[1].data + row_off;
            float* p2 = out.planes[2].data + row_off;
            for (int x = 0; x < w; ++x) {
                p0[x] = clampf(row[3 * x + 0], 0.0f, 1.0f);
                p1[x] = clampf(row[3 * x + 1], 0.0f, 1.0f);
                p2[x] = clampf(row[3 * x + 2], 0.0f, 1.0f);
            }
        }
    }
}

void AdaptiveNoiseRemoval::convertRgbToYcbcr(PlanarImage& img) {
    if (img.channels != 3) return;
    const std::size_t n = static_cast<std::size_t>(img.width) * img.height;
    float* r = img.planes[0].data;
    float* g = img.planes[1].data;
    float* b = img.planes[2].data;

    for (std::size_t i = 0; i < n; ++i) {
        const float rv = r[i], gv = g[i], bv = b[i];
        const float y  =  0.299f * rv + 0.587f * gv + 0.114f * bv;
        const float cb = -0.168736f * rv - 0.331264f * gv + 0.5f * bv + 0.5f;
        const float cr =  0.5f * rv - 0.418688f * gv - 0.081312f * bv + 0.5f;
        r[i] = y;
        g[i] = cb;
        b[i] = cr;
    }
}

void AdaptiveNoiseRemoval::convertYcbcrToRgb(PlanarImage& img) {
    if (img.channels != 3) return;
    const std::size_t n = static_cast<std::size_t>(img.width) * img.height;
    float* y_p  = img.planes[0].data;
    float* cb_p = img.planes[1].data;
    float* cr_p = img.planes[2].data;

    for (std::size_t i = 0; i < n; ++i) {
        const float y  = y_p[i];
        const float cb = cb_p[i] - 0.5f;
        const float cr = cr_p[i] - 0.5f;
        y_p[i]  = clampf(y + 1.402f * cr, 0.0f, 1.0f);
        cb_p[i] = clampf(y - 0.344136f * cb - 0.714136f * cr, 0.0f, 1.0f);
        cr_p[i] = clampf(y + 1.772f * cb, 0.0f, 1.0f);
    }
}

// ============================================================================
// 6. Proxy Pre-Cleaning for the Analysis Branch (Fast 3x3 Median)
// ============================================================================

void AdaptiveNoiseRemoval::buildAnalysisProxy(const AlignedBuffer& src_y,
                                              AlignedBuffer& proxy_y,
                                              int w, int h) {
    std::array<float, 9> win{};
    for (int y = 0; y < h; ++y) {
        const int y0 = clampi(y - 1, 0, h - 1);
        const int y2 = clampi(y + 1, 0, h - 1);
        const float* r0 = src_y.data + static_cast<std::size_t>(y0) * w;
        const float* r1 = src_y.data + static_cast<std::size_t>(y) * w;
        const float* r2 = src_y.data + static_cast<std::size_t>(y2) * w;
        float* dst = proxy_y.data + static_cast<std::size_t>(y) * w;

        for (int x = 0; x < w; ++x) {
            const int x0 = clampi(x - 1, 0, w - 1);
            const int x2 = clampi(x + 1, 0, w - 1);
            win = {r0[x0], r0[x], r0[x2],
                   r1[x0], r1[x], r1[x2],
                   r2[x0], r2[x], r2[x2]};
            dst[x] = median9(win);
        }
    }
}

// ============================================================================
// 7. Adaptive Noise Estimation (Multiscale Laplacian-MAD + Poisson-Gaussian)
// ============================================================================

void AdaptiveNoiseRemoval::estimateNoiseStatistics(const AlignedBuffer& src_y,
                                                   ImageAnalysisCore& core) {
    const int w = core.width;
    const int h = core.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;

    const int r = config_.noise.local_window_radius;
    const float inv_N = 1.0f / static_cast<float>((2 * r + 1) * (2 * r + 1));

    boxSum2D(src_y, ws_->scratch, core.local_mean, w, h, r);
    for (std::size_t i = 0; i < n; ++i) {
        core.local_mean.data[i] *= inv_N;
        ws_->R2.data[i] = src_y.data[i] * src_y.data[i];
    }
    boxSum2D(ws_->R2, ws_->scratch, core.local_var, w, h, r);
    for (std::size_t i = 0; i < n; ++i) {
        const float m = core.local_mean.data[i];
        core.local_var.data[i] = std::max(0.0f, core.local_var.data[i] * inv_N - m * m);
    }

    std::vector<float> abs_lap;
    abs_lap.reserve(n / 4);
    for (int y = 1; y < h - 1; y += 2) {
        const float* ru = src_y.data + static_cast<std::size_t>(y - 1) * w;
        const float* rc = src_y.data + static_cast<std::size_t>(y) * w;
        const float* rd = src_y.data + static_cast<std::size_t>(y + 1) * w;
        for (int x = 1; x < w - 1; x += 2) {
            const float lap = ru[x] + rd[x] + rc[x - 1] + rc[x + 1] - 4.0f * rc[x];
            abs_lap.push_back(std::fabs(lap));
        }
    }

    constexpr float kNormLap = 0.67449f * 4.472135955f; // 0.67449 * sqrt(20)
    float sigma_s1 = computeMedian(abs_lap) / kNormLap;

    float corr_factor = 1.0f;
    if (config_.noise.enable_multiscale_correlation && w >= 16 && h >= 16) {
        std::vector<float> abs_lap_s2;
        abs_lap_s2.reserve(n / 16);
        for (int y = 2; y < h - 2; y += 4) {
            const float* ru = src_y.data + static_cast<std::size_t>(y - 2) * w;
            const float* rc = src_y.data + static_cast<std::size_t>(y) * w;
            const float* rd = src_y.data + static_cast<std::size_t>(y + 2) * w;
            for (int x = 2; x < w - 2; x += 4) {
                const float lap = ru[x] + rd[x] + rc[x - 2] + rc[x + 2] - 4.0f * rc[x];
                abs_lap_s2.push_back(std::fabs(lap));
            }
        }
        const float sigma_s2 = computeMedian(abs_lap_s2) / kNormLap;
        if (sigma_s1 > 1e-6f && sigma_s2 > sigma_s1) {
            corr_factor = clampf(sigma_s2 / sigma_s1, 1.0f, 2.0f);
            core.baseline_autocorr_rho0 = clampf(1.0f - (sigma_s1 / sigma_s2), 0.0f, 0.4f);
        } else {
            core.baseline_autocorr_rho0 = 0.0f;
        }
    }

    core.global_sigma_n = sigma_s1 * corr_factor;
    core.poisson_a = 0.0f;
    core.gaussian_b = core.global_sigma_n * core.global_sigma_n;

    for (std::size_t i = 0; i < n; ++i) {
        core.local_sigma_n2.data[i] = core.gaussian_b;
    }
}

void AdaptiveNoiseRemoval::estimatePoissonGaussianParams(const AlignedBuffer& src_y,
                                                         ImageAnalysisCore& core) {
    const int w = core.width;
    const int h = core.height;
    const int block = 16;
    if (w < block * 2 || h < block * 2) return;

    struct BlockStat { float mean; float var; };
    std::vector<BlockStat> stats;
    stats.reserve(static_cast<std::size_t>((w / block) * (h / block)));

    for (int by = 0; by + block <= h; by += block) {
        for (int bx = 0; bx + block <= w; bx += block) {
            double sum = 0.0, sum2 = 0.0;
            for (int y = by; y < by + block; ++y) {
                const float* row = src_y.data + static_cast<std::size_t>(y) * w;
                for (int x = bx; x < bx + block; ++x) {
                    const double v = row[x];
                    sum += v;
                    sum2 += v * v;
                }
            }
            const double inv = 1.0 / (block * block);
            const float m = static_cast<float>(sum * inv);
            const float v = static_cast<float>(std::max(0.0, sum2 * inv - m * m));
            if (m > 0.03f && m < 0.97f) {
                stats.push_back({m, v});
            }
        }
    }

    if (stats.size() < 12) return;

    std::sort(stats.begin(), stats.end(),
              [](const BlockStat& a, const BlockStat& b) { return a.var < b.var; });
    const std::size_t keep = std::max<std::size_t>(8, stats.size() * 30 / 100);
    stats.resize(keep);

    std::vector<float> slopes;
    slopes.reserve(keep * (keep - 1) / 2);
    for (std::size_t i = 0; i < keep; ++i) {
        for (std::size_t j = i + 1; j < keep; ++j) {
            const float dm = stats[j].mean - stats[i].mean;
            if (std::fabs(dm) > 0.05f) {
                slopes.push_back((stats[j].var - stats[i].var) / dm);
            }
        }
    }

    if (slopes.empty()) return;
    const float a_est = std::max(0.0f, computeMedian(slopes));

    std::vector<float> intercepts;
    intercepts.reserve(keep);
    for (const auto& s : stats) {
        intercepts.push_back(s.var - a_est * s.mean);
    }
    const float b_est = std::max(1e-7f, computeMedian(intercepts));

    core.poisson_a = a_est;
    core.gaussian_b = b_est;

    const std::size_t n = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < n; ++i) {
        core.local_sigma_n2.data[i] = std::max(1e-7f, a_est * core.local_mean.data[i] + b_est);
    }
}

// ============================================================================
// 8. AED-Based Structural Analysis and Confidence Maps (N, E, T, R)
// ============================================================================

void AdaptiveNoiseRemoval::computeStructuralConfidence(const AlignedBuffer& proxy_y,
                                                       ImageAnalysisCore& core) {
    const int w = core.width;
    const int h = core.height;

    core.tensor.grad_x.zero();
    core.tensor.grad_y.zero();
    ws_->jxx.zero();
    ws_->jxy.zero();
    ws_->jyy.zero();

    for (int y = 1; y < h - 1; ++y) {
        const float* ru = proxy_y.data + static_cast<std::size_t>(y - 1) * w;
        const float* rc = proxy_y.data + static_cast<std::size_t>(y) * w;
        const float* rd = proxy_y.data + static_cast<std::size_t>(y + 1) * w;
        const std::size_t off = static_cast<std::size_t>(y) * w;

        for (int x = 1; x < w - 1; ++x) {
            const float gx = 0.125f * ((ru[x + 1] + 2.0f * rc[x + 1] + rd[x + 1]) -
                                       (ru[x - 1] + 2.0f * rc[x - 1] + rd[x - 1]));
            const float gy = 0.125f * ((rd[x - 1] + 2.0f * rd[x] + rd[x + 1]) -
                                       (ru[x - 1] + 2.0f * ru[x] + ru[x + 1]));
            core.tensor.grad_x.data[off + x] = gx;
            core.tensor.grad_y.data[off + x] = gy;
            ws_->jxx.data[off + x] = gx * gx;
            ws_->jxy.data[off + x] = gx * gy;
            ws_->jyy.data[off + x] = gy * gy;
        }
    }

    boxSum2D(ws_->jxx, ws_->scratch, ws_->s_jxx, w, h, 2);
    boxSum2D(ws_->jxy, ws_->scratch, ws_->s_jxy, w, h, 2);
    boxSum2D(ws_->jyy, ws_->scratch, ws_->s_jyy, w, h, 2);

    constexpr float inv25 = 1.0f / 25.0f;
    for (int y = 0; y < h; ++y) {
        const int yu = clampi(y - 1, 0, h - 1);
        const int yd = clampi(y + 1, 0, h - 1);
        const std::size_t off = static_cast<std::size_t>(y) * w;

        for (int x = 0; x < w; ++x) {
            const std::size_t i = off + x;
            const float jxx = ws_->s_jxx.data[i] * inv25;
            const float jxy = ws_->s_jxy.data[i] * inv25;
            const float jyy = ws_->s_jyy.data[i] * inv25;

            const float trace = jxx + jyy;
            const float diff  = jxx - jyy;
            const float disc  = std::sqrt(diff * diff + 4.0f * jxy * jxy);
            const float lam1  = 0.5f * (trace + disc);
            const float lam2  = std::max(0.0f, 0.5f * (trace - disc));

            const float coherence = (lam1 + lam2 > kEps) ? ((lam1 - lam2) / (lam1 + lam2 + kEps)) : 0.0f;
            const float theta = 0.5f * std::atan2(2.0f * jxy, diff);

            core.tensor.coherence.data[i]   = coherence;
            core.tensor.orientation.data[i] = theta;
            core.tensor.tangent_x.data[i]   = -std::sin(theta);
            core.tensor.tangent_y.data[i]   =  std::cos(theta);

            const float sigma_n = std::sqrt(core.local_sigma_n2.data[i] + kEps);

            const float gx = core.tensor.grad_x.data[i];
            const float gy = core.tensor.grad_y.data[i];
            const float gmag = std::sqrt(gx * gx + gy * gy);
            const float snr_edge = gmag / (2.5f * sigma_n + 1e-4f);
            const float E = clampf((snr_edge - 0.5f) * (0.4f + 0.6f * coherence), 0.0f, 1.0f);

            const int xl = clampi(x - 1, 0, w - 1);
            const int xr = clampi(x + 1, 0, w - 1);
            const float c_val = proxy_y.data[i];
            const float dxx = proxy_y.data[off + xl] + proxy_y.data[off + xr] - 2.0f * c_val;
            const float dyy = proxy_y.data[static_cast<std::size_t>(yu) * w + x] +
                              proxy_y.data[static_cast<std::size_t>(yd) * w + x] - 2.0f * c_val;
            const float ridge_resp = std::max(std::fabs(dxx), std::fabs(dyy));
            const float R = clampf((ridge_resp / (3.0f * sigma_n + 1e-4f) - 0.6f) * coherence, 0.0f, 1.0f);

            const float var_ratio = core.local_var.data[i] / (core.local_sigma_n2.data[i] + kEps);
            const float T = clampf((var_ratio - 2.0f) * 0.25f * (1.0f - coherence), 0.0f, 1.0f);

            const float N = clampf(core.local_sigma_n2.data[i] /
                                   (core.local_var.data[i] + core.local_sigma_n2.data[i] + kEps) * 1.4f,
                                   0.0f, 1.0f);

            core.confidence.edge.data[i]    = E;
            core.confidence.ridge.data[i]   = R;
            core.confidence.texture.data[i] = T;
            core.confidence.noise.data[i]   = N;
        }
    }
}

// ============================================================================
// 9. Selective Adaptive Median (Switching Adaptive Median - Impulse Removal)
// ============================================================================

void AdaptiveNoiseRemoval::detectAndFilterImpulse(const AlignedBuffer& src,
                                                  AlignedBuffer& impulse_filtered,
                                                  ImageAnalysisCore& core) {
    const int w = core.width;
    const int h = core.height;
    std::array<float, 9> win3{};
    std::array<float, 9> abs_dev3{};
    std::array<float, 25> win5{};

    for (int y = 0; y < h; ++y) {
        const std::size_t off = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const std::size_t i = off + x;
            const float val = src.data[i];

            int idx = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int yy = clampi(y + dy, 0, h - 1);
                const float* row = src.data + static_cast<std::size_t>(yy) * w;
                for (int dx = -1; dx <= 1; ++dx) {
                    win3[idx++] = row[clampi(x + dx, 0, w - 1)];
                }
            }

            const float med3 = median9(win3);
            for (int k = 0; k < 9; ++k) {
                abs_dev3[k] = std::fabs(win3[k] - med3);
            }
            const float mad3 = median9(abs_dev3);
            const float z_m = std::fabs(val - med3) / (1.4826f * mad3 + 1e-4f);

            const float ridge_guard = 1.0f + 1.5f * core.confidence.ridge.data[i];
            const float impulse_thresh = 3.5f * ridge_guard;

            if (z_m > impulse_thresh) {
                core.confidence.impulse_mask.data[i] = clampf((z_m - impulse_thresh) / 3.0f, 0.0f, 1.0f);
                if (med3 <= 0.01f || med3 >= 0.99f) {
                    int idx5 = 0;
                    for (int dy = -2; dy <= 2; ++dy) {
                        const int yy = clampi(y + dy, 0, h - 1);
                        const float* row = src.data + static_cast<std::size_t>(yy) * w;
                        for (int dx = -2; dx <= 2; ++dx) {
                            win5[idx5++] = row[clampi(x + dx, 0, w - 1)];
                        }
                    }
                    impulse_filtered.data[i] = median25(win5);
                } else {
                    impulse_filtered.data[i] = med3;
                }
            } else {
                core.confidence.impulse_mask.data[i] = 0.0f;
                impulse_filtered.data[i] = val;
            }
        }
    }
}

// ============================================================================
// 10. Directional Adaptive Smoothing & Heteroscedastic Wiener (AVX2 Optimized)
// ============================================================================

void AdaptiveNoiseRemoval::applyDirectionalWiener(const AlignedBuffer& src,
                                                  const ImageAnalysisCore& core,
                                                  AlignedBuffer& smoothed_out,
                                                  float strength_scale) {
    const int w = core.width;
    const int h = core.height;
    const float* src_p = src.data;
    const float* coh_p = core.tensor.coherence.data;
    const float* tx_p  = core.tensor.tangent_x.data;
    const float* ty_p  = core.tensor.tangent_y.data;
    const float* sn2_p = core.local_sigma_n2.data;
    float* dst_p       = smoothed_out.data;

#if defined(__AVX2__)
    const float sig_par = 1.6f * strength_scale;
    const __m256 v_inv_2par2 = _mm256_set1_ps(0.5f / (sig_par * sig_par));
    const __m256 v_scale     = _mm256_set1_ps(strength_scale);
    const __m256 v_1p6_scale = _mm256_set1_ps(1.6f * strength_scale);
    const __m256 v_0p78      = _mm256_set1_ps(0.78f);
    const __m256 v_min_perp  = _mm256_set1_ps(0.35f);
    const __m256 v_half      = _mm256_set1_ps(0.5f);
    const __m256 v_one       = _mm256_set1_ps(1.0f);
    const __m256 v_zero      = _mm256_setzero_ps();
    const __m256 v_eps       = _mm256_set1_ps(kEps);

    for (int y = 0; y < h; ++y) {
        const std::size_t off = static_cast<std::size_t>(y) * w;

        if (y < 2 || y >= h - 2 || w < 12) {
            for (int x = 0; x < w; ++x) {
                const std::size_t i = off + x;
                dst_p[i] = directionalWienerPixelScalar(
                    src_p, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale);
            }
            continue;
        }

        for (int x = 0; x < 2; ++x) {
            const std::size_t i = off + x;
            dst_p[i] = directionalWienerPixelScalar(
                src_p, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale);
        }

        int x = 2;
        const int x_vec_end = w - 2 - 7;
        for (; x < x_vec_end; x += 8) {
            const std::size_t idx = off + x;

            const __m256 v_tx  = _mm256_loadu_ps(tx_p + idx);
            const __m256 v_ty  = _mm256_loadu_ps(ty_p + idx);
            const __m256 v_coh = _mm256_loadu_ps(coh_p + idx);

            const __m256 v_sig_perp = _mm256_max_ps(
                v_min_perp,
                _mm256_mul_ps(v_1p6_scale, fnmadd_ps(v_0p78, v_coh, v_one)));
            const __m256 v_inv_2perp2 = _mm256_div_ps(
                v_half, _mm256_mul_ps(v_sig_perp, v_sig_perp));

            __m256 v_wsum  = v_zero;
            __m256 v_macc  = v_zero;
            __m256 v_sqacc = v_zero;

            for (int dy = -2; dy <= 2; ++dy) {
                const float* row = src_p + static_cast<std::size_t>(y + dy) * w + x;
                const __m256 v_dy    = _mm256_set1_ps(static_cast<float>(dy));
                const __m256 v_dy_ty = _mm256_mul_ps(v_dy, v_ty);
                const __m256 v_dy_tx = _mm256_mul_ps(v_dy, v_tx);

                for (int dx = -2; dx <= 2; ++dx) {
                    const __m256 v_dx   = _mm256_set1_ps(static_cast<float>(dx));
                    const __m256 u_par  = fmadd_ps(v_dx, v_tx, v_dy_ty);
                    const __m256 u_perp = fnmadd_ps(v_dx, v_ty, v_dy_tx);

                    const __m256 dist2 = fmadd_ps(
                        _mm256_mul_ps(u_par, u_par), v_inv_2par2,
                        _mm256_mul_ps(_mm256_mul_ps(u_perp, u_perp), v_inv_2perp2));

                    const __m256 wt = fastExpNegAvx2(_mm256_sub_ps(v_zero, dist2));
                    const __m256 v  = _mm256_loadu_ps(row + dx);

                    v_wsum  = _mm256_add_ps(v_wsum, wt);
                    v_macc  = fmadd_ps(wt, v, v_macc);
                    v_sqacc = fmadd_ps(wt, _mm256_mul_ps(v, v), v_sqacc);
                }
            }

            const __m256 inv_w   = _mm256_div_ps(v_one, _mm256_add_ps(v_wsum, v_eps));
            const __m256 mu      = _mm256_mul_ps(v_macc, inv_w);
            const __m256 local_v = _mm256_max_ps(
                v_zero, fnmadd_ps(mu, mu, _mm256_mul_ps(v_sqacc, inv_w)));

            const __m256 sig_n2 = _mm256_mul_ps(_mm256_loadu_ps(sn2_p + idx), v_scale);
            const __m256 gain   = _mm256_div_ps(
                _mm256_max_ps(v_zero, _mm256_sub_ps(local_v, sig_n2)),
                _mm256_add_ps(local_v, v_eps));

            const __m256 v_src = _mm256_loadu_ps(src_p + idx);
            const __m256 v_out = fmadd_ps(gain, _mm256_sub_ps(v_src, mu), mu);
            _mm256_storeu_ps(dst_p + idx, v_out);
        }

        for (; x < w; ++x) {
            const std::size_t i = off + x;
            dst_p[i] = directionalWienerPixelScalar(
                src_p, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale);
        }
    }
#else
    for (int y = 0; y < h; ++y) {
        const std::size_t off = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const std::size_t i = off + x;
            dst_p[i] = directionalWienerPixelScalar(
                src_p, w, h, x, y, coh_p[i], tx_p[i], ty_p[i], sn2_p[i], strength_scale);
        }
    }
#endif
}

// ============================================================================
// 11. Structure-Gated Fusion: I_out = I + lambda * (F - I)
// ============================================================================

void AdaptiveNoiseRemoval::applyStructureGatedFusion(const AlignedBuffer& orig,
                                                     const AlignedBuffer& filtered,
                                                     const ImageAnalysisCore& core,
                                                     AlignedBuffer& lambda_map,
                                                     AlignedBuffer& denoised_out,
                                                     float strength_scale) {
    const std::size_t n = orig.size;
    const float we = config_.structure.weight_edge;
    const float wt = config_.structure.weight_texture;
    const float wr = config_.structure.weight_ridge;

    for (std::size_t i = 0; i < n; ++i) {
        const float P = clampf(std::max({we * core.confidence.edge.data[i],
                                         wt * core.confidence.texture.data[i],
                                         wr * core.confidence.ridge.data[i]}),
                               0.0f, 1.0f);
        const float lam = clampf(core.confidence.noise.data[i] * (1.0f - P) * strength_scale, 0.0f, 1.0f);
        lambda_map.data[i] = lam;
        denoised_out.data[i] = orig.data[i] + lam * (filtered.data[i] - orig.data[i]);
    }
}

// ============================================================================
// 12. Residual Noise Verification & O(1) Local Rollback
// ============================================================================

float AdaptiveNoiseRemoval::verifyAndRollback(const AlignedBuffer& orig,
                                              const AlignedBuffer& denoised,
                                              const ImageAnalysisCore& core,
                                              AlignedBuffer& lambda_map,
                                              AlignedBuffer& beta_map,
                                              AlignedBuffer& out_final) {
    const int w = core.width;
    const int h = core.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;

    const auto& P = config_.rollback;
    const int N_area = (2 * P.window_radius + 1) * (2 * P.window_radius + 1);
    const float inv_N  = 1.0f / static_cast<float>(N_area);
    const float inv_tg = 1.0f / std::max(1e-4f, 1.0f - P.tau_grad);
    const float inv_ta = 1.0f / std::max(1e-4f, 1.0f - P.tau_auto);

    // Stage 1: R and mean-removed R_tilde
    for (std::size_t i = 0; i < n; ++i) {
        ws_->R.data[i] = orig.data[i] - denoised.data[i];
    }
    boxSum2D(ws_->R, ws_->scratch, ws_->sum_R, w, h, P.window_radius);
    for (std::size_t i = 0; i < n; ++i) {
        ws_->R_tilde.data[i] = ws_->R.data[i] - ws_->sum_R.data[i] * inv_N;
    }

    // Stage 2: Gradient products (S_grad)
    ws_->dot_RD.zero();
    ws_->nrm_R2.zero();
    ws_->nrm_D2.zero();
    for (int y = 1; y < h - 1; ++y) {
        const std::size_t ru = static_cast<std::size_t>(y - 1) * w;
        const std::size_t rc = static_cast<std::size_t>(y) * w;
        const std::size_t rd = static_cast<std::size_t>(y + 1) * w;
        for (int x = 1; x < w - 1; ++x) {
            const std::size_t idx = rc + x;
            const float gx_R = ws_->R.data[idx + 1] - ws_->R.data[idx - 1];
            const float gy_R = ws_->R.data[rd + x]  - ws_->R.data[ru + x];
            const float gx_D = denoised.data[idx + 1] - denoised.data[idx - 1];
            const float gy_D = denoised.data[rd + x]  - denoised.data[ru + x];

            ws_->dot_RD.data[idx] = gx_R * gx_D + gy_R * gy_D;
            ws_->nrm_R2.data[idx] = gx_R * gx_R + gy_R * gy_R;
            ws_->nrm_D2.data[idx] = gx_D * gx_D + gy_D * gy_D;
        }
    }
    boxSum2D(ws_->dot_RD, ws_->scratch, ws_->sum_dot, w, h, P.window_radius);
    boxSum2D(ws_->nrm_R2, ws_->scratch, ws_->sum_nR2, w, h, P.window_radius);
    boxSum2D(ws_->nrm_D2, ws_->scratch, ws_->sum_nD2, w, h, P.window_radius);

    // Stage 3: Local autocorrelation (S_auto)
    for (std::size_t i = 0; i < n; ++i) {
        ws_->R2.data[i] = ws_->R_tilde.data[i] * ws_->R_tilde.data[i];
    }
    boxSum2D(ws_->R2, ws_->scratch, ws_->sum_R2, w, h, P.window_radius);

    ws_->max_abs_cov.zero();
    constexpr int shifts[4][2] = {{1, 0}, {0, 1}, {1, 1}, {1, -1}};
    for (int s = 0; s < 4; ++s) {
        const int dx = shifts[s][0];
        const int dy = shifts[s][1];
        const int y_start = std::max(0, -dy);
        const int y_end   = std::min(h - 1, h - 1 - dy);
        const int x_start = std::max(0, -dx);
        const int x_end   = std::min(w - 1, w - 1 - dx);

        ws_->prod_shift.zero();
        for (int y = y_start; y <= y_end; ++y) {
            const std::size_t ra = static_cast<std::size_t>(y) * w;
            const std::size_t rb = static_cast<std::size_t>(y + dy) * w + dx;
            for (int x = x_start; x <= x_end; ++x) {
                ws_->prod_shift.data[ra + x] = ws_->R_tilde.data[ra + x] * ws_->R_tilde.data[rb + x];
            }
        }
        boxSum2D(ws_->prod_shift, ws_->scratch, ws_->sum_cov, w, h, P.window_radius);
        for (std::size_t i = 0; i < n; ++i) {
            ws_->max_abs_cov.data[i] = std::max(ws_->max_abs_cov.data[i], std::fabs(ws_->sum_cov.data[i]));
        }
    }

    // Stage 4: Combined leakage score L, rollback beta, and output
    std::size_t rollback_pixels = 0;
    const float rho0 = core.baseline_autocorr_rho0;
    const bool fast_p15 = (std::fabs(P.sharpness_exp_p - 1.5f) < 1e-3f);

    for (std::size_t i = 0; i < n; ++i) {
        const float sig_n2 = core.local_sigma_n2.data[i];
        const float eps_g = P.c_grad * static_cast<float>(N_area) * sig_n2 + kEps;
        const float eps_a = P.c_auto * static_cast<float>(N_area) * sig_n2 + kEps;

        const float denom_g = std::sqrt((ws_->sum_nR2.data[i] + eps_g) * (ws_->sum_nD2.data[i] + eps_g));
        const float S_grad  = std::max(0.0f, ws_->sum_dot.data[i]) / denom_g;

        const float S_auto     = ws_->max_abs_cov.data[i] / (ws_->sum_R2.data[i] + eps_a);
        const float S_auto_adj = std::max(0.0f, S_auto - rho0);

        const float L_g = clampf((S_grad     - P.tau_grad) * inv_tg, 0.0f, 1.0f);
        const float L_a = clampf((S_auto_adj - P.tau_auto) * inv_ta, 0.0f, 1.0f);
        const float L   = std::max(L_g, L_a);

        if (L > 0.0f) ++rollback_pixels;

        const float L_pow = fast_p15 ? (L * std::sqrt(L)) : std::pow(L, P.sharpness_exp_p);
        const float beta  = P.max_rollback_gamma * L_pow * (1.0f - core.confidence.impulse_mask.data[i]);

        beta_map.data[i]   = beta;
        lambda_map.data[i] *= (1.0f - beta);
        out_final.data[i]  = clampf(denoised.data[i] + beta * ws_->R.data[i], 0.0f, 1.0f);
    }

    return static_cast<float>(rollback_pixels) / static_cast<float>(n);
}

// ============================================================================
// 13. Optional Enhancements (Noise-Aware CLAHE & Adaptive Sharpening)
// ============================================================================

void AdaptiveNoiseRemoval::applyNoiseAwareClahe(AlignedBuffer& y_plane,
                                                const ImageAnalysisCore& core) {
    const int w = core.width;
    const int h = core.height;
    constexpr int bins = 256;
    const int tile_w = std::max(32, w / 8);
    const int tile_h = std::max(32, h / 8);

    std::array<float, bins> hist{};
    std::array<float, bins> cdf{};

    for (int ty = 0; ty < h; ty += tile_h) {
        const int y_end = std::min(h, ty + tile_h);
        for (int tx = 0; tx < w; tx += tile_w) {
            const int x_end = std::min(w, tx + tile_w);
            hist.fill(0.0f);

            float avg_noise = 0.0f;
            int count = 0;
            for (int y = ty; y < y_end; ++y) {
                const std::size_t off = static_cast<std::size_t>(y) * w;
                for (int x = tx; x < x_end; ++x) {
                    const int b = clampi(static_cast<int>(y_plane.data[off + x] * 255.0f + 0.5f), 0, 255);
                    hist[static_cast<std::size_t>(b)] += 1.0f;
                    avg_noise += core.confidence.noise.data[off + x];
                    ++count;
                }
            }
            if (count == 0) continue;
            avg_noise /= static_cast<float>(count);

            const float c_limit_norm = 1.0f + (config_.enhancement.clahe_max_clip_limit - 1.0f) /
                                       (1.0f + config_.enhancement.clahe_noise_sensitivity_k * avg_noise);
            const float clip_val = c_limit_norm * (static_cast<float>(count) / static_cast<float>(bins));

            float excess = 0.0f;
            for (int b = 0; b < bins; ++b) {
                if (hist[static_cast<std::size_t>(b)] > clip_val) {
                    excess += hist[static_cast<std::size_t>(b)] - clip_val;
                    hist[static_cast<std::size_t>(b)] = clip_val;
                }
            }
            const float redist = excess / static_cast<float>(bins);
            float run_sum = 0.0f;
            for (int b = 0; b < bins; ++b) {
                run_sum += hist[static_cast<std::size_t>(b)] + redist;
                cdf[static_cast<std::size_t>(b)] = run_sum / static_cast<float>(count);
            }

            for (int y = ty; y < y_end; ++y) {
                const std::size_t off = static_cast<std::size_t>(y) * w;
                for (int x = tx; x < x_end; ++x) {
                    const float v = y_plane.data[off + x];
                    if (v <= 0.01f || v >= 0.99f) continue;
                    const int b = clampi(static_cast<int>(v * 255.0f + 0.5f), 0, 255);
                    y_plane.data[off + x] = clampf(cdf[static_cast<std::size_t>(b)], 0.0f, 1.0f);
                }
            }
        }
    }
}

void AdaptiveNoiseRemoval::applyAdaptiveSharpening(AlignedBuffer& y_plane,
                                                   const ImageAnalysisCore& core) {
    const int w = core.width;
    const int h = core.height;
    const std::size_t n = static_cast<std::size_t>(w) * h;

    boxSum2D(y_plane, ws_->scratch, ws_->sum_R, w, h, 1);
    constexpr float inv9 = 1.0f / 9.0f;

    const float k_max = config_.enhancement.sharpening_max_gain;
    const float we = config_.structure.weight_edge;
    const float wt = config_.structure.weight_texture;
    const float wr = config_.structure.weight_ridge;

    std::memcpy(ws_->denoised_tmp.data, y_plane.data, n * sizeof(float));

    for (int y = 0; y < h; ++y) {
        const std::size_t off = static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const std::size_t i = off + x;
            const float P = clampf(std::max({we * core.confidence.edge.data[i],
                                             wt * core.confidence.texture.data[i],
                                             wr * core.confidence.ridge.data[i]}),
                                   0.0f, 1.0f);
            const float k_xy = k_max * P * (1.0f - core.confidence.noise.data[i]);
            const float high_freq = ws_->denoised_tmp.data[i] - ws_->sum_R.data[i] * inv9;
            float sharpened = ws_->denoised_tmp.data[i] + k_xy * high_freq;

            if (config_.enhancement.clamp_local_extrema) {
                float lo = 1.0f, hi = 0.0f;
                for (int dy = -1; dy <= 1; ++dy) {
                    const float* row = ws_->denoised_tmp.data +
                                       static_cast<std::size_t>(clampi(y + dy, 0, h - 1)) * w;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float v = row[clampi(x + dx, 0, w - 1)];
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                }
                sharpened = clampf(sharpened, lo, hi);
            }
            y_plane.data[i] = clampf(sharpened, 0.0f, 1.0f);
        }
    }
}

// ============================================================================
// 14. O(1) Separable SIMD-Friendly Box Sum (boxSum2D)
// ============================================================================

void AdaptiveNoiseRemoval::boxSum2D(const AlignedBuffer& src, AlignedBuffer& tmp,
                                    AlignedBuffer& dst, int w, int h, int radius) {
    for (int y = 0; y < h; ++y) {
        const float* row_in = src.data + static_cast<std::size_t>(y) * w;
        float* row_out = tmp.data + static_cast<std::size_t>(y) * w;

        double acc = 0.0;
        for (int k = -radius; k <= radius; ++k) {
            acc += static_cast<double>(row_in[clampi(k, 0, w - 1)]);
        }
        row_out[0] = static_cast<float>(acc);

        for (int x = 1; x < w; ++x) {
            const int add_idx = std::min(x + radius, w - 1);
            const int sub_idx = std::max(x - radius - 1, 0);
            acc += static_cast<double>(row_in[add_idx]) - static_cast<double>(row_in[sub_idx]);
            row_out[x] = static_cast<float>(acc);
        }
    }

    float* acc_row = ws_->acc_row.data;
    std::memset(acc_row, 0, static_cast<std::size_t>(w) * sizeof(float));

    for (int k = -radius; k <= radius; ++k) {
        const float* in_row = tmp.data + static_cast<std::size_t>(clampi(k, 0, h - 1)) * w;
        for (int x = 0; x < w; ++x) {
            acc_row[x] += in_row[x];
        }
    }
    std::memcpy(dst.data, acc_row, static_cast<std::size_t>(w) * sizeof(float));

    for (int y = 1; y < h; ++y) {
        const float* add_row = tmp.data + static_cast<std::size_t>(std::min(y + radius, h - 1)) * w;
        const float* sub_row = tmp.data + static_cast<std::size_t>(std::max(y - radius - 1, 0)) * w;
        float* out_row = dst.data + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            acc_row[x] += add_row[x] - sub_row[x];
            out_row[x] = acc_row[x];
        }
    }
}

} // namespace anr