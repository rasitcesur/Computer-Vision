#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include <limits>
#include <stdexcept>

#if defined(_MSC_VER)
    #include <malloc.h>
    #define EDGE_RESTRICT __restrict
    #define EDGE_FORCE_INLINE __forceinline
#else
    #define EDGE_RESTRICT __restrict__
    #define EDGE_FORCE_INLINE inline __attribute__((always_inline))
#endif

namespace vision::processing {

/**
 * Supported zero-copy input pixel layouts.
 */
enum class PixelFormat : uint8_t {
    Gray8,
    Rgb24,
    Bgr24,
    Argb32,
    Abgr32,
    Rgba32,
    Bgra32
};

/**
 * Non-owning zero-copy view over a 1D or strided input image buffer.
 */
struct ImageView {
    const uint8_t* data = nullptr;
    int32_t width = 0;
    int32_t height = 0;
    int32_t strideBytes = 0;
    PixelFormat format = PixelFormat::Bgr24;
};

/**
 * Non-owning zero-copy view over a 1-bit MSB-first packed binary edge image.
 */
struct BitImageView {
    const uint8_t* data = nullptr;
    int32_t width = 0;
    int32_t height = 0;
    int32_t rowBytes = 0;
    size_t totalBytes = 0;
};

/**
 * Cache-line aligned (64-byte) RAII buffer for zero-allocation reuse across frames.
 * Eliminates std::vector default-initialization overhead and guarantees SIMD alignment.
 */
template <typename T, size_t Alignment = 64>
class AlignedBuffer {
public:
    AlignedBuffer() noexcept = default;

    ~AlignedBuffer() noexcept {
        release();
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), capacity_(other.capacity_) {
        other.ptr_ = nullptr;
        other.capacity_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            capacity_ = other.capacity_;
            other.ptr_ = nullptr;
            other.capacity_ = 0;
        }
        return *this;
    }

    /**
     * Ensures capacity for at least requiredCount elements without shrinking.
     */
    void ensureCapacity(size_t requiredCount) {
        if (capacity_ >= requiredCount) {
            return;
        }
        release();
        if (requiredCount > (std::numeric_limits<size_t>::max() - Alignment + 1) / sizeof(T)) throw std::bad_alloc();
        const size_t rawBytes = requiredCount * sizeof(T);
        const size_t alignedBytes = (rawBytes + Alignment - 1) & ~(Alignment - 1);
#if defined(_MSC_VER)
        ptr_ = static_cast<T*>(_aligned_malloc(alignedBytes, Alignment));
#else
        ptr_ = static_cast<T*>(std::aligned_alloc(Alignment, alignedBytes));
#endif
        if (!ptr_) throw std::bad_alloc();
        capacity_ = requiredCount;
    }

    /**
     * Resizes buffer if needed while preserving existing elements.
     */
    void growPreserve(size_t requiredCount, size_t activeCount) {
        if (capacity_ >= requiredCount) {
            return;
        }
        AlignedBuffer<T, Alignment> next;
        next.ensureCapacity(requiredCount);
        if (ptr_ && next.ptr_ && activeCount > 0) {
            std::memcpy(next.ptr_, ptr_, activeCount * sizeof(T));
        }
        *this = std::move(next);
    }

    EDGE_FORCE_INLINE T* data() noexcept { return ptr_; }
    EDGE_FORCE_INLINE const T* data() const noexcept { return ptr_; }
    EDGE_FORCE_INLINE size_t capacity() const noexcept { return capacity_; }
    EDGE_FORCE_INLINE T& operator[](size_t idx) noexcept { return ptr_[idx]; }
    EDGE_FORCE_INLINE const T& operator[](size_t idx) const noexcept { return ptr_[idx]; }

private:
    void release() noexcept {
        if (ptr_) {
#if defined(_MSC_VER)
            _aligned_free(ptr_);
#else
            std::free(ptr_);
#endif
            ptr_ = nullptr;
            capacity_ = 0;
        }
    }

    T* ptr_ = nullptr;
    size_t capacity_ = 0;
};

/**
 * Zero-copy, zero-allocation, SIMD-friendly multi-channel adaptive edge detector.
 * Operates strictly on 64-byte aligned 1D SoA buffers and outputs a zero-copy 1-bit packed bitmap.
 */
class AdaptiveEdgeDetection {
public:
    AdaptiveEdgeDetection() noexcept = default;
    ~AdaptiveEdgeDetection() noexcept = default;

    AdaptiveEdgeDetection(const AdaptiveEdgeDetection&) = delete;
    AdaptiveEdgeDetection& operator=(const AdaptiveEdgeDetection&) = delete;
    AdaptiveEdgeDetection(AdaptiveEdgeDetection&&) noexcept = default;
    AdaptiveEdgeDetection& operator=(AdaptiveEdgeDetection&&) noexcept = default;

    /**
     * Executes the complete adaptive edge detection pipeline on a zero-copy ImageView
     * and returns a non-owning view over the internal 1-bit packed binary output buffer.
     */
    BitImageView applyCanny(const ImageView& source);

    /**
     * Returns the Devernay sub-pixel refined X coordinate for a detected edge pixel.
     */
    EDGE_FORCE_INLINE float getSubPixelX(int32_t x, int32_t y) const noexcept {
        if (x < 0 || x >= width_ || y < 0 || y >= height_ || !subPixOffsetBuf_.data()) {
            return static_cast<float>(x);
        }
        const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(width_) + static_cast<size_t>(x);
        return static_cast<float>(x) + subPixOffsetBuf_[idx] * dirXBuf_[idx];
    }

    /**
     * Returns the Devernay sub-pixel refined Y coordinate for a detected edge pixel.
     */
    EDGE_FORCE_INLINE float getSubPixelY(int32_t x, int32_t y) const noexcept {
        if (x < 0 || x >= width_ || y < 0 || y >= height_ || !subPixOffsetBuf_.data()) {
            return static_cast<float>(y);
        }
        const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(width_) + static_cast<size_t>(x);
        return static_cast<float>(y) + subPixOffsetBuf_[idx] * dirYBuf_[idx];
    }

    /**
     * Exposes the reusable 1D flat edge map (0 or 1 per pixel) for zero-copy downstream consumers.
     */
    EDGE_FORCE_INLINE const uint8_t* getFlatEdgeMap() const noexcept {
        return flatMapBuf_.data();
    }

    // Configuration getters and setters
    void setThreshold(int32_t value) noexcept { threshold_ = value; }
    int32_t getThreshold() const noexcept { return threshold_; }

    void setWidGaussianKernel(int32_t value) noexcept { widGaussianKernel_ = value; }
    int32_t getWidGaussianKernel() const noexcept { return widGaussianKernel_; }

    int32_t getThreshold1() const noexcept { return threshold1_; }
    void setThreshold1(int32_t value) noexcept {
        threshold1_ = value;
        autoThreshold_ = false;
    }

    int32_t getThreshold2() const noexcept { return threshold2_; }
    void setThreshold2(int32_t value) noexcept {
        threshold2_ = value;
        autoThreshold_ = false;
    }

    float getSigma() const noexcept { return sigma_; }
    void setSigma(float value) noexcept {
        sigma_ = value;
        autoSigma_ = false;
    }

    bool isAutoSigma() const noexcept { return autoSigma_; }
    void setAutoSigma(bool enabled) noexcept { autoSigma_ = enabled; }

    bool isAutoThreshold() const noexcept { return autoThreshold_; }
    void setAutoThreshold(bool enabled) noexcept { autoThreshold_ = enabled; }

    bool isAutoHighPercentile() const noexcept { return autoHighPercentile_; }
    void setAutoHighPercentile(bool enabled) noexcept { autoHighPercentile_ = enabled; }

    bool isUseOtsuThreshold() const noexcept { return useOtsuThreshold_; }
    void setUseOtsuThreshold(bool enabled) noexcept { useOtsuThreshold_ = enabled; }

    bool isSpatialAdaptation() const noexcept { return spatialAdaptation_; }
    void setSpatialAdaptation(bool enabled) noexcept { spatialAdaptation_ = enabled; }

    bool isColorEdges() const noexcept { return colorEdges_; }
    void setColorEdges(bool enabled) noexcept { colorEdges_ = enabled; }

    bool isSpeckleFilter() const noexcept { return speckleFilter_; }
    void setSpeckleFilter(bool enabled) noexcept { speckleFilter_ = enabled; }

    bool isGapLinking() const noexcept { return gapLinking_; }
    void setGapLinking(bool enabled) noexcept { gapLinking_ = enabled; }

    bool isTJunctionSnapping() const noexcept { return tJunctionSnapping_; }
    void setTJunctionSnapping(bool enabled) noexcept { tJunctionSnapping_ = enabled; }

    bool isTopologicalThinning() const noexcept { return topologicalThinning_; }
    void setTopologicalThinning(bool enabled) noexcept { topologicalThinning_ = enabled; }

    bool isCoarseMistySupport() const noexcept { return coarseMistySupport_; }
    void setCoarseMistySupport(bool enabled) noexcept { coarseMistySupport_ = enabled; }

    bool isRidgeDetection() const noexcept { return ridgeDetection_; }
    void setRidgeDetection(bool enabled) noexcept { ridgeDetection_ = enabled; }

    bool isAngularHysteresis() const noexcept { return angularHysteresis_; }
    void setAngularHysteresis(bool enabled) noexcept { angularHysteresis_ = enabled; }

    bool isPhaseCongruencyFusion() const noexcept { return phaseCongruencyFusion_; }
    void setPhaseCongruencyFusion(bool enabled) noexcept { phaseCongruencyFusion_ = enabled; }

    bool isSurroundSuppression() const noexcept { return surroundSuppression_; }
    void setSurroundSuppression(bool enabled) noexcept { surroundSuppression_ = enabled; }

    float getAngularCosThreshold() const noexcept { return angularCosThreshold_; }
    void setAngularCosThreshold(float value) noexcept {
        angularCosThreshold_ = clamp(value, 0.0f, 0.99f);
    }

    float getSurroundStrength() const noexcept { return surroundStrength_; }
    void setSurroundStrength(float value) noexcept {
        surroundStrength_ = clamp(value, 0.0f, 1.5f);
    }

    float getPhaseBlendWeight() const noexcept { return phaseBlendWeight_; }
    void setPhaseBlendWeight(float value) noexcept {
        phaseBlendWeight_ = clamp(value, 0.0f, 1.0f);
    }

    int32_t getMaxGapLength() const noexcept { return maxGapLength_; }
    void setMaxGapLength(int32_t value) noexcept {
        maxGapLength_ = std::max(0, std::min(6, value));
    }

    int32_t getMinEdgeLength() const noexcept { return minEdgeLength_; }
    void setMinEdgeLength(int32_t value) noexcept {
        minEdgeLength_ = std::max(0, value);
    }

    float getHighPercentile() const noexcept { return highPercentile_; }
    void setHighPercentile(float value) noexcept {
        highPercentile_ = clamp(value, 0.05f, 0.99f);
        autoHighPercentile_ = false;
    }

    float getLowToHighRatio() const noexcept { return lowToHighRatio_; }
    void setLowToHighRatio(float value) noexcept {
        lowToHighRatio_ = clamp(value, 0.05f, 0.95f);
    }

    // Telemetry getters from the last execution
    float getLastNoiseStd() const noexcept { return lastNoiseStd_; }
    float getLastEdgeDensity() const noexcept { return lastEdgeDensity_; }
    float getLastEffectiveSigma() const noexcept { return lastEffectiveSigma_; }
    float getLastEffectiveHighPercentile() const noexcept { return lastEffectiveHighPercentile_; }

private:
    static constexpr float INV_SQRT3 = 0.57735026f;
    static constexpr float EPSILON = 1e-6f;
    static constexpr int32_t TILE_ROWS = 64;
    static constexpr std::array<int32_t, 4> PC_RADII = {1, 2, 4, 7};

    struct IngestResult {
        const uint32_t* rgbPixels = nullptr;
        bool isColor = false;
    };

    // Core pipeline stages
    bool processImage(const ImageView& source);
    IngestResult ingestImage(const ImageView& source);
    BitImageView packToZeroCopyBitImage();
    void ensureCapacity(int32_t w, int32_t h);

    void inferImageStatistics(const int32_t* EDGE_RESTRICT lum);
    void computeStepAndRidgeResponse(const uint32_t* EDGE_RESTRICT rgbPixels,
                                     bool isColor,
                                     float sigmaVal,
                                     int32_t maxKernelWidth);
    void buildAllGradientIntegrals(float orientGate, float bgClip, float activeGate);
    void applyCoherenceGatedSurroundSuppression(float sigmaVal);
    void fuseCoarseMistySpines(float baseSigma, float rawNoiseFloor);
    void computeMultiScalePhaseCongruency(float noiseFloor);
    void runOccupancyGatedAdaptivePipeline(float sigmaVal,
                                           float rawNoiseFloor,
                                           float effectivePct,
                                           int32_t minLen);
    void runGlobalPipeline(float gradNoiseStd,
                           float noiseFloor,
                           float effectivePercentile,
                           int32_t effectiveMinLen);

    // Thresholding, hysteresis, linking, and thinning
    float computeUnifiedSnrThreshold(const float* EDGE_RESTRICT mag,
                                     float maxVal,
                                     float percentile,
                                     float floorVal);
    void hysteresisTrackerInitial(float* EDGE_RESTRICT magnitude,
                                  float highThreshold,
                                  float lowThreshold,
                                  bool filterTinyDust);
    void linkEndpointGapsAndJunctions(float minBridgeVal, int32_t maxGap);
    bool isValidBridge(int32_t x0, int32_t y0,
                       int32_t backX, int32_t backY,
                       int32_t x1, int32_t y1,
                       float minVal,
                       bool isTJunction) const;
    int32_t collectBresenhamInnerPixels(int32_t x0, int32_t y0,
                                        int32_t x1, int32_t y1,
                                        int32_t* EDGE_RESTRICT outBuffer,
                                        int32_t count) const noexcept;
    void pruneWeakShortComponents(const float* EDGE_RESTRICT snrField,
                                  float highThreshold,
                                  float lowThreshold,
                                  int32_t minLen);
    void thinDiagonalStaircases(const float* EDGE_RESTRICT snrField);
    int32_t countComponentEndpoints(const int32_t* EDGE_RESTRICT compIndices,
                                    int32_t compSize) const noexcept;
    float evaluateLazyRawSnr(int32_t x, int32_t y) const noexcept;

    // Ridge and NMS stages
    void fuseNonDestructiveStegerRidges(const float* EDGE_RESTRICT verticalSmoothLum,
                                        const float* EDGE_RESTRICT gKernel,
                                        const float* EDGE_RESTRICT d1Kernel,
                                        const float* EDGE_RESTRICT d2Kernel,
                                        int32_t kWidth,
                                        float sigmaVal);
    void nonMaxSuppressionDevernay(const float* EDGE_RESTRICT dirX,
                                   const float* EDGE_RESTRICT dirY,
                                   const float* EDGE_RESTRICT rawMag,
                                   float* EDGE_RESTRICT nmsMag,
                                   float* EDGE_RESTRICT subPixOffset,
                                   float earlyGate);

    // SIMD-friendly loop-interchanged separable convolutions
    int32_t buildDerivativeKernels(float sigmaVal,
                                   int32_t maxKernelWidth,
                                   float* EDGE_RESTRICT gKernel,
                                   float* EDGE_RESTRICT d1Kernel,
                                   float* EDGE_RESTRICT d2Kernel,
                                   float& outNoiseGain) const noexcept;
    void convolveVerticalIntToFloat(const int32_t* EDGE_RESTRICT src,
                                    float* EDGE_RESTRICT dst,
                                    const float* EDGE_RESTRICT gKernel,
                                    int32_t kWidth) const noexcept;
    void convolveHorizontalIntToFloat(const int32_t* EDGE_RESTRICT src,
                                      float* EDGE_RESTRICT dst,
                                      const float* EDGE_RESTRICT gKernel,
                                      int32_t kWidth) const noexcept;
    void accumulateTensorDerivativesTiled(const float* EDGE_RESTRICT smoothY,
                                          const float* EDGE_RESTRICT smoothX,
                                          float* EDGE_RESTRICT gxx,
                                          float* EDGE_RESTRICT gyy,
                                          float* EDGE_RESTRICT gxy,
                                          const float* EDGE_RESTRICT dKernel,
                                          int32_t kWidth) noexcept;
    void convolveHorizontalFloat(const float* EDGE_RESTRICT src,
                                 float* EDGE_RESTRICT dst,
                                 const float* EDGE_RESTRICT gKernel,
                                 int32_t kWidth) const noexcept;
    void convolveHorizontalDiffFloat(const float* EDGE_RESTRICT src,
                                     float* EDGE_RESTRICT dst,
                                     const float* EDGE_RESTRICT d1Kernel,
                                     int32_t kWidth) const noexcept;
    void convolveVerticalDiffFloat(const float* EDGE_RESTRICT src,
                                   float* EDGE_RESTRICT dst,
                                   const float* EDGE_RESTRICT d1Kernel,
                                   int32_t kWidth) const noexcept;
    void convolveHorizontalSecondDiffFloat(const float* EDGE_RESTRICT src,
                                           float* EDGE_RESTRICT dst,
                                           const float* EDGE_RESTRICT d2Kernel,
                                           int32_t kWidth) const noexcept;
    void convolveVerticalSecondDiffFloat(const float* EDGE_RESTRICT src,
                                         float* EDGE_RESTRICT dst,
                                         const float* EDGE_RESTRICT d2Kernel,
                                         int32_t kWidth) const noexcept;

    // Inline hot-path helpers
    EDGE_FORCE_INLINE void setEdgePixel(int32_t idx) noexcept {
        flatMapBuf_[static_cast<size_t>(idx)] = 1;
        edgeBitsetBuf_[static_cast<size_t>(idx >> 6)] |= (uint64_t{1} << (idx & 63));
    }

    EDGE_FORCE_INLINE void clearEdgePixel(int32_t idx) noexcept {
        flatMapBuf_[static_cast<size_t>(idx)] = 0;
        edgeBitsetBuf_[static_cast<size_t>(idx >> 6)] &= ~(uint64_t{1} << (idx & 63));
    }

    EDGE_FORCE_INLINE static int32_t fastRound(float v) noexcept {
        return static_cast<int32_t>(v + 16384.5f) - 16384;
    }

    EDGE_FORCE_INLINE static float clamp(float val, float minVal, float maxVal) noexcept {
        return val < minVal ? minVal : (val > maxVal ? maxVal : val);
    }

    EDGE_FORCE_INLINE static int32_t mirrorIndex(int32_t idx, int32_t length) noexcept {
        if (idx < 0) {
            const int32_t reflected = -idx;
            return reflected < length ? reflected : length - 1;
        }
        if (idx >= length) {
            const int32_t reflected = (2 * length - 2) - idx;
            return reflected >= 0 ? reflected : 0;
        }
        return idx;
    }

    EDGE_FORCE_INLINE static float gaussian(float x, float sigmaVal) noexcept {
        return std::exp(-(x * x) / (2.0f * sigmaVal * sigmaVal));
    }

    template <typename T>
    EDGE_FORCE_INLINE static T rectSum(const T* EDGE_RESTRICT integral,
                                       int32_t stride,
                                       int32_t x0, int32_t y0,
                                       int32_t x1, int32_t y1) noexcept {
        return integral[y1 * stride + x1]
             - integral[y0 * stride + x1]
             - integral[y1 * stride + x0]
             + integral[y0 * stride + x0];
    }

    EDGE_FORCE_INLINE float meanClampedLong(const int64_t* EDGE_RESTRICT integral,
                                            int32_t stride,
                                            int32_t x0, int32_t y0,
                                            int32_t x1, int32_t y1) const noexcept {
        const int32_t cx0 = std::max(0, std::min(width_ - 1, x0));
        const int32_t cy0 = std::max(0, std::min(height_ - 1, y0));
        const int32_t cx1 = std::max(cx0 + 1, std::min(width_, x1));
        const int32_t cy1 = std::max(cy0 + 1, std::min(height_, y1));
        const int64_t sum = rectSum(integral, stride, cx0, cy0, cx1, cy1);
        return static_cast<float>(sum) / static_cast<float>((cx1 - cx0) * (cy1 - cy0));
    }

    static float otsuFromHistogram(const int32_t* EDGE_RESTRICT hist,
                                   int32_t bins,
                                   int32_t total,
                                   float scale) noexcept;
    static float percentileFromHistogram(const int32_t* EDGE_RESTRICT hist,
                                         int32_t bins,
                                         int32_t total,
                                         float scale,
                                         float percentile) noexcept;

    // Frame dimensions
    int32_t height_ = 0;
    int32_t width_ = 0;
    int32_t picsize_ = 0;
    int32_t bitsetWords_ = 0;

    // Parameters
    int32_t threshold1_ = 50;
    int32_t threshold2_ = 230;
    int32_t threshold_ = 128;
    int32_t widGaussianKernel_ = 31;
    float sigma_ = 1.0f;

    bool autoSigma_ = true;
    bool autoThreshold_ = true;
    bool autoHighPercentile_ = true;
    bool useOtsuThreshold_ = true;
    bool spatialAdaptation_ = true;
    bool colorEdges_ = true;
    bool speckleFilter_ = true;
    bool gapLinking_ = true;

    bool tJunctionSnapping_ = true;
    bool topologicalThinning_ = true;
    bool coarseMistySupport_ = true;
    bool ridgeDetection_ = false;
    bool angularHysteresis_ = true;
    bool phaseCongruencyFusion_ = true;
    bool surroundSuppression_ = true;

    float angularCosThreshold_ = 0.45f;
    float surroundStrength_ = 0.24f;
    float phaseBlendWeight_ = 0.28f;

    int32_t maxGapLength_ = 3;
    int32_t minEdgeLength_ = 0;
    float highPercentile_ = 0.85f;
    float lowToHighRatio_ = 0.36f;

    // Last-frame telemetry
    float lastNoiseStd_ = 0.0f;
    float lastEdgeDensity_ = 0.0f;
    float lastEffectiveSigma_ = 1.0f;
    float lastEffectiveHighPercentile_ = 0.85f;
    float lastFilterNoiseGain_ = 0.5f;

    // Lazy adaptive SNR state for on-demand bridge evaluation
    int32_t lazyCoreR_ = 0;
    int32_t lazyLocalR_ = 0;
    int32_t lazyOccR_ = 0;
    float lazyNoiseFloorSq_ = 0.0f;
    bool lazySpatialActive_ = false;

    // Allocation tracking
    size_t allocatedSize_ = 0;
    size_t allocatedIntegralSize_ = 0;
    size_t allocatedBitImageBytes_ = 0;
    bool ridgeBuffersAllocated_ = false;
    bool coarseBuffersAllocated_ = false;

    // 64-byte aligned SoA working buffers
    AlignedBuffer<uint32_t> fallbackPixelBuf_;
    AlignedBuffer<int32_t> lumBuf_;
    AlignedBuffer<int32_t> channelBuf_;
    AlignedBuffer<int32_t> stackBuf_;
    AlignedBuffer<int32_t> compBuf_;
    AlignedBuffer<uint8_t> flatMapBuf_;
    AlignedBuffer<uint8_t> visitedBuf_;
    AlignedBuffer<uint64_t> edgeBitsetBuf_;
    AlignedBuffer<uint8_t> bitImageBuf_;

    AlignedBuffer<float> dirXBuf_;
    AlignedBuffer<float> dirYBuf_;
    AlignedBuffer<float> rawMagBuf_;
    AlignedBuffer<float> nmsMagBuf_;
    AlignedBuffer<float> subPixOffsetBuf_;
    AlignedBuffer<float> workBufA_;
    AlignedBuffer<float> workBufB_;
    AlignedBuffer<float> phaseBuf_;

    AlignedBuffer<float> coarseDirXBuf_;
    AlignedBuffer<float> coarseDirYBuf_;
    AlignedBuffer<float> coarseNmsBuf_;

    AlignedBuffer<float> ridgeSmoothBuf_;
    AlignedBuffer<float> ridgeRxBuf_;
    AlignedBuffer<float> ridgeRyBuf_;
    AlignedBuffer<float> ridgeRxxBuf_;
    AlignedBuffer<float> ridgeRyyBuf_;
    AlignedBuffer<float> ridgeRxyBuf_;

    AlignedBuffer<int64_t> lumIntegralBuf_;
    AlignedBuffer<float> energyIntegralA_;
    AlignedBuffer<float> energyIntegralClipped_;
    AlignedBuffer<float> energyIntegralB_;
    AlignedBuffer<float> energyIntegralC_;
    AlignedBuffer<int32_t> activeCountIntegral_;

    // Fixed-size stack-resident kernel and histogram buffers (cache-line aligned)
    alignas(64) std::array<float, 64> gKernelBuf_{};
    alignas(64) std::array<float, 64> d1KernelBuf_{};
    alignas(64) std::array<float, 64> d2KernelBuf_{};

    alignas(64) std::array<float, 64> coarseGKernelBuf_{};
    alignas(64) std::array<float, 64> coarseD1KernelBuf_{};
    alignas(64) std::array<float, 64> coarseD2DummyBuf_{};

    alignas(64) std::array<int32_t, 2049> lapHistBuf_{};
    alignas(64) std::array<int32_t, 512> gradHistBuf_{};
    alignas(64) std::array<int32_t, 1024> otsuHist1024_{};

    // Endpoint linking buffers
    AlignedBuffer<int32_t> endXBuf_;
    AlignedBuffer<int32_t> endYBuf_;
    AlignedBuffer<int32_t> backXBuf_;
    AlignedBuffer<int32_t> backYBuf_;
    AlignedBuffer<int32_t> endDirXBuf_;
    AlignedBuffer<int32_t> endDirYBuf_;
    AlignedBuffer<int32_t> bridgePixelsBuf_;
};

} // namespace vision::processing