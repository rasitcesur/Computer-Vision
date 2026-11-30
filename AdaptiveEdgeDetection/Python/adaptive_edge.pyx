# distutils: language = c++
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True

from libc.stdint cimport uint8_t, int32_t
from libcpp cimport bool as cbool
import numpy as np
import weakref
cimport numpy as cnp

cnp.import_array()

cdef extern from "AdaptiveEdgeDetection.h" namespace "vision::processing":
    cdef cppclass PixelFormat:
        pass

    PixelFormat PIXEL_GRAY8 "vision::processing::PixelFormat::Gray8"
    PixelFormat PIXEL_RGB24 "vision::processing::PixelFormat::Rgb24"
    PixelFormat PIXEL_BGR24 "vision::processing::PixelFormat::Bgr24"
    PixelFormat PIXEL_ARGB32 "vision::processing::PixelFormat::Argb32"
    PixelFormat PIXEL_ABGR32 "vision::processing::PixelFormat::Abgr32"
    PixelFormat PIXEL_RGBA32 "vision::processing::PixelFormat::Rgba32"
    PixelFormat PIXEL_BGRA32 "vision::processing::PixelFormat::Bgra32"

    cdef struct ImageView:
        const uint8_t* data
        int32_t width
        int32_t height
        int32_t strideBytes
        PixelFormat format

    cdef struct BitImageView:
        const uint8_t* data
        int32_t width
        int32_t height
        int32_t rowBytes
        size_t totalBytes

    cdef cppclass AdaptiveEdgeDetection:
        AdaptiveEdgeDetection() noexcept
        BitImageView applyCanny(const ImageView& source) except +
        float getSubPixelX(int32_t x, int32_t y) noexcept nogil
        float getSubPixelY(int32_t x, int32_t y) noexcept nogil
        const uint8_t* getFlatEdgeMap() noexcept nogil

        void setThreshold(int32_t value) noexcept
        int32_t getThreshold() noexcept
        void setWidGaussianKernel(int32_t value) noexcept
        int32_t getWidGaussianKernel() noexcept
        void setThreshold1(int32_t value) noexcept
        int32_t getThreshold1() noexcept
        void setThreshold2(int32_t value) noexcept
        int32_t getThreshold2() noexcept
        void setSigma(float value) noexcept
        float getSigma() noexcept

        void setAutoSigma(cbool enabled) noexcept
        cbool isAutoSigma() noexcept
        void setAutoThreshold(cbool enabled) noexcept
        cbool isAutoThreshold() noexcept
        void setAutoHighPercentile(cbool enabled) noexcept
        cbool isAutoHighPercentile() noexcept
        void setUseOtsuThreshold(cbool enabled) noexcept
        cbool isUseOtsuThreshold() noexcept
        void setSpatialAdaptation(cbool enabled) noexcept
        cbool isSpatialAdaptation() noexcept
        void setColorEdges(cbool enabled) noexcept
        cbool isColorEdges() noexcept
        void setSpeckleFilter(cbool enabled) noexcept
        cbool isSpeckleFilter() noexcept
        void setGapLinking(cbool enabled) noexcept
        cbool isGapLinking() noexcept
        void setTJunctionSnapping(cbool enabled) noexcept
        cbool isTJunctionSnapping() noexcept
        void setTopologicalThinning(cbool enabled) noexcept
        cbool isTopologicalThinning() noexcept
        void setCoarseMistySupport(cbool enabled) noexcept
        cbool isCoarseMistySupport() noexcept
        void setRidgeDetection(cbool enabled) noexcept
        cbool isRidgeDetection() noexcept
        void setAngularHysteresis(cbool enabled) noexcept
        cbool isAngularHysteresis() noexcept
        void setPhaseCongruencyFusion(cbool enabled) noexcept
        cbool isPhaseCongruencyFusion() noexcept
        void setSurroundSuppression(cbool enabled) noexcept
        cbool isSurroundSuppression() noexcept

        void setAngularCosThreshold(float value) noexcept
        float getAngularCosThreshold() noexcept
        void setSurroundStrength(float value) noexcept
        float getSurroundStrength() noexcept
        void setPhaseBlendWeight(float value) noexcept
        float getPhaseBlendWeight() noexcept
        void setMaxGapLength(int32_t value) noexcept
        int32_t getMaxGapLength() noexcept
        void setMinEdgeLength(int32_t value) noexcept
        int32_t getMinEdgeLength() noexcept
        void setHighPercentile(float value) noexcept
        float getHighPercentile() noexcept
        void setLowToHighRatio(float value) noexcept
        float getLowToHighRatio() noexcept

        float getLastNoiseStd() noexcept
        float getLastEdgeDensity() noexcept
        float getLastEffectiveSigma() noexcept
        float getLastEffectiveHighPercentile() noexcept


cdef class PyAdaptiveEdgeDetection:
    """Zero-copy Python/Cython wrapper for the C++ AdaptiveEdgeDetection engine."""
    cdef AdaptiveEdgeDetection* _engine
    cdef int32_t _lastWidth
    cdef int32_t _lastHeight
    cdef object _borrowed

    def __cinit__(self):
        self._engine = new AdaptiveEdgeDetection()
        self._lastWidth = 0
        self._lastHeight = 0
        self._borrowed = None

    def __dealloc__(self):
        if self._engine != NULL:
            del self._engine
            self._engine = NULL

    def applyCanny(self, cnp.ndarray image, str colorOrder="BGR", cbool returnBitPacked=False, cbool copy=True):
        """
        Executes the edge detection pipeline on a contiguous uint8 NumPy array.

        Args:
            image: 2D (H, W) grayscale or 3D (H, W, 3|4) uint8 NumPy array.
            colorOrder: Channel order for 3/4-channel images ('BGR', 'RGB', 'BGRA', 'RGBA', 'ARGB', 'ABGR').
            returnBitPacked: If True, returns 1-bit MSB-first packed (H, rowBytes) uint8 array.
                             If False, returns (H, W) uint8 array with values 0 or 1.
            copy: True (default) returns an owned snapshot. False returns a read-only
                  borrowed view; release it and its slices before calling again.
        """
        if self._borrowed is not None and self._borrowed() is not None:
            raise RuntimeError("Release the previous borrowed edge map before reusing the detector.")
        if image.dtype != np.uint8:
            raise ValueError("Input image must have dtype uint8.")

        if image.ndim not in (2, 3):
            raise ValueError("Input image must be 2D (H, W) or 3D (H, W, C).")
        if image.shape[0] > 65535 or image.shape[1] > 65535:
            raise ValueError("Image dimensions exceed the native coordinate range.")
        cdef cnp.ndarray contig = np.ascontiguousarray(image)
        cdef ImageView view
        cdef int ndim = contig.ndim

        if ndim == 2:
            view.height = <int32_t>contig.shape[0]
            view.width = <int32_t>contig.shape[1]
            view.strideBytes = <int32_t>contig.strides[0]
            view.format = PIXEL_GRAY8
        elif ndim == 3:
            view.height = <int32_t>contig.shape[0]
            view.width = <int32_t>contig.shape[1]
            view.strideBytes = <int32_t>contig.strides[0]
            if contig.shape[2] == 3:
                if colorOrder.upper() not in ("RGB", "BGR"):
                    raise ValueError("3-channel image requires RGB or BGR.")
                view.format = PIXEL_RGB24 if colorOrder.upper() == "RGB" else PIXEL_BGR24
            elif contig.shape[2] == 4:
                order = colorOrder.upper()
                if order == "RGBA":
                    view.format = PIXEL_RGBA32
                elif order == "ARGB":
                    view.format = PIXEL_ARGB32
                elif order == "ABGR":
                    view.format = PIXEL_ABGR32
                elif order in ("BGRA", "BGR"):
                    view.format = PIXEL_BGRA32
                else:
                    raise ValueError("4-channel image requires RGBA, ARGB, ABGR or BGRA.")
            else:
                raise ValueError("3D image must have 3 or 4 channels.")
        else:
            raise ValueError("Input image must be 2D (H, W) or 3D (H, W, C).")

        view.data = <const uint8_t*>cnp.PyArray_DATA(contig)
        self._lastWidth = view.width
        self._lastHeight = view.height

        cdef BitImageView bitResult
        bitResult = self._engine.applyCanny(view)

        if bitResult.data == NULL or bitResult.height == 0:
            return np.empty((0, 0), dtype=np.uint8)

        cdef cnp.npy_intp dims[2]
        cdef const uint8_t* ptr
        cdef cnp.ndarray result
        dims[0] = bitResult.height
        if returnBitPacked:
            dims[1] = bitResult.rowBytes
            ptr = bitResult.data
        else:
            dims[1] = bitResult.width
            ptr = self._engine.getFlatEdgeMap()
        result = cnp.PyArray_SimpleNewFromData(2, dims, cnp.NPY_UINT8, <void*>ptr)
        if copy:
            return result.copy()
        cnp.set_array_base(result, self)
        result.setflags(write=False)
        self._borrowed = weakref.ref(result)
        return result

    def getSubPixelX(self, int32_t x, int32_t y) -> float:
        return self._engine.getSubPixelX(x, y)

    def getSubPixelY(self, int32_t x, int32_t y) -> float:
        return self._engine.getSubPixelY(x, y)

    # Configuration properties
    @property
    def sigma(self) -> float:
        return self._engine.getSigma()

    @sigma.setter
    def sigma(self, float val):
        self._engine.setSigma(val)

    @property
    def autoSigma(self) -> bool:
        return self._engine.isAutoSigma()

    @autoSigma.setter
    def autoSigma(self, cbool val):
        self._engine.setAutoSigma(val)

    @property
    def autoThreshold(self) -> bool:
        return self._engine.isAutoThreshold()

    @autoThreshold.setter
    def autoThreshold(self, cbool val):
        self._engine.setAutoThreshold(val)

    @property
    def spatialAdaptation(self) -> bool:
        return self._engine.isSpatialAdaptation()

    @spatialAdaptation.setter
    def spatialAdaptation(self, cbool val):
        self._engine.setSpatialAdaptation(val)

    @property
    def tJunctionSnapping(self) -> bool:
        return self._engine.isTJunctionSnapping()

    @tJunctionSnapping.setter
    def tJunctionSnapping(self, cbool val):
        self._engine.setTJunctionSnapping(val)

    @property
    def topologicalThinning(self) -> bool:
        return self._engine.isTopologicalThinning()

    @topologicalThinning.setter
    def topologicalThinning(self, cbool val):
        self._engine.setTopologicalThinning(val)

    @property
    def coarseMistySupport(self) -> bool:
        return self._engine.isCoarseMistySupport()

    @coarseMistySupport.setter
    def coarseMistySupport(self, cbool val):
        self._engine.setCoarseMistySupport(val)

    @property
    def ridgeDetection(self) -> bool:
        return self._engine.isRidgeDetection()

    @ridgeDetection.setter
    def ridgeDetection(self, cbool val):
        self._engine.setRidgeDetection(val)

    @property
    def maxGapLength(self) -> int:
        return self._engine.getMaxGapLength()

    @maxGapLength.setter
    def maxGapLength(self, int32_t val):
        self._engine.setMaxGapLength(val)

    # Telemetry properties
    @property
    def lastNoiseStd(self) -> float:
        return self._engine.getLastNoiseStd()

    @property
    def lastEffectiveSigma(self) -> float:
        return self._engine.getLastEffectiveSigma()

    @property
    def lastEdgeDensity(self) -> float:
        return self._engine.getLastEdgeDensity()