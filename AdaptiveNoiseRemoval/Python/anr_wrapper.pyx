# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True

from libc.stdint cimport uint8_t, uint16_t
from libc.stddef cimport size_t
from libc.string cimport memcpy
from libcpp cimport bool
from libcpp.vector cimport vector
from libcpp.utility cimport move

import numpy as np
cimport numpy as cnp

cnp.import_array()


cdef extern from "AdaptiveNoiseRemoval.h" namespace "anr":
    cdef cppclass AlignedBuffer:
        float* data
        size_t size
        size_t capacity

    cdef cppclass ImageView[T]:
        const T* data
        int width
        int height
        int channels
        int stride_elems

    cdef cppclass PlanarImage:
        int width
        int height
        int channels
        vector[AlignedBuffer] planes

    cdef cppclass NoiseEstimationConfig:
        bool enable_multiscale_correlation
        bool enable_poisson_gaussian
        int local_window_radius

    cdef cppclass StructuralConfig:
        bool use_proxy_preclean
        float weight_edge
        float weight_texture
        float weight_ridge

    cdef cppclass RollbackConfig:
        bool enabled
        int window_radius
        float tau_grad
        float tau_auto
        float c_grad
        float c_auto
        float max_rollback_gamma
        float sharpness_exp_p
        int max_iterations
        float stop_leakage_ratio

    cdef cppclass EnhancementConfig:
        bool enable_noise_aware_clahe
        float clahe_max_clip_limit
        float clahe_noise_sensitivity_k
        bool enable_adaptive_sharpening
        float sharpening_max_gain
        bool clamp_local_extrema

    cdef cppclass Config:
        bool process_in_ycbcr
        float chroma_smoothing_boost
        bool export_diagnostic_maps
        NoiseEstimationConfig noise
        StructuralConfig structure
        RollbackConfig rollback
        EnhancementConfig enhancement

    cdef cppclass ConfidenceMaps:
        AlignedBuffer noise
        AlignedBuffer edge
        AlignedBuffer texture
        AlignedBuffer ridge
        AlignedBuffer impulse_mask

    cdef cppclass ImageAnalysisCore:
        int width
        int height
        bool is_populated
        float global_sigma_n
        float poisson_a
        float gaussian_b
        float baseline_autocorr_rho0

    cdef cppclass Diagnostics:
        float estimated_global_sigma
        float poisson_a
        float gaussian_b
        float baseline_autocorr_rho0
        float impulse_pixel_ratio
        float rollback_pixel_ratio
        int iterations_executed
        double elapsed_ms

    cdef cppclass Result:
        PlanarImage denoised
        Diagnostics diagnostics
        AlignedBuffer noise_map
        AlignedBuffer rollback_beta_map
        ConfidenceMaps confidence_maps

    cdef cppclass CppANR "anr::AdaptiveNoiseRemoval":
        CppANR(const Config& config) except +
        void setConfig(const Config& config)
        Result process(const ImageView[uint8_t]& input) nogil
        Result process(const ImageView[uint16_t]& input, uint16_t max_value) nogil
        Result process(const ImageView[float]& input) nogil
        Result processWithCore(const ImageView[float]& input, ImageAnalysisCore& shared_core) nogil
        void analyzeOnly(const ImageView[float]& input, ImageAnalysisCore& core) nogil


cdef cnp.ndarray[cnp.float32_t, ndim=2] _buffer_to_2d(const AlignedBuffer& buf, int h, int w):
    cdef cnp.ndarray[cnp.float32_t, ndim=2] out = np.empty((h, w), dtype=np.float32)
    if buf.data != NULL and buf.size >= <size_t>(h * w):
        memcpy(<void*>out.data, <const void*>buf.data, <size_t>(h * w) * sizeof(float))
    return out


cdef object _planar_to_numpy(const PlanarImage& img):
    cdef int h = img.height
    cdef int w = img.width
    cdef int c = img.channels
    cdef int y, x
    cdef size_t off
    cdef const float* p0
    cdef const float* p1
    cdef const float* p2
    cdef float[:, :, :] out3_view

    if c == 1:
        return _buffer_to_2d(img.planes[0], h, w)

    cdef cnp.ndarray[cnp.float32_t, ndim=3] out3 = np.empty((h, w, c), dtype=np.float32)
    out3_view = out3
    p0 = img.planes[0].data
    p1 = img.planes[1].data
    p2 = img.planes[2].data

    with nogil:
        for y in range(h):
            off = <size_t>y * <size_t>w
            for x in range(w):
                out3_view[y, x, 0] = p0[off + x]
                out3_view[y, x, 1] = p1[off + x]
                out3_view[y, x, 2] = p2[off + x]
    return out3


cdef dict _pack_result(const Result& res, bool export_maps):
    cdef dict diag = {
        "estimated_global_sigma": res.diagnostics.estimated_global_sigma,
        "poisson_a": res.diagnostics.poisson_a,
        "gaussian_b": res.diagnostics.gaussian_b,
        "baseline_autocorr_rho0": res.diagnostics.baseline_autocorr_rho0,
        "impulse_pixel_ratio": res.diagnostics.impulse_pixel_ratio,
        "rollback_pixel_ratio": res.diagnostics.rollback_pixel_ratio,
        "iterations_executed": res.diagnostics.iterations_executed,
        "elapsed_ms": res.diagnostics.elapsed_ms,
    }
    cdef dict output = {
        "denoised": _planar_to_numpy(res.denoised),
        "diagnostics": diag,
    }
    cdef int h = res.denoised.height
    cdef int w = res.denoised.width

    if export_maps:
        output["noise_map"] = _buffer_to_2d(res.noise_map, h, w)
        output["rollback_beta_map"] = _buffer_to_2d(res.rollback_beta_map, h, w)
        output["confidence_maps"] = {
            "noise": _buffer_to_2d(res.confidence_maps.noise, h, w),
            "edge": _buffer_to_2d(res.confidence_maps.edge, h, w),
            "texture": _buffer_to_2d(res.confidence_maps.texture, h, w),
            "ridge": _buffer_to_2d(res.confidence_maps.ridge, h, w),
            "impulse_mask": _buffer_to_2d(res.confidence_maps.impulse_mask, h, w),
        }
    return output


cdef class PyImageAnalysisCore:
    """Shared analysis core reusable between AED and ANR."""
    cdef ImageAnalysisCore _core

    @property
    def is_populated(self):
        return self._core.is_populated

    @property
    def global_sigma_n(self):
        return self._core.global_sigma_n

    @property
    def poisson_a(self):
        return self._core.poisson_a

    @property
    def gaussian_b(self):
        return self._core.gaussian_b

    def reset(self):
        self._core.is_populated = False


cdef class AdaptiveNoiseRemoval:
    """High-performance Python interface wrapping the C++ AVX2 core."""
    cdef CppANR* _ptr
    cdef Config _cfg

    def __cinit__(
        self,
        bool process_in_ycbcr=True,
        float chroma_smoothing_boost=1.25,
        bool export_diagnostic_maps=False,
        bool enable_multiscale_correlation=True,
        bool enable_poisson_gaussian=True,
        bool use_proxy_preclean=True,
        bool rollback_enabled=True,
        int max_iterations=2,
        bool enable_noise_aware_clahe=False,
        bool enable_adaptive_sharpening=False,
    ):
        self._cfg.process_in_ycbcr = process_in_ycbcr
        self._cfg.chroma_smoothing_boost = chroma_smoothing_boost
        self._cfg.export_diagnostic_maps = export_diagnostic_maps

        self._cfg.noise.enable_multiscale_correlation = enable_multiscale_correlation
        self._cfg.noise.enable_poisson_gaussian = enable_poisson_gaussian

        self._cfg.structure.use_proxy_preclean = use_proxy_preclean

        self._cfg.rollback.enabled = rollback_enabled
        self._cfg.rollback.max_iterations = max_iterations

        self._cfg.enhancement.enable_noise_aware_clahe = enable_noise_aware_clahe
        self._cfg.enhancement.enable_adaptive_sharpening = enable_adaptive_sharpening

        self._ptr = new CppANR(self._cfg)

    def __dealloc__(self):
        if self._ptr != NULL:
            del self._ptr
            self._ptr = NULL

    def process(self, object image, uint16_t max_u16=65535):
        """Process a uint8, uint16, or float32 NumPy image of shape (H, W) or (H, W, 3)."""
        arr = np.ascontiguousarray(image)
        if arr.ndim not in (2, 3):
            raise ValueError("Image must be 2D (H, W) or 3D (H, W, 3).")

        cdef int h = <int>arr.shape[0]
        cdef int w = <int>arr.shape[1]
        cdef int c = 1 if arr.ndim == 2 else <int>arr.shape[2]
        if c not in (1, 3):
            raise ValueError("Only 1-channel (grayscale) or 3-channel (RGB) input is supported.")

        cdef ImageView[uint8_t] view_u8
        cdef ImageView[uint16_t] view_u16
        cdef ImageView[float] view_f32
        cdef Result res

        if arr.dtype == np.uint8:
            view_u8.data = <const uint8_t*>cnp.PyArray_DATA(arr)
            view_u8.width = w
            view_u8.height = h
            view_u8.channels = c
            view_u8.stride_elems = 0
            with nogil:
                res = move(self._ptr.process(view_u8))
        elif arr.dtype == np.uint16:
            view_u16.data = <const uint16_t*>cnp.PyArray_DATA(arr)
            view_u16.width = w
            view_u16.height = h
            view_u16.channels = c
            view_u16.stride_elems = 0
            with nogil:
                res = move(self._ptr.process(view_u16, max_u16))
        elif arr.dtype == np.float32:
            view_f32.data = <const float*>cnp.PyArray_DATA(arr)
            view_f32.width = w
            view_f32.height = h
            view_f32.channels = c
            view_f32.stride_elems = 0
            with nogil:
                res = move(self._ptr.process(view_f32))
        else:
            raise TypeError("Desteklenen tipler: uint8, uint16, float32")

        return _pack_result(res, self._cfg.export_diagnostic_maps)

    def process_with_core(self, object image, PyImageAnalysisCore core):
        """Process a float32 image using a shared ImageAnalysisCore instance."""
        arr = np.ascontiguousarray(image, dtype=np.float32)
        cdef int h = <int>arr.shape[0]
        cdef int w = <int>arr.shape[1]
        cdef int c = 1 if arr.ndim == 2 else <int>arr.shape[2]

        cdef ImageView[float] view_f32
        view_f32.data = <const float*>cnp.PyArray_DATA(arr)
        view_f32.width = w
        view_f32.height = h
        view_f32.channels = c
        view_f32.stride_elems = 0

        cdef Result res
        with nogil:
            res = move(self._ptr.processWithCore(view_f32, core._core))

        return _pack_result(res, self._cfg.export_diagnostic_maps)