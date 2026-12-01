# distutils: language = c++
# cython: language_level = 3
# cython: boundscheck = False
# cython: wraparound = False
# cython: cdivision = True

from libc.stdint cimport uint8_t
from libcpp.vector cimport vector
from libc.stddef cimport size_t

cdef extern from "<array>" namespace "std":
    cdef cppclass Float3 "std::array<float, 3>":
        float& operator[](size_t)
import numpy as np
cimport numpy as cnp

cnp.import_array()

cdef extern from "AdaptivePhotometricNormalization.hpp" namespace "zermind::apn":
    cdef struct CppApnConfig "zermind::apn::ApnConfig":
        float max_shadow_gain
        float max_polarizer_strength
        float min_transmission
        float min_target_linear_luminance
        float bright_attenuation_strength
        float bright_detail_boost
        float transition_chroma_damping
        float max_hue_drift_deg
        int fgs_iterations

    cdef struct CppApnResult "zermind::apn::ApnResult":
        int width
        int height
        int channels
        vector[uint8_t] normalized_image
        vector[float] illumination_map
        vector[float] transmission_map
        vector[float] gain_map
        vector[float] rollback_alpha_map
        vector[uint8_t] status_bitmask
        vector[uint8_t] validity_class
        float estimated_sigma
        Float3 estimated_illuminant
        Float3 estimated_airlight
        float applied_polarizer_strength

    cdef cppclass CppAPN "zermind::apn::AdaptivePhotometricNormalization":
        CppAPN() except +
        CppAPN(const CppApnConfig& config) except +
        void normalize(const uint8_t* input_buf,
                       uint8_t* output_buf,
                       int width,
                       int height,
                       int channels) except + nogil
        CppApnResult normalizeWithDiagnostics(const uint8_t* input_buf,
                                              int width,
                                              int height,
                                              int channels) except + nogil
        @staticmethod
        void printDiagnostics(const CppApnResult& res) nogil


cdef class ApnConfig:
    """APN v1.0.0 physical safety configuration."""
    cdef CppApnConfig _cfg

    def __cinit__(self,
                  float max_shadow_gain=4.0,
                  float max_polarizer_strength=0.22,
                  float min_transmission=0.65,
                  float min_target_linear_luminance=0.14,
                  float bright_attenuation_strength=0.14,
                  float bright_detail_boost=0.12,
                  float transition_chroma_damping=0.25,
                  float max_hue_drift_deg=12.0,
                  int fgs_iterations=3):
        self._cfg.max_shadow_gain = max_shadow_gain
        self._cfg.max_polarizer_strength = max_polarizer_strength
        self._cfg.min_transmission = min_transmission
        self._cfg.min_target_linear_luminance = min_target_linear_luminance
        self._cfg.bright_attenuation_strength = bright_attenuation_strength
        self._cfg.bright_detail_boost = bright_detail_boost
        self._cfg.transition_chroma_damping = transition_chroma_damping
        self._cfg.max_hue_drift_deg = max_hue_drift_deg
        self._cfg.fgs_iterations = fgs_iterations

    @property
    def max_shadow_gain(self):
        return self._cfg.max_shadow_gain

    @max_shadow_gain.setter
    def max_shadow_gain(self, float v):
        self._cfg.max_shadow_gain = v

    @property
    def max_polarizer_strength(self):
        return self._cfg.max_polarizer_strength

    @max_polarizer_strength.setter
    def max_polarizer_strength(self, float v):
        self._cfg.max_polarizer_strength = v

    @property
    def min_transmission(self):
        return self._cfg.min_transmission

    @min_transmission.setter
    def min_transmission(self, float v):
        self._cfg.min_transmission = v

    @property
    def min_target_linear_luminance(self):
        return self._cfg.min_target_linear_luminance

    @min_target_linear_luminance.setter
    def min_target_linear_luminance(self, float v):
        self._cfg.min_target_linear_luminance = v

    @property
    def bright_attenuation_strength(self):
        return self._cfg.bright_attenuation_strength

    @bright_attenuation_strength.setter
    def bright_attenuation_strength(self, float v):
        self._cfg.bright_attenuation_strength = v

    @property
    def bright_detail_boost(self):
        return self._cfg.bright_detail_boost

    @bright_detail_boost.setter
    def bright_detail_boost(self, float v):
        self._cfg.bright_detail_boost = v

    @property
    def transition_chroma_damping(self):
        return self._cfg.transition_chroma_damping

    @transition_chroma_damping.setter
    def transition_chroma_damping(self, float v):
        self._cfg.transition_chroma_damping = v

    @property
    def max_hue_drift_deg(self):
        return self._cfg.max_hue_drift_deg

    @max_hue_drift_deg.setter
    def max_hue_drift_deg(self, float v):
        self._cfg.max_hue_drift_deg = v

    @property
    def fgs_iterations(self):
        return self._cfg.fgs_iterations

    @fgs_iterations.setter
    def fgs_iterations(self, int v):
        self._cfg.fgs_iterations = v


cdef class AdaptivePhotometricNormalization:
    """High-performance Python interface to the APN v1.0.0 C++17 core."""
    cdef CppAPN* _engine

    def __cinit__(self, ApnConfig config=None):
        if config is None:
            self._engine = new CppAPN()
        else:
            self._engine = new CppAPN(config._cfg)

    def __dealloc__(self):
        if self._engine != NULL:
            del self._engine
            self._engine = NULL

    def normalize(self, cnp.ndarray image):
        """
        Normalize a uint8 RGB/RGBA array of shape (H, W, 3) or (H, W, 4).
        Runs with the GIL released.
        """
        cdef cnp.ndarray[uint8_t, ndim=3, mode="c"] img = np.ascontiguousarray(image, dtype=np.uint8)
        cdef int h = img.shape[0]
        cdef int w = img.shape[1]
        cdef int c = img.shape[2]

        if c != 3 and c != 4:
            raise ValueError(f"Expected 3 (RGB) or 4 (RGBA) channels, got {c}.")

        cdef cnp.ndarray[uint8_t, ndim=3, mode="c"] out = np.empty((h, w, c), dtype=np.uint8)
        cdef const uint8_t* in_ptr = &img[0, 0, 0]
        cdef uint8_t* out_ptr = &out[0, 0, 0]

        with nogil:
            self._engine.normalize(in_ptr, out_ptr, w, h, c)

        return out

    def normalize_with_diagnostics(self, cnp.ndarray image, bint print_summary=False):
        """
        Return the normalized image and all physical maps as a dictionary.
        """
        cdef cnp.ndarray[uint8_t, ndim=3, mode="c"] img = np.ascontiguousarray(image, dtype=np.uint8)
        cdef int h = img.shape[0]
        cdef int w = img.shape[1]
        cdef int c = img.shape[2]

        if c != 3 and c != 4:
            raise ValueError(f"Expected 3 (RGB) or 4 (RGBA) channels, got {c}.")

        cdef const uint8_t* in_ptr = &img[0, 0, 0]
        cdef CppApnResult res

        with nogil:
            res = self._engine.normalizeWithDiagnostics(in_ptr, w, h, c)
            if print_summary:
                CppAPN.printDiagnostics(res)

        cdef cnp.ndarray[uint8_t, ndim=3] out_img = np.empty((h, w, c), dtype=np.uint8)
        cdef cnp.ndarray[float, ndim=2] illum_map = np.empty((h, w), dtype=np.float32)
        cdef cnp.ndarray[float, ndim=2] trans_map = np.empty((h, w), dtype=np.float32)
        cdef cnp.ndarray[float, ndim=2] gain_map = np.empty((h, w), dtype=np.float32)
        cdef cnp.ndarray[float, ndim=2] alpha_map = np.empty((h, w), dtype=np.float32)
        cdef cnp.ndarray[uint8_t, ndim=2] bitmask = np.empty((h, w), dtype=np.uint8)
        cdef cnp.ndarray[uint8_t, ndim=2] validity = np.empty((h, w), dtype=np.uint8)

        out_img[...] = np.asarray(<uint8_t[:h*w*c]> res.normalized_image.data()).reshape((h, w, c))
        illum_map[...] = np.asarray(<float[:h*w]> res.illumination_map.data()).reshape((h, w))
        trans_map[...] = np.asarray(<float[:h*w]> res.transmission_map.data()).reshape((h, w))
        gain_map[...] = np.asarray(<float[:h*w]> res.gain_map.data()).reshape((h, w))
        alpha_map[...] = np.asarray(<float[:h*w]> res.rollback_alpha_map.data()).reshape((h, w))
        bitmask[...] = np.asarray(<uint8_t[:h*w]> res.status_bitmask.data()).reshape((h, w))
        validity[...] = np.asarray(<uint8_t[:h*w]> res.validity_class.data()).reshape((h, w))

        return {
            "normalized_image": out_img,
            "illumination_map": illum_map,
            "transmission_map": trans_map,
            "gain_map": gain_map,
            "rollback_alpha_map": alpha_map,
            "status_bitmask": bitmask,
            "validity_class": validity,
            "estimated_sigma": res.estimated_sigma,
            "estimated_illuminant": (
                res.estimated_illuminant[0],
                res.estimated_illuminant[1],
                res.estimated_illuminant[2],
            ),
            "estimated_airlight": (
                res.estimated_airlight[0],
                res.estimated_airlight[1],
                res.estimated_airlight[2],
            ),
            "applied_polarizer_strength": res.applied_polarizer_strength,
        }