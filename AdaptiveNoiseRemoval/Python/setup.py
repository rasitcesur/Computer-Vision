import sys
import numpy as np
from setuptools import Extension, setup
from Cython.Build import cythonize

if sys.platform == "win32":
    compile_args = ["/std:c++17", "/O2", "/arch:AVX2", "/EHsc"]
else:
    compile_args = ["-std=c++17", "-O3", "-mavx2", "-mfma"]

extensions = [
    Extension(
        name="anr_wrapper",
    version="1.0.0",
        sources=["anr_wrapper.pyx", "AdaptiveNoiseRemoval.cpp"],
        include_dirs=[".", np.get_include()],
        language="c++",
        extra_compile_args=compile_args,
    )
]

setup(
    name="anr_wrapper",
    version="1.0.0",
    ext_modules=cythonize(extensions, compiler_directives={"language_level": "3"}),
)