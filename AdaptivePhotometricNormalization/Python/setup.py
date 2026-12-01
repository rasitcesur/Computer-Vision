import sys
import numpy as np
from setuptools import Extension, setup
from Cython.Build import cythonize

if sys.platform == "win32":
    extra_compile_args = ["/O2", "/std:c++17", "/EHsc"]
else:
    extra_compile_args = ["-O3", "-std=c++17", "-march=native"]

ext_modules = [
    Extension(
        name="_apn",
        sources=["_apn.pyx", "AdaptivePhotometricNormalization.cpp"],
        include_dirs=[".", np.get_include()],
        language="c++",
        extra_compile_args=extra_compile_args,
    )
]

setup(
    name="zermind-apn",
    version="1.0.0",
    ext_modules=cythonize(ext_modules, compiler_directives={"language_level": "3"}),
)