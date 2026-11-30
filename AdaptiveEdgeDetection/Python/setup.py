import sys
import numpy as np
from setuptools import Extension, setup
from Cython.Build import cythonize

if sys.platform == "win32":
    compileArgs = ["/std:c++17", "/O2", "/Oi", "/Ot", "/DNDEBUG", "/fp:strict"]
    linkArgs = []
else:
    compileArgs = [
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-ffp-contract=off",
    ]
    linkArgs = []

extensions = [
    Extension(
        name="adaptive_edge",
        sources=["adaptive_edge.pyx", "AdaptiveEdgeDetection.cpp"],
        include_dirs=[np.get_include(), "."],
        depends=["../C++/AdaptiveEdgeDetection.h", "../C++/AdaptiveEdgeDetection.cpp"],
        language="c++",
        extra_compile_args=compileArgs,
        extra_link_args=linkArgs,
    )
]

setup(
    name="adaptive_edge",
    version="1.0.0",
    ext_modules=cythonize(extensions, compiler_directives={"language_level": "3"}),
)