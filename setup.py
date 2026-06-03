from __future__ import annotations

import platform

from setuptools import Extension, find_packages, setup

import pybind11


compile_args = ["-O3", "-std=c++17", "-Wall", "-Wextra"]
if platform.system() == "Windows":
    compile_args = ["/O2", "/std:c++17"]


setup(
    name="fastgrib-tiles",
    version="0.1.0",
    description="Fast targeted GRIB2 JPEG2000 extraction and Web Mercator data tiles",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=[
        "imagecodecs",
        "numpy",
        "Pillow",
        "torch",
    ],
    extras_require={
        "validation": ["pygrib"],
        "build": ["pybind11"],
    },
    ext_modules=[
        Extension(
            "fastgrib_native",
            ["src/fastgrib_tiles/native/fastgrib_native.cpp"],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=compile_args,
        )
    ],
    entry_points={
        "console_scripts": [
            "fastgrib-tiles=fastgrib_tiles.cli.tiles:main",
            "fastgrib-smoke=fastgrib_tiles.cli.smoke:main",
            "fastgrib=fastgrib_tiles.cli:main",
        ]
    },
)
