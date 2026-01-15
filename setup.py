from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "algorithms_cpp",
        ["src/cpp/bind.cpp"]
    ),
]

setup(ext_modules=ext_modules)
