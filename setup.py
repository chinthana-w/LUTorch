from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="LUTorch",
    version="0.1.0",
    author="Chinthana Wimalasuriya",
    author_email="chinthana.w@siu.edu",
    description="Python Library to Simulate Memristor Crossbar Array Networks, Based on PyTorch",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Jester-2-6/LUTorch",
    packages=find_packages(),
    python_requires=">=3.7",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
