from setuptools import find_packages, setup

setup(
    name="cohortkit",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={
        "cohortkit": [
            "resources/*.json",
            "resources/dictionaries/*.json",
        ],
    },
    include_package_data=True,
    install_requires=[
        "lxml>=4.9.0",
        "numpy>=1.23.0",
        "regex>=2023.0.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "llm": [
            "llama-cpp-python>=0.3.0",
        ],
        "semantic": [
            "sentence-transformers>=2.7.0",
            "scikit-learn>=1.2.0",
        ],
        "eval": [
            "sentence-transformers>=2.7.0",
            "scikit-learn>=1.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "cohortkit-extract=cohortkit.cli:main",
        ],
    },
    python_requires=">=3.8",
)
