# Data Drift and Model Decay Demonstrator


[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)


Demonstrator for the Data Drift and Model Decay project

## About

[//]: # (Explain the goals and intended use of the project)


## Installation

[//]: # (Describe how the project can be installed)

### Package Installation

The "Data Drift and Model Decay Demonstrator" project can be installed by first cloning the
repository using git and subsequently installing the `ddmd_demonstrator`
using `pip`. The command `pip install -e .` creates an "editable" installation.

```bash
git clone https://gitlab.fhnw.ch/ml/projects/deepsignature/ddmd-demonstrator.git
cd ddmd-demonstrator
pip install -e .
```

### Development Dependencies
If you intend to contribute to Data Drift and Model Decay Demonstrator consider also installing
the development dependencies using the following commands:

```bash
cd ddmd-demonstrator
pip install -e .'[dev]'
```

This project uses `pre-commit` to check code style before creating a commit. To install
the pre-commit hooks on your machine use the following command in the root directory of
the project:
```bash
pre-commit install
```

## Repository Structure

```
├── .gitlab-ci.yml                            Gitlab CI configuration file
├── .pre-commit-config.yaml                   Pre-commit hook configuration
├── Readme.md                                 Top-level README for developers using this project
├── data                                      
│   ├── external/                             Data from third party sources
│   ├── interim/                              Intermediate data that has been transformed
│   ├── processed/                            The final, cannonical data sets for modelling
│   └── raw/                                  The original, immutable data dump
├── docs                                      Sphinx documentation for the package
│   ├── Makefile                              Makefile to build documentation
│   ├── make.bat                              Windows wrapper for make
│   └── source                                Source files for documentation
│       ├── Readme.rst                        Sphinx documentation README for developers
│       ├── build/                            Generated documentation
│       ├── conf.py                           Sphinx config file
│       └── index.rst                         Top level documentation source
├── models/                                   Trained and serialized models, model predictions, or model summaries
├── notebooks/                                Directory for jupyter notebooks
├── pyproject.toml                            Configuration file for package configuration as well as tools
├── references/                               Data dictionaries, manuals, and all other explanatory materials.
├── reports                                   Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures/                              Generated graphics and figures to be used in reporting
├── setup.py                                  Installation information for pip
├── src                                       
│   └── ddmd_demonstrator                     Package source code
│       ├── __init__.py                       Makes ddmd_demonstrator a Python module
│       ├── main.py                           
│       └── py.typed                          Marker file to mark project as typed (for mypy)
└── test                                      Automated tests (unittests, integration tests, etc.)
    └── test_main.py                          
```

## Usage

[//]: # (TODO: Show example useage of the project)


## Documentation
The full documentation of this project can be found on 
[gitlab pages](https://ml.pages.fhnw.ch/projects/ddmd-demonstrator.git).