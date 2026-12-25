# Research Reproducibility Guide

## Project

Mango FPO AI Decision Support System — V2

Author: Anuj Goyal
Institution: VIT Bhopal University

## Experimental Environment

- Python 3.14
- macOS / Apple Silicon
- Dependencies recorded in requirements.txt
- MPS used for supported vision feature extraction

## Data Preparation

Refer to docs/DATA_SOURCES.md for dataset origins,
fixed splits and experimental limitations.

Raw datasets must be restored separately using
the documented sources and original local backup.

Do not change the original experimental splits
when reproducing reported results.

## Evaluation Pipeline

The forecasting evaluation compares Persistence,
Linear and Hybrid forecasting models across
1, 3, 5 and 7-day horizons.

The vision evaluation compares HSV with Logistic
Regression against MobileNetV3.

The presence screening model is evaluated separately.

## Regenerating Research Reports

From the project root, activate the environment:

    source .venv/bin/activate

Check dependencies:

    python3 -m pip check

With the original datasets and evaluation artifacts
restored, execute:

    python3 src/v2/vision/research_evaluation.py

The script generates research evaluation tables,
figures and associated provenance records.

## Running the Application

    python3 -m streamlit run app.py

Live deployment:

https://mango-fpo-ai-dss-v2-anuj.streamlit.app

## Verification Record — 25 December 2026

- Recorded research file checksums verified: 8
- Failed or missing recorded files: 0
- Dependency check: passed
- Local and remote V2 commits synchronized
- Cloud forecasting dashboard successfully loaded

Checksum verification establishes file integrity.
It does not establish independent model validity
or full reproducibility on a new environment.

## Important Limitations

The experimental results are exploratory research
findings based on the available datasets.

Independent field evaluation, cloud vision testing,
and fresh-environment reproduction remain pending.

The original datasets, models and reports should
be preserved before performing additional experiments.

