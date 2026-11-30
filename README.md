# fMRI Craving Prediction

Research software for machine-learning-based prediction of subjective craving from task-based fMRI drug cue reactivity data in individuals with methamphetamine use disorder.

## Associated Publication

Mahdavi-Doost et al. (2025). **Craving Prediction From fMRI Drug Cue Reactivity in Methamphetamine Use Disorder: A Parsimonious Neurobiological Model.** *Brain and Behavior*.

DOI: [10.1002/brb3.70991](https://doi.org/10.1002/brb3.70991)

## Overview

This repository provides research code and a modular implementation of computational methods associated with the published study, including:

- Machine-learning-based craving prediction
- Dimensionality reduction using principal component analysis (PCA)
- Comparison of predictive models
- Participant-level cross-validation
- Permutation-based statistical evaluation
- Classification of high and low craving states
- Classification of drug-related and neutral cues
- Model-weight interpretation

## Repository Structure

- `original_scripts/`: Original research and exploratory analysis scripts.
- `src/craving_fmri/`: Reconstructed modular implementation of the computational methods.
- `docs/`: Methodological documentation and correspondence between the publication and software implementation.
- `examples/`: Synthetic datasets and demonstration workflows.
- `tests/`: Automated software tests.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[full]'
python examples/make_synthetic.py
python -m pytest -q
craving-fmri --data examples/synthetic_blocks.csv --task regression --components 4 --output results/demo
craving-fmri --data examples/synthetic_blocks.csv --task compare --quick --folds 5
```

## Input Format

The command-line interface accepts CSV files containing:

- `subject_id`: Participant identifier
- `craving`: Craving rating (1–4)
- `cue_type`: Cue category (0 = neutral, 1 = drug)
- `voxel_0`, `voxel_1`, ...: Neuroimaging features

Each row represents a task block. Blocks should be consistently ordered within each participant for sequence-based permutation analyses.

## Available Analyses

```bash
craving-fmri --data YOUR_DATA.csv --task regression --components 100
craving-fmri --data YOUR_DATA.csv --task compare
craving-fmri --data YOUR_DATA.csv --task permutation --permutations 1000
craving-fmri --data YOUR_DATA.csv --task high_low --components 50
craving-fmri --data YOUR_DATA.csv --task cue --components 100
craving-fmri --data YOUR_DATA.csv --task weights --components 100
```

## Reproducibility and Limitations

This repository includes original research scripts and a reconstructed modular implementation intended to improve accessibility and reuse.

The reconstructed implementation has not been validated to reproduce the exact numerical results reported in the publication. Certain methodological components, including classification threshold selection and permutation procedures, differ from the published workflow. Permutation assumptions should be evaluated before inferential use.

Model-weight estimation uses all supplied observations; independent holdout data should therefore be excluded from model fitting. Atlas-based regional interpretation requires an appropriately aligned voxel-to-region mapping.

Additional methodological details and implementation differences are documented in `docs/PAPER_TO_CODE.md`.

## Data Availability and Privacy

The original clinical and neuroimaging datasets are not included in this repository. Synthetic data are provided exclusively for demonstration and software testing.

Users should use appropriately approved and deidentified datasets for their own analyses.

## Citation

If you use this software in your research, please cite the associated publication:

Mahdavi-Doost et al. (2025). Craving Prediction From fMRI Drug Cue Reactivity in Methamphetamine Use Disorder: A Parsimonious Neurobiological Model. *Brain and Behavior*. https://doi.org/10.1002/brb3.70991
