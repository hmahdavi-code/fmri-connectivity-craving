# Functional-connectivity craving modeling (246-ROI Brainnetome workflow)

Research-code release prepared from the original `connectivity.ipynb` and
`clf_connectivity.ipynb` notebooks. The original analyses used 246 × 246
connectivity matrices, 40 participants × 8 blocks, participant-grouped
cross-validation, PCA and ANOVA feature reduction, regression, classification,
and exploratory permutation procedures.

**Important:** The 246-ROI dimensions match Brainnetome, but the notebooks
do not record the atlas used upstream to generate `data_CPM_block.mat`.
Confirm that provenance before describing results as Brainnetome-derived.

## Contents

- The original notebooks were reviewed but are **not included**, to avoid accidental disclosure of paths, embedded research details, or data.
- `src/brainnetome_connectivity.py`: simplified, executable demonstration of
  connectivity vectorization, participant-grouped CV, PCA/ANOVA regression,
  and classification. **This is a refactoring, not a validated reproduction**
  of the original results.
- `tests/`: synthetic-data smoke test.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Example (with authorized local data only)

```bash
python -m src.brainnetome_connectivity --mat /secure/path/data_CPM_block.mat --task regression --method pca
python -m src.brainnetome_connectivity --mat /secure/path/data_CPM_block.mat --task regression --method anova
python -m src.brainnetome_connectivity --mat /secure/path/data_CPM_block.mat --task classification
```

The source notebooks expect MATLAB variables `Z_in` and `b_in`. The
demonstration assumes 40 participants with 8 consecutive samples each and
246 ROIs; confirm ordering before use.

## Scientific limitations

- The original notebooks contain several exploratory analyses, alternative
  model configurations, and permutation implementations. Their permutation
  tests have **not been validated** and should not be used to support
  inferential claims without review.
- The demonstration deliberately **does not report permutation p-values**.
  Valid null construction must respect repeated measurements, the scientific
  null hypothesis, and any hyperparameter-selection process.
- Any model selection must occur within training folds. The demonstration
  uses fixed settings and is not nested hyperparameter tuning.
- A 246-ROI atlas yields 30,135 undirected, non-self connectivity edges.
- No participant data or original MAT files are distributed.
- This repository is for research-method transparency, not clinical use.

## Attribution

Prepared from the author's original functional-connectivity modeling
notebooks. If linking from an NIH R50 Research Strategy, describe this as
an open research-code repository rather than a validated software package.
