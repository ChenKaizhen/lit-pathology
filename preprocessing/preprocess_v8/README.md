# Fluorescence pathology preprocessing

A modular, single-layer-per-stack inspection pipeline. Raw data are read-only.
No notebooks, patient annotations, reference caches or generated images are included.
The processing functions are organized by operation; shared numerical code lives in
`preprocess_v8/common`. There is no vendored package or dependency on V6/V7.

## Installation and execution

From the repository root, install into an environment containing the required scientific packages:

```shell
python -m pip install -e .
pathology-preprocess --help
```

Alternatively, without installation in Windows CMD:

```cmd
set PYTHONPATH=%CD%\preprocessing
python -m preprocess_v8 --help
```

Example using external inventories and saved seam annotations:

```cmd
pathology-preprocess --inventory-roots "X:\metadata" --seam-roots "X:\metadata" --raw-root "X:\raw" --reference-stack-id REFERENCE_STACK_ID --reference-z 150 218 240 --output "X:\results"
```

The layer numbers above are examples, not universal defaults. Choose valid zero-based
reference layers and keep them fixed for comparisons. `--patients ID ...`,
`--stack-id ID`, `--z Z` and `--selection-from PRIOR_RUN` restrict targets or reuse selections.
Every run creates a new output directory and does not overwrite prior runs.

For a single input, provide `--input`, `--seam-decision`, `--reference-input`,
`--reference-seam`, `--reference-z`, and the inventory/seam/raw-root arguments.
Inventory/seam search roots are accepted but unused in explicit-input mode.

## Workflow and modules

1. `common/volume_io.py`: single-plane stitched TIFF I/O, pixel-size metadata.
2. `seam.py`: reuse a manual line, estimate current-layer offset-aware seam gains.
3. `background.py`: outside-tissue robust additive surface (800 um scale).
4. `foreground.py`: shared tissue regions and exterior-boundary distances.
5. `contour_gain.py`: peak-aligned radial correction, independent channel amplitudes.
6. `domain_align.py`: C0 log-mode / C1 rightmost fitted-peak scale alignment.
7. `normalize.py`: frozen reference P0.01/P99.9 windows, clipped to [0, 1].
8. `render.py`: Beer-Lambert pseudo-H&E; KE=3.961, KH=14.979,
   C1 baseline=0, strength=0.70.

`config.py` contains public dataclass parameters. `haze.py` retains an optional
in-tissue constant subtraction, disabled by default. No post-distance rolling ball is used.
`workflow.py` orchestrates targets; `pipeline.py` builds references;
`plots.py` and `diagnostics.py` only present results.

Automatic layer selection evaluates 35%, 42.5%, 50%, 57.5% and 65% of Z. It rejects
empty/nonfinite/excessively saturated candidates and prefers the central layer among
candidates within 95% of the largest foreground area. Crop/crp inventory paths are skipped.
Distinct acquisition/flip entries remain separate. No drawing UI is opened.

## External metadata

An inventory JSON contains a `stacks` list. Each entry requires `stack_id`, `patient`,
and `input_path`. A saved seam decision is searched at
`<root>/<patient>/<acquisition>__<token>/seam/decision.json`,
`<root>/step1_seam_review/<stack_id>/decision.json`, or `<root>/<stack_id>/decision.json`.
The token is the final `__` component of the stack ID. Conflicting records raise an error.
Seam records use the existing schema: `stride`, `decision.enabled`, `decision.vertices`,
and `decision.metadata.channels` with per-channel `gain` and `dark_sign` for fallback.
Disabled records can contain `{"decision": {"enabled": false}}`.
Do not commit real patient metadata or raw-data paths.

## Outputs and limitations

Each target saves six native float32 channel pairs, an RGB H&E TIFF, `run.json`,
`selection.json`, and a summary PNG containing stages, histograms, distance contours,
gain fields and H&E. Runs also save `plan.json` and `summary.csv`.
Reference profiles are rebuilt when the code/settings key changes. Reference fitting
reads only the selected layers and does not write duplicate native stage TIFFs.

`COMPLETE` indicates execution success, not image-quality or clinical validation.
The two-dimensional distance model is an approximation of three-dimensional penetration.
Layer-to-layer continuity and preservation of weak biological signals require evaluation.
KE/KH are rendering coefficients, not absolute chemical concentration measurements.
