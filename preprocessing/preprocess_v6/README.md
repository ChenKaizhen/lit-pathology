# V6: rightmost fitted C1 peak alignment

Upload the complete `preprocess_v6` folder to `F:\zxj\preprocess_v6`.
No V4/V5 code folder is required. Raw images are read from the existing
workstation inventory under `F:\Pathology\MaryHospital_raw`.
Saved manual seam decisions are reused; there are no interactive windows.

Activate the existing environment with numpy, scipy, scikit-image, tifffile
and matplotlib, then run this single CMD command:

```cmd
python F:\zxj\preprocess_v6\run_workstation.py
```

Default output: `J:\pathology\preprocess_v6\run_<timestamp>\<patient>\<stack_id>\`.
Each stack gets one informative central layer, all native stage C0/C1
float32 TIFFs, a native RGB H&E TIFF, `run.json`, `selection.json`, and
`summary.png`. The summary includes raw/seam/background/distance/C1-haze/
alignment/normalization, before/after/reference histograms, Gaussian fits,
V6 H&E and a P95-anchor H&E control using the exact same upstream pixels
and reference windows. The control is a preview; native RGB TIFF is V6.
No whole-stack processing is performed.

## What changed

Only C1 alignment changed: instead of P95, select the valid fitted peak
with the greatest intensity coordinate. This is not the tallest peak and
not the maximum pixel. Detect local maxima in a smoothed log10 histogram,
fit each supported candidate with one Gaussian plus constant baseline,
and select the rightmost fitted center. It is not an anatomical classifier.

Default noise-peak safeguards, configurable in `DomainAlignConfig`:
5% relative prominence, >=1% sample mass and >=64 pixels per fitting
window, detected peak width >=2 bins. These are engineering thresholds,
not cohort-validated biological criteria. A small real cell population
can be excluded by them; inspect the saved candidate fits when needed.
No valid peak means an explicit stack error, not a silent P95 fallback.
Other stacks continue; final exit code is nonzero if any failed.

C0 log-mode alignment, V5 seam/background/distance/C1 rolling-ball and
normalization settings are copied unchanged (C1 rolling-ball radius 500 um,
normalization P0.01/P99.9 with clipping). Pseudo-H&E coefficients are
recalibrated for V6 rightmost-peak alignment (`calibrate_ke_kh.py`):
KE=3.864, KH=8.853, strength=0.70, C1 render baseline=0.0.
V5 files are not modified. New alignment does not fix upstream artifacts.

## Reference and layer selection

The reference remains `21592__F__2b21f83d41`, Z150/Z218/Z240 as in the
current V5 code. It is rebuilt automatically with the V6 peak fit and
same preprocessing. References are stored in the output parent's
`reference` folder, named by code/config/input/seam/Z signature; a matching
existing reference can be reused. All reference preprocessing-stage TIFFs
are saved too. A failed fit stops reference construction before target runs.

Nine patients: 17184, 18453, 19189, 21592, 21864, 22142, 22143, 22211, 22585.
Crop/crp paths are excluded; distinct flip acquisitions are retained.
Inventory locations default to J:/pathology, H:/pathology,
I:/pathology/MaryHospital_preprocess and F:/Pathology/output_1120.
Seam records are looked up in the same roots using both historical layouts.

Layer selection uses the same candidate fractions as V4: 35%, 42.5%, 50%,
57.5%, 65% of Z. It rejects nonfinite/excess-saturated/empty previews,
then selects the largest foreground area (within 95% of best, nearest
stack center). Foreground is the current V5 detector, so automatic Z can
differ from V4. For exact comparisons, reuse a V4 or V6 run's selection:

```cmd
python F:\zxj\preprocess_v6\run_workstation.py --selection-from "J:\pathology\previous_run" --output "H:\pathology\preprocess_v6"
```

Optional one-stack run:

```cmd
python F:\zxj\preprocess_v6\run_workstation.py --stack-id 22143__I__ab933e80c1
```

To supply relocated inventory/seam roots:

```cmd
python F:\zxj\preprocess_v6\run_workstation.py --inventory-roots J:\pathology --seam-roots J:\pathology H:\pathology I:\pathology\MaryHospital_preprocess F:\Pathology\output_1120
```

`summary.csv` reports every target's status, selected Z, alignment scales,
fitted C1 anchors and PNG. COMPLETE means execution completed, not that
the biological appearance passed a validation criterion. Raw data and
earlier results are read-only; every invocation creates a new output run.
Uncompressed stage TIFFs use substantial disk space: seven two-channel
float32 stages plus RGB is about 59 bytes/native pixel for each target.

## Notebook

Open `preprocess_v6.ipynb` from this folder or its parent and execute its
eight cells in order. It uses the same modules and saves all TIFF stages.
The original local case is 18453S Z210; when the E: path is absent it
resolves that same stack from workstation inventory. Input/Z/config are
editable in cell 1. Plots are results, not additional QC experiments.
