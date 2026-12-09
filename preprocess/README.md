# LITScan preprocessing

This package is an independent migration of the V6 single-layer pipeline. It
does not import `preprocessing` at runtime. Each target stack produces one
representative Z plane, not a processed volume.

## Demo

Install NumPy, SciPy, scikit-image, tifffile and Matplotlib, then run from the
repository root:

```powershell
python -m preprocess.demo_single_stack
```

The demo writes synthetic TIFF inputs, seam metadata, three reference layers
and all target outputs into a new temporary directory printed as `DEMO`.
Pass `--output <folder>` to create a new demo directory under that folder.
The demo uses reference Z indices `1 2 3`; production still defaults to
`150 218 240`. The default upstream settings follow V6, while pseudo-H&E
uses the V8 coefficients KE=3.961 and KH=14.979, with strength 0.70 and C1
baseline 0. The rendering formula and normalization remain unchanged. Other
upstream settings, including haze removal, can differ from V8, so matching
these coefficients does not make the entire pipeline equivalent to V8.

## Workstation

```powershell
python -m preprocess.litscan_preprocess_pipeline --help
python -m preprocess.litscan_preprocess_pipeline --stack-id <stack_id>
```

Inventory and seam decisions are still external inputs. The default output
root is `J:/pathology/preprocess_litscan` to keep V6 artifacts and reference
caches separate. `--output` overrides it. Each run produces a plan and CSV
summary, plus stage TIFFs, a pseudo-H&E TIFF, JSON and a summary PNG per target.
The summary displays the same fitted-peak alignment used for the exported H&E.
Reference cache keys do not hash TIFF contents; clear the corresponding new
cache or use another output root if the reference TIFF changes in place.
Rendering coefficients do not affect reference fitting or invalidate its cache.
An existing reference JSON retains its creation-time config snapshot; the
current run's rendering coefficients are recorded in `plan.json` and `run.json`.

Background subtraction and C1 haze removal are separate in-memory operations:
`preprocess.core.litscan_preprocess_subtract_bg` handles both-channel smooth
background subtraction, while `preprocess.core.litscan_preprocess_rollingball`
handles C1 rolling-ball haze removal. The old background module continues to
export `estimate_rolling_ball`, `subtract_rolling_ball`, and
`subtract_c1_haze_pair` for compatibility. Both operations share coarse-grid
utilities in `preprocess.core.litscan_preprocess_background_utils`. Reference
keys track all three modules; this refactoring may cause a one-time reference
rebuild without deleting existing caches.

### Optional corrections

All corrections are enabled by default. The workstation pipeline and
`preprocess.demo_single_stack` accept these independent switches:

| Switch | Correction skipped |
| --- | --- |
| `--no-seam` | Seam correction |
| `--no-background` | Smooth background subtraction for both channels |
| `--no-contour-gain` | The selected intensity correction (`contour`, `e6`, `e6_v1` or `rim`) |
| `--no-c1-haze` | C1 rolling-ball haze subtraction |

For example, to process a single stack without seam or background correction:

```powershell
python -m preprocess.litscan_preprocess_pipeline --input "<target TIFF or directory>" --reference-input "<reference TIFF or directory>" --reference-z 50 73 80 --output "<output directory>" --no-seam --no-background
```

With `--no-seam`, neither target nor reference seam decision is required.
Otherwise both decisions remain required for a single-stack run. Skipped stages
still produce their usual TIFFs and are marked in `run.json`. Disabling contour
gain still computes foreground geometry for reference and target sampling.
Alignment, reference-window normalization and pseudo-H&E rendering always run.
Reference and target use the same switches, and each configuration has a
separate reference cache. Background left in the image may change foreground
sampling or make C1 peak fitting fail; review outputs for each configuration.

### E6 local histogram correction

Use `--correction-method e6` on the workstation or single-stack command to
replace contour-distance gain with CPU E6 local histogram mapping. The default
is `contour`. Both modes keep the existing order: seam correction, smooth
background subtraction, intensity correction, then C1 haze subtraction.
`03_distance` remains the stage filename; `run.json` records the E6 method
and per-channel fitting or skip details. The reference is computed with the
same method and cached separately; its key tracks the E6 code and parameters.

To try the contour foreground detection rules on E6's working image, add
`--e6-foreground-method contour_rules` to a single-stack command. The default
`original` preserves the prior E6 detector. The contour rules use `tight=True`
and zero detection offset, including when background subtraction is disabled;
E6 still estimates its own background and noise for mapping. E6 uses pooled
images, so this is not the same mask as the contour method's sampled image.
Inspect weak tissue and compare results before changing the default.

E6 works on finite, nonnegative planes. It passes through empty, constant or
insufficient-foreground channels. This does not bypass later requirements for
shared positive samples and a supported C1 peak. E6 fits the two channels
independently, so compare C1/C0 ratios, tissue contrast and pseudo-H&E against
`contour` before adopting it. This is not a reproduction of the full-volume
workstation pipeline, which applies E6 before its background subtraction.

### V8 rim distance correction

Select `--correction-method rim` on the workstation or single-stack command,
or set `"correction_method": "rim"` in the batch JSON. The rim method uses
linear-intensity medians, supported edge peaks, peak-aligned smoothing between
perimeter segments, and independent channel gains. Its parameters are in
`PipelineConfig.rim`, with the V8 defaults; batch JSON does not override them.
`contour_gain_enable` or `--no-contour-gain` controls whether the selected
distance correction runs, including rim. A disabled correction preserves the
input pixels while retaining foreground geometry for sampling.

Reference and target use the same selected method and stage order, and the rim
reference cache tracks its parameters and implementation. Existing stage TIFF
names are retained; `run.json` reports the method and its segment diagnostics.
Only the rim algorithm is migrated: the existing rolling-ball haze remains
unchanged. All correction methods use the V8 pseudo-H&E defaults. Set
`c1_haze_enable` to `0` in batch JSON, or pass
`--no-c1-haze`, to omit rolling-ball haze as in the V8 default. The geometry is
computed from the input at the configured distance stage, so changing stage
order can change results and does not reproduce V8's optional constant-haze
workflow. This package's output is not necessarily identical to full V8.

The JSON batch command also supports `correction_method: "e6_v1"` as a
separate alternative to `contour` and `e6`. It independently fits both
channels using the same E6 configuration and foreground selector. The v1
channel function preserves its input dtype and applies integer highlight
protection; saved stage TIFFs are still float32. The reference and targets use
the same method and a separate reference cache. As with E6, inspect tissue
contrast, noise and C1/C0 ratios before adopting it.

## JSON batch processing

From the repository root, pass the zero-based Z indices confirmed for the
reference stack (the indices below are examples):

```powershell
python -m preprocess.demo_batch_stack --reference-z 50 73 80
```

`--config` defaults to `D:/Exp/006Pathology/batch_stack_process_info.json`;
`--output` defaults to this package's `result` directory. The JSON requires:

- `input_root`: base directory for relative paths; a relative root is resolved
	against the JSON directory. Absolute data and decision paths are normalized.
- `base_params`: one object in an array, with integer `0` or `1` for
	`stitch_seam_enable`, `subtract_background_enable`, `contour_gain_enable`
	and `c1_haze_enable`. The optional `correction_method` is `contour` (default),
	`e6`, `e6_v1` or `rim`; `contour_gain_enable` enables or disables the selected method.
	Set `e6_foreground_method` to `contour_rules` to use the alternate E6
	foreground detector, or omit it for the default `original`.
	These settings apply to both reference and targets.
- `references_info`: an array containing exactly one shared reference record.
- `process_stack_info`: a non-empty array of target records, processed in order.

#### Ordered preprocessing and custom steps

The optional `stage_order` and `custom_steps` fields belong to the single
`base_params` object. For example:

```json
{
	"stitch_seam_enable": 1,
	"subtract_background_enable": 1,
	"contour_gain_enable": 1,
	"c1_haze_enable": 1,
	"correction_method": "contour",
	"stage_order": ["seam", "background", "haze", "custom_gain", "distance"],
	"custom_steps": [
		{"id": "custom_gain", "script": "custom_gain.py", "function": "process", "params": {"gain": 1.1}}
	]
}
```

The built-in step IDs are `seam`, `background`, `distance` (the selected
intensity correction), and `haze`. `stage_order` must contain each of them and
each configured custom ID exactly once, including disabled built-in steps.
Omitting both fields preserves the existing order and output names. Relative
script paths are resolved against the JSON file's directory. Custom IDs begin
with a letter and contain only letters, digits and underscores.

A custom script must define the configured function (`process` by default),
for example:

```python
def process(pair, pixel_um, *, params, context):
		gain = float(params.get('gain', 1.0))
		return [pair[0] * gain, pair[1] * gain], {'gain': gain}
```

`pair` contains two same-shaped 2D NumPy arrays. `pixel_um` is the pixel size;
`params` is the configured JSON object; `context` contains `input_path`, `z`,
and `is_reference`. Return a pair of finite real numeric 2D arrays with the
original shape and a JSON-serializable details object. Negative values are not
automatically clipped and may be rejected by later steps. Load only trusted
scripts: importing them executes arbitrary Python code with process privileges.

Each processing step runs on copies of the input channels. If it raises an
exception or returns invalid outputs, its changes are discarded and the next
step runs on the prior images. This isolation increases peak memory use. Errors
loading configuration or scripts, sampling, fitting, alignment, saving, or
plotting still stop the affected operation. The step statuses and exceptions
are recorded in `run.json`; a completed target with a target or reference step
failure is marked `COMPLETE_WITH_WARNINGS` in `summary.csv`. A reference with
failed steps is saved for that run only and is not reused as a shared cache.

Reference and target use the same configured order, but their actual successful
steps can differ. The reference cache tracks the order, parameters and script
contents, not external files, imported helper modules, or random state used by
a script. Ensure those dependencies are stable or use a new output root. The
sampling geometry is normally obtained when `distance` executes; if that step
fails, it is recomputed after preprocessing. Reordering steps can change the
foreground and output substantially, and not every ordering is appropriate for
every image. Compare results on representative data before relying on them.

Each record has string `id`, `region_id` and `folder_path` (a TIFF directory
or a TIFF file). A directory must contain either one `*_p_<number>.tif[f]`
file or one set of `*_p_0_g_<number>.tif[f]` groups sorted by numeric group ID.
Do not mix the two naming formats. If there are multiple single-file TIFFs,
point `folder_path` to the intended file. `seam_info_path` is required only
when seam correction is enabled. IDs label the records; paths determine the
data that is loaded.

On Windows, paths may use forward slashes or escaped backslashes, including a
mix of both. In JSON, write backslashes as `\\` (for example,
`"C:\\data\\stack"`), or use forward slashes (`"C:/data/stack"`). A single
unescaped backslash can cause a JSON error or be interpreted as an escape. The
configuration file is not modified.

Each target uses the center Z plane (`round(0.5 * (n_z - 1))`, zero-based)
without evaluating candidate planes. The demo writes its stage TIFFs,
`selection.json`, `run.json` and `summary.png` to
`run_<timestamp>/{id}_{region_id}/`. The run root contains `plan.json` with the
resolved reference and `summary.csv` with each target's paths and status.
Invalid configuration or a failed reference stops the batch. A failed target
gets `error.json`, the remaining targets still run, and the final exit code is 1.

Before pseudo-H&E rendering, the JSON batch also saves
`z<Z>_gradient_C0.tif` and `z<Z>_gradient_C1.tif` for each target. These are
float32 XY Sobel gradient magnitudes of the normalized channels, divided by
eight and by the pixel size in micrometers; the units are normalized intensity
per micrometer. Reflect boundaries are used, and `run.json` records the paths
and method. They do not modify the pseudo-H&E input and are not generated for
reference layers or by other entry points by default. The normalization window
and clipping affect the gradients, and no additional noise smoothing or
per-image contrast scaling is applied. Each pair uses approximately eight
bytes per image pixel on disk, plus TIFF metadata. Export errors mark the target
as failed. Changes to pipeline source may cause an existing reference cache to
be rebuilt once.

### Optional structure evaluation

Enable reference-free evaluation for batch targets with:

```powershell
python -m preprocess.demo_batch_stack --config "<batch.json>" --reference-z 50 73 80 --evaluate
```

The switch is off by default. It evaluates saved outputs without changing them
and does not process reference layers. The batch `evaluation_metrics.csv`
contains all per-ROI rows. Each target has `evaluation/metrics.csv`,
`evaluation/report.json`, and `evaluation/roi_*.png` overlays. `run.json`
records paths and `summary.csv` reports evaluation status. Errors or no
evaluable edges are recorded as warnings; partially evaluable results are
marked `partial` and individual rows contain a reason. The batch continues.
`evaluation_summary.csv` reports the median and 10th/90th percentiles across
patients: ROI values are first reduced to a stack median, then stacks to a
patient median. Counts show how many patients, stacks and ROI values contributed.

The automatic, unreviewed union-tissue mask is computed from the raw channels
on a reduced geometry grid. Up to 12 regularly sampled 512-pixel ROIs are
evaluated at original resolution. These are not exhaustive or necessarily
representative, and ROI boundaries and invalid RGB neighborhoods are excluded.
Rows compare raw to normalized, normalized to the actual render input (including
clipping and C1 baseline), and render input to pseudo-H&E. The latter uses an
approximate inverse of the actual Beer-Lambert coefficients; RGB 0/255 endpoints
are excluded and rank-deficient or ill-conditioned inverses are unavailable.
The changed-render-input percentage and RGB-endpoint percentage do not by
themselves establish structural loss.

Edge pixels are thinned Sobel magnitude above a fixed threshold after Gaussian
smoothing. Raw intensities use each target's foreground 1st/99th percentiles;
normalized and recovered components retain their own values. The default
threshold `0.02` per micrometer, Gaussian sigma `1` micrometer, and matching
tolerance of two pixels are experimental, not calibrated acceptance limits.
Use `--evaluation-threshold`, `--evaluation-sigma-um`,
`--evaluation-tolerance-um`, `--evaluation-roi-size`, and
`--evaluation-max-rois` to change them. Parameters and raw scales are saved in
the report. Do not compare results produced with different settings.

The report includes edge retention and unmatched-output percentages, input to
nearest-output distance median/P95 in micrometers within each ROI, edge counts
and densities, valid coverage, aligned-window-outside and nonpositive fractions.
Window-outside fractions indicate clipping only when normalization clipping is
enabled. Missing denominators and insufficient valid ROIs are blank in CSV and
`null` in JSON. Overlay colors are green for matched input edges, red for
unmatched input edges, cyan for unmatched output edges, and darkened for excluded
areas. Figures require review: removed noise can count as a missing edge.
These metrics are not a diagnostic score or proof of agreement with real H&E;
thresholds and ROI selection require validation against independent human review.

## Manual seam review

Run from the repository root in an environment with Tk and a desktop display:

```powershell
python -m preprocess.tools.litscan_preprocess_correct_seam --input "<TIFF or directory>" --output-dir "<new review directory>"
```

Use `--z <index>` to review a specific zero-based Z. Otherwise, the legacy
review selects the largest tissue mask among the 25%, 50% and 75% Z planes;
this is different from the pipeline's automatic Z selection. Click two or more
points on either Input panel, then Preview and Apply, or choose Skip seam.
Closing the window without a decision writes nothing. Existing `decision.json`
or `review.png` files are not overwritten.

The middle column shows the legacy review correction, while the right column
shows the current pipeline's correction for the displayed Z at native
resolution. These algorithms use different gain and ramp parameters. Other Z
planes may have different gains because the pipeline re-estimates each layer.
Native-resolution preview requires memory for both full-size channels and
corrected images. Run this tool separately for target and reference, then pass
their `decision.json` paths to the single-stack pipeline's `--seam-decision`
and `--reference-seam` arguments. The saved input signature uses file paths,
sizes and modification times, not image-content hashes.

## Regression

From a checkout containing both packages:

```powershell
python -B -m unittest discover -s preprocess/tests -v
```

Only the regression tests import the original V6 package. They compare
reference and target arrays, TIFF metadata, selection and alignment values
under the same interpreter and dependency versions.