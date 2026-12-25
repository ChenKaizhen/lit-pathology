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
`--output` is the output root (OutputPath) and defaults to this package's
`result` directory. For example:

```powershell
python -m preprocess.demo_batch_stack --config batch_stack_process_info.json --output "D:/Pathology/results" --reference-z 50 73 80
```

To discover targets automatically, set `InputPath` to the input folder in the
JSON and omit `process_stack_info`. Relative `InputPath` is resolved against
the JSON's directory. The output root must not be equal to or inside
`InputPath`. The batch recursively finds `mda_summary.json` without following
directory links, and accepts only integer `Number of Positions` equal to 1 and
`Number of Channels` equal to 2. Nonmatching summaries are skipped; invalid or
unreadable summaries and traversal errors are reported in `plan.json` and
cause a nonzero exit after the eligible targets have run. If there are no
eligible targets, the batch stops before building the reference.

Each eligible summary's directory is a target, including the input root itself.
It is written to `OutputPath/run_<timestamp>/<relative directory>/`, preserving
the input hierarchy. A reference located inside `InputPath` is also processed
as a target if it matches. The relative path identifies a stack and its first
component is used as the patient for evaluation aggregation; a root-level
stack uses `__root__`. With seam correction enabled, targets use a sibling
`decision.json`; missing files skip only that target's seam step. Malformed
decisions are reported for the affected target. The shared reference still
uses the explicitly configured `seam_info_path` when seam correction is enabled.

The JSON fields are:

- `input_root`: base directory for reference and legacy target paths; a relative
	root is resolved against the JSON directory. When omitted in discovery mode,
	`InputPath` is used. Absolute data and decision paths are normalized.
- `base_params`: one object in an array, with integer `0` or `1` for
	`stitch_seam_enable`, `subtract_background_enable`, `contour_gain_enable`
	and `c1_haze_enable`. The optional `correction_method` is `contour` (default),
	`e6`, `e6_v1` or `rim`; `contour_gain_enable` enables or disables the selected method.
	Set `e6_foreground_method` to `contour_rules` to use the alternate E6
	foreground detector, or omit it for the default `original`.
	These settings apply to both reference and targets.
	`save_intermediate_visualizations` is an integer `0` or `1` (default `1`).
	With `0`, the batch retains each target's raw C0/C1 TIFFs by default, pseudo-H&E TIFF,
	JSON and CSV records, but omits intermediate stage TIFFs (except the optional
	normalized pair below), gradients, summary PNGs and evaluation ROI PNGs.
	New reference builds do not write stage images either;
	existing cache artifacts are not deleted. Evaluation metrics remain available
	and its temporary stage files are removed after use.
	`save_normalized_channels` is an integer `0` or `1` (default `0`). Set it to
	`1` with `save_intermediate_visualizations: 0` to also keep the exact C0/C1
	inputs to pseudo-H&E for every target layer. These are full-resolution float32
	BigTIFFs, for example `z0002_06_normalized_C0.tif` and `z0002_06_normalized_C1.tif`
	with the default stage order. Find the paths under `stage_paths` in the layer's
	`run.json`. The pair costs about eight bytes per pixel plus TIFF metadata, and
	is already included without duplication when intermediate outputs are enabled.
	`save_raw_channels` is an integer `0` or `1` (default `1`). Set it to `0` to
	omit target raw C0/C1 TIFFs, independently of intermediate visualization.
	Reference artifacts and existing outputs are unaffected. For only normalized
	C0/C1 and pseudo-H&E TIFFs per target layer, use:

	```json
	"save_intermediate_visualizations": 0,
	"save_normalized_channels": 1,
	"save_raw_channels": 0
	```

	JSON and CSV records remain, as do optional evaluation reports and masks.
	When raw channels are omitted, `stage_paths` has no `00_raw` entry.
	`workers` is a positive integer (default `1`) controlling the maximum number
	of target layers processed concurrently in separate processes. The command
	line `--workers 2` overrides this value. Reference preparation and stack
	selection remain sequential; the main process writes the batch summary in
	selection order. Use a small value initially because each worker requires
	memory and concurrent TIFF reads and writes can saturate storage.
	`target_z_percentages` optionally selects target layers, for example
	`[40, 45, 50, 55, 60]`. Its numbers must be distinct and between 0 and 100;
	use `--no-all-z` to follow the JSON selection, which defaults to the center
	layer if omitted. The command defaults to processing all Z layers. The
	command-line option `--z-percent 40 45 50 55 60` overrides that default and
	the JSON value for one run. This does not change the reference layers
	specified by `--reference-z`.
- `references_info`: an array containing exactly one shared reference record.
- `process_stack_info`: in legacy mode, a non-empty array of target records,
	processed in order; it cannot be combined with `InputPath`.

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

Each target percentage selects the zero-based Z index
`round((n_z - 1) * percentage / 100)` without evaluating candidate planes;
Python rounds exact half-way values to the nearest even integer. For example,
0 and 100 select the first and last layers. Multiple percentages mapping to
one Z are processed once; `selection.json` and `summary.csv` record all of its
percentages. With `--no-all-z` and no Z selection in JSON, only the center
layer is processed. Raw channel TIFFs preserve the pixel values but are
saved as float32, not as the original uint16 or full Z stack.

When multiple percentages are requested, each distinct Z is saved under a
`z0002/`-style subdirectory of its target directory, even if all percentages
map to one layer. With just one percentage, or center-layer selection, outputs
remain directly in the target directory. In legacy mode the target directory
is `run_<timestamp>/{id}_{region_id}/`. The run root contains `plan.json` with
the resolved reference and percentages and `summary.csv` with one row per
processed layer. Invalid configuration or a failed reference stops the batch.
A failed layer gets `error.json`; other layers and targets continue, and the
final exit code is 1. Errors opening a stack or its decision are recorded at
the target directory level.

### Process every target Z layer

```powershell
python -m preprocess.demo_batch_stack --config "<batch.json>" --all-z
```

All target layers are processed by default. To use the JSON selection instead,
pass `--no-all-z`; in that mode `"process_all_z": 1` selects all layers and
must not be combined with `target_z_percentages`. The JSON switch accepts only
integer `0` or `1` and defaults to `0`. The CLI options `--all-z`, `--no-all-z`
and `--z-percent` are mutually exclusive. Reference selection (`--reference-z`)
is unchanged.

Every target layer is scheduled in ascending Z order using the existing
per-layer pipeline; concurrent layers may finish in a different order. Outputs go into `z0000/`, `z0001/`, etc., even for a
one-layer stack. `plan.json` records `target_z_mode: "all"`, each successful
layer's `selection.json` records its actual index, and `summary.csv` has one
row per attempted layer with the percentage column blank. Failed layers do
not prevent later layers from running. Full stacks take more time and disk
space; set `"save_intermediate_visualizations": 0` to reduce output volume
while keeping raw channel and pseudo-H&E TIFFs. Add `"save_normalized_channels": 1`
to also retain the normalized C0/C1 TIFFs for each layer.

When intermediate visualization is enabled, before pseudo-H&E rendering the JSON batch also saves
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

The switch is off by default. It reads raw C0/C1 and pseudo-H&E without
changing them; when raw output is disabled, temporary raw TIFFs are removed after
each layer is processed. Reference layers are not scored. The batch `summary.csv` has one
`structure_score` (0-100) and `evaluation_status` per target Z layer. Each
layer's `evaluation/report.json` records channel and ROI scores, valid coverage,
exclusion reasons, parameters and raw scaling. ROI valid masks are saved in
`evaluation/roi_*_valid.npz`; diagnostic `roi_*.png` images are saved only
when intermediate visualizations are enabled. Errors and unevaluable layers
are warnings; the batch continues and their score is blank.

An automatic, unreviewed union-tissue mask is computed from the raw channels.
Up to 12 regularly sampled 512-pixel ROIs are evaluated at original resolution.
The pseudo-H&E image is approximately inverted with its actual Beer-Lambert
coefficients into two render-input channels. RGB 0/255 endpoints and their
neighborhoods are excluded; singular or ill-conditioned matrices cannot be
evaluated. The inversion cannot restore values lost to clipping or C1 baseline
subtraction, and is affected by 8-bit quantization.

Each raw channel is scaled linearly by its foreground 1st/99th percentiles
without clipping. Both images are Gaussian-smoothed, then compared using their
two-dimensional Sobel gradient vectors. The ROI score is 100 times the vector
cosine similarity, clamped to 0-100. A channel score is the median of its valid
ROI scores, and the layer score is the equal-weight mean of the two channels.
If either channel has no valid ROI, the layer score is unavailable. Low raw
gradient is unavailable; low recovered gradient with sufficient raw gradient
scores zero. The result is invariant to positive overall gradient scaling, but
penalizes spatial shifts and reversed gradient directions.

Defaults are sigma `1` micrometer, gradient RMS minimum `0.001` per micrometer,
and valid tissue coverage `0.8` with at least 64 valid pixels. These thresholds
are experimental, not calibrated acceptance limits. Set them using
`--evaluation-sigma-um`, `--evaluation-min-gradient`,
`--evaluation-min-coverage`, `--evaluation-roi-size`, and
`--evaluation-max-rois`. The former edge options `--evaluation-threshold` and
`--evaluation-tolerance-um` are no longer supported.

Use the same input, Z, ROI selection and settings for all schemes. Different
HE outputs can exclude different saturated pixels or ROIs, so scores from
independent runs are exploratory unless recomputed on their common valid masks;
automatic common-mask rescoring is not provided. The score is not a measure of
color or diagnostic quality, and raw noise may be counted as structure. Validate
thresholds and rankings against independent human review before using them.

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