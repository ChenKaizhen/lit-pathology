# LITScan preprocessing

This package is an independent migration of the V6 single-layer pipeline. It
does not import `preprocessing` at runtime. Each target stack produces one
representative Z plane, not a processed volume.

## Demo

Install NumPy, SciPy, scikit-image, tifffile and Matplotlib, then run from the
repository root:

```powershell
python -m preprocess.demo
```

The demo writes synthetic TIFF inputs, seam metadata, three reference layers
and all target outputs into a new temporary directory printed as `DEMO`.
Pass `--output <folder>` to create a new demo directory under that folder.
The demo uses reference Z indices `1 2 3`; production still defaults to
`150 218 240` and uses the same algorithm parameters as V6.

## Workstation

```powershell
python -m preprocess.litscan_preprocess_pipeline --help
python -m preprocess.litscan_preprocess_pipeline --stack-id <stack_id>
```

Inventory and seam decisions are still external inputs. The default output
root is `J:/pathology/preprocess_litscan` to keep V6 artifacts and reference
caches separate. `--output` overrides it. Each run produces a plan and CSV
summary, plus stage TIFFs, a pseudo-H&E TIFF, JSON and a summary PNG per target.
The P95 comparison in the summary is a preview, not the exported H&E.
Reference cache keys do not hash TIFF contents; clear the corresponding new
cache or use another output root if the reference TIFF changes in place.

### Optional corrections

All corrections are enabled by default. The workstation pipeline and
`preprocess.demo_single_stack` accept these independent switches:

| Switch | Correction skipped |
| --- | --- |
| `--no-seam` | Seam correction |
| `--no-background` | Smooth background subtraction for both channels |
| `--no-contour-gain` | Contour-distance gain correction |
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
	and `c1_haze_enable`. These switches apply to both reference and targets.
- `references_info`: an array containing exactly one shared reference record.
- `process_stack_info`: a non-empty array of target records, processed in order.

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