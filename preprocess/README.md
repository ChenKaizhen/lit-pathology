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