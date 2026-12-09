"""Run V6 on a local TIFF stack or a reproducible synthetic example."""

import argparse
from pathlib import Path
from tempfile import mkdtemp

import matplotlib
import numpy as np
import tifffile

from .io.litscan_preprocess_artifacts import dump_json, new_run


REFERENCE_Z = (1, 2, 3)

INPUT_DATA_PATH = Path(r"D:\Exp\006Pathology\22143I_StitchResult_Sub_1\multiview_0\22143I_StitchResult_t_0_p_0.tiff")
INPUT_SEAM_PATH = Path(r"D:\Exp\006Pathology\22143I_StitchResult_Sub_1\multiview_0\decision.json")
REFERENCE_DATA_PATH = Path(r"D:\Exp\006Pathology\reference_data\26BX21592F_2nd_1-1_520_638_5um_StitchResult_Sub_1\multiview_0\26BX21592F_2nd_1-1_520_638_5um_StitchResult_t_0_p_0.tiff")
REFERENCE_SEAM_PATH = Path(r"D:\Exp\006Pathology\reference_data\26BX21592F_2nd_1-1_520_638_5um_StitchResult_Sub_1\multiview_0\decision.json")
OUTPUT_PATH = Path(r"D:\LitCode\lit-pathology\preprocess\result")

def write_stack(path, seed, signal_scale):
	rng = np.random.default_rng(seed)
	size = 256
	rows, columns = np.ogrid[:size, :size]
	planes = []
	for z in range(5):
		radius = 92 - 4 * abs(z - 2)
		distance = np.hypot((rows - 128) / 0.9, columns - 128)
		tissue = distance < radius
		rim = np.exp(-np.maximum(radius - distance, 0) / 12)
		cyto = rng.normal(1150, 100, (size, size))
		high_nucleus = rng.random((size, size)) > 0.35
		nucleus = np.where(high_nucleus, 2700, 750) + rng.normal(0, 100, (size, size))
		channels = []
		for signal in (cyto, nucleus):
			background = rng.normal(85, 4, (size, size)) + columns / 40
			intensity = background + np.where(tissue, signal_scale * signal * (1 + 0.35 * rim), 0)
			intensity *= np.where(columns < 128, 1.0, 0.86)
			channels.append(np.rint(intensity).astype(np.uint16))
		planes.append(channels)

	tifffile.imwrite(path, np.asarray(planes), photometric='minisblack',
					 metadata={'axes': 'ZCYX'}, resolution=(2000, 2000),
					 resolutionunit='CENTIMETER')


def write_fixture(folder):
	folder = Path(folder)
	folder.mkdir(parents=True, exist_ok=True)
	target, reference = folder / 'target.tif', folder / 'reference.tif'
	write_stack(target, seed=867, signal_scale=0.8)
	write_stack(reference, seed=468, signal_scale=1.0)
	decision = folder / 'seam.json'
	dump_json(decision, {
		'stride': 1,
		'decision': {
			'enabled': True,
			'vertices': [[128, 0], [128, 255]],
			'metadata': {'channels': [{'dark_sign': -1, 'gain': 1 / 0.86} for _ in range(2)]},
		},
	})
	return target, reference, decision


def run_single_stack(target, reference, seam_decision, reference_seam, output, *, z=None, reference_z=None,
					 no_seam=False, no_background=False, no_contour_gain=False, no_c1_haze=False,
					 correction_method='contour', e6_foreground_method='original'):
	matplotlib.use('Agg')
	from .litscan_preprocess_pipeline import main as run_pipeline

	arguments = [
		'--input', str(target), '--reference-input', str(reference),
		'--output', str(output),
	]
	if seam_decision is not None:
		arguments.extend(('--seam-decision', str(seam_decision)))
	if reference_seam is not None:
		arguments.extend(('--reference-seam', str(reference_seam)))
	if correction_method != 'contour':
		arguments.extend(('--correction-method', correction_method))
	if e6_foreground_method != 'original':
		arguments.extend(('--e6-foreground-method', e6_foreground_method))
	for disabled, option in ((no_seam, '--no-seam'), (no_background, '--no-background'),
							 (no_contour_gain, '--no-contour-gain'), (no_c1_haze, '--no-c1-haze')):
		if disabled:
			arguments.append(option)
	if z is not None:
		arguments.extend(('--z', str(z)))
	if reference_z is not None:
		arguments.extend(('--reference-z', *map(str, reference_z)))
	run_pipeline(arguments)


def run_demo(fixture, output, *, correction_method='contour', e6_foreground_method='original'):
	target, reference, decision = fixture
	run_single_stack(target, reference, decision, decision, output, reference_z=REFERENCE_Z,
					 correction_method=correction_method, e6_foreground_method=e6_foreground_method)


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--input', type=Path, default=INPUT_DATA_PATH, help='Target TIFF or directory of grouped TIFFs')
	parser.add_argument('--seam-decision', type=Path, default=INPUT_SEAM_PATH, help='Target seam decision JSON')
	parser.add_argument('--reference-input', type=Path, default=REFERENCE_DATA_PATH, help='Reference TIFF or directory of grouped TIFFs')
	parser.add_argument('--reference-seam', type=Path, default=REFERENCE_SEAM_PATH, help='Reference seam decision JSON')
	parser.add_argument('--z', type=int, help='Zero-based target Z (default: automatic selection)')
	parser.add_argument('--reference-z', nargs='+', type=int, default=(50, 73, 80), help='Zero-based reference Z indices (default: 150 218 240)')
	parser.add_argument('--output', type=Path, default=OUTPUT_PATH, help='Output root for real data, or parent folder for synthetic demos')
	parser.add_argument('--no-seam', action='store_true', help='Skip seam correction')
	parser.add_argument('--no-background', action='store_true', help='Skip smooth background subtraction')
	parser.add_argument('--correction-method', choices=('contour', 'e6', 'rim'), default='contour')
	parser.add_argument('--e6-foreground-method', choices=('original', 'contour_rules'), default='original')
	parser.add_argument('--no-contour-gain', action='store_true', help='Skip the selected intensity correction')
	parser.add_argument('--no-c1-haze', action='store_true', help='Skip C1 rolling-ball haze subtraction')
	args = parser.parse_args(argv)
	inputs = {
		'--input': args.input,
		'--seam-decision': args.seam_decision,
		'--reference-input': args.reference_input,
		'--reference-seam': args.reference_seam,
	}
	if args.no_seam:
		inputs.pop('--seam-decision')
		inputs.pop('--reference-seam')
	if any(path is not None for path in inputs.values()):
		missing = [option for option, path in inputs.items() if path is None]
		if missing:
			parser.error('local stack mode requires ' + ', '.join(missing))
		for option, path in inputs.items():
			is_valid = path.is_file() if option in ('--seam-decision', '--reference-seam') else path.exists()
			if not is_valid:
				parser.error(f'{option} not found: {path}')
		output = args.output or Path(mkdtemp(prefix='litscan_stack_'))
		run_single_stack(args.input, args.reference_input, args.seam_decision, args.reference_seam,
						 output, z=args.z, reference_z=args.reference_z, no_seam=args.no_seam,
						 no_background=args.no_background, no_contour_gain=args.no_contour_gain,
						 no_c1_haze=args.no_c1_haze, correction_method=args.correction_method,
						 e6_foreground_method=args.e6_foreground_method)
		return
	if args.z is not None or args.reference_z is not None:
		parser.error('--z and --reference-z require local stack inputs')
	output = new_run(args.output, 'demo') if args.output else Path(mkdtemp(prefix='litscan_demo_'))
	fixture = write_fixture(output / 'inputs')
	run_demo(fixture, output, correction_method=args.correction_method,
			 e6_foreground_method=args.e6_foreground_method)
	print('DEMO:', output.resolve())


if __name__ == '__main__':
	main()
