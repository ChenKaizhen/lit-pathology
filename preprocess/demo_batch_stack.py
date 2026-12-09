"""Process the center Z plane of each target stack from a local batch JSON."""

import argparse
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re

import matplotlib

from .config.litscan_preprocess_config import PipelineConfig, configure_steps
from .core.litscan_preprocess_seam import load_seam_decision
from .io.litscan_preprocess_artifacts import new_run


DEFAULT_CONFIG = Path('D:/Exp/006Pathology/batch_stack_process_info.json')
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'result'
STEP_FLAGS = {
	'stitch_seam_enable': 'seam',
	'subtract_background_enable': 'background',
	'contour_gain_enable': 'contour_gain',
	'c1_haze_enable': 'c1_haze',
}


def required_text(record, field, location):
	value = record.get(field)
	if not isinstance(value, str) or not value.strip():
		raise ValueError(f'{location}.{field} must be a non-empty string')
	return value


def resolve_path(value, root):
	path = Path(value)
	if path.is_absolute():
		return os.path.normpath(path)
	if path.anchor:
		raise ValueError(f'Use a fully qualified absolute path or a relative path: {value}')
	return str((root / path).resolve())


def parse_record(record, root, seam_enabled, location):
	if not isinstance(record, dict):
		raise ValueError(f'{location} must be an object')
	sample_id = required_text(record, 'id', location)
	region_id = required_text(record, 'region_id', location)
	stack_id = f'{sample_id}_{region_id}'
	if (any(part.startswith(' ') or part.endswith((' ', '.')) for part in (sample_id, region_id))
			or re.search(r'[<>:"/\\|?*\x00-\x1f]', stack_id)
			or PureWindowsPath(stack_id).is_reserved()):
		raise ValueError(f'{location} gives an invalid Windows directory name: {stack_id!r}')
	input_path = resolve_path(required_text(record, 'folder_path', location), root)
	seam_path = resolve_path(required_text(record, 'seam_info_path', location), root) if seam_enabled else None
	return dict(id=sample_id, patient=sample_id, region_id=region_id, stack_id=stack_id,
				input_path=input_path, seam_info_path=seam_path)


def load_batch_config(path):
	path = Path(path).resolve()
	data = json.loads(path.read_text(encoding='utf-8-sig'))
	if not isinstance(data, dict):
		raise ValueError('Batch configuration must be a JSON object')
	root = Path(resolve_path(required_text(data, 'input_root', 'config'), path.parent))
	params = data.get('base_params')
	if not isinstance(params, list) or len(params) != 1 or not isinstance(params[0], dict):
		raise ValueError('base_params must contain exactly one object')
	cfg = PipelineConfig()
	cfg.correction_method = params[0].get('correction_method', 'contour')
	if cfg.correction_method not in ('contour', 'e6', 'e6_v1', 'rim'):
		raise ValueError('base_params[0].correction_method must be contour, e6, e6_v1 or rim')
	cfg.e6.foreground_method = params[0].get('e6_foreground_method', 'original')
	if cfg.e6.foreground_method not in ('original', 'contour_rules'):
		raise ValueError('base_params[0].e6_foreground_method must be original or contour_rules')
	for field, stage in STEP_FLAGS.items():
		value = params[0].get(field)
		if type(value) is not int or value not in (0, 1):
			raise ValueError(f'base_params[0].{field} must be the integer 0 or 1')
		getattr(cfg, stage).enabled = bool(value)
	cfg.stage_order = params[0].get('stage_order', cfg.stage_order)
	cfg.custom_steps = params[0].get('custom_steps', [])
	configure_steps(cfg, path.parent)

	references = data.get('references_info')
	if not isinstance(references, list) or len(references) != 1:
		raise ValueError('references_info must contain exactly one reference')
	reference = parse_record(references[0], root, cfg.seam.enabled, 'references_info[0]')
	targets = data.get('process_stack_info')
	if not isinstance(targets, list) or not targets:
		raise ValueError('process_stack_info must be a non-empty array')
	records, used_names = [], set()
	for index, target in enumerate(targets):
		location = f'process_stack_info[{index}]'
		record = parse_record(target, root, cfg.seam.enabled, location)
		name = record['stack_id'].casefold()
		if name in used_names:
			raise ValueError(f"{location} duplicates an output directory: {record['stack_id']}")
		used_names.add(name)
		records.append(record)
	return cfg, reference, records


def select_center_layer(volume, _cfg):
	z = round(0.5 * (volume.n_z - 1))
	return z, dict(selected_z=z, rule='center Z (50%, no candidate evaluation)')


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='Batch JSON path (default: %(default)s)')
	parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Batch output root (default: %(default)s)')
	parser.add_argument('--reference-z', nargs='+', type=int, default=(50, 73, 80), help='Zero-based reference Z indices')
	parser.add_argument('--evaluate', action='store_true', help='Evaluate structure preservation for target layers')
	parser.add_argument('--evaluation-roi-size', type=int, default=512, help='Evaluation ROI width in pixels')
	parser.add_argument('--evaluation-max-rois', type=int, default=12, help='Maximum ROIs per target')
	parser.add_argument('--evaluation-sigma-um', type=float, default=1.0, help='Evaluation smoothing sigma in micrometers')
	parser.add_argument('--evaluation-tolerance-um', type=float, help='Edge matching tolerance in micrometers (default: two pixels)')
	parser.add_argument('--evaluation-threshold', type=float, default=0.02, help='Experimental gradient threshold per micrometer')
	args = parser.parse_args(argv)
	if min(args.reference_z) < 0 or len(set(args.reference_z)) != len(args.reference_z):
		parser.error('--reference-z requires distinct, non-negative indices')
	if (args.evaluation_roi_size < 8 or args.evaluation_max_rois < 1
			or not math.isfinite(args.evaluation_sigma_um) or args.evaluation_sigma_um < 0
			or (args.evaluation_tolerance_um is not None and
				(not math.isfinite(args.evaluation_tolerance_um) or args.evaluation_tolerance_um < 0))
			or not math.isfinite(args.evaluation_threshold) or args.evaluation_threshold <= 0):
		parser.error('Invalid evaluation ROI size, count, smoothing, tolerance or threshold')
	try:
		cfg, reference, records = load_batch_config(args.config)
	except (OSError, ValueError) as error:
		parser.error(f'{args.config}: {error}')

	matplotlib.use('Agg')
	from .litscan_preprocess_pipeline import run_batch

	def decision_for(record):
		return load_seam_decision(record['seam_info_path'])

	try:
		ref_decision = decision_for(reference) if cfg.seam.enabled else None
	except (OSError, ValueError) as error:
		parser.error(f"Reference {reference['stack_id']} seam decision: {error}")
	output = args.output.resolve()
	out = new_run(output, 'run')
	evaluation_options = dict(roi_size=args.evaluation_roi_size, max_rois=args.evaluation_max_rois,
							  sigma_um=args.evaluation_sigma_um, tolerance_um=args.evaluation_tolerance_um,
							  threshold=args.evaluation_threshold) if args.evaluate else None
	run_batch(records, out, cfg, output / 'reference', reference['input_path'], ref_decision,
			  args.reference_z, decision_for, flat_output=True, layer_selector=select_center_layer, save_gradients=True,
			  evaluation_options=evaluation_options,
			  plan_metadata=dict(config_path=str(args.config.resolve()),
								 reference_record=reference, reference_z=args.reference_z,
								 evaluation=evaluation_options))


if __name__ == '__main__':
	main()
