"""Process selected or all Z planes of each target stack from a local batch JSON."""

import argparse
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat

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


def discover_stacks(input_root):
	root = Path(input_root).resolve()
	if not root.is_dir():
		raise ValueError(f'InputPath is not a directory: {root}')
	records, events = [], []

	def on_error(error):
		events.append(dict(path=str(error.filename or root), status='error', reason=str(error)))

	for directory, dirs, files in os.walk(root, onerror=on_error, followlinks=False):
		children = []
		for name in dirs:
			child = Path(directory) / name
			try:
				attributes = child.lstat()
			except OSError as error:
				on_error(error)
				continue
			if stat.S_ISLNK(attributes.st_mode) or getattr(attributes, 'st_file_attributes', 0) & 0x400:
				events.append(dict(path=str(child), status='skipped', reason='directory link'))
				continue
			children.append(name)
		dirs[:] = sorted(children, key=lambda name: (name.casefold(), name))
		if 'mda_summary.json' not in files:
			continue
		folder = Path(directory)
		summary = folder / 'mda_summary.json'
		try:
			metadata = json.loads(summary.read_text(encoding='utf-8-sig'))
			if not isinstance(metadata, dict):
				raise ValueError('Summary must be a JSON object')
			positions = metadata['Number of Positions']
			channels = metadata['Number of Channels']
			if type(positions) is not int or type(channels) is not int:
				raise ValueError('Position and channel counts must be integers')
		except (OSError, ValueError, KeyError) as error:
			events.append(dict(path=str(summary), status='error', reason=str(error)))
			continue
		if positions != 1 or channels != 2:
			events.append(dict(path=str(summary), status='skipped', reason='position or channel count mismatch'))
			continue
		relative = folder.relative_to(root)
		stack_id = relative.as_posix()
		patient = relative.parts[0] if relative.parts else '__root__'
		decision = folder / 'decision.json'
		try:
			decision.stat()
		except FileNotFoundError:
			decision = None
		except OSError:
			pass
		records.append(dict(id=patient, patient=patient, region_id=stack_id, stack_id=stack_id,
						input_path=str(folder), relative_path=stack_id,
						seam_info_path=str(decision) if decision is not None else None))
	records.sort(key=lambda record: (record['relative_path'].casefold(), record['relative_path']))
	events.sort(key=lambda event: (event['path'].casefold(), event['path']))
	return records, events


def validate_output_layout(records, *, multi_layer=False):
	paths = {Path(record['relative_path']) for record in records}
	root_names = {'plan.json', 'summary.csv', 'evaluation_metrics.csv', 'evaluation_summary.csv'}
	stage_names = {'selection.json', 'run.json', 'error.json', 'summary.png', 'evaluation'}
	for path in paths:
		for index, part in enumerate(path.parts):
			parent = Path(*path.parts[:index])
			name = part.casefold()
			if (index == 0 and name in root_names) or (parent in paths and
					(name in stage_names or re.fullmatch(r'z\d+_.*\.tiff?', name)
					 or (multi_layer and re.fullmatch(r'z\d{4,}', name)))):
				raise ValueError(f'Input directory conflicts with generated output: {path}')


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


def load_batch_config(path, *, include_options=False, output=None, z_percentages=None, all_z=False, workers=None):
	path = Path(path).resolve()
	data = json.loads(path.read_text(encoding='utf-8-sig'))
	if not isinstance(data, dict):
		raise ValueError('Batch configuration must be a JSON object')
	root_field = 'input_root' if 'input_root' in data else 'InputPath'
	root = Path(resolve_path(required_text(data, root_field, 'config'), path.parent))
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
	save_intermediate = params[0].get('save_intermediate_visualizations', 1)
	if type(save_intermediate) is not int or save_intermediate not in (0, 1):
		raise ValueError('base_params[0].save_intermediate_visualizations must be the integer 0 or 1')
	save_normalized_channels = params[0].get('save_normalized_channels', 0)
	if type(save_normalized_channels) is not int or save_normalized_channels not in (0, 1):
		raise ValueError('base_params[0].save_normalized_channels must be the integer 0 or 1')
	save_raw_channels = params[0].get('save_raw_channels', 1)
	if type(save_raw_channels) is not int or save_raw_channels not in (0, 1):
		raise ValueError('base_params[0].save_raw_channels must be the integer 0 or 1')
	workers = params[0].get('workers', 1) if workers is None else workers
	if type(workers) is not int or workers < 1:
		raise ValueError('workers must be a positive integer')
	process_all_z = params[0].get('process_all_z', 0)
	if type(process_all_z) is not int or process_all_z not in (0, 1):
		raise ValueError('base_params[0].process_all_z must be the integer 0 or 1')
	if all_z and z_percentages is not None:
		raise ValueError('--all-z and --z-percent cannot be used together')
	percentages = None
	if all_z:
		mode, source = 'all', 'command_line'
	elif z_percentages is not None:
		mode, source = 'percentages', 'command_line'
		percentages = validate_z_percentages(z_percentages)
	elif process_all_z:
		if 'target_z_percentages' in params[0]:
			raise ValueError('Remove target_z_percentages when process_all_z is 1, or set process_all_z to 0')
		mode, source = 'all', 'config'
	elif 'target_z_percentages' in params[0]:
		mode, source = 'percentages', 'config'
		percentages = validate_z_percentages(params[0]['target_z_percentages'])
	else:
		mode, source = 'center', 'default'
	separate_layers = mode == 'all' or (percentages is not None and len(percentages) > 1)
	cfg.stage_order = params[0].get('stage_order', cfg.stage_order)
	cfg.custom_steps = params[0].get('custom_steps', [])
	configure_steps(cfg, path.parent)

	references = data.get('references_info')
	if not isinstance(references, list) or len(references) != 1:
		raise ValueError('references_info must contain exactly one reference')
	reference = parse_record(references[0], root, cfg.seam.enabled, 'references_info[0]')
	input_path = data.get('InputPath')
	events = []
	if input_path is not None:
		if 'process_stack_info' in data:
			raise ValueError('InputPath and process_stack_info cannot be used together')
		scan_root = Path(resolve_path(required_text(data, 'InputPath', 'config'), path.parent)).resolve()
		if output is not None:
			output_path = Path(output).resolve()
			if output_path == scan_root or scan_root in output_path.parents:
				raise ValueError('OutputPath must not be inside InputPath')
		records, events = discover_stacks(scan_root)
		if not records:
			raise ValueError(f'No eligible stacks found in {scan_root}; scan issues: {events}')
		validate_output_layout(records, multi_layer=separate_layers)
	else:
		scan_root = None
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
	options = dict(input_path=str(scan_root) if scan_root is not None else None,
				   scan_events=events, save_intermediate=bool(save_intermediate),
				   save_normalized_channels=bool(save_normalized_channels),
				   save_raw_channels=bool(save_raw_channels), workers=workers,
				   target_z_percentages=percentages, target_z_mode=mode, target_z_source=source)
	return (cfg, reference, records, options) if include_options else (cfg, reference, records)


def select_center_layer(volume, _cfg):
	z = round(0.5 * (volume.n_z - 1))
	return z, dict(selected_z=z, rule='center Z (50%, no candidate evaluation)')


def validate_z_percentages(percentages):
	if not isinstance(percentages, list) or not percentages:
		raise ValueError('target_z_percentages must be a non-empty array')
	if any(type(value) not in (int, float) or not 0 <= value <= 100 for value in percentages):
		raise ValueError('target_z_percentages must contain finite numbers between 0 and 100')
	if len(set(percentages)) != len(percentages):
		raise ValueError('target_z_percentages must not contain duplicates')
	return list(percentages)


def select_percentage_layers(volume, percentages):
	percentages = validate_z_percentages(percentages)
	if volume.n_z < 1:
		raise ValueError('Input volume must have at least one Z layer')
	selected = {}
	for percentage in percentages:
		z = round((volume.n_z - 1) * percentage / 100)
		selected.setdefault(z, []).append(percentage)
	return [dict(selected_z=z, n_z=volume.n_z, requested_percentages=percentages,
				percentages=mapped, rule='round((n_z - 1) * percentage / 100), ties to even')
			for z, mapped in selected.items()]


def select_all_layers(volume):
	n_z = volume.n_z
	if n_z < 1:
		raise ValueError('Input volume must have at least one Z layer')
	return (dict(selected_z=z, n_z=n_z, rule='all Z layers in ascending order') for z in range(n_z))


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='Batch JSON path (default: %(default)s)')
	parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Batch output root (default: %(default)s)')
	parser.add_argument('--reference-z', nargs='+', type=int, default=(50, 73, 80), help='Zero-based reference Z indices')
	z_options = parser.add_mutually_exclusive_group()
	z_options.add_argument('--z-percent', nargs='+', type=float, help='Target Z percentages from 0 to 100 (overrides JSON)')
	z_options.add_argument('--all-z', dest='all_z', type=bool, default=True, help='Process every Z layer of each target stack')
	z_options.add_argument('--no-all-z', dest='all_z', type=bool, default=False, help='Use Z selection from JSON')
	parser.add_argument('--workers', type=int, default=20, help='Number of layer worker processes (overrides JSON, default: 1)')
	parser.add_argument('--evaluate', action='store_true', help='Evaluate structure preservation for target layers')
	parser.add_argument('--evaluation-roi-size', type=int, default=512, help='Evaluation ROI width in pixels')
	parser.add_argument('--evaluation-max-rois', type=int, default=12, help='Maximum ROIs per target')
	parser.add_argument('--evaluation-sigma-um', type=float, default=1.0, help='Evaluation smoothing sigma in micrometers')
	parser.add_argument('--evaluation-min-gradient', type=float, default=0.001, help='Experimental minimum gradient RMS per micrometer')
	parser.add_argument('--evaluation-min-coverage', type=float, default=0.8, help='Minimum valid tissue fraction per ROI')
	args = parser.parse_args(argv)
	if min(args.reference_z) < 0 or len(set(args.reference_z)) != len(args.reference_z):
		parser.error('--reference-z requires distinct, non-negative indices')
	if (args.evaluation_roi_size < 8 or args.evaluation_max_rois < 1
			or not math.isfinite(args.evaluation_sigma_um) or args.evaluation_sigma_um < 0
			or not math.isfinite(args.evaluation_min_gradient) or args.evaluation_min_gradient <= 0
			or not math.isfinite(args.evaluation_min_coverage) or not 0 <= args.evaluation_min_coverage <= 1):
		parser.error('Invalid evaluation ROI size, count, smoothing, gradient or coverage')
	try:
		cfg, reference, records, options = load_batch_config(args.config, include_options=True, output=args.output,
																					 z_percentages=args.z_percent,
																					 all_z=args.all_z and args.z_percent is None, workers=args.workers)
	except (OSError, ValueError) as error:
		parser.error(f'{args.config}: {error}')
	for event in options['scan_events']:
		print(f"SCAN {event['status'].upper()}: {event['path']}: {event['reason']}", flush=True)

	matplotlib.use('Agg')
	from .litscan_preprocess_pipeline import run_batch

	def decision_for(record):
		path = record['seam_info_path']
		return load_seam_decision(path) if path is not None else None

	try:
		ref_decision = decision_for(reference) if cfg.seam.enabled else None
	except (OSError, ValueError) as error:
		parser.error(f"Reference {reference['stack_id']} seam decision: {error}")
	output = args.output.resolve()
	out = new_run(output, 'run')
	evaluation_options = dict(roi_size=args.evaluation_roi_size, max_rois=args.evaluation_max_rois,
							  sigma_um=args.evaluation_sigma_um, min_gradient=args.evaluation_min_gradient,
							  min_coverage=args.evaluation_min_coverage) if args.evaluate else None
	percentages = options['target_z_percentages']
	all_z = options['target_z_mode'] == 'all'
	selections_for = select_all_layers if all_z else None
	plan_options = dict(options)
	if percentages is not None:
		def selections_for(volume):
			return select_percentage_layers(volume, percentages)
	elif not all_z:
		plan_options['target_z_percentages'] = [50]
	run_batch(records, out, cfg, output / 'reference', reference['input_path'], ref_decision,
			  args.reference_z, decision_for, flat_output=True, layer_selector=select_center_layer, save_gradients=True,
			  destination_for=(lambda record: out / record['relative_path']) if options['input_path'] else None,
			  save_intermediate=options['save_intermediate'],
			  save_normalized_channels=options['save_normalized_channels'],
			  save_raw_channels=options['save_raw_channels'],
			  workers=options['workers'],
			  selections_for=selections_for,
			  separate_layers=all_z or (percentages is not None and len(percentages) > 1),
			  evaluation_options=evaluation_options,
			  plan_metadata=dict(config_path=str(args.config.resolve()),
								 reference_record=reference, reference_z=args.reference_z,
								 evaluation=evaluation_options, **plan_options))
	if any(event['status'] == 'error' for event in options['scan_events']):
		raise SystemExit(1)


if __name__ == '__main__':
	main()
