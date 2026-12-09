"""One command: rebuild the reference if needed, then inspect all inventoried stacks."""
import sys
print('sys.executable:',sys.executable,flush=True)
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(key,'1')
from pathlib import Path
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import csv
import copy
from dataclasses import replace
import gc
import json
import re
import traceback
import numpy as np
import matplotlib
if __name__ == '__main__': matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tifffile
from preprocess.config.litscan_preprocess_config import PipelineConfig
from preprocess.io.litscan_preprocess_artifacts import dump_json, save_pair, save_gradient_pair, new_run
from preprocess.core.litscan_preprocess_seam import correct_seam_pair, load_seam_decision
from preprocess.core.litscan_preprocess_subtract_bg import subtract_background_pair
from preprocess.core.litscan_preprocess_rollingball import subtract_c1_haze_pair
from preprocess.core.litscan_preprocess_distance_map import correct_contour_gain_pair
from preprocess.core.litscan_preprocess_distance_map_rim import correct_rim_gain_pair
from preprocess.core.litscan_preprocess_distance_map_e6 import correct_e6_pair
from preprocess.core.litscan_preprocess_distance_map_e6_v1 import correct_e6_pair as correct_e6_v1_pair
from preprocess.core.litscan_preprocess_foreground import region_geometry
from preprocess.core.litscan_preprocess_histogram_align import sample_pair, foreground_mask, fit_profile, align_pair
from preprocess.core.litscan_preprocess_normalize import normalize_pair, reference_windows
from preprocess.core.litscan_preprocess_convert_he import render_pseudo_he
from preprocess.core.litscan_preprocess_create_reference import ensure_reference
from preprocess.core.litscan_preprocess_custom_steps import load_custom_steps
from preprocess.io.litscan_preprocess_io import StitchedVolume, select_layer
from preprocess.litscan_preprocess_plots import summary_figure

class LayerSession:
    """One native layer in memory; only small stage previews are retained."""
    def __init__(self, volume, z, decision, output, cfg=None, *, custom_steps=None, is_reference=False):
        self.volume, self.z, self.decision = volume, int(z), decision
        self.cfg = cfg or PipelineConfig()
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.stride = max(1, int(np.ceil(max(volume.shape_yx)/1200)))
        self.pair = list(volume.read_pair(z))
        self.custom_steps = custom_steps or {}
        self.is_reference = is_reference
        self.maps = None
        self.last_preprocess_stage = '00_raw'
        self.normalized_stage = f'{len(self.cfg.stage_order) + 2:02d}_normalized'
        self.previews, self.paths = {}, {}
        self.details = dict(z=int(z), input_path=str(volume.path), pixel_um=volume.pixel_um,
                    config=self.cfg.to_dict(), scope='single_layer_inspection_not_full_stack',
                            stages=[], warnings=[], custom_steps={})
        self.record('00_raw')

    def record(self, name):
        self.paths[name] = save_pair(self.output, name, self.pair, self.volume.pixel_um, self.z)
        self.previews[name] = [np.asarray(im[::self.stride,::self.stride], np.float32).copy() for im in self.pair]
        self.details['stage_paths'] = self.paths
        dump_json(self.output/'run.json', self.details)
        gc.collect()
        return self.previews[name]

    def _distance(self, pair):
        method = self.cfg.correction_method
        if method == 'rim':
            rim_cfg = replace(self.cfg.rim, enabled=self.cfg.contour_gain.enabled)
            output, maps, details = correct_rim_gain_pair(pair, self.volume.pixel_um, rim_cfg)
        elif method == 'contour' or (method in ('e6', 'e6_v1') and not self.cfg.contour_gain.enabled):
            output, maps, details = correct_contour_gain_pair(pair, self.volume.pixel_um, self.cfg.contour_gain)
            if method in ('e6', 'e6_v1'):
                details['method'] = method
        elif method in ('e6', 'e6_v1'):
            geometry = region_geometry(pair, self.volume.pixel_um, self.cfg.contour_gain)
            maps = {key: geometry[key] for key in ('labels', 'foreground', 'stride')}
            del geometry
            correct_pair = correct_e6_pair if method == 'e6' else correct_e6_v1_pair
            output, details = correct_pair(pair, self.volume.pixel_um, self.cfg.e6)
        else:
            raise ValueError(f'Unknown intensity correction method: {method}')
        return output, details, maps

    def run_stage(self, name, index):
        label = 'c1_haze' if name == 'haze' else name
        stage_name = f'{index:02d}_{label}'
        maps = None
        try:
            pair = [np.asarray(image).copy() for image in self.pair]
            if name == 'seam':
                result, details = correct_seam_pair(pair, self.volume.pixel_um, decision=self.decision, cfg=self.cfg.seam)
            elif name == 'background':
                result, details = subtract_background_pair(pair, self.volume.pixel_um, self.cfg.background)
            elif name == 'distance':
                result, details, maps = self._distance(pair)
            elif name == 'haze':
                result, details = subtract_c1_haze_pair(pair, self.volume.pixel_um, self.cfg.c1_haze)
            else:
                config = next(step for step in self.cfg.custom_steps if step['id'] == name)
                context = dict(input_path=str(self.volume.path), z=self.z, is_reference=self.is_reference)
                result, details = self.custom_steps[name](pair, self.volume.pixel_um,
                                                          params=copy.deepcopy(config['params']), context=context)
                if not isinstance(details, dict):
                    raise ValueError('Custom step details must be an object')
                json.dumps(details, allow_nan=False)
            if not isinstance(result, (list, tuple)) or len(result) != 2:
                raise ValueError('Step must return two image channels')
            checked = [np.asarray(image) for image in result]
            if any(image.ndim != 2 or image.shape != self.pair[0].shape or image.dtype.kind not in 'uif'
                   for image in checked):
                raise ValueError('Step outputs must be real numeric 2D images with the original shape')
            if any(not np.isfinite(image[start:start + 192]).all()
                   for image in checked for start in range(0, image.shape[0], 192)):
                raise ValueError('Step outputs must be finite')
        except Exception as error:
            warning = dict(stage=name, error_type=type(error).__name__, message=str(error))
            self.details['warnings'].append(warning)
            details = dict(enabled=False, reason='error', **warning)
            status = 'error_skipped'
        else:
            self.pair = checked
            if name == 'distance':
                self.maps = maps
            enabled = {'seam': self.cfg.seam.enabled, 'background': self.cfg.background.enabled,
                       'distance': self.cfg.contour_gain.enabled, 'haze': self.cfg.c1_haze.enabled}.get(name, True)
            status = 'applied' if enabled else 'disabled'
        if name in ('seam', 'background', 'distance', 'haze'):
            self.details[label] = details
        else:
            self.details['custom_steps'][name] = details
        self.details['stages'].append(dict(id=name, stage=stage_name, status=status))
        self.last_preprocess_stage = stage_name
        return self.record(stage_name)

    def sample(self):
        if self.maps is None:
            geometry = region_geometry(self.pair, self.volume.pixel_um, self.cfg.contour_gain)
            self.maps = {key: geometry[key] for key in ('labels', 'foreground', 'stride')}
        self.samples = sample_pair(self.pair, foreground_mask(self.maps), self.maps['stride'], self.cfg.domain_align)
        self.profile = fit_profile(self.samples, self.cfg.domain_align, self.cfg.normalize)
        self.details['source_profile'] = self.profile
        dump_json(self.output/'run.json', self.details)

    def align(self, reference):
        self.reference = reference
        self.pair, self.scales = align_pair(self.pair, self.profile, reference)
        self.details.update(alignment_scales=self.scales, reference=reference.get('reference_file'),
                            reference_preparation_key=reference.get('preparation_key'))
        return self.record(f'{len(self.cfg.stage_order) + 1:02d}_aligned')

    def normalize(self):
        self.windows = reference_windows(self.reference)
        self.pair = normalize_pair(self.pair, self.windows, clip=self.cfg.normalize.clip)
        self.details['normalization_windows'] = self.windows
        return self.record(self.normalized_stage)

    def render(self):
        path = self.output/f'z{self.z:04d}_{len(self.cfg.stage_order) + 3:02d}_pseudo_he.tif'
        rgb = tifffile.memmap(path, shape=(*self.pair[0].shape,3), dtype='uint8', bigtiff=True, photometric='rgb',
                              metadata=dict(axes='YXS', pixel_um=self.volume.pixel_um, z=self.z),
                              resolution=(10000/self.volume.pixel_um,)*2, resolutionunit='CENTIMETER')
        for y in range(0,self.pair[0].shape[0],192):
            rgb[y:y+192] = render_pseudo_he([im[y:y+192] for im in self.pair], cfg=self.cfg.pseudo_he, already_normalized=True)
        rgb.flush()
        self.he = rgb[::self.stride,::self.stride].copy()
        rgb._mmap.close()
        self.details['he_tiff'] = str(path)
        dump_json(self.output/'run.json',self.details)
        return self.he

ROOTS=['J:/pathology','H:/pathology','I:/pathology/MaryHospital_preprocess','F:/Pathology/output_1120']
PATIENTS=['17184','18453','19189','21592','21864','22142','22143','22211','22585']

def read_inventory(roots, patients):
    records={}
    for root in roots:
        path=Path(root)/'inventory.json'
        if not path.exists(): continue
        for record in json.loads(path.read_text(encoding='utf-8-sig'))['stacks']:
            if str(record['patient']) not in patients or re.search(r'crop|crp',record['input_path'],re.I): continue
            old=records.get(record['stack_id'])
            if old and Path(old['input_path']) != Path(record['input_path']):
                raise ValueError('Conflicting inventory paths: '+record['stack_id'])
            records[record['stack_id']]=record
    if not records: raise ValueError('No inventory records; supply --inventory-roots containing inventory.json')
    return sorted(records.values(),key=lambda r:r['stack_id'])

def find_decision(record, roots):
    sid=record['stack_id']; token=sid.rsplit('__',1)[-1]
    found=[]
    for root in roots:
        base=Path(root)
        paths=list((base/str(record['patient'])).glob(f'*__{token}/seam/decision.json'))
        paths += [base/'step1_seam_review'/sid/'decision.json',base/sid/'decision.json']
        for path in paths:
            if path.is_file(): found.append((path,load_seam_decision(path)))
    if not found: raise FileNotFoundError('Saved seam decision not found: '+sid)
    signatures={json.dumps({k:d.get(k) for k in ('stride','decision')},sort_keys=True) for _,d in found}
    if len(signatures)>1: raise ValueError('Conflicting seam records; restrict --seam-roots: '+sid)
    return found[0]

def prepare_layer(session, on_stage=None):
    for index, name in enumerate(session.cfg.stage_order, start=1):
        if on_stage is not None:
            on_stage(name)
        session.run_stage(name, index)
    session.sample()
    return session


def process_record(record,decision,out,cfg,reference,z=None,selection_from=None,*,destination=None,layer_selector=None,custom_steps=None,save_gradients=False,evaluation_options=None):
    volume=StitchedVolume(record['input_path'])
    selection=None
    if z is None and selection_from:
        base=Path(selection_from)
        for path in [base/str(record['patient'])/(record['stack_id']+'_selection.json'),
                     base/str(record['patient'])/record['stack_id']/'selection.json']:
            if path.exists():
                selection=json.loads(path.read_text(encoding='utf-8')); z=selection['selected_z']; break
        if z is None: raise FileNotFoundError('Requested previous Z selection is missing: '+record['stack_id'])
    if z is None:
        selector = select_layer if layer_selector is None else layer_selector
        z, selection = selector(volume, cfg)
    if destination is None:
        destination=out/str(record['patient'])/record['stack_id']
    destination.mkdir(parents=True)
    dump_json(destination/'selection.json',selection or dict(selected_z=z,rule='explicit Z'))
    session=LayerSession(volume,z,decision,destination,cfg,custom_steps=custom_steps)
    prepare_layer(session, lambda name: print(record['stack_id'], f'Z{z}', name, flush=True))
    session.details['reference_warnings'] = reference.get('warnings', [])
    session.align(reference); session.normalize()
    if save_gradients:
        paths = save_gradient_pair(destination, session.pair, volume.pixel_um, z)
        session.details['gradient'] = dict(paths=paths, method='sobel_magnitude', boundary='reflect',
                                           units='normalized_intensity_per_um')
        dump_json(destination/'run.json', session.details)
    session.render()
    fig=summary_figure(session,record['stack_id']); png=destination/'summary.png'
    fig.savefig(png,dpi=130); plt.close(fig)
    if evaluation_options is not None:
        try:
            from preprocess.core.litscan_preprocess_evaluation import evaluate_layer
            session.details['evaluation'] = evaluate_layer(session, record, **evaluation_options)
            if session.details['evaluation']['status'] == 'not_evaluable':
                session.details['warnings'].append(dict(stage='evaluation', error_type='NotEvaluable',
                                                        message='No ROI has evaluable edge metrics'))
        except Exception as error:
            warning = dict(stage='evaluation', error_type=type(error).__name__, message=str(error))
            session.details['warnings'].append(warning)
            session.details['evaluation'] = dict(status='error', **warning)
        dump_json(destination/'run.json', session.details)
    warning_count = len(session.details['warnings']) + len(session.details['reference_warnings'])
    row=dict(stack_id=record['stack_id'],patient=record['patient'],z=z,
             status='COMPLETE_WITH_WARNINGS' if warning_count else 'COMPLETE',
             warning_count=warning_count,png=str(png),error='')
    row.update(c0_scale=session.scales[0],c1_scale=session.scales[1],
               c1_source_peak=session.profile['channels'][1]['anchor'],c1_reference_peak=reference['channels'][1]['anchor'])
    if evaluation_options is not None:
        evaluation = session.details['evaluation']
        row.update(evaluation_status=evaluation.get('status', 'complete'),
                   evaluation_metrics=evaluation.get('metrics', ''))
    del session; gc.collect()
    return row

def run_batch(records, out, cfg, reference_root, ref_input, ref_decision, reference_z,
              decision_for, *, z=None, selection_from=None, flat_output=False, plan_metadata=None,
              layer_selector=None, save_gradients=False, evaluation_options=None):
    custom_steps = load_custom_steps(cfg)

    def prepare_reference_layer(volume, z, decision, destination, cfg):
        return prepare_layer(LayerSession(volume, z, decision, destination, cfg,
                                          custom_steps=custom_steps, is_reference=True))

    reference = ensure_reference(ref_input, ref_decision, reference_root, cfg,
                                 z_indices=reference_z, prepare_layer=prepare_reference_layer,
                                 warning_folder=out / 'reference_uncached')
    plan = dict(records=records, config=cfg.to_dict(), reference=reference['reference_file'])
    if plan_metadata is not None:
        plan.update(plan_metadata)
    dump_json(out / 'plan.json', plan)
    rows = []
    fields = ['stack_id', 'patient', 'z', 'status', 'warning_count', 'png', 'error', 'c0_scale', 'c1_scale',
              'c1_source_peak', 'c1_reference_peak']
    if evaluation_options is not None:
        fields.extend(('evaluation_status', 'evaluation_metrics'))
    record_fields = ('id', 'region_id', 'input_path', 'seam_info_path') if flat_output else ()
    if flat_output:
        fields.extend((*record_fields, 'output_dir'))
    for record in records:
        destination = out / record['stack_id'] if flat_output else None
        try:
            decision = decision_for(record) if cfg.seam.enabled else None
            row = process_record(record, decision, out, cfg, reference, z, selection_from,
                                 destination=destination, layer_selector=layer_selector, custom_steps=custom_steps,
                                 save_gradients=save_gradients, evaluation_options=evaluation_options)
        except Exception as error:
            traceback.print_exc()
            row = dict(stack_id=record['stack_id'], patient=record['patient'], status='ERROR', error=str(error))
            error_path = destination / 'error.json' if destination is not None else out / (record['stack_id'] + '_error.json')
            dump_json(error_path, dict(error=str(error), traceback=traceback.format_exc()))
        if destination is not None:
            row.update({name: record[name] for name in record_fields}, output_dir=str(destination))
        rows.append(row)
        with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        gc.collect()
    if evaluation_options is not None:
        metrics = []
        for row in rows:
            if row.get('evaluation_metrics'):
                with Path(row['evaluation_metrics']).open(newline='', encoding='utf-8') as stream:
                    metrics.extend(csv.DictReader(stream))
        if metrics:
            with (out / 'evaluation_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
                writer.writeheader()
                writer.writerows(metrics)
            from preprocess.core.litscan_preprocess_evaluation import summarize_rows
            summaries = summarize_rows(metrics)
            if summaries:
                with (out / 'evaluation_summary.csv').open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
                    writer.writeheader()
                    writer.writerows(summaries)
    print('RESULTS:', out, flush=True)
    print('COMPLETE:', sum(row['status'] == 'COMPLETE' for row in rows),
          'WARNINGS:', sum(row['status'] == 'COMPLETE_WITH_WARNINGS' for row in rows),
          'ERROR:', sum(row['status'] == 'ERROR' for row in rows))
    if any(row['status'] == 'ERROR' for row in rows):
        raise SystemExit(1)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory-roots',nargs='+',default=ROOTS)
    parser.add_argument('--seam-roots',nargs='+',default=ROOTS)
    parser.add_argument('--raw-root',default='F:/Pathology/MaryHospital_raw')
    parser.add_argument('--output',default='J:/pathology/preprocess_litscan')
    parser.add_argument('--patients',nargs='+',default=PATIENTS)
    parser.add_argument('--stack-id',help='Optional exact stack ID')
    parser.add_argument('--selection-from',help='Prior V4/V6 run root; use the exact same Z')
    parser.add_argument('--reference-input')
    parser.add_argument('--reference-seam')
    parser.add_argument('--reference-z', nargs='+', type=int, default=(150, 218, 240),
                        help='Reference Z indices (default: 150 218 240)')
    parser.add_argument('--input',help='Optional local single-stack run instead of workstation inventory')
    parser.add_argument('--seam-decision',help='Saved decision for --input')
    parser.add_argument('--z',type=int,help='Explicit Z; otherwise choose an informative central candidate')
    parser.add_argument('--no-seam', action='store_true', help='Skip seam correction')
    parser.add_argument('--no-background', action='store_true', help='Skip smooth background subtraction')
    parser.add_argument('--correction-method', choices=('contour', 'e6', 'rim'), default='contour',
                        help='Intensity correction after background subtraction (default: contour)')
    parser.add_argument('--e6-foreground-method', choices=('original', 'contour_rules'), default='original',
                        help='Foreground detection for E6 (default: original)')
    parser.add_argument('--no-contour-gain', action='store_true', help='Skip the selected intensity correction')
    parser.add_argument('--no-c1-haze', action='store_true', help='Skip C1 rolling-ball haze subtraction')
    args=parser.parse_args(argv); cfg=PipelineConfig()
    cfg.correction_method = args.correction_method
    cfg.e6.foreground_method = args.e6_foreground_method
    if args.no_seam: cfg.seam.enabled = False
    if args.no_background: cfg.background.enabled = False
    if args.no_contour_gain: cfg.contour_gain.enabled = False
    if args.no_c1_haze: cfg.c1_haze.enabled = False
    out=new_run(args.output,'run')
    if args.input:
        if not args.reference_input:
            parser.error('--input requires --reference-input')
        if cfg.seam.enabled and (not args.seam_decision or not args.reference_seam):
            parser.error('--input requires --seam-decision and --reference-seam when seam correction is enabled')
        records=[dict(stack_id='18453__S__local',patient='18453',input_path=args.input)]
        ref_input=args.reference_input
        ref_decision=load_seam_decision(args.reference_seam) if cfg.seam.enabled else None
    else:
        all_records=read_inventory(args.inventory_roots,PATIENTS)
        ref_record=next((r for r in all_records if r['stack_id']=='21592__F__2b21f83d41'),None)
        if ref_record is None: raise ValueError('Reference 21592F is missing from the inventories')
        ref_input=args.reference_input or ref_record['input_path']
        ref_decision=(load_seam_decision(args.reference_seam) if args.reference_seam else find_decision(ref_record,args.seam_roots)[1]) if cfg.seam.enabled else None
        records=[r for r in all_records if str(r['patient']) in args.patients and (not args.stack_id or r['stack_id']==args.stack_id)]
        if not records: raise ValueError('No matching target stacks')
        root=Path(args.raw_root).resolve()
        for record in records:
            if not Path(record['input_path']).resolve().is_relative_to(root):
                raise ValueError('Inventory raw input is outside --raw-root: '+record['input_path'])
    def decision_for(record):
        return load_seam_decision(args.seam_decision) if args.input else find_decision(record,args.seam_roots)[1]

    run_batch(records, out, cfg, Path(args.output) / 'reference', ref_input, ref_decision,
              args.reference_z, decision_for, z=args.z, selection_from=args.selection_from)

if __name__=='__main__': main()
