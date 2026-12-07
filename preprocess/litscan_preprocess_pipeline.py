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
from preprocess.io.litscan_preprocess_artifacts import dump_json, save_pair, new_run
from preprocess.core.litscan_preprocess_seam import correct_seam_pair, load_seam_decision
from preprocess.core.litscan_preprocess_subtract_bg import subtract_background_pair
from preprocess.core.litscan_preprocess_rollingball import subtract_c1_haze_pair
from preprocess.core.litscan_preprocess_distance_map import correct_contour_gain_pair
from preprocess.core.litscan_preprocess_distance_map_e6 import correct_e6_pair
from preprocess.core.litscan_preprocess_distance_map_e6_v1 import correct_e6_pair as correct_e6_v1_pair
from preprocess.core.litscan_preprocess_foreground import region_geometry
from preprocess.core.litscan_preprocess_histogram_align import sample_pair, foreground_mask, fit_profile, align_pair, alignment_scales
from preprocess.core.litscan_preprocess_normalize import normalize_pair, reference_windows
from preprocess.core.litscan_preprocess_convert_he import render_pseudo_he
from preprocess.core.litscan_preprocess_create_reference import ensure_reference
from preprocess.io.litscan_preprocess_io import StitchedVolume, select_layer
from preprocess.litscan_preprocess_plots import summary_figure

class LayerSession:
    """One native layer in memory; only small stage previews are retained."""
    def __init__(self, volume, z, decision, output, cfg=None):
        self.volume, self.z, self.decision = volume, int(z), decision
        self.cfg = cfg or PipelineConfig()
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.stride = max(1, int(np.ceil(max(volume.shape_yx)/1200)))
        self.pair = list(volume.read_pair(z))
        self.previews, self.paths = {}, {}
        self.details = dict(z=int(z), input_path=str(volume.path), pixel_um=volume.pixel_um,
                            config=self.cfg.to_dict(), scope='single_layer_inspection_not_full_stack')
        self.record('00_raw')

    def record(self, name):
        self.paths[name] = save_pair(self.output, name, self.pair, self.volume.pixel_um, self.z)
        self.previews[name] = [np.asarray(im[::self.stride,::self.stride], np.float32).copy() for im in self.pair]
        self.details['stage_paths'] = self.paths
        dump_json(self.output/'run.json', self.details)
        gc.collect()
        return self.previews[name]

    def seam(self):
        self.pair, self.details['seam'] = correct_seam_pair(self.pair, self.volume.pixel_um,
                                                          decision=self.decision, cfg=self.cfg.seam)
        return self.record('01_seam')

    def background(self):
        self.pair, self.details['background'] = subtract_background_pair(self.pair, self.volume.pixel_um, self.cfg.background)
        return self.record('02_background')

    def distance(self):
        method = self.cfg.correction_method
        if method == 'contour' or (method in ('e6', 'e6_v1') and not self.cfg.contour_gain.enabled):
            self.pair, self.maps, self.details['distance'] = correct_contour_gain_pair(self.pair, self.volume.pixel_um, self.cfg.contour_gain)
            if method in ('e6', 'e6_v1'):
                self.details['distance']['method'] = method
        elif method in ('e6', 'e6_v1'):
            geometry = region_geometry(self.pair, self.volume.pixel_um, self.cfg.contour_gain)
            self.maps = {key: geometry[key] for key in ('labels', 'foreground', 'stride')}
            del geometry
            correct_pair = correct_e6_pair if method == 'e6' else correct_e6_v1_pair
            self.pair, self.details['distance'] = correct_pair(self.pair, self.volume.pixel_um, self.cfg.e6)
        else:
            raise ValueError(f'Unknown intensity correction method: {method}')
        return self.record('03_distance')

    def haze(self):
        self.pair, self.details['c1_haze'] = subtract_c1_haze_pair(self.pair, self.volume.pixel_um, self.cfg.c1_haze)
        self.samples = sample_pair(self.pair, foreground_mask(self.maps), self.maps['stride'], self.cfg.domain_align)
        self.profile = fit_profile(self.samples, self.cfg.domain_align, self.cfg.normalize)
        self.details['source_profile'] = self.profile
        return self.record('04_c1_haze')

    def align(self, reference):
        self.reference = reference
        self.pair, self.scales = align_pair(self.pair, self.profile, reference)
        self.details.update(alignment_scales=self.scales, reference=reference.get('reference_file'),
                            reference_preparation_key=reference.get('preparation_key'))
        return self.record('05_aligned')

    def normalize(self):
        self.windows = reference_windows(self.reference)
        self.pair = normalize_pair(self.pair, self.windows, clip=self.cfg.normalize.clip)
        self.details['normalization_windows'] = self.windows
        return self.record('06_normalized')

    def render(self):
        path = self.output/f'z{self.z:04d}_07_pseudo_he.tif'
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

    def p95_control_he(self):
        """Same upstream pixels/reference windows; change only the C1 anchor to P95."""
        scales = alignment_scales(self.profile,self.reference)
        scales[1] = self.reference['channels'][1]['p95']/self.profile['channels'][1]['p95']
        pair = [im*np.float32(scales[c]) for c,im in enumerate(self.previews['04_c1_haze'])]
        normalized = normalize_pair(pair, self.windows, clip=self.cfg.normalize.clip)
        return render_pseudo_he(normalized, cfg=self.cfg.pseudo_he, already_normalized=True)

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
    for name in ('seam', 'background', 'distance', 'haze'):
        if on_stage is not None:
            on_stage(name)
        getattr(session, name)()
    return session


def process_record(record,decision,out,cfg,reference,z=None,selection_from=None,*,destination=None,layer_selector=None):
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
    session=LayerSession(volume,z,decision,destination,cfg)
    prepare_layer(session, lambda name: print(record['stack_id'], f'Z{z}', name, flush=True))
    session.align(reference); session.normalize(); session.render()
    fig=summary_figure(session,record['stack_id']); png=destination/'summary.png'
    fig.savefig(png,dpi=130); plt.close(fig)
    row=dict(stack_id=record['stack_id'],patient=record['patient'],z=z,status='COMPLETE',png=str(png),error='')
    row.update(c0_scale=session.scales[0],c1_scale=session.scales[1],
               c1_source_peak=session.profile['channels'][1]['anchor'],c1_reference_peak=reference['channels'][1]['anchor'])
    del session; gc.collect()
    return row

def run_batch(records, out, cfg, reference_root, ref_input, ref_decision, reference_z,
              decision_for, *, z=None, selection_from=None, flat_output=False, plan_metadata=None,
              layer_selector=None):
    def prepare_reference_layer(volume, z, decision, destination, cfg):
        return prepare_layer(LayerSession(volume, z, decision, destination, cfg))

    reference = ensure_reference(ref_input, ref_decision, reference_root, cfg,
                                 z_indices=reference_z, prepare_layer=prepare_reference_layer)
    plan = dict(records=records, config=cfg.to_dict(), reference=reference['reference_file'])
    if plan_metadata is not None:
        plan.update(plan_metadata)
    dump_json(out / 'plan.json', plan)
    rows = []
    fields = ['stack_id', 'patient', 'z', 'status', 'png', 'error', 'c0_scale', 'c1_scale',
              'c1_source_peak', 'c1_reference_peak']
    record_fields = ('id', 'region_id', 'input_path', 'seam_info_path') if flat_output else ()
    if flat_output:
        fields.extend((*record_fields, 'output_dir'))
    for record in records:
        destination = out / record['stack_id'] if flat_output else None
        try:
            decision = decision_for(record) if cfg.seam.enabled else None
            row = process_record(record, decision, out, cfg, reference, z, selection_from,
                                 destination=destination, layer_selector=layer_selector)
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
    print('RESULTS:', out, flush=True)
    print('COMPLETE:', sum(row['status'] == 'COMPLETE' for row in rows),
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
    parser.add_argument('--correction-method', choices=('contour', 'e6'), default='contour',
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
