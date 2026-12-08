"""One command: rebuild the reference if needed, then inspect all inventoried stacks."""
import sys
print('sys.executable:',sys.executable,flush=True)
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ.setdefault(key,'1')
from pathlib import Path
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
from .config import PipelineConfigV8 as PipelineConfig, PACKAGE_ROOT
from .common.io_utils import StitchedVolume, dump_json, new_run
from .foreground import region_geometry
from .seam import load_seam_decision
from .workflow import LayerSession
from .pipeline import ensure_reference
from .plots import summary_figure


def read_inventory(roots, patients):
    records={}
    for root in roots:
        path=Path(root)/'inventory.json'
        if not path.exists(): continue
        for record in json.loads(path.read_text(encoding='utf-8-sig'))['stacks']:
            if (patients is not None and str(record['patient']) not in patients) or re.search(r'crop|crp',record['input_path'],re.I): continue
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

def select_layer(volume,cfg):
    """Same central candidate fractions as V4; largest reliable foreground area, near-center tie break."""
    candidates=sorted({round(f*(volume.n_z-1)) for f in (.35,.425,.5,.575,.65)})
    rows=[]; stride=max(1,int(np.ceil(max(volume.shape_yx)/1000)))
    from dataclasses import replace
    for z in candidates:
        row=dict(z=z,eligible=False)
        try:
            pair=[]
            for c in (0,1):
                native=volume.read(z,c)
                cover=native[::stride,::stride]
                if not np.isfinite(cover).all(): raise ValueError('Nonfinite acquisition')
                if np.issubdtype(cover.dtype,np.integer) and np.any(cover>0):
                    if np.mean(cover[cover>0]==np.iinfo(cover.dtype).max)>.05: raise ValueError('Excess saturation')
                pair.append(cover.copy()); del cover,native
            maps=region_geometry(pair,volume.pixel_um*stride,replace(cfg.contour_gain,working_size=1000),post_background=False)
            area=float(np.sum(maps['labels']>0)*(volume.pixel_um*stride*maps['stride'])**2/1e6)
            if area<.001: raise ValueError('Empty/insufficient foreground')
            row.update(eligible=True,area_mm2=area)
            del pair,maps
        except (ValueError,OSError,IndexError) as error: row['reason']=str(error)
        rows.append(row)
        print('SELECT',row,flush=True)
    good=[r for r in rows if r['eligible']]
    if not good: raise ValueError('No informative central candidate layer')
    maximum=max(r['area_mm2'] for r in good)
    chosen=min([r for r in good if r['area_mm2']>=.95*maximum],key=lambda r:(abs(r['z']-(volume.n_z-1)/2),r['z']))['z']
    return chosen,dict(selected_z=chosen,candidates=rows,rule='central 35–65%; >=95% best area, nearest center')

def process_record(record,decision,out,cfg,reference,z=None,selection_from=None):
    volume=StitchedVolume(record['input_path'])
    selection=None
    if z is None and selection_from:
        base=Path(selection_from)
        for path in [base/str(record['patient'])/(record['stack_id']+'_selection.json'),
                     base/str(record['patient'])/record['stack_id']/'selection.json']:
            if path.exists():
                selection=json.loads(path.read_text(encoding='utf-8')); z=selection['selected_z']; break
        if z is None: raise FileNotFoundError('Requested previous Z selection is missing: '+record['stack_id'])
    if z is None: z,selection=select_layer(volume,cfg)
    destination=out/str(record['patient'])/record['stack_id']
    destination.mkdir(parents=True)
    dump_json(destination/'selection.json',selection or dict(selected_z=z,rule='explicit Z'))
    session=LayerSession(volume,z,decision,destination,cfg)
    for name in ('seam','background','geometry','haze','distance'):
        print(record['stack_id'],f'Z{z}',name,flush=True); getattr(session,name)()
    session.align(reference); session.normalize(); session.render()
    fig=summary_figure(session,record['stack_id']); png=destination/'summary.png'
    fig.savefig(png,dpi=130); plt.close(fig)
    row=dict(stack_id=record['stack_id'],patient=record['patient'],z=z,status='COMPLETE',png=str(png),error='')
    row.update(c0_scale=session.scales[0],c1_scale=session.scales[1],
               c1_source_peak=session.profile['channels'][1]['anchor'],c1_reference_peak=reference['channels'][1]['anchor'])
    del session; gc.collect()
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory-roots',nargs='+',required=True)
    parser.add_argument('--seam-roots',nargs='+',required=True)
    parser.add_argument('--raw-root',required=True)
    parser.add_argument('--output',default='results',
                        help='Output parent for all TIFFs, figures, metadata and reference cache')
    parser.add_argument('--patients',nargs='+',default=None)
    parser.add_argument('--stack-id',help='Optional exact stack ID')
    parser.add_argument('--selection-from',help='Prior V4/V6 run root; use the exact same Z')
    parser.add_argument('--reference-stack-id', help='Reference inventory ID, or use explicit reference input/seam')
    parser.add_argument('--reference-z',nargs='+',type=int,required=True,help='Reference layers, zero-based')
    parser.add_argument('--reference-input')
    parser.add_argument('--reference-seam')
    parser.add_argument('--input',help='Optional local single-stack run instead of workstation inventory')
    parser.add_argument('--seam-decision',help='Saved decision for --input')
    parser.add_argument('--z',type=int,help='Explicit Z; otherwise choose an informative central candidate')
    args=parser.parse_args(); cfg=PipelineConfig()
    out=new_run(args.output,'run')
    if args.input:
        if not args.seam_decision or not args.reference_input or not args.reference_seam:
            parser.error('--input requires --seam-decision, --reference-input, --reference-seam')
        records=[dict(stack_id='local',patient='local',input_path=args.input)]
        ref_input=args.reference_input; ref_decision=load_seam_decision(args.reference_seam)
    else:
        all_records=read_inventory(args.inventory_roots,None)
        if args.reference_input and args.reference_seam:
            ref_input=args.reference_input
            ref_decision=load_seam_decision(args.reference_seam)
        else:
            ref_record=next((r for r in all_records if r['stack_id']==args.reference_stack_id),None)
            if ref_record is None: parser.error('Supply --reference-stack-id or --reference-input and --reference-seam')
            ref_input=ref_record['input_path']
            ref_decision=find_decision(ref_record,args.seam_roots)[1]
        records=[r for r in all_records if (args.patients is None or str(r['patient']) in args.patients) and (not args.stack_id or r['stack_id']==args.stack_id)]
        if not records: raise ValueError('No matching target stacks')
        root=Path(args.raw_root).resolve()
        for record in records:
            if not Path(record['input_path']).resolve().is_relative_to(root):
                raise ValueError('Inventory raw input is outside --raw-root: '+record['input_path'])
    reference=ensure_reference(ref_input,ref_decision,Path(args.output)/'reference',cfg,z_indices=tuple(args.reference_z))
    dump_json(out/'plan.json',dict(records=records,config=cfg.to_dict(),reference=reference['reference_file'], scope='single_layer_per_stack_not_full_volume'))
    rows=[]
    fields=['stack_id','patient','z','status','png','error','c0_scale','c1_scale','c1_source_peak','c1_reference_peak']
    for record in records:
        try:
            decision=load_seam_decision(args.seam_decision) if args.input else find_decision(record,args.seam_roots)[1]
            rows.append(process_record(record,decision,out,cfg,reference,args.z,args.selection_from))
        except Exception as error:
            traceback.print_exc()
            rows.append(dict(stack_id=record['stack_id'],patient=record['patient'],status='ERROR',error=str(error)))
            dump_json(out/(record['stack_id']+'_error.json'),dict(error=str(error),traceback=traceback.format_exc()))
        with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
        gc.collect()
    print('RESULTS:',out,flush=True)
    print('COMPLETE:',sum(r['status']=='COMPLETE' for r in rows),'ERROR:',sum(r['status']=='ERROR' for r in rows))
    if any(r['status']=='ERROR' for r in rows): raise SystemExit(1)

if __name__=='__main__': main()
