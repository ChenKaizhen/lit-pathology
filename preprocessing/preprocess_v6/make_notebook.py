"""Generate the step-by-step V6 notebook; all processing remains in Python modules."""
import sys
print('sys.executable:',sys.executable,flush=True)
import json
from pathlib import Path
from textwrap import dedent

cells=[]
def code(source):
    cells.append(dict(cell_type='code',id=f'step-{len(cells)+1}',metadata={},execution_count=None,outputs=[],source=dedent(source).strip()))
code('''
# 1. Inputs and raw layer. Change paths/Z here; all native stage TIFFs are saved.
import sys
print('sys.executable:',sys.executable,flush=True)
from pathlib import Path
import matplotlib.pyplot as plt
HERE=Path.cwd()
PACKAGE=HERE if (HERE/'volume_io.py').exists() else HERE/'preprocess_v6'
sys.path.insert(0,str(PACKAGE.parent))
from preprocess_v6.config import PipelineConfig, DEFAULT_CASE, DEFAULT_REFERENCE_STACK_PATH
from preprocess_v6.io_utils import StitchedVolume, new_run
from preprocess_v6.workflow import LayerSession
from preprocess_v6.seam import load_seam_decision
from preprocess_v6.reference import ensure_reference
from preprocess_v6.plots import stage_figure, draw_histogram, summary_figure
cfg=PipelineConfig()
RAW_PATH=DEFAULT_CASE
REFERENCE_INPUT=DEFAULT_REFERENCE_STACK_PATH
SEAM_PATH=PACKAGE/'assets/seam_18453S.json'
REFERENCE_SEAM=PACKAGE/'assets/seam_21592F.json'
Z=210
# On the workstation, reuse the inventory paths and existing seam decisions.
if not Path(RAW_PATH).exists():
    from preprocess_v6.run_workstation import read_inventory, find_decision, ROOTS, PATIENTS
    records=read_inventory(ROOTS,PATIENTS)
    target=next(r for r in records if r['stack_id']=='18453__S__e402e4425f')
    ref_record=next(r for r in records if r['stack_id']=='21592__F__2b21f83d41')
    RAW_PATH=target['input_path']; REFERENCE_INPUT=ref_record['input_path']
    SEAM_PATH=find_decision(target,ROOTS)[0]; REFERENCE_SEAM=find_decision(ref_record,ROOTS)[0]
out=new_run(PACKAGE/'notebook_results','18453S')
session=LayerSession(StitchedVolume(str(RAW_PATH)),Z,load_seam_decision(SEAM_PATH),out,cfg)
def display_stage(name):
    fig=stage_figure(session.previews[name],name)
    fig.savefig(out/(name+'.png'),dpi=130); plt.show(); plt.close(fig)
display_stage('00_raw')
print('Results:',out)
''')
for method,name,comment in [('seam','01_seam','Seam gain: unchanged V5 algorithm'),
                             ('background','02_background','Background surface subtraction: unchanged'),
                             ('distance','03_distance','Local distance-map correction: unchanged'),
                             ('haze','04_c1_haze','C1 haze removal: unchanged; fit the source distribution')]:
    code(f'# {len(cells)+1}. {comment}\nsession.{method}()\ndisplay_stage({name!r})')
code('''
# 6. Rebuild the matching reference if missing, then align C1 by its rightmost fitted peak.
reference=ensure_reference(REFERENCE_INPUT,load_seam_decision(REFERENCE_SEAM),PACKAGE/'reference',cfg)
session.align(reference)
display_stage('05_aligned')
fig,axes=plt.subplots(1,2,figsize=(15,5))
for c in (0,1): draw_histogram(axes[c],session,c)
fig.tight_layout(); fig.savefig(out/'histograms.png',dpi=140); plt.show(); plt.close(fig)
print('Scales:',session.scales)
print('C1 selected fitted peak:',session.profile['channels'][1]['peak_fit']['selected'])
''')
code('''
# 7. Fixed reference-domain normalization: unchanged V5 percentiles and clipping.
session.normalize()
display_stage('06_normalized')
print('Reference windows:',session.windows)
''')
code('''
# 8. Native-resolution H&E TIFF and complete stage/histogram/H&E comparison.
session.render()
fig,ax=plt.subplots(figsize=(13,9)); ax.imshow(session.he); ax.axis('off')
ax.set_title('V6 pseudo-H&E | rightmost fitted C1 peak')
fig.tight_layout(); fig.savefig(out/'07_pseudo_he.png',dpi=140); plt.show(); plt.close(fig)
fig=summary_figure(session,'18453S')
fig.savefig(out/'summary.png',dpi=130); plt.show(); plt.close(fig)
print('All TIFFs and comparison images:',out)
''')
path=Path(__file__).resolve().parent/'preprocess_v6.ipynb'
path.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                                                     language_info=dict(name='python')),nbformat=4,nbformat_minor=5),indent=1),encoding='utf-8')
print(path)
