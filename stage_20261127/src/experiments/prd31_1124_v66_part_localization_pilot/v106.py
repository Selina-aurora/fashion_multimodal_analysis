#!/usr/bin/env python3
"""Resolution-only pilot on frozen V69; native source pixels, no retraining."""
import argparse, collections, hashlib, json, math, pathlib, shutil, time, traceback, zipfile
H=pathlib.Path(__file__).resolve().parent
O=H/'output_v106'; DEST=H.parent/'PRD31_1127_V106_PART_RESOLUTION_PILOT_AB_RESULTS.zip'; LATEST=H.parent/'00_PRD_LATEST/by_name'/DEST.name

def need(x,msg):
    if not x: raise RuntimeError(msg)
def scalar(x):
    if hasattr(x,'item'): return x.item()
    raise TypeError(type(x).__name__)
def write(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=scalar,allow_nan=False)); tmp.replace(p)
def compare(ref,rows,key,idx):
    r={key(x):x for x in ref}; q={key(x):x for x in rows}; need(len(r)==len(ref) and len(q)==len(rows) and set(r)==set(q),'KEY_MISMATCH')
    groups={'all':lambda x:True,'pocket':lambda x:x['category']==32,'neckline':lambda x:x['category']==33,'tiny':lambda x:x['area_fraction']<.001}; out={}
    for n,fn in groups.items():
        ids=[k for k,x in r.items() if fn(x)]; c=collections.Counter((bool(r[k]['sweep'][idx]['success']),bool(q[k]['sweep'][idx]['success'])) for k in ids)
        out[n]={'n':len(ids),'reference_correct':c[True,True]+c[True,False],'candidate_correct':c[True,True]+c[False,True],'fixes':c[False,True],'regressions':c[True,False]}
    return out

def selftest():
    def row(k,c,area,s):return {'k':k,'category':c,'area_fraction':area,'sweep':[{'success':s}]}
    r=[row(1,32,.0005,True),row(2,33,.1,False)]; q=[row(2,33,.1,True),row(1,32,.0005,False)]
    x=compare(r,q,lambda r:r['k'],0);need(x['all']=={'n':2,'reference_correct':1,'candidate_correct':1,'fixes':1,'regressions':1},'PAIR_TEST');need(x['tiny']['regressions']==1,'AREA_TEST');print('V106_PAIR_SELFTEST_PASS',flush=True)

def load():
    import v83
    # V83 verifies V69 checkpoint, reference hashes, source plans, authorized train caches, counts.
    return v83.sources()

def preflight():
    selftest(); torch,u,t,b,d,a,v,p,old,entries,nums,state,ref=load();need(torch.cuda.is_available(),'CUDA_REQUIRED');free=torch.cuda.mem_get_info()[0];print('GPU_FREE_GIB',round(free/2**30,3),flush=True);need(free>=3*2**30,'GPU_FREE_LT_3GIB');need(b.S==160,'BASE_RESOLUTION_DRIFT');need(not any(x.exists() for x in (O,DEST,LATEST)),'PRESERVE_PRIOR_OUTPUT')
    a.seed(torch);m=v.build(torch);m.load_state_dict(state['model'],strict=True);m=m.cuda().eval()
    with torch.inference_mode():
        for size in (160,320):
            x=torch.zeros(1,4,size,size,device='cuda');y=m(x);need(tuple(y.shape)==(1,b.K,size,size),'MODEL_SHAPE');need(bool(torch.isfinite(y).all().item()),'MODEL_NONFINITE');del x,y
    del m;torch.cuda.empty_cache();print('V106_PREFLIGHT_PASS',flush=True)

def run():
    selftest();torch,u,t,b,d,a,v,p,old,entries,nums,state,ref=load();need(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=3*2**30,'GPU_FREE_LT_3GIB');need(b.S==160,'BASE_RESOLUTION_DRIFT');need(not any(x.exists() for x in (O,DEST,LATEST)),'PRESERVE_PRIOR_OUTPUT');O.mkdir()
    idx=d.TH.index(.4);keys={d.key(r) for r in ref};need(len(keys)==908,'REF_KEYS');a.seed(torch);m=v.build(torch);m.load_state_dict(state['model'],strict=True);m=m.cuda().eval();result={'status':'RUNNING','checkpoint':'V69 class_area','checkpoint_sha256':__import__('v83').CK,'fixed_threshold':.4,'holdout_image_reads':0,'arms':{},'limits':['Native source ROI resized directly to 160 or 320, not upscaled cached pixels.','Frozen weights trained at 160; this is inference only, not high-resolution training.','DEV908 positive-only geometric parent; repeated development set, not independent validation.','Evaluation wall time includes image decode and GT metrics, not production latency.']};write(O/'SUMMARY.json',result)
    original=b.S
    try:
        for name,size in [('A',160),('B',320)]:
            b.S=size;torch.cuda.synchronize();start=time.perf_counter();rr=a.evaluate(torch,m,old,p,nums,keys);torch.cuda.synchronize();elapsed=time.perf_counter()-start;write(O/f'{name}_RECORDS.json',rr)
            s=a.summarize(rr,old);pair=compare(ref,rr,d.key,idx);result['arms'][name]={'resolution':size,'fixed_0.4':s['overall']['sweep'][idx],'per_class':{k:z['sweep'][idx] for k,z in s['per_class'].items()},'paired':pair,'eval_wall_seconds':elapsed};write(O/'SUMMARY.json',result)
            if name=='A':
                lookup={d.key(r):r['sweep'][idx] for r in ref};mismatch=sum(r['sweep'][idx]['pred_bbox']!=lookup[d.key(r)]['pred_bbox'] or r['sweep'][idx]['success']!=lookup[d.key(r)]['success'] for r in rr);result['baseline_mismatches']=mismatch;write(O/'SUMMARY.json',result);need(mismatch==0 and pair['all']['candidate_correct']==524,'V69_REPLAY_FAIL')
            print('V106',name,size,pair['all'],flush=True)
        result['status']='DIAGNOSTIC_ONLY';write(O/'SUMMARY.json',result)
    finally:b.S=original

def pack():
    need(O.is_dir() and not DEST.exists() and not LATEST.exists(),'PACK_PATH_EXISTS_OR_NO_OUTPUT')
    with zipfile.ZipFile(DEST,'x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.glob('*.json')):z.write(f,f.name)
    with zipfile.ZipFile(DEST) as z:need(z.testzip() is None,'ZIP_CRC')
    LATEST.parent.mkdir(parents=True,exist_ok=True)
    with DEST.open('rb') as src,LATEST.open('xb') as dst:shutil.copyfileobj(src,dst)
    print('UPLOAD:',LATEST,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True,choices=['selftest','preflight','live','pack']);p.add_argument('--allow-live-gpu',action='store_true');p.add_argument('--confirm-data-authorization',action='store_true');args=p.parse_args()
    if args.phase=='selftest':selftest()
    elif args.phase=='pack':pack()
    else:
        need(args.confirm_data_authorization,'DATA_AUTHORIZATION_REQUIRED');need(args.allow_live_gpu,'GPU_AUTHORIZATION_REQUIRED')
        if args.phase=='preflight':preflight()
        else:
            try:run()
            except Exception as e:
                if O.is_dir() and not DEST.exists() and not LATEST.exists():write(O/'BLOCKER.json',{'error':str(e),'traceback':traceback.format_exc()});pack()
                raise
            pack()
