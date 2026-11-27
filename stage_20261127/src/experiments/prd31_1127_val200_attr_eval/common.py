import argparse, collections as C, csv, hashlib, io, json, math, statistics, sys, time, zipfile, traceback
from pathlib import Path
import numpy as np
from PIL import Image
H=Path(__file__).resolve().parent
PAIR={'E0116':'E0049','E0142':'E0139'}
def need(x,m):
    if not x: raise RuntimeError(m)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(p,rr):
    need(rr,'EMPTY_TABLE'); tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    tmp.replace(p)
def dump(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');t.replace(p)
def unique(rr,key):
    d={key(x):x for x in rr};need(len(d)==len(rr),'DUPLICATE_KEYS');return d
def setup(a):
    par=a.workspace/'PRD31_32_1127_VAL200_PARALLEL';sys.path.insert(0,str(par));import run_eval as pe
    v,r,refs,_=pe.setup(a);import gt_gate as g
    seg=par/'seg';need((seg/'SUMMARY.json').is_file(),'COMPLETE_SEG_FIRST');pred=unique(read(seg/'LOCAL_ONLY_PREDICTIONS.json'),lambda x:x['image_group']);ledger=unique(rows(seg/'LOCAL_ONLY_SEG_LEDGER.csv'),lambda x:x['target']);need(len(pred)==200 and set(pred)=={x['review_image_id'] for x in r} and set(ledger)==set(refs),'SEG_SCOPE')
    ix={t['target_id']:(row,t) for row in r for t in row['targets']}
    need(len(ix)==611 and set(ix)==set(refs),'TARGET_SCOPE')
    for row in r:
        q=pred[row['review_image_id']];need(q['image_sha256']==row['image_sha256'],'PRED_IMAGE_DRIFT');need(all(ledger[t['target_id']]['image_group']==row['review_image_id'] and ledger[t['target_id']]['category']==t['category'] for t in row['targets']),'LEDGER_ID_DRIFT')
    return v,g,r,refs,ix,seg,pred,ledger

def image(z,row):
    raw=z.read(row['member']);need(hashlib.sha256(raw).hexdigest()==row['image_sha256'],'IMAGE_DRIFT');im=Image.open(io.BytesIO(raw)).convert('RGB');need(list(im.size)==row['size'],'SIZE_DRIFT');return im

def predictions(row,pred,seg,ledger):
    q=pred[row['review_image_id']];ps=q['predictions'];p=(seg/q['mask_file']).resolve();need(p.is_relative_to(seg.resolve()) and sha(p)==q['mask_sha256'],'PRED_MASK_DRIFT')
    w,h=row['size'];
    with np.load(p,allow_pickle=False) as f:
        need(f['size'].tolist()==[w,h] and f['packed'].shape==(len(ps),(w*h+7)//8),'PRED_MASK_SHAPE');ms=[np.unpackbits(m,count=w*h).reshape(h,w).astype(bool) for m in f['packed']]
    out={};used=set()
    for t in row['targets']:
        rec=ledger[t['target_id']];j=rec['pred_index'];matched=rec['matched'].lower()=='true';need(matched==bool(j),'MATCH_DRIFT')
        if matched:
            j=int(j);need(0<=j<len(ps) and j not in used,'PRED_INDEX');used.add(j);out[t['target_id']]=(ps[j],ms[j])
    return out

def pack(a,out,name,summary):
    dump(out/'SUMMARY.json',summary);dest=a.workspace/'00_PRD_LATEST/by_name'/name;dest.parent.mkdir(parents=True,exist_ok=True);need(not dest.exists(),'PRESERVE_RESULTS:'+str(dest));tmp=dest.with_suffix('.tmp');need(not tmp.exists(),'PRESERVE_TMP')
    with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED) as z:z.write(out/'SUMMARY.json','SUMMARY.json')
    with zipfile.ZipFile(tmp) as z:need(z.testzip() is None,'CRC')
    tmp.replace(dest);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True);print('RESULT',dest,flush=True)

def configure(a):
    import torch
    torch.set_num_threads(a.threads);need(a.device=='cpu' or (torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=3*1024**3),'GPU_UNAVAILABLE_OR_FREE_LT_3GIB; use CPU');return torch

def mask_iou(a,b):
    n=int(np.count_nonzero(a|b));return float(np.count_nonzero(a&b)/n) if n else 0.
def bbox(m):
    y,x=np.where(m);return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None
def box_iou(a,b):
    if a is None or b is None:return 0.
    x,y,X,Y=a;u,v,U,V=b;i=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v));return i/max(1,(X-x)*(Y-y)+(U-u)*(V-v)-i)
def crop_box(m):
    h,w=m.shape;x,y,X,Y=bbox(m);px=max(4,round(.12*(X-x)));py=max(4,round(.12*(Y-y)));return [max(0,x-px),max(0,y-py),min(w,X+px),min(h,Y+py)]
def resize_mask(m,size):return np.asarray(Image.fromarray((m>0).astype('uint8')*255).resize(size,Image.Resampling.NEAREST))>0
def tensor_input(im,parent,box):
    x,y,X,Y=box;rgb=np.asarray(im.crop(tuple(box)).resize((160,160),Image.Resampling.BILINEAR));m=resize_mask(parent[y:Y,x:X],(160,160));return np.concatenate([rgb.transpose(2,0,1),m[None].astype('uint8')*255],axis=0)
def common_limits():return ['Historical data provenance is incomplete; diagnostic only. No TEST500 access.','V5 prediction cache uses fixed class-agnostic one-to-one box matching. Predicted-condition score is conditioned on reference target association; not a full production request benchmark.','CPU timing with possible contention is not formal GPU acceptance.']
