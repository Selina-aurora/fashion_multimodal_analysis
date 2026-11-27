# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Read-only, model-blind GT audit of 48 frozen Dev queries."""
import argparse, html, json, zipfile, hashlib, io, csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import v66 as v
H = Path(__file__).resolve().parent
M = H / 'V66_AUDIT48_MANIFEST.json'
O = H / 'output_v66_audit48'

def need(b, m):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        b: Second operand or bounding-box input, as used below.
        m: Failure message or metric input, as used below.

    Raises:
        RuntimeError: When its explicit validation branch is reached."""
    if not b:
        raise RuntimeError(m)

def panel(im, mask, box, color, limit=900):
    """Implement the panel operation in this experiment.

    Args:
        im: Image input. Accesses: .size.
        mask: Input to the operation; see its use in the implementation.
        box: Input to the operation; see its use in the implementation.
        color: Input to the operation; see its use in the implementation.
        limit: Input to the operation; see its use in the implementation.

    Returns:
        `pic`. See the branches below for exact values."""
    a = np.asarray(im).copy()
    a[mask] = np.round(0.62 * a[mask] + 0.38 * np.array(color)).astype('uint8')
    pic = Image.fromarray(a)
    d = ImageDraw.Draw(pic)
    if box:
        x, y, X, Y = box
        d.rectangle((x, y, max(x, X - 1), max(y, Y - 1)), outline=color, width=max(2, round(max(im.size) / 500)))
    pic.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    return pic

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression."""
    im = Image.new('RGB', (80, 60), 'white')
    m = np.zeros((60, 80), bool)
    m[10:20, 20:30] = True
    need(panel(im, m, v.bbox(m), (255, 0, 0)).size == (80, 60), 'PANEL')
    q = v.read(M)
    need(len(q['cases']) == 48 and len({x['audit_id'] for x in q['cases']}) == 48, 'MANIFEST')
    print('V66_AUDIT48_SELFTEST_PASS')

def run():
    """Execute the experiment procedure defined by this module."""
    manifest = v.read(M)
    p = v.frozen()
    need(v.sha(v.O / 'PLAN.json') == manifest['plan_sha256'], 'PLAN_HASH')
    plan = v.read(v.O / 'PLAN.json')
    need(plan['source_plan_sha256'] == v.sha(v.R / 'V65_1_PLAN.json'), 'SOURCE_PLAN')
    ap = Path(p['annotation_path'])
    need(v.sha(ap) == p['annotation_sha256'], 'ANN_HASH')
    data = v.read(ap)
    anns = {int(a['id']): a for a in data['annotations']}
    imgs = {x['image_sha256']: x for x in p['images'] if x['split'] == 'dev'}
    cases = {(r['image_sha256'], r['parent_id'], q['category']): (r, q) for r in plan['cases'] if r['split'] == 'dev' for q in r['queries']}
    need(not O.exists(), 'OUTPUT_EXISTS: preserve previous audit or rename output directory')
    O.mkdir()
    cards = []
    rows = []
    with zipfile.ZipFile(p['source_archive']) as z:
        for c in manifest['cases']:
            aid = c['audit_id']
            r, q = cases[c['image_sha256'], c['parent_id'], c['category']]
            need(q['part_ids'] == c['part_ids'] and q['bbox'] == c['gt_bbox'], 'QUERY_DRIFT')
            im = v.input_image(imgs[c['image_sha256']], z)
            w, h = im.size
            parent = v.decode(anns[r['parent_id']]['segmentation'], w, h) > 0
            gt = np.logical_or.reduce([v.decode(anns[k]['segmentation'], w, h) > 0 for k in q['part_ids']])
            need(v.bbox(gt) == q['bbox'] and int(gt.sum()) == q['pixels'] and (v.crop_box(parent) == r['box']), 'GT_DRIFT')
            name = plan['names'][str(c['category'])]
            panel(im, parent, v.bbox(parent), (0, 180, 80)).save(O / f'{aid}_parent.jpg', quality=92)
            panel(im, gt, v.bbox(gt), (235, 45, 50)).save(O / f'{aid}_part.jpg', quality=92)
            im0 = im.copy()
            im0.thumbnail((900, 900))
            im0.save(O / f'{aid}_raw.jpg', quality=92)
            x, y, X, Y = v.bbox(gt)
            pad = max(15, round(max(X - x, Y - y) * 0.5))
            b = (max(0, x - pad), max(0, y - pad), min(w, X + pad), min(h, Y + pad))
            xx, yy, XX, YY = b
            zoom = panel(im.crop(b), gt[yy:YY, xx:XX], [x - xx, y - yy, X - xx, Y - yy], (235, 45, 50))
            if max(zoom.size) < 350:
                f = 350 / max(zoom.size)
                zoom = zoom.resize(tuple((max(1, round(t * f)) for t in zoom.size)), Image.Resampling.NEAREST)
            zoom.save(O / f'{aid}_zoom.jpg', quality=92)
            rows.append({'audit_id': aid, 'part_class': name})
            labels = [('parent_binding', '父实例绑定'), ('part_class_valid', '部件类别'), ('mask_geometry', '掩码范围'), ('union_valid', '同类部件合并是否合理')]
            fields = ''.join((f'<label>{label}<select data-field="{k}"><option value="">未审核</option><option value="pass">正确</option><option value="fail">错误</option><option value="uncertain">无法判断</option></select></label>' for k, label in labels))
            pictures = ''.join((f'<figure><a href="{aid}_{suffix}.jpg" target="_blank"><img loading="lazy" src="{aid}_{suffix}.jpg"></a><figcaption>{caption}</figcaption></figure>' for suffix, caption in [('raw', '原图'), ('parent', '父实例 GT（绿）'), ('part', '部件 GT（红）'), ('zoom', '局部放大')]))
            cards.append(f'''<article data-id="{aid}" data-class="{html.escape(name, quote=True)}"><h2>{aid} · {html.escape(name)} · {len(q['part_ids'])} 个部件标注</h2><div class="pics">{pictures}</div><div class="fields">{fields}<label>备注<input data-field="notes" type="text"></label></div></article>''')
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>V66 GT Audit48</title>\n<style>body{font:16px system-ui;margin:24px;background:#f6f7f8;color:#20252b}article{background:white;border:1px solid #ddd;padding:16px;margin:16px 0;border-radius:8px}.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}figure{margin:0}img{width:100%;height:300px;object-fit:contain;background:#eee}figcaption{font-size:13px}.fields{display:flex;flex-wrap:wrap;gap:14px;margin-top:12px}label{display:flex;flex-direction:column}select,input,button{font:inherit;padding:6px}header{position:sticky;top:0;background:white;padding:12px;border:1px solid #ddd;z-index:1}</style>\n<header><b>V66 GT 审核 · 48 条</b> <span id="progress"></span> <button onclick="download()">导出审核 CSV</button><p>仅查看原图和 GT，不显示模型预测或成功/失败分组。按可见证据判断，无法确认请选择无法判断。点击图像可放大。浏览器本地保存仅为辅助，请及时导出 CSV。</p></header>'
    js = '<script>\nconst cards=[...document.querySelectorAll("article")], key="V66_GT_AUDIT48_v1";\nfunction progress(){document.getElementById("progress").textContent=cards.filter(a=>[...a.querySelectorAll("select")].every(s=>s.value)).length+"/48 已完成"}\nfunction values(){return cards.map(a=>Object.assign({audit_id:a.dataset.id,part_class:a.dataset.class},Object.fromEntries([...a.querySelectorAll("[data-field]")].map(e=>[e.dataset.field,e.value]))))}\nfunction save(){try{localStorage.setItem(key,JSON.stringify(values()))}catch(e){}progress()}\ntry{const prev=JSON.parse(localStorage.getItem(key)||"[]");for(const a of cards){const r=prev.find(x=>x.audit_id===a.dataset.id);if(r)for(const e of a.querySelectorAll("[data-field]"))e.value=r[e.dataset.field]||""}}catch(e){}\ndocument.addEventListener("change",save);document.addEventListener("input",save);progress();\nfunction download(){const rows=values(), cols=["audit_id","part_class","parent_binding","part_class_valid","mask_geometry","union_valid","notes"];const esc=x=>\'"\'+String(x??"").replaceAll(\'"\',\'""\')+\'"\';const b=new Blob(["\ufeff"+[cols.join(","),...rows.map(r=>cols.map(c=>esc(r[c])).join(","))].join("\r\n")],{type:"text/csv;charset=utf-8"});const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="V66_GT_AUDIT48_REVIEW.csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}\n</script></html>'
    (O / 'index.html').write_text(page + ''.join(cards) + js, encoding='utf8')
    with (O / 'V66_GT_AUDIT48_REVIEW_TEMPLATE.csv').open('w', newline='', encoding='utf-8-sig') as f:
        wr = csv.DictWriter(f, fieldnames=['audit_id', 'part_class', 'parent_binding', 'part_class_valid', 'mask_geometry', 'union_valid', 'notes'])
        wr.writeheader()
        wr.writerows(rows)
    v.write(O / 'SUMMARY.json', {'status': 'READY_FOR_HUMAN_REVIEW', 'n': len(rows), 'plan_sha256': manifest['plan_sha256'], 'prediction_blinded': True, 'diagnostic_only': True})
    print('Open locally:', O / 'index.html')

def pack():
    """Package the designated experiment outputs for local review or transfer."""
    need((O / 'index.html').exists(), 'AUDIT_NOT_READY')
    dest = H.parent / 'PRD31_1124_V66_GT_AUDIT48_LOCAL.zip'
    need(not dest.exists(), 'ZIP_EXISTS')
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(O.iterdir()):
            z.write(p, p.name)
    with zipfile.ZipFile(dest) as z:
        need(z.testzip() is None, 'CRC')
    print(dest, '(contains source imagery; keep local unless explicitly authorized)')
if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--phase', choices=['selftest', 'prepare', 'pack'], required=True)
    a.add_argument('--confirm-data-authorization', action='store_true')
    x = a.parse_args()
    if x.phase != 'selftest':
        need(x.confirm_data_authorization, 'DATA_AUTHORIZATION_REQUIRED')
    {'selftest': selftest, 'prepare': run, 'pack': pack}[x.phase]()

# Original comments (line numbers refer to the frozen source):
# Original L1: !/usr/bin/env python3
