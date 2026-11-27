# REVIEW COPY ONLY - use src/experiments for frozen execution.
# Added docstrings are static review notes; validate contract before promotion.
"""Restore masks from frozen annotation references, never from predictions or rectangular boxes.
Original polygon rasterization: build_prd31_core_stress_review_pool_v1.py, GitHub commit bb1ab00f465d79024b87f1cbf9902a1f162b70ec.
COCO RLE fallback uses the COCO mask API run-length encoding convention (column-major).
"""
import json, re, math, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
DF2_FINE = {1: 'short_sleeve_top', 2: 'long_sleeve_top', 3: 'short_sleeve_outwear', 4: 'long_sleeve_outwear', 5: 'vest', 6: 'sling', 7: 'shorts', 8: 'trousers', 9: 'skirt', 10: 'short_sleeve_dress', 11: 'long_sleeve_dress', 12: 'vest_dress', 13: 'sling_dress'}
DF2 = {1: 'top', 2: 'top', 3: 'outerwear', 4: 'outerwear', 5: 'top', 6: 'top', 7: 'pants', 8: 'pants', 9: 'skirt', 10: 'dress', 11: 'dress', 12: 'dress', 13: 'dress'}
FP = {i: 'shoe' if i == 23 else 'bag' if i == 24 else 'accessory' for i in range(13, 26)}
FP_NAMES = dict(zip(range(13, 26), ['glasses', 'hat', 'headband, head covering, hair accessory', 'tie', 'glove', 'watch', 'belt', 'leg warmer', 'tights, stockings', 'sock', 'shoe', 'bag, wallet', 'scarf']))

def need(x, msg):
    """Enforce a fail-closed precondition before continuing the experiment.

    Args:
        x: Input to the operation; see its use in the implementation.
        msg: Input to the operation; see its use in the implementation.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    if not x:
        raise ValueError(msg)

def integer(x):
    """Implement the integer operation in this experiment.

    Args:
        x: Input to the operation; see its use in the implementation.

    Returns:
        result of int. See the branches below for exact values."""
    y = float(x)
    need(math.isfinite(y) and y.is_integer(), 'NONINTEGER_ID')
    return int(y)

def rle_counts(s):
    """Implement the rle counts operation in this experiment.

    Args:
        s: Input to the operation; see its use in the implementation. Accesses: .decode.

    Returns:
        list, `out`. See the branches below for exact values."""
    if isinstance(s, list):
        return [integer(x) for x in s]
    need(isinstance(s, (str, bytes)), 'INVALID_RLE_COUNTS')
    if isinstance(s, bytes):
        s = s.decode('ascii')
    out = []
    p = 0
    while p < len(s):
        x = 0
        k = 0
        while True:
            need(p < len(s) and k < 13, 'INVALID_COMPRESSED_RLE')
            c = ord(s[p]) - 48
            p += 1
            need(0 <= c <= 63, 'INVALID_RLE_CHARACTER')
            x |= (c & 31) << 5 * k
            k += 1
            if not c & 32:
                if c & 16:
                    x |= -1 << 5 * k
                break
        if len(out) > 2:
            x += out[-2]
        out.append(x)
    return out

def decode(seg, w, h):
    """Decode the input using the experiment’s expected representation.

    Args:
        seg: Input to the operation; see its use in the implementation. Accesses: ['counts'], ['size'].
        w: Input to the operation; see its use in the implementation.
        h: Input to the operation; see its use in the implementation.

    Returns:
        `a`. See the branches below for exact values.

    Raises:
        ValueError: When its explicit validation branch is reached."""
    if isinstance(seg, list):
        if seg and all((isinstance(v, (int, float)) for v in seg)):
            seg = [seg]
        canvas = Image.new('L', (w, h), 0)
        d = ImageDraw.Draw(canvas)
        for p in seg:
            need(isinstance(p, list) and len(p) >= 6 and (len(p) % 2 == 0) and all((math.isfinite(float(v)) for v in p)), 'INVALID_POLYGON')
            d.polygon([(float(p[i]), float(p[i + 1])) for i in range(0, len(p), 2)], fill=1)
        a = np.asarray(canvas, dtype=np.uint8)
    elif isinstance(seg, dict):
        need(list(seg['size']) == [h, w], 'RLE_DIMENSION_MISMATCH')
        counts = rle_counts(seg['counts'])
        need(all((x >= 0 for x in counts)) and sum(counts) == w * h, 'INVALID_RLE_LENGTH')
        flat = np.zeros(w * h, dtype=np.uint8)
        i = 0
        for k, n in enumerate(counts):
            if k % 2:
                flat[i:i + n] = 1
            i += n
        a = flat.reshape((h, w), order='F')
        try:
            from pycocotools import mask as mu
        except ImportError:
            pass
        else:
            r = dict(seg)
            if isinstance(r['counts'], list):
                r = mu.frPyObjects(r, h, w)
            elif isinstance(r['counts'], str):
                r['counts'] = r['counts'].encode('ascii')
            original = mu.decode(r)
            original = np.any(original > 0, axis=2) if original.ndim == 3 else original > 0
            need(np.array_equal(original, a), 'RLE_DECODER_DISAGREEMENT')
    else:
        raise ValueError('UNSUPPORTED_SEGMENTATION')
    need(a.shape == (h, w) and a.any(), 'EMPTY_OR_WRONG_SHAPE')
    return a

class Recovery:
    """Recovery encapsulates the state and operations for this experiment.

    Public methods: annotation, get."""

    def __init__(self, ws, manifest, output, resolve, paths_for, sha):
        self.ws, self.manifest, self.output, self.resolve, self.paths_for, self.sha = (ws, manifest, output, resolve, paths_for, sha)
        self.cache = {}

    def annotation(self, r, im, b, w, h):
        """Implement the annotation operation in this experiment.

        Args:
            r: Input to the operation; see its use in the implementation. Accesses: ['annotation_path'], ['source_dataset'], ['fine_or_source_category'], ['garment_category'], ['garment_id'].
            im: Image input. Accesses: .name, .stem.
            b: Second operand or bounding-box input, as used below.
            w: Input to the operation; see its use in the implementation.
            h: Input to the operation; see its use in the implementation.

        Returns:
            2-element tuple. See the branches below for exact values.

        Raises:
            ValueError: When its explicit validation branch is reached."""
        key = r['annotation_path']
        ds = r['source_dataset']
        cid = integer(r['source_category_id'])
        fine = r['fine_or_source_category']
        cat = r['garment_category']
        gid = r['garment_id']
        if key not in self.cache:
            p = self.resolve(key, self.ws, self.manifest)
            data = json.loads(p.read_text(encoding='utf-8-sig'))
            hh = self.sha(p)
            if ds == 'Fashionpedia':
                need(p.name == 'instances_attributes_val2020.json', 'UNEXPECTED_FP_ANNOTATION_FILE')
                a = {integer(x['id']): x for x in data['annotations']}
                imgs = {integer(x['id']): x for x in data['images']}
                names = {integer(x['id']): str(x['name']).strip() for x in data['categories']}
                need(len(a) == len(data['annotations']) and len(imgs) == len(data['images']), 'DUPLICATE_FP_ID')
                need(all((names.get(k) == v for k, v in FP_NAMES.items())), 'FP_CATEGORY_MAP_DRIFT')
                data = (a, imgs, names)
            self.cache[key] = (p, hh, data)
        p, hh, data = self.cache[key]
        need(im.name == r['source_image_name'], 'IMAGE_NAME_DRIFT')
        if ds == 'DeepFashion2':
            m = re.fullmatch('(item\\d+)_(.+)', gid)
            need(m and m.group(2) == fine and (DF2_FINE.get(cid) == fine) and (DF2.get(cid) == cat), 'DF2_CATEGORY_OR_ID_DRIFT')
            need(p.stem == im.stem, 'DF2_IMAGE_ANNOTATION_MISMATCH')
            item = data[m.group(1)]
            need(integer(item['category_id']) == cid, 'DF2_NATIVE_CATEGORY_DRIFT')
            box = list(map(float, item['bounding_box']))
            seg = item['segmentation']
            ident = m.group(1)
        elif ds == 'Fashionpedia':
            aid = integer(r['annotation_id'])
            need(gid == f'fashionpedia_ann_{aid}' and FP.get(cid) == cat, 'FP_CATEGORY_OR_ID_DRIFT')
            a, imgs, names = data
            item = a[aid]
            info = imgs[integer(item['image_id'])]
            need(Path(info['file_name']).name == im.name and (integer(info['width']), integer(info['height'])) == (w, h), 'FP_IMAGE_ID_OR_SIZE_DRIFT')
            need(integer(item['category_id']) == cid and names.get(cid) == fine, 'FP_NATIVE_CATEGORY_DRIFT')
            x, y, bw, bh = map(float, item['bbox'])
            box = [x, y, x + bw, y + bh]
            seg = item['segmentation']
            ident = str(aid)
        else:
            raise ValueError('UNKNOWN_SOURCE_DATASET:' + ds)
        need(len(box) == 4 and all((math.isclose(x, y, rel_tol=0, abs_tol=1e-05) for x, y in zip(box, b))), 'RAW_ANNOTATION_BBOX_DRIFT')
        return (decode(seg, w, h), {'annotation_path': str(p), 'annotation_sha256': hh, 'annotation_id': ident, 'dataset': ds, 'segmentation_sha256': hashlib.sha256(json.dumps(seg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()})

    def get(self, r, im, b, w, h):
        """Implement the get operation in this experiment.

        Args:
            r: Input to the operation; see its use in the implementation. Accesses: ['final_sample_id'], ['gt_mask_path'].
            im: Image input.
            b: Second operand or bounding-box input, as used below.
            w: Input to the operation; see its use in the implementation.
            h: Input to the operation; see its use in the implementation.

        Returns:
            2-element tuple. See the branches below for exact values."""
        a, prov = self.annotation(r, im, b, w, h)
        prov['foreground_pixels'] = int(a.sum())
        prov['mask_pixel_sha256'] = hashlib.sha256(a.tobytes()).hexdigest()
        ys, xs = np.nonzero(a)
        prov['mask_bbox_xyxy'] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        x1, y1, x2, y2 = b
        prov['inside_bbox_fraction'] = float(a[max(0, math.floor(y1)):min(h, math.ceil(y2)), max(0, math.floor(x1)):min(w, math.ceil(x2))].sum() / a.sum())
        prov['historic_pixel_hash_available'] = False
        candidates = self.paths_for(r['gt_mask_path'], self.ws, self.manifest)
        if candidates:
            for c in candidates:
                with Image.open(c) as mm:
                    old = np.asarray(mm.convert('L')) > 0
                need(np.array_equal(old, a > 0), 'EXISTING_MASK_DISAGREES_WITH_ANNOTATION')
            prov['method'] = 'original_png_verified_against_source'
            return (candidates[0], prov)
        sid = r['final_sample_id']
        need(re.fullmatch('SEGTEST1_\\d{4}', sid), 'INVALID_SAMPLE_ID')
        dest = self.output / 'recovered_masks' / f'{sid}.png'
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a * 255).save(dest)
        prov['method'] = 'reconstructed_from_source_annotation'
        return (dest, prov)

def selftest():
    """Run the module’s embedded checks; passing is not full GPU regression.

    Raises:
        AssertionError: When its explicit validation branch is reached."""
    a = decode([[1, 1, 4, 1, 4, 4, 1, 4]], 6, 6)
    need(a.sum() == 16, 'POLYGON_TEST')
    need(np.array_equal(a, decode([1, 1, 4, 1, 4, 4, 1, 4], 6, 6)), 'FLAT_POLYGON_TEST')
    r = [1, 3, 2, 4, 2]
    s = '13210'
    need(rle_counts(s) == r, 'COMPRESSED_RLE_TEST')
    b = decode({'size': [3, 4], 'counts': r}, 4, 3)
    need(b.sum() == 7 and np.array_equal(b, decode({'size': [3, 4], 'counts': s}, 4, 3)), 'RLE_TEST')
    for seg in ({'size': [3, 4], 'counts': [1, 2]}, [], [[1, 1, 2]]):
        try:
            decode(seg, 4, 3)
        except ValueError:
            pass
        else:
            raise AssertionError('BAD_GT_NOT_BLOCKED')
    print('GT_RECOVERY_SELFTEST_PASS')

# Original comments (line numbers refer to the frozen source):
# Original L78: Core was reviewed previously. Report geometry, but never change mask to fit bbox.
# Original L90: 3x4, runs [1,3,2,4,2], compressed differential form 13210.
