"""Fold-local crops and label-preserving export for conditional solder rendering."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CLASSES = ['good', 'exc_solder', 'poor_solder', 'spike']
COLORS = np.array([[0, 0, 0], [0, 180, 0], [240, 100, 0], [0, 100, 240], [220, 0, 220]], dtype=np.uint8)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fold_stems(root, fold, split):
    return (Path(root) / 'data/splits' / f'solder_logo{fold}_{split}.txt').read_text().split()


def prepare(root, fold, out, resolution=256):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = [set(fold_stems(root, fold, s)) for s in ('train', 'val', 'test')]
    if train & val or train & test or val & test:
        raise ValueError('Fold image leakage')
    # The Phase 1 audit verifies group disjointness; do not recreate splits here.
    labeled = root / 'data/raw/SolDef_AI/Labeled'
    rows = []
    for stem in sorted(train):
        doc = json.loads((labeled / f'{stem}.json').read_text())
        im = np.asarray(Image.open(labeled / f'{stem}.jpg').convert('RGB'))
        h, w = im.shape[:2]
        for index, shape in enumerate(doc['shapes']):
            if shape['label'] not in CLASSES:
                continue
            points = np.array(shape['points'], dtype=np.float32)
            lo, hi = points.min(0), points.max(0)
            side = min(max(128, int(np.ceil(max(hi - lo) * 1.5))), h, w)
            cx, cy = (lo + hi) / 2
            x = int(np.clip(cx - side / 2, 0, w - side))
            y = int(np.clip(cy - side / 2, 0, h - side))
            # Reject a crop that truncates its target polygon.
            if np.any(lo < [x, y]) or np.any(hi >= [x + side, y + side]):
                raise ValueError(f'Target does not fit crop: {stem}/{index}')
            mask = np.zeros((side, side), np.uint8)
            cv2.fillPoly(mask, [np.rint(points - [x, y]).astype(np.int32)], 1)
            crop = cv2.resize(im[y:y + side, x:x + side], (resolution, resolution), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (resolution, resolution), interpolation=cv2.INTER_NEAREST)
            if not mask.any():
                raise ValueError('Empty resized mask')
            class_id = CLASSES.index(shape['label']) + 1
            context = crop.copy()
            context[mask > 0] = 127
            # Both models receive observed context with the target region removed.
            condition = context.copy()
            condition[mask > 0] = COLORS[class_id]
            name = f'{stem}_{index:02d}'
            for suffix, array in [('image', crop), ('mask', mask * 255), ('context', context), ('condition', condition)]:
                Image.fromarray(array).save(out / f'{name}_{suffix}.png')
            rows.append({'id': name, 'source_stem': stem, 'shape_index': index,
                         'class_id': class_id, 'class_name': shape['label'],
                         'crop_xywh': [x, y, side, side],
                         'image': f'{name}_image.png', 'mask': f'{name}_mask.png',
                         'context': f'{name}_context.png', 'condition': f'{name}_condition.png',
                         'text': f'Macro photograph of a PCB solder joint, {shape["label"].replace("_", " ")}',
                         'source_image_sha256': sha256(labeled / f'{stem}.jpg'),
                         'source_annotation_sha256': sha256(labeled / f'{stem}.json')})
    manifest = {'fold': fold, 'resolution': resolution, 'classes': CLASSES,
                'train_stems': sorted(train), 'split_sha256': {
                    s: sha256(root / 'data/splits' / f'solder_logo{fold}_{s}.txt') for s in ('train', 'val', 'test')},
                'rows': rows}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    # JSON loader keeps paths as strings, matching the bundled HF trainer.
    with (out / 'train.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ('image', 'condition', 'text')}) + '\n')
    return manifest


def export_sample(root, crops, row, rendered, output, seed, method):
    """Composite strictly inside the original polygon; retain all original instances."""
    root, crops, output = Path(root), Path(crops), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    labeled = root / 'data/raw/SolDef_AI/Labeled'
    stem = row['source_stem']
    doc = json.loads((labeled / f'{stem}.json').read_text())
    original = np.array(Image.open(labeled / f'{stem}.jpg').convert('RGB'))
    x, y, w, h = row['crop_xywh']
    points = np.array(doc['shapes'][row['shape_index']]['points']) - [x, y]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    patch = np.array(rendered.convert('RGB').resize((w, h), Image.Resampling.BILINEAR))
    composite = original.copy()
    composite[y:y + h, x:x + w][mask > 0] = patch[mask > 0]
    name = f'{method}_{row["id"]}_seed{seed}'
    Image.fromarray(composite).save(output / f'{name}.png')
    doc.update(imagePath=f'{name}.png', imageData=None)
    (output / f'{name}.json').write_text(json.dumps(doc))
    changed = np.any(composite != original, axis=2)
    support = np.zeros(changed.shape, bool)
    support[y:y + h, x:x + w] = mask.astype(bool)
    if np.any(changed & ~support):
        raise AssertionError('Pixels outside the target polygon changed')
    return {'stem': name, 'source_stem': stem, 'class_name': row['class_name'],
            'shape_index': row['shape_index'], 'seed': seed, 'method': method,
            'image': str(output / f'{name}.png'), 'annotation': str(output / f'{name}.json'),
            'outside_mask_changed_pixels': int((changed & ~support).sum()),
            'source_image_sha256': row['source_image_sha256'],
            'source_annotation_sha256': row['source_annotation_sha256'],
            'semantic_label_status': 'conditioning label; not independently verified'}


def export_coco(rows, output):
    """Export unchanged polygons and classes with generation provenance."""
    output = Path(output)
    coco = {'images': [], 'annotations': [], 'categories': [
        {'id': i + 1, 'name': name} for i, name in enumerate(CLASSES)],
        'info': {'description': 'Conditioning labels; semantic correctness unverified'}}
    for image_id, row in enumerate(rows, 1):
        doc = json.loads(Path(row['annotation']).read_text())
        with Image.open(row['image']) as image:
            w, h = image.size
        coco['images'].append({'id': image_id, 'file_name': str(Path(row['image']).relative_to(output.parent)),
                               'width': w, 'height': h, 'source_stem': row['source_stem'],
                               'generation_seed': row['seed']})
        for shape in doc['shapes']:
            if shape['label'] not in CLASSES:
                continue
            points = np.array(shape['points'], dtype=np.float32)
            lo, hi = points.min(0), points.max(0)
            coco['annotations'].append({'id': len(coco['annotations']) + 1,
                                        'image_id': image_id, 'category_id': CLASSES.index(shape['label']) + 1,
                                        'bbox': [float(lo[0]), float(lo[1]), float(hi[0]-lo[0]), float(hi[1]-lo[1])],
                                        'area': float(cv2.contourArea(points)),
                                        'segmentation': [points.flatten().tolist()], 'iscrowd': 0})
    output.write_text(json.dumps(coco, indent=2))
    return coco
