"""Solder-joint layouts as short token sequences.

One image -> [component, view, (class, x, y, w, h, shape) * n, EOS].
Positions are bbox centres on a uniform grid; sizes use log bins because joint
widths span 2-24% of the frame. Polygon geometry is a fold-local k-means code
over contours normalised to their bounding box.
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

CLASSES = ['good', 'exc_solder', 'poor_solder', 'spike']
COMPONENTS = ['R0603', 'R0805', 'R1206', 'C0805']
VIEWS = ['V2', 'V2.1']
BINS = 32
SHAPES = 8
CONTOUR = 32
MAX_INSTANCES = 4
SIZE_RANGE = (0.01, 0.6)  # fraction of image side; measured extremes 0.02-0.44

# Field order inside one instance; 'cls' also carries EOS as its last value.
FIELDS = ['comp', 'view', 'cls', 'x', 'y', 'w', 'h', 'shape']
SIZES = {'comp': len(COMPONENTS), 'view': len(VIEWS), 'cls': len(CLASSES) + 1,
         'x': BINS, 'y': BINS, 'w': BINS, 'h': BINS, 'shape': SHAPES}
OFFSET = dict(zip(FIELDS, np.cumsum([0] + [SIZES[f] for f in FIELDS[:-1]]).tolist()))
VOCAB = sum(SIZES.values())
EOS = len(CLASSES)
INSTANCE = ['cls', 'x', 'y', 'w', 'h', 'shape']
MAX_LEN = 2 + len(INSTANCE) * MAX_INSTANCES + 1


def field_at(position):
    """Field type predicted at a sequence position (0 and 1 are the condition)."""
    if position < 2:
        return FIELDS[position]
    return INSTANCE[(position - 2) % len(INSTANCE)]


def inventory(root):
    path = Path(root) / 'Phase_1_Baseline/outputs/dataset_statistics/image_inventory.csv'
    return {r['stem']: r for r in csv.DictReader(path.open())}


def normalised_contour(points):
    """Resample a polygon inside its unit bbox to CONTOUR points, canonical start and direction."""
    p = np.asarray(points, np.float64)
    lo, hi = p.min(0), p.max(0)
    p = (p - lo) / np.maximum(hi - lo, 1e-6)
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        p = p[::-1]
    closed = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, arc[-1], CONTOUR, endpoint=False)
    out = np.stack([np.interp(t, arc, closed[:, k]) for k in range(2)], 1)
    # Start at the point closest to angle 0 about the centroid, so codes compare like with like.
    angle = np.arctan2(out[:, 1] - out[:, 1].mean(), out[:, 0] - out[:, 0].mean())
    return np.roll(out, -int(np.argmin(np.abs(angle))), axis=0)


def size_bin(v):
    lo, hi = np.log(SIZE_RANGE[0]), np.log(SIZE_RANGE[1])
    return int(np.clip((np.log(max(v, 1e-6)) - lo) / (hi - lo) * BINS, 0, BINS - 1))


def size_value(b):
    lo, hi = np.log(SIZE_RANGE[0]), np.log(SIZE_RANGE[1])
    return float(np.exp(lo + (b + 0.5) / BINS * (hi - lo)))


def pos_bin(v):
    return int(np.clip(v * BINS, 0, BINS - 1))


def read_instances(root, stem):
    doc = json.loads((Path(root) / 'data/raw/SolDef_AI/Labeled' / f'{stem}.json').read_text())
    W, H = doc['imageWidth'], doc['imageHeight']
    out = []
    for index, shape in enumerate(doc['shapes']):
        if shape['label'] not in CLASSES:
            continue
        p = np.asarray(shape['points'], np.float64)
        lo, hi = p.min(0), p.max(0)
        out.append({'cls': CLASSES.index(shape['label']), 'points': p, 'index': index,
                    'cx': (lo[0] + hi[0]) / 2 / W, 'cy': (lo[1] + hi[1]) / 2 / H,
                    'w': (hi[0] - lo[0]) / W, 'h': (hi[1] - lo[1]) / H})
    # Left-to-right order makes the sequence a function of the image, not of annotation order.
    out.sort(key=lambda r: (r['cx'], r['cy']))
    return out, (W, H)


def fit_codebook(root, stems, seed):
    contours = [normalised_contour(i['points']).ravel()
                for s in stems for i in read_instances(root, s)[0]]
    return KMeans(SHAPES, n_init=10, random_state=seed).fit(np.array(contours))


def encode(root, stem, codebook, inv):
    row = inv[stem]
    instances, _ = read_instances(root, stem)
    if not instances or len(instances) > MAX_INSTANCES:
        return None
    codes = codebook.predict(np.array([normalised_contour(i['points']).ravel() for i in instances]))
    seq = [OFFSET['comp'] + COMPONENTS.index(row['component']),
           OFFSET['view'] + VIEWS.index(row['view'])]
    for inst, code in zip(instances, codes):
        seq += [OFFSET['cls'] + inst['cls'], OFFSET['x'] + pos_bin(inst['cx']),
                OFFSET['y'] + pos_bin(inst['cy']), OFFSET['w'] + size_bin(inst['w']),
                OFFSET['h'] + size_bin(inst['h']), OFFSET['shape'] + int(code)]
    return seq + [OFFSET['cls'] + EOS]


def decode(seq, codebook, width, height):
    """Token sequence -> list of {class, polygon in image pixels}."""
    local = [t - OFFSET[field_at(i)] for i, t in enumerate(seq)]
    out = []
    for k in range(2, len(local) - len(INSTANCE) + 1, len(INSTANCE)):
        c, x, y, w, h, s = local[k:k + len(INSTANCE)]
        if c == EOS:
            break
        cx, cy = (x + 0.5) / BINS * width, (y + 0.5) / BINS * height
        bw, bh = size_value(w) * width, size_value(h) * height
        contour = codebook.cluster_centers_[s].reshape(CONTOUR, 2)
        poly = np.stack([cx - bw / 2 + contour[:, 0] * bw, cy - bh / 2 + contour[:, 1] * bh], 1)
        out.append({'class_name': CLASSES[c], 'class_id': c + 1, 'polygon': poly})
    return out


def fold_sequences(root, fold, codebook, inv):
    stems = {s: (Path(root) / 'data/splits' / f'solder_logo{fold}_{s}.txt').read_text().split()
             for s in ('train', 'val', 'test')}
    seqs, dropped = {}, {}
    for split, names in stems.items():
        enc = [(s, encode(root, s, codebook, inv)) for s in names]
        seqs[split] = [(s, q) for s, q in enc if q is not None]
        dropped[split] = [s for s, q in enc if q is None]
    return stems, seqs, dropped
