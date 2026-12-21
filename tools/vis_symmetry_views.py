#!/usr/bin/env python3
"""Mine and render a 3x3 text-free symmetry-view figure (Sec. 3.2, Scheme A).

Rows (top to bottom):
    1. (i) Chiral
    2. (ii) Non-chiral view-dependent
    3. (iii) View-independent

Columns (left to right):
    1. Original View (V^(0))
    2. Lateral reflection across the yz-plane (x -> -x)
    3. 180-deg yaw rotation ((x, y) -> (-x, -y))

All labels, headers, badges, and prompts are intentionally omitted from the
rendered PDF/PNG so they can be overlaid cleanly in LaTeX/TikZ.

Usage:
    python tools/vis_symmetry_views.py preview
    python tools/vis_symmetry_views.py final \
        --row1 sceneXXXX_00:12 \
        --row2 sceneYYYY_00:34 \
        --row3 sceneZZZZ_00:56
"""

import argparse
from collections import defaultdict
import copy
import csv
import json
import os
import re
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from datasets.joint_det_dataset import _VIEW_DEP_WORDS, _has_chirality_word
from tools.vis_chirality_comparison import _render_scene_view

DEFAULT_MESH_DIR = os.path.join(ROOT_DIR, 'data/scannetv2/val')
DEFAULT_ALIGN_JSON = os.path.join(
    ROOT_DIR, 'data/meta_data/scans_axis_alignment_matrices.json'
)
DEFAULT_NR3D_CSV = os.path.join(ROOT_DIR, 'data/ReferIt3D/nr3d.csv')
DEFAULT_SR_JSON = os.path.join(
    ROOT_DIR, 'data/ScanRefer/ScanRefer_filtered_val.json'
)
DEFAULT_PREVIEW_DIR = (
    '/home/c_zhang/.gemini/antigravity/brain/'
    '97174270-d998-41e3-9fe4-e90acb2dd18b/scratch/sym_previews'
)
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, 'assets')

GOOD_TARGET_CLASSES = frozenset({
    'chair', 'armchair', 'table', 'coffee table', 'desk', 'couch', 'sofa',
    'ottoman', 'nightstand', 'bed', 'trash can', 'monitor', 'tv', 'stool',
    'cabinet', 'bench', 'loveseat', 'office chair', 'dining chair',
})

ANCHOR_SYNONYMS = {
    'couch': ('couch', 'sofa', 'loveseat'),
    'sofa': ('sofa', 'couch', 'loveseat'),
    'tv': ('tv', 'television', 'monitor'),
    'television': ('tv', 'television', 'monitor'),
    'fridge': ('refrigerator', 'fridge'),
    'refrigerator': ('refrigerator', 'fridge'),
    'table': ('table', 'coffee table', 'dining table', 'end table', 'desk'),
    'desk': ('desk', 'table'),
    'chair': ('chair', 'armchair', 'office chair', 'dining chair', 'desk chair'),
    'armchair': ('armchair', 'chair'),
    'window': ('window', 'windows'),
    'windows': ('window', 'windows'),
    'whiteboard': ('whiteboard', 'board'),
    'chalkboard': ('blackboard', 'chalkboard', 'board'),
    'blackboard': ('blackboard', 'chalkboard', 'board'),
    'bed': ('bed', 'bunk bed'),
    'door': ('door',),
    'toilet': ('toilet',),
    'sink': ('sink',),
    'cabinet': ('cabinet', 'kitchen cabinet', 'cabinets'),
    'shelf': ('shelf', 'bookshelf', 'shelving'),
    'bookshelf': ('bookshelf', 'shelf'),
    'suitcase': ('suitcase', 'luggage', 'bag'),
    'suitcases': ('suitcase', 'luggage', 'bag'),
    'monitor': ('monitor', 'computer monitor', 'tv'),
    'keyboard': ('keyboard',),
    'washer': ('washing machine', 'washer'),
    'lamp': ('lamp', 'desk lamp', 'floor lamp'),
    'nightstand': ('nightstand', 'end table'),
    'ottoman': ('ottoman', 'footstool'),
    'counter': ('counter', 'kitchen counter'),
    'mirror': ('mirror',),
    'dresser': ('dresser',),
    'heater': ('heater', 'radiator'),
    'radiator': ('radiator', 'heater'),
    'fireplace': ('fireplace',),
    'piano': ('piano',),
}

ANCHOR_PREPS = (
    'in front of the ',
    'in front of ',
    'behind the ',
    'behind ',
    'to the left of the ',
    'to the right of the ',
    'on the left of the ',
    'on the right of the ',
    'left of the ',
    'right of the ',
    'next to the ',
    'beside the ',
)

VALID_GREEN = (0.05, 0.72, 0.22)
EXCLUDED_RED = (0.88, 0.14, 0.14)
BOX_RADIUS = 0.025


def _load_centered_scan(scan_id, mesh_dir, align_mats):
    """Load aligned ScanNet mesh centered at XY=(0, 0) and exact object AABBs."""
    mesh_path = os.path.join(mesh_dir, f'{scan_id}_vh_clean_2.ply')
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    mat = np.array(align_mats[scan_id], dtype=np.float64).reshape(4, 4)
    hom = np.concatenate([verts, np.ones((len(verts), 1), dtype=np.float64)], axis=1)
    verts = (hom @ mat.T)[:, :3].copy()

    xy_min = verts[:, :2].min(axis=0)
    xy_max = verts[:, :2].max(axis=0)
    room_cx, room_cy = 0.5 * (xy_min + xy_max)
    verts[:, 0] -= room_cx
    verts[:, 1] -= room_cy

    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    room_dx = float(xy_max[0] - xy_min[0])
    room_dy = float(xy_max[1] - xy_min[1])
    room_dz = float(z_max - z_min)

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()

    segs_path = os.path.join(mesh_dir, f'{scan_id}_vh_clean_2.0.010000.segs.json')
    agg_path = os.path.join(mesh_dir, f'{scan_id}.aggregation.json')
    with open(segs_path, 'r') as f:
        seg_indices = json.load(f)['segIndices']
    with open(agg_path, 'r') as f:
        seg_groups = json.load(f)['segGroups']

    seg_to_vids = defaultdict(list)
    for vid, sid in enumerate(seg_indices):
        seg_to_vids[sid].append(vid)

    objects = {}
    for g in seg_groups:
        oid = int(g['objectId'])
        vids = []
        for s in g['segments']:
            vids.extend(seg_to_vids[s])
        if not vids:
            continue
        pts = verts[np.asarray(vids, dtype=np.int64)]
        pmin = pts.min(axis=0)
        pmax = pts.max(axis=0)
        c = 0.5 * (pmin + pmax)
        ext = pmax - pmin
        if np.any(ext <= 1e-4):
            continue
        objects[oid] = {
            'object_id': oid,
            'label': str(g['label']).lower(),
            'box': np.array([c[0], c[1], c[2], ext[0], ext[1], ext[2]], dtype=np.float64),
        }

    return {
        'scan_id': scan_id,
        'mesh': mesh,
        'verts': verts,
        'room_size': (room_dx, room_dy, room_dz),
        'z_min': z_min,
        'z_max': z_max,
        'objects': objects,
        'n_objs': len(seg_groups),
    }


def _transform_mesh_and_box(mesh_orig, box_orig, op):
    """Apply exact symmetry transform (orig | reflect_yz | rot_180)."""
    mesh = copy.deepcopy(mesh_orig)
    verts = np.asarray(mesh.vertices).copy()
    tris = np.asarray(mesh.triangles).copy()
    box = np.asarray(box_orig, dtype=np.float64).copy()

    if op == 'orig':
        pass
    elif op == 'reflect_yz':
        verts[:, 0] = -verts[:, 0]
        tris = tris[:, [0, 2, 1]]
        box[0] = -box[0]
    elif op == 'rot_180':
        verts[:, 0] = -verts[:, 0]
        verts[:, 1] = -verts[:, 1]
        box[0] = -box[0]
        box[1] = -box[1]
    else:
        raise ValueError(f'Unknown op: {op}')

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    mesh.compute_vertex_normals()
    return mesh, box


def _box_sample_points(box):
    cx, cy, cz, lx, ly, lz = [float(v) for v in box]
    pts = [[cx, cy, cz]]
    for sx in (-0.34, 0.34):
        for sy in (-0.34, 0.34):
            for sz in (-0.25, 0.35):
                pts.append([cx + sx * lx, cy + sy * ly, cz + sz * lz])
    return np.asarray(pts, dtype=np.float32)


def _extract_anchor_phrase(utt):
    ul = utt.lower()
    for prep in ANCHOR_PREPS:
        idx = ul.find(prep)
        if idx >= 0:
            rest = ul[idx + len(prep):].strip()
            toks = re.findall(r'[a-z]+', rest)
            if not toks:
                continue
            # Check 2-word then 1-word matches against known anchor terms
            if len(toks) >= 2:
                bi = f'{toks[0]} {toks[1]}'
                if bi in ANCHOR_SYNONYMS:
                    return bi
            for t in toks[:3]:
                if t in ANCHOR_SYNONYMS:
                    return t
    return None


def _find_anchor_object(scan_data, target_id, utt):
    noun = _extract_anchor_phrase(utt)
    if noun is None:
        return None, None
    syns = ANCHOR_SYNONYMS.get(noun, (noun,))
    t_box = scan_data['objects'][target_id]['box']
    best = None
    best_dist = 1e9
    for oid, obj in scan_data['objects'].items():
        if oid == target_id:
            continue
        lbl = obj['label']
        if any(s == lbl or s in lbl for s in syns):
            d = float(np.linalg.norm(obj['box'][:2] - t_box[:2]))
            if d < best_dist:
                best_dist = d
                best = obj
    return best, noun


def _proj_ndc(pt, eye, look_at, fov_deg=52.0, width=1100, height=740):
    fwd = look_at - eye
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    tan_half_y = np.tan(np.deg2rad(fov_deg * 0.5))
    tan_half_x = tan_half_y * (float(width) / float(height))
    v = np.asarray(pt, dtype=np.float64) - eye
    z = float(np.dot(v, fwd))
    if z <= 0.25:
        return None
    x = float(np.dot(v, right)) / (z * tan_half_x)
    y = float(np.dot(v, cam_up)) / (z * tan_half_y)
    return x, y, z


def _ray_visibility(rscene, eye, box):
    pts = _box_sample_points(box)
    eye_f = eye.astype(np.float32)
    dirs = pts - eye_f[None, :]
    dists = np.linalg.norm(dirs, axis=1)
    dirs_u = dirs / np.maximum(dists[:, None], 1e-6)
    rays = np.hstack([np.broadcast_to(eye_f, dirs_u.shape), dirs_u.astype(np.float32)])
    ans = rscene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
    t_hit = ans['t_hit'].numpy()
    visible = (t_hit >= dists * 0.78) | np.isinf(t_hit)
    return float(visible.mean()), float(visible[0])


def _make_rscene(mesh):
    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    rs = o3d.t.geometry.RaycastingScene()
    rs.add_triangles(tmesh)
    return rs


def _select_y_axis_camera(
    scan_data,
    target_id,
    case_type,
    utt,
    anchor_obj=None,
    cam_sign_override=None,
    fov_deg=52.0,
    width=1100,
    height=740,
):
    """Select a fixed camera strictly on the y-axis (0, ±D, H) valid across all 3 views."""
    mesh_orig = scan_data['mesh']
    box_orig = scan_data['objects'][target_id]['box']
    room_dx, room_dy, room_dz = scan_data['room_size']
    span = max(room_dx, room_dy)
    z0 = float(np.clip(scan_data['z_min'] + 0.35 * room_dz, 0.35, 0.95))
    look_at = np.array([0.0, 0.0, z0], dtype=np.float64)

    ul = utt.lower()
    # Precompute all 3 transformed meshes + raycast scenes once
    views = {}
    for op in ('orig', 'reflect_yz', 'rot_180'):
        m, b = _transform_mesh_and_box(mesh_orig, box_orig, op)
        views[op] = (m, b, _make_rscene(m))

    signs = [cam_sign_override] if cam_sign_override is not None else [-1, 1]
    elevs_deg = [48.0, 54.0, 58.0]
    dist_scales = [0.85, 0.98, 1.12]

    best = None
    best_score = -1e9

    for cam_sign in signs:
        for el_deg in elevs_deg:
            el = np.deg2rad(el_deg)
            for ds in dist_scales:
                dist = max(span * ds, 3.6)
                eye = np.array([
                    0.0,
                    cam_sign * dist * np.cos(el),
                    z0 + dist * np.sin(el),
                ], dtype=np.float64)

                # Directional truthfulness enforcement in original view
                p_orig = _proj_ndc(box_orig[:3], eye, look_at, fov_deg, width, height)
                if p_orig is None:
                    continue
                if abs(p_orig[0]) > 0.78 or abs(p_orig[1]) > 0.78:
                    continue

                dir_bonus = 0.0
                if case_type == 'chiral':
                    wants_left = 'left' in ul and 'right' not in ul
                    wants_right = 'right' in ul and 'left' not in ul
                    if anchor_obj is not None:
                        p_anc = _proj_ndc(anchor_obj['box'][:3], eye, look_at, fov_deg, width, height)
                        if p_anc is None:
                            continue
                        dx_ndc = p_orig[0] - p_anc[0]
                        if wants_left and dx_ndc > -0.10:
                            continue
                        if wants_right and dx_ndc < 0.10:
                            continue
                        dir_bonus = min(abs(dx_ndc), 0.6) * 2.0
                    else:
                        if wants_left and p_orig[0] > -0.12:
                            continue
                        if wants_right and p_orig[0] < 0.12:
                            continue
                        dir_bonus = min(abs(p_orig[0]), 0.6) * 1.5

                elif case_type == 'nonchiral_vd':
                    if anchor_obj is None:
                        continue
                    t_c = box_orig[:3]
                    a_c = anchor_obj['box'][:3]
                    dx = float(t_c[0] - a_c[0])
                    dy = float(t_c[1] - a_c[1])
                    if abs(dy) <= 1.2 * abs(dx) or abs(dy) < 0.45:
                        continue
                    p_anc = _proj_ndc(a_c, eye, look_at, fov_deg, width, height)
                    if p_anc is None:
                        continue
                    wants_front = 'in front of' in ul and 'behind' not in ul
                    wants_behind = 'behind' in ul and 'in front of' not in ul
                    # Smaller depth z means closer to camera ("in front of")
                    dz_cam = p_orig[2] - p_anc[2]
                    if wants_front and dz_cam >= -0.25:
                        continue
                    if wants_behind and dz_cam <= 0.25:
                        continue
                    # Also verify rot_180 flips front/behind clearly
                    _, b_rot, _ = views['rot_180']
                    a_rot = a_c.copy()
                    a_rot[0] = -a_rot[0]
                    a_rot[1] = -a_rot[1]
                    p_tr = _proj_ndc(b_rot[:3], eye, look_at, fov_deg, width, height)
                    p_ar = _proj_ndc(a_rot, eye, look_at, fov_deg, width, height)
                    if p_tr is None or p_ar is None:
                        continue
                    if wants_front and (p_tr[2] - p_ar[2]) <= 0.25:
                        continue
                    if wants_behind and (p_tr[2] - p_ar[2]) >= -0.25:
                        continue
                    dir_bonus = min(abs(dz_cam), 1.5) * 1.4

                # Check target box visibility & framing in all 3 views
                vis_all = []
                center_all = []
                ok = True
                for op in ('orig', 'reflect_yz', 'rot_180'):
                    _, b_op, rs_op = views[op]
                    p_op = _proj_ndc(b_op[:3], eye, look_at, fov_deg, width, height)
                    if p_op is None or abs(p_op[0]) > 0.80 or abs(p_op[1]) > 0.80:
                        ok = False
                        break
                    vr, cv = _ray_visibility(rs_op, eye, b_op)
                    vis_all.append(vr)
                    center_all.append(cv)
                if not ok:
                    continue
                min_vis = min(vis_all)
                if min_vis < 0.75:
                    continue

                # Room framing: prefer scale keeping room centered without huge empty margin
                corners_xy = np.array([
                    [-0.45 * room_dx, -0.45 * room_dy, z0],
                    [0.45 * room_dx, -0.45 * room_dy, z0],
                    [-0.45 * room_dx, 0.45 * room_dy, z0],
                    [0.45 * room_dx, 0.45 * room_dy, z0],
                ])
                in_frame = 0
                for c_pt in corners_xy:
                    pc = _proj_ndc(c_pt, eye, look_at, fov_deg, width, height)
                    if pc is not None and abs(pc[0]) <= 1.05 and abs(pc[1]) <= 1.05:
                        in_frame += 1

                score = (
                    3.0 * float(np.mean(vis_all))
                    + 1.5 * min_vis
                    + 1.0 * float(np.mean(center_all))
                    + 0.4 * in_frame
                    + dir_bonus
                    - 0.25 * abs(ds - 0.98)
                    - 0.02 * abs(el_deg - 54.0)
                )
                if score > best_score:
                    best_score = score
                    best = {
                        'eye': eye,
                        'look_at': look_at,
                        'cam_sign': int(cam_sign),
                        'elev_deg': float(el_deg),
                        'dist_scale': float(ds),
                        'fov_deg': float(fov_deg),
                        'vis_all': [round(v, 3) for v in vis_all],
                        'score': float(score),
                    }
    return best, views


def _has_nonchiral_vd(ul):
    toks = set(re.findall(r'[a-z]+', ul))
    return bool(toks & (_VIEW_DEP_WORDS - {'left', 'right', 'leftmost', 'rightmost'}))


def _collect_text_candidates(mesh_dir, nr3d_csv, sr_json):
    val_meshes = {
        fn.replace('_vh_clean_2.ply', '')
        for fn in os.listdir(mesh_dir)
        if fn.endswith('_vh_clean_2.ply')
    }
    obj_counts = {}
    for sid in val_meshes:
        agg_p = os.path.join(mesh_dir, f'{sid}.aggregation.json')
        if os.path.exists(agg_p):
            with open(agg_p, 'r') as f:
                obj_counts[sid] = len(json.load(f)['segGroups'])

    items = []
    with open(nr3d_csv, 'r') as f:
        for r in csv.DictReader(f):
            sid = r['scan_id']
            if sid in obj_counts and r.get('correct_guess', 'True') == 'True':
                items.append(('nr3d', sid, int(r['target_id']), r['instance_type'].lower(), r['utterance'].strip()))
    with open(sr_json, 'r') as f:
        for r in json.load(f):
            sid = r['scene_id']
            if sid in obj_counts:
                items.append(('sr', sid, int(r['object_id']), r['object_name'].lower(), r['description'].strip()))

    buckets = {'chiral': [], 'nonchiral_vd': [], 'view_indep': []}
    for src, sid, tid, cls, utt in items:
        n_objs = obj_counts[sid]
        if not (20 <= n_objs <= 65):
            continue
        words = utt.split()
        if not (5 <= len(words) <= 13):
            continue
        if any(ch in utt for ch in '/()"0123456789'):
            continue
        if cls not in GOOD_TARGET_CLASSES:
            continue
        ul = utt.lower()
        has_ch = _has_chirality_word(ul)
        has_vd = _has_nonchiral_vd(ul)

        if has_ch and not has_vd:
            if (('on the left' in ul or 'to the left' in ul or 'leftmost' in ul) and 'right' not in ul) or (
                ('on the right' in ul or 'to the right' in ul or 'rightmost' in ul) and 'left' not in ul
            ):
                buckets['chiral'].append((src, sid, tid, cls, utt, n_objs))
        elif (not has_ch) and has_vd:
            if (('in front of the' in ul or 'in front of ' in ul) and 'behind' not in ul) or (
                ('behind the' in ul or 'behind ' in ul) and 'in front of' not in ul
            ):
                if not any(w in ul for w in ('facing', 'looking', 'back')):
                    buckets['nonchiral_vd'].append((src, sid, tid, cls, utt, n_objs))
        elif (not has_ch) and (not has_vd):
            if any(p in ul for p in ('next to the', 'beside the', 'between the')):
                if not any(w in ul for w in ('far', 'close', 'corner', 'top', 'bottom', 'near', 'middle', 'center', 'side')):
                    buckets['view_indep'].append((src, sid, tid, cls, utt, n_objs))

    for k in buckets:
        buckets[k].sort(
            key=lambda x: (
                0 if x[0] == 'nr3d' else 1,
                abs(x[5] - 36),
                abs(len(x[4].split()) - 8),
            )
        )
    return buckets


def _render_row_panels(views, cam, case_type, width, height):
    eye = cam['eye']
    look_at = cam['look_at']
    fov_deg = cam['fov_deg']
    colors = {
        'orig': VALID_GREEN,
        'reflect_yz': VALID_GREEN,
        'rot_180': VALID_GREEN if case_type == 'view_indep' else EXCLUDED_RED,
    }
    imgs = []
    for op in ('orig', 'reflect_yz', 'rot_180'):
        mesh_op, box_op, _ = views[op]
        img = _render_scene_view(
            mesh_op,
            [(box_op, colors[op], BOX_RADIUS, 0.0)],
            eye,
            look_at,
            width=width,
            height=height,
            fov_deg=fov_deg,
        )
        imgs.append(img)
    return imgs


def cmd_preview(args):
    with open(args.align_json, 'r') as f:
        align_mats = json.load(f)
    os.makedirs(args.preview_dir, exist_ok=True)
    buckets = _collect_text_candidates(args.mesh_dir, args.nr3d_csv, args.sr_json)
    print({k: len(v) for k, v in buckets.items()})

    scan_cache = {}

    def get_scan(sid):
        if sid not in scan_cache:
            scan_cache[sid] = _load_centered_scan(sid, args.mesh_dir, align_mats)
        return scan_cache[sid]

    results = {}
    for case_type in ('chiral', 'nonchiral_vd', 'view_indep'):
        chosen = []
        seen_scans = set()
        tried = 0
        for src, sid, tid, cls, utt, n_objs in buckets[case_type]:
            if sid in seen_scans:
                continue
            if tried >= args.max_try:
                break
            tried += 1
            sd = get_scan(sid)
            if tid not in sd['objects']:
                continue
            box = sd['objects'][tid]['box']
            vol = float(box[3] * box[4] * box[5])
            if vol < 0.12 or vol > 4.5:
                continue
            anchor_obj, anchor_noun = _find_anchor_object(sd, tid, utt)
            if case_type == 'nonchiral_vd' and anchor_obj is None:
                continue
            cam, views = _select_y_axis_camera(
                sd, tid, case_type, utt, anchor_obj=anchor_obj, width=800, height=540
            )
            if cam is None:
                continue
            seen_scans.add(sid)
            imgs = _render_row_panels(views, cam, case_type, width=800, height=540)
            chosen.append({
                'src': src,
                'scan_id': sid,
                'target_id': tid,
                'cls': cls,
                'n_objs': n_objs,
                'vol': round(vol, 3),
                'utt': utt,
                'anchor_noun': anchor_noun,
                'cam': {
                    'eye': cam['eye'].tolist(),
                    'look_at': cam['look_at'].tolist(),
                    'cam_sign': cam['cam_sign'],
                    'elev_deg': cam['elev_deg'],
                    'dist_scale': cam['dist_scale'],
                    'fov_deg': cam['fov_deg'],
                    'vis_all': cam['vis_all'],
                    'score': round(cam['score'], 3),
                },
                'imgs': imgs,
            })
            print(
                f'[{case_type}] #{len(chosen)} {sid}:{tid} ({cls}, objs={n_objs}, '
                f'vis={cam["vis_all"]}, sign={cam["cam_sign"]}, anc={anchor_noun}) | {utt}'
            )
            if len(chosen) >= args.num_preview:
                break

        if not chosen:
            print(f'[Warn] No passing candidates found for {case_type}')
            results[case_type] = []
            continue

        n = len(chosen)
        fig, axes = plt.subplots(n, 3, figsize=(13.5, 3.3 * n), dpi=130, facecolor='white')
        if n == 1:
            axes = axes[None, :]
        col_titles = ['Original', 'Reflect yz (x -> -x)', 'Rot 180 ((x,y) -> (-x,-y))']
        for ri, item in enumerate(chosen):
            for ci in range(3):
                ax = axes[ri, ci]
                ax.imshow(item['imgs'][ci])
                ax.set_xticks([])
                ax.set_yticks([])
                if ri == 0:
                    ax.set_title(col_titles[ci], fontsize=11, fontweight='bold')
                if ci == 0:
                    ax.set_ylabel(
                        f"[{ri}] {item['scan_id']}:{item['target_id']}\n"
                        f"{item['cls']} (objs={item['n_objs']}, s={item['cam']['cam_sign']})",
                        fontsize=8.5, fontweight='bold',
                    )
                if ci == 1:
                    ax.set_xlabel(f"{item['utt']}", fontsize=8.5)
        fig.tight_layout()
        out_p = os.path.join(args.preview_dir, f'preview_{case_type}.png')
        fig.savefig(out_p, dpi=130, facecolor='white')
        plt.close(fig)
        print(f'[Preview] Saved {out_p}')

        results[case_type] = [{k: v for k, v in it.items() if k != 'imgs'} for it in chosen]

    meta_p = os.path.join(args.preview_dir, 'candidates.json')
    with open(meta_p, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'[Preview] Saved metadata -> {meta_p}')


def _parse_spec(spec):
    parts = spec.split(':')
    sid = parts[0]
    tid = int(parts[1])
    cam_sign = int(parts[2]) if len(parts) >= 3 and parts[2] else None
    return sid, tid, cam_sign


def _compose_3x3(rows_imgs, out_png, out_pdf):
    """Compose a pure 3x3 image-only grid (zero text) with clean inter-row strips."""
    fig = plt.figure(figsize=(18.0, 12.6), dpi=150, facecolor='white')
    gs = fig.add_gridspec(
        nrows=3,
        ncols=3,
        wspace=0.025,
        hspace=0.14,
        left=0.004,
        right=0.996,
        top=0.996,
        bottom=0.004,
    )

    axes = [[None] * 3 for _ in range(3)]
    for ri in range(3):
        for ci in range(3):
            ax = fig.add_subplot(gs[ri, ci])
            ax.imshow(rows_imgs[ri][ci])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor('#CBD5E1')
                spine.set_linewidth(0.9)
            ax.set_aspect('auto')
            axes[ri][ci] = ax

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(
        out_png,
        dpi=150,
        facecolor='white',
        bbox_inches='tight',
        pad_inches=0.015,
        pil_kwargs={'optimize': True, 'compress_level': 9},
    )
    tmp_pdf = out_pdf + '.tmp.pdf'
    fig.savefig(tmp_pdf, facecolor='white', bbox_inches='tight', pad_inches=0.015)

    # Measure exact panel boxes in final ink-cropped normalized coordinates
    row_boxes = [axes[ri][0].get_position() for ri in range(3)]
    col_boxes = [axes[0][ci].get_position() for ci in range(3)]
    x_min = min(b.x0 for b in col_boxes)
    x_max = max(b.x1 for b in col_boxes)
    y_min = min(b.y0 for b in row_boxes)
    y_max = max(b.y1 for b in row_boxes)
    w_tot = x_max - x_min
    h_tot = y_max - y_min

    plt.close(fig)

    # Ink-based tight crop on PNG
    with Image.open(out_png) as im_png:
        arr = np.asarray(im_png.convert('RGB'))
        mask = arr.min(axis=2) < 252
        if np.any(mask):
            ys, xs = np.where(mask)
            pad_px = 2
            cy0 = max(0, int(ys.min()) - pad_px)
            cy1 = min(arr.shape[0], int(ys.max()) + 1 + pad_px)
            cx0 = max(0, int(xs.min()) - pad_px)
            cx1 = min(arr.shape[1], int(xs.max()) + 1 + pad_px)
            im_png.crop((cx0, cy0, cx1, cy1)).save(
                out_png, optimize=True, compress_level=9
            )

    # Exact ink-based tight crop + 4:4:4 JPEG compression on PDF
    bbox_res = subprocess.run(
        ['gs', '-q', '-dNOPAUSE', '-dBATCH', '-sDEVICE=bbox', tmp_pdf],
        capture_output=True, text=True,
    )
    bbox_text = bbox_res.stderr + '\n' + bbox_res.stdout
    m_bb = re.search(
        r'%%HiResBoundingBox:\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)',
        bbox_text,
    )
    gs_cmd = [
        'gs', '-sDEVICE=pdfwrite', '-dCompatibilityLevel=1.5',
        '-dNOPAUSE', '-dQUIET', '-dBATCH',
    ]
    distiller_ps = (
        '<< /ColorImageDict << /QFactor 0.25 /Blend 1 '
        '/HSamples [1 1 1 1] /VSamples [1 1 1 1] >> >> setdistillerparams'
    )
    if m_bb:
        llx, lly, urx, ury = [float(v) for v in m_bb.groups()]
        pad_pt = 1.0
        x0, y0 = llx - pad_pt, lly - pad_pt
        w, h = (urx - llx) + 2.0 * pad_pt, (ury - lly) + 2.0 * pad_pt
        gs_cmd.extend([
            '-dFIXEDMEDIA',
            f'-dDEVICEWIDTHPOINTS={w:.2f}',
            f'-dDEVICEHEIGHTPOINTS={h:.2f}',
        ])
        ps_cmd = f'{distiller_ps} << /PageOffset [{-x0:.2f} {-y0:.2f}] >> setpagedevice'
    else:
        ps_cmd = distiller_ps

    gs_cmd.extend([
        '-dAutoFilterColorImages=false',
        '-dColorImageFilter=/DCTEncode',
        '-dEncodeColorImages=true',
        '-dDownsampleColorImages=true',
        '-dColorImageDownsampleType=/Bicubic',
        '-dColorImageDownsampleThreshold=1.0',
        '-dColorImageResolution=160',
        f'-sOutputFile={out_pdf}',
        '-c', ps_cmd,
        '-f', tmp_pdf,
    ])
    res = subprocess.run(gs_cmd, capture_output=True, text=True)
    if res.returncode == 0 and os.path.exists(out_pdf):
        os.remove(tmp_pdf)
    else:
        os.replace(tmp_pdf, out_pdf)
        print(f'[Compose][Warn] gs compression failed: {res.stderr}')

    # Report TikZ normalized coordinates (x left->right in [0,1], y bottom->top in [0,1])
    norm_rows = []
    for b in row_boxes:
        ry0 = (b.y0 - y_min) / h_tot
        ry1 = (b.y1 - y_min) / h_tot
        norm_rows.append((round(ry0, 4), round(ry1, 4), round(0.5 * (ry0 + ry1), 4)))
    norm_cols = []
    for b in col_boxes:
        cx0 = (b.x0 - x_min) / w_tot
        cx1 = (b.x1 - x_min) / w_tot
        norm_cols.append((round(cx0, 4), round(cx1, 4), round(0.5 * (cx0 + cx1), 4)))

    print(f'[Compose] Saved {out_png} ({os.path.getsize(out_png)/1024:.1f} KB)')
    print(f'[Compose] Saved {out_pdf} ({os.path.getsize(out_pdf)/1024:.1f} KB)')
    print('[Compose] Normalized rows (y0, y1, y_center) [top->bottom]:', norm_rows)
    print('[Compose] Normalized cols (x0, x1, x_center) [left->right]:', norm_cols)
    return {'rows': norm_rows, 'cols': norm_cols}


def cmd_final(args):
    with open(args.align_json, 'r') as f:
        align_mats = json.load(f)

    meta = {}
    meta_p = os.path.join(args.preview_dir, 'candidates.json')
    if os.path.exists(meta_p):
        with open(meta_p, 'r') as f:
            meta = json.load(f)

    specs = [
        ('chiral', args.row1, args.utt1),
        ('nonchiral_vd', args.row2, args.utt2),
        ('view_indep', args.row3, args.utt3),
    ]
    rows_imgs = []
    for case_type, spec, utt_override in specs:
        sid, tid, cam_sign_override = _parse_spec(spec)
        sd = _load_centered_scan(sid, args.mesh_dir, align_mats)

        saved = None
        for it in meta.get(case_type, []):
            if it['scan_id'] == sid and int(it['target_id']) == tid:
                saved = it
                break
        utt = utt_override or (saved['utt'] if saved else '')
        anchor_obj, _ = _find_anchor_object(sd, tid, utt)

        if saved is not None and cam_sign_override is None:
            cam = {
                'eye': np.array(saved['cam']['eye'], dtype=np.float64),
                'look_at': np.array(saved['cam']['look_at'], dtype=np.float64),
                'fov_deg': float(saved['cam']['fov_deg']),
            }
            views = {}
            box_orig = sd['objects'][tid]['box']
            for op in ('orig', 'reflect_yz', 'rot_180'):
                m, b = _transform_mesh_and_box(sd['mesh'], box_orig, op)
                views[op] = (m, b, None)
        else:
            cam, views = _select_y_axis_camera(
                sd, tid, case_type, utt,
                anchor_obj=anchor_obj,
                cam_sign_override=cam_sign_override,
                width=args.width, height=args.height,
            )
            if cam is None:
                raise RuntimeError(f'No valid y-axis camera for {case_type} {spec}')

        print(f'[Final] {case_type}: {sid}:{tid} | {utt}')
        rows_imgs.append(_render_row_panels(views, cam, case_type, args.width, args.height))

    out_png = os.path.join(args.out_dir, 'symmetry_views_3x3.png')
    out_pdf = os.path.join(args.out_dir, 'symmetry_views_3x3.pdf')
    _compose_3x3(rows_imgs, out_png, out_pdf)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_pre = sub.add_parser('preview')
    p_pre.add_argument('--mesh_dir', default=DEFAULT_MESH_DIR)
    p_pre.add_argument('--align_json', default=DEFAULT_ALIGN_JSON)
    p_pre.add_argument('--nr3d_csv', default=DEFAULT_NR3D_CSV)
    p_pre.add_argument('--sr_json', default=DEFAULT_SR_JSON)
    p_pre.add_argument('--preview_dir', default=DEFAULT_PREVIEW_DIR)
    p_pre.add_argument('--num_preview', type=int, default=5)
    p_pre.add_argument('--max_try', type=int, default=35)

    p_fin = sub.add_parser('final')
    p_fin.add_argument('--mesh_dir', default=DEFAULT_MESH_DIR)
    p_fin.add_argument('--align_json', default=DEFAULT_ALIGN_JSON)
    p_fin.add_argument('--preview_dir', default=DEFAULT_PREVIEW_DIR)
    p_fin.add_argument('--out_dir', default=DEFAULT_OUT_DIR)
    p_fin.add_argument('--row1', required=True)
    p_fin.add_argument('--row2', required=True)
    p_fin.add_argument('--row3', required=True)
    p_fin.add_argument('--utt1', default='')
    p_fin.add_argument('--utt2', default='')
    p_fin.add_argument('--utt3', default='')
    p_fin.add_argument('--width', type=int, default=1100)
    p_fin.add_argument('--height', type=int, default=740)

    args = parser.parse_args()
    if args.cmd == 'preview':
        cmd_preview(args)
    else:
        cmd_final(args)


if __name__ == '__main__':
    main()
