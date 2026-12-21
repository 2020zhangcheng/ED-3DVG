#!/usr/bin/env python3
"""Mine and render a 5x5 NR3D qualitative comparison figure.

Rows (top to bottom):
    1. MCLN
    2. Ours (MCLN)
    3. PV-Ground
    4. Ours (PV-Ground)
    5. GT

Columns (left to right):
    5 diverse NR3D validation samples (distinct scans) where both MCLN and
    PV-Ground fail or localize poorly while both Ours (MCLN) and Ours
    (PV-Ground) localize the target accurately.

Usage:
    # Step 1: 4-stage cascade mining (1 model on GPU at a time)
    CUDA_VISIBLE_DEVICES=2 python tools/vis_nr3d_qualitative_grid.py mine

    # Step 2: Render preview strips for top diverse candidates
    python tools/vis_nr3d_qualitative_grid.py render --mode preview

    # Step 3: Render final 5x5 publication figure (PNG + PDF)
    python tools/vis_nr3d_qualitative_grid.py render --mode final --indices 0,1,2,3,4
"""

import argparse
import copy
import gc
import json
import os
import pickle
import re
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Subset

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from main_utils import _align_state_dict_prefix
from models import MCLN
from models.losses.set_criterion import _iou3d_par, box_cxcyczwhd_to_xyzxyz
from tools.vis_chirality_comparison import (
    _batch_to_device,
    _box_iou_np,
    _build_pvground_tester,
    _draw_wireframe_cube_icon,
    _get_distractor_boxes,
    _get_pvground_inputs,
    _load_aligned_mesh,
    _load_pvground_model,
    _norm_caption,
    _render_scene_view,
    _select_best_camera,
)
from train_dist_mod import voxel_collate


DEFAULT_CACHE = (
    '/home/c_zhang/.gemini/antigravity/brain/'
    'be712aca-d7ae-4186-b6e3-cb415d21db17/scratch/nr3d_qualitative_cases.pkl'
)
DEFAULT_PREVIEW_DIR = (
    '/home/c_zhang/.gemini/antigravity/brain/'
    'be712aca-d7ae-4186-b6e3-cb415d21db17/scratch/nr3d_preview'
)
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, 'assets')
DEFAULT_MESH_DIR = os.path.join(ROOT_DIR, 'data/scannetv2/val')
DEFAULT_ALIGN_JSON = os.path.join(
    ROOT_DIR, 'data/meta_data/scans_axis_alignment_matrices.json'
)

DEFAULT_PV_BASE_CKPT = os.path.join(ROOT_DIR, 'data/PV-Ground_NR3D_single.pth')
DEFAULT_PV_OURS_CKPT = os.path.join(
    ROOT_DIR,
    'logs/nr3d/PVGround_nr3d_routeA_cos_relu_decay3_6ep/1797150882/ckpt_epoch_3.pth',
)
DEFAULT_MCLN_BASE_CKPT = os.path.join(ROOT_DIR, 'data/MCLN_NR3D_single.pth')
DEFAULT_MCLN_OURS_CKPT = os.path.join(ROOT_DIR, 'data/MCLN_NR3D_single_ours.pth')

SPATIAL_WORDS = {
    'left', 'right', 'leftmost', 'rightmost', 'front', 'behind', 'back',
    'facing', 'next', 'beside', 'between', 'near', 'closest', 'closer',
    'furthest', 'farthest', 'corner', 'top', 'bottom', 'middle', 'center',
    'across', 'opposite', 'under', 'underneath', 'above', 'below',
}


def _load_mcln_model(opt, ckpt_path, device):
    """Instantiate MCLN matching train_dist_mod.py and load weights."""
    model = MCLN(
        num_class=256,
        num_obj_class=485,
        input_feature_dim=3,
        num_queries=opt.num_target,
        num_decoder_layers=opt.num_decoder_layers,
        self_position_embedding=opt.self_position_embedding,
        contrastive_align_loss=opt.use_contrastive_align,
        butd=False,
        pointnet_ckpt=opt.pp_checkpoint,
        data_path=opt.data_root,
        self_attend=opt.self_attend,
    )
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state = ckpt['model']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
    else:
        state = ckpt
    state = _align_state_dict_prefix(model, state)
    model_sd = model.state_dict()
    shape_mismatch = [
        k for k, v in state.items()
        if k in model_sd and hasattr(v, 'shape') and v.shape != model_sd[k].shape
    ]
    assert not shape_mismatch, f'Unexpected shape mismatches: {shape_mismatch[:6]}'
    info = model.load_state_dict(dict(state), strict=False)
    print(
        f'[Load MCLN] {os.path.basename(ckpt_path)} -> '
        f'missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}'
    )
    model.to(device)
    model.eval()
    return model


def _get_mcln_inputs(batch_data):
    return {
        'point_clouds': batch_data['point_clouds'].float(),
        'text': batch_data['utterances'],
        'superpoint': batch_data['superpoint'],
    }


def _predict_pos_top1_batch(end_points, batch, prefix='last_'):
    """Vectorized GroundingEvaluator.evaluate_bbox_by_pos_align Top-1 boxes [B, 6]."""
    pmap = (batch['positive_map'][:, 0] > 0).float()
    pmap_modi = batch['modify_positive_map'][:, 0].float()
    pmap_pron = batch['pron_positive_map'][:, 0].float()
    pmap_other = batch['other_entity_map'][:, 0].float()
    pmap_rel = batch['rel_positive_map'][:, 0].float()
    signed_w = pmap + pmap_modi + pmap_pron + pmap_rel - pmap_other

    sem_scores = end_points[f'{prefix}sem_cls_scores'].softmax(-1).float()
    t_sem, t_w = sem_scores.shape[-1], signed_w.shape[-1]
    if t_sem < t_w:
        sem_scores = torch.nn.functional.pad(sem_scores, (0, t_w - t_sem))
    elif t_sem > t_w:
        sem_scores = sem_scores[..., :t_w]

    scores = torch.einsum('bqt,bt->bq', sem_scores, signed_w)
    top1 = scores.argmax(dim=-1)
    b_arange = torch.arange(scores.shape[0], device=scores.device)
    pred_center = end_points[f'{prefix}center'][b_arange, top1]
    pred_size = end_points[f'{prefix}pred_size'][b_arange, top1].clamp(min=1e-6)
    return torch.cat([pred_center, pred_size], dim=-1).detach().cpu().numpy()


@torch.no_grad()
def _infer_indices(model, dataset, indices, model_type, device, batch_size=12):
    """Run batched inference over a list of dataset indices, returning {idx: box}."""
    preds = {}
    if not indices:
        return preds
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=voxel_collate,
        pin_memory=True,
    )
    offset = 0
    for batch in loader:
        bsz = int(batch['batch_size'])
        chunk_idx = indices[offset:offset + bsz]
        offset += bsz
        batch = _batch_to_device(batch, device)
        if model_type == 'pvground':
            inputs = _get_pvground_inputs(batch)
        else:
            inputs = _get_mcln_inputs(batch)
        end_points = model(inputs)
        pred_boxes = _predict_pos_top1_batch(end_points, batch)
        for k, idx in enumerate(chunk_idx):
            preds[idx] = pred_boxes[k].astype(np.float32)
        if offset % (batch_size * 40) < batch_size or offset >= len(indices):
            print(f'    [{model_type}] processed {offset}/{len(indices)}')
    return preds


def _unload_model(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _gt_box_from_dataset(dataset, idx):
    anno = dataset.annos[idx]
    scan = dataset.scans[anno['scan_id']]
    tid = anno['target_id'] if isinstance(anno['target_id'], int) else anno['target_id'][0]
    b = scan.get_object_bbox(tid).reshape(-1)
    c = 0.5 * (b[:3] + b[3:])
    s = b[3:] - b[:3]
    return np.concatenate([c, s]).astype(np.float32), _get_distractor_boxes(scan, anno)


def cmd_mine(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for mining.')
    device = torch.device('cuda:0')

    opt, base_cfg, val_dataset = _build_pvground_tester(args)

    by_scan = {}
    for idx, anno in enumerate(val_dataset.annos):
        mesh_path = os.path.join(args.mesh_dir, f"{anno['scan_id']}_vh_clean_2.ply")
        if not os.path.exists(mesh_path):
            continue
        by_scan.setdefault(anno['scan_id'], []).append(idx)

    scan_ids = sorted(by_scan.keys())
    candidate_indices = []
    pos = 0
    while True:
        added = False
        for sid in scan_ids:
            if pos < len(by_scan[sid]):
                candidate_indices.append(by_scan[sid][pos])
                added = True
        if not added:
            break
        pos += 1

    if args.max_scan > 0:
        candidate_indices = candidate_indices[:args.max_scan]

    print(
        f'[Mine] Scanning {len(candidate_indices)} NR3D val samples '
        f'across {len(scan_ids)} scans (batch_size={args.batch_size}).'
    )

    gt_cache = {}
    for idx in candidate_indices:
        gt_cache[idx] = _gt_box_from_dataset(val_dataset, idx)

    # Stage 1: PV-Ground baseline
    raw_fail = max(args.fail_iou, 0.32)
    raw_pass = min(args.pass_iou, 0.35)
    raw_gain = min(args.min_gain, 0.25)

    print('[Stage 1/4] Loading PV-Ground baseline...')
    pv_base = _load_pvground_model(opt, base_cfg, args.pv_base_ckpt, device)
    pv_base_preds = _infer_indices(
        pv_base, val_dataset, candidate_indices, 'pvground', device, args.batch_size
    )
    _unload_model(pv_base)

    pv_base_ious = {
        idx: _box_iou_np(pv_base_preds[idx], gt_cache[idx][0])
        for idx in candidate_indices
    }
    stage1_idx = [idx for idx in candidate_indices if pv_base_ious[idx] < raw_fail]
    print(f'[Stage 1/4] PV-Ground fail (<{raw_fail}): {len(stage1_idx)}/{len(candidate_indices)}')

    # Stage 2: Ours (PV-Ground)
    print('[Stage 2/4] Loading Ours (PV-Ground)...')
    pv_ours = _load_pvground_model(opt, base_cfg, args.pv_ours_ckpt, device)
    pv_ours_preds = _infer_indices(
        pv_ours, val_dataset, stage1_idx, 'pvground', device, args.batch_size
    )
    _unload_model(pv_ours)

    pv_ours_ious = {
        idx: _box_iou_np(pv_ours_preds[idx], gt_cache[idx][0])
        for idx in stage1_idx
    }
    stage2_idx = [
        idx for idx in stage1_idx
        if pv_ours_ious[idx] >= raw_pass
        and (pv_ours_ious[idx] - pv_base_ious[idx]) >= raw_gain
    ]
    print(
        f'[Stage 2/4] Ours (PV-Ground) pass (>={raw_pass}, gain>={raw_gain}): '
        f'{len(stage2_idx)}/{len(stage1_idx)}'
    )

    # Stage 3: MCLN baseline
    print('[Stage 3/4] Loading MCLN baseline...')
    mcln_base = _load_mcln_model(opt, args.mcln_base_ckpt, device)
    mcln_base_preds = _infer_indices(
        mcln_base, val_dataset, stage2_idx, 'mcln', device, args.batch_size
    )
    _unload_model(mcln_base)

    mcln_base_ious = {
        idx: _box_iou_np(mcln_base_preds[idx], gt_cache[idx][0])
        for idx in stage2_idx
    }
    stage3_idx = [idx for idx in stage2_idx if mcln_base_ious[idx] < raw_fail]
    print(f'[Stage 3/4] MCLN fail (<{raw_fail}): {len(stage3_idx)}/{len(stage2_idx)}')

    # Stage 4: Ours (MCLN)
    print('[Stage 4/4] Loading Ours (MCLN)...')
    mcln_ours = _load_mcln_model(opt, args.mcln_ours_ckpt, device)
    mcln_ours_preds = _infer_indices(
        mcln_ours, val_dataset, stage3_idx, 'mcln', device, args.batch_size
    )
    _unload_model(mcln_ours)

    raw_cases = []
    cases = []
    for idx in stage3_idx:
        gt_box, dist_boxes = gt_cache[idx]
        mcln_o_box = mcln_ours_preds[idx]
        mcln_o_iou = _box_iou_np(mcln_o_box, gt_box)
        mcln_b_iou = mcln_base_ious[idx]
        if mcln_o_iou < raw_pass or (mcln_o_iou - mcln_b_iou) < raw_gain:
            continue

        pv_b_box = pv_base_preds[idx]
        pv_o_box = pv_ours_preds[idx]
        mcln_b_box = mcln_base_preds[idx]

        pv_b_iou = pv_base_ious[idx]
        pv_o_iou = pv_ours_ious[idx]

        pv_dist_iou = max((_box_iou_np(pv_b_box, db) for _, db in dist_boxes), default=0.0)
        mcln_dist_iou = max((_box_iou_np(mcln_b_box, db) for _, db in dist_boxes), default=0.0)

        anno = val_dataset.annos[idx]
        utt = _norm_caption(anno['utterance'])
        n_words = len(utt.split())
        vol = float(gt_box[3] * gt_box[4] * gt_box[5])
        sep_pv = float(np.linalg.norm(gt_box[:2] - pv_b_box[:2]))
        sep_mcln = float(np.linalg.norm(gt_box[:2] - mcln_b_box[:2]))
        n_objs = len(val_dataset.scans[anno['scan_id']].three_d_objects)

        len_bonus = 0.4 if 6 <= n_words <= 18 else (-0.4 if n_words > 26 else 0.0)
        vol_bonus = 0.45 if vol >= 0.05 else -0.6
        miss_bonus = (2.0 if mcln_b_iou < 0.10 else 0.0) + (2.0 if pv_b_iou < 0.10 else 0.0)
        sep_bonus = (0.8 if sep_mcln >= 0.8 else 0.0) + (0.8 if sep_pv >= 0.8 else 0.0)
        score = (
            2.5 * (pv_o_iou + mcln_o_iou)
            - 2.5 * (pv_b_iou + mcln_b_iou)
            + miss_bonus
            + sep_bonus
            + 0.7 * (pv_dist_iou + mcln_dist_iou)
            + 0.25 * min(sep_pv, 2.5)
            + 0.25 * min(sep_mcln, 2.5)
            + 0.02 * min(n_objs, 40)
            + len_bonus
            + vol_bonus
        )

        rec = {
            'idx': idx,
            'scan_id': anno['scan_id'],
            'target_id': anno['target_id'],
            'target_cat': anno.get('target', ''),
            'utterance': utt,
            'n_words': n_words,
            'n_objs': n_objs,
            'box_vol': vol,
            'gt_box': gt_box,
            'mcln_base_box': mcln_b_box,
            'mcln_base_iou': mcln_b_iou,
            'mcln_ours_box': mcln_o_box,
            'mcln_ours_iou': mcln_o_iou,
            'pv_base_box': pv_b_box,
            'pv_base_iou': pv_b_iou,
            'pv_ours_box': pv_o_box,
            'pv_ours_iou': pv_o_iou,
            'pv_dist_iou': pv_dist_iou,
            'mcln_dist_iou': mcln_dist_iou,
            'sep_pv': sep_pv,
            'sep_mcln': sep_mcln,
            'rank_score': score,
        }
        raw_cases.append(rec)
        if (
            pv_b_iou < args.fail_iou
            and mcln_b_iou < args.fail_iou
            and pv_o_iou >= args.pass_iou
            and mcln_o_iou >= args.pass_iou
            and (pv_o_iou - pv_b_iou) >= args.min_gain
            and (mcln_o_iou - mcln_b_iou) >= args.min_gain
        ):
            cases.append(rec)

    raw_cases.sort(key=lambda c: c['rank_score'], reverse=True)
    cases.sort(key=lambda c: c['rank_score'], reverse=True)
    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    with open(args.cache, 'wb') as f:
        pickle.dump({'cases': cases, 'raw_cases': raw_cases}, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f'\n[Mine] Found {len(cases)} strict cases '
        f'({len(raw_cases)} raw pool cases) -> {args.cache}'
    )

    # Print unique-scan top 20
    seen_scans = set()
    uniq_cases = []
    for c in cases:
        if c['scan_id'] not in seen_scans:
            seen_scans.add(c['scan_id'])
            uniq_cases.append(c)

    print(f'Unique scans among gold cases: {len(uniq_cases)}. Top 25 unique-scan candidates:')
    for rank, c in enumerate(uniq_cases[:25]):
        print(
            f"  [{rank:2d}] idx={c['idx']:4d} {c['scan_id']} cat={c['target_cat']:<14s} "
            f"MCLN({c['mcln_base_iou']:.2f}->{c['mcln_ours_iou']:.2f}) "
            f"PV({c['pv_base_iou']:.2f}->{c['pv_ours_iou']:.2f}) "
            f"sep=({c['sep_mcln']:.2f},{c['sep_pv']:.2f})m vol={c['box_vol']:.3f}\n"
            f"       \"{c['utterance']}\""
        )


def _box_corners(box):
    cx, cy, cz, l, w, h = [float(x) for x in box]
    hx, hy, hz = 0.5 * l, 0.5 * w, 0.5 * h
    return np.array([
        [cx + sx * hx, cy + sy * hy, cz + sz * hz]
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ], dtype=np.float64)


def _strip_ceiling(mesh, agg_path, segs_path, target_cat, gt_box):
    """Remove scanned ceiling triangles so bird's-eye views see inside rooms."""
    if any(k in str(target_cat).lower() for k in ('ceiling', 'light')):
        return mesh

    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    if len(tris) == 0:
        return mesh

    ceil_v_mask = np.zeros(len(verts), dtype=bool)
    if os.path.exists(agg_path) and os.path.exists(segs_path):
        with open(agg_path, 'r') as f:
            agg = json.load(f)
        with open(segs_path, 'r') as f:
            seg_indices = np.asarray(json.load(f)['segIndices'], dtype=np.int64)
        ceil_segs = set()
        for grp in agg.get('segGroups', []):
            if grp.get('label') in {'ceiling', 'ceiling light', 'smoke detector'}:
                ceil_segs.update(int(s) for s in grp.get('segments', []))
        if ceil_segs and len(seg_indices) == len(verts):
            ceil_v_mask = np.isin(seg_indices, list(ceil_segs))

    tri_ceil_sem = np.any(ceil_v_mask[tris], axis=1)

    mesh.compute_triangle_normals()
    tri_norms = np.asarray(mesh.triangle_normals)
    tri_centers = verts[tris].mean(axis=1)
    z_lo, z_hi = np.percentile(verts[:, 2], [1.0, 99.0])
    z_thresh = z_lo + 0.88 * (z_hi - z_lo)
    tri_ceil_geom = (tri_centers[:, 2] > z_thresh) & (tri_norms[:, 2] < -0.70)

    # Protect triangles inside GT box (+0.10 m margin)
    gx, gy, gz, gl, gw, gh = [float(x) for x in gt_box]
    in_gt = (
        (np.abs(tri_centers[:, 0] - gx) <= 0.5 * gl + 0.10)
        & (np.abs(tri_centers[:, 1] - gy) <= 0.5 * gw + 0.10)
        & (np.abs(tri_centers[:, 2] - gz) <= 0.5 * gh + 0.10)
    )
    rm_mask = (tri_ceil_sem | tri_ceil_geom) & (~in_gt)
    if np.any(rm_mask):
        mesh.remove_triangles_by_mask(rm_mask)
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()
    return mesh


def _select_full_room_camera(mesh, case, width=1000, height=680, fov_deg=46.0):
    """Pick an elevated full-room bird's-eye camera maximizing raycast fill & visibility."""
    import open3d as o3d

    verts_np = np.asarray(mesh.vertices, dtype=np.float64)
    room_lo = np.percentile(verts_np, 1.0, axis=0)
    room_hi = np.percentile(verts_np, 99.0, axis=0)
    room_center = 0.5 * (room_lo + room_hi)
    room_box = np.concatenate([room_center, room_hi - room_lo]).astype(np.float64)

    gt_b = case['gt_box']
    m_b = case['mcln_base_box']
    p_b = case['pv_base_box']
    all_corners = np.vstack([
        _box_corners(room_box),
        _box_corners(gt_b),
        _box_corners(m_b),
        _box_corners(p_b),
    ])

    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    rscene = o3d.t.geometry.RaycastingScene()
    rscene.add_triangles(tmesh)

    def _sample_box_pts(b):
        cx, cy, cz, l, w, h = [float(x) for x in b]
        pts = [[cx, cy, cz]]
        for sx in (-0.30, 0.30):
            for sy in (-0.30, 0.30):
                for sz in (-0.25, 0.25):
                    pts.append([cx + sx * l, cy + sy * w, cz + sz * h])
        return np.asarray(pts, dtype=np.float32)

    gt_pts = _sample_box_pts(gt_b)
    m_pts = _sample_box_pts(m_b)
    p_pts = _sample_box_pts(p_b)
    vis_pts = np.vstack([gt_pts, m_pts, p_pts])
    n_gt = len(gt_pts)

    tan_half_y = np.tan(np.deg2rad(fov_deg * 0.5))
    aspect = float(width) / float(height)
    tan_half_x = tan_half_y * aspect
    up = np.array([0.0, 0.0, 1.0])

    # 10x7 ray grid across NDC [-0.85, 0.85] for true 2D pixel occupancy
    gx, gy = np.meshgrid(np.linspace(-0.85, 0.85, 10), np.linspace(-0.85, 0.85, 7))
    grid_ndc = np.stack([gx.ravel(), gy.ravel()], axis=1)

    rel_room = all_corners - room_center[None, :]
    azimuths = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    elevs_deg = [42.0, 50.0, 58.0]

    gt_c = np.asarray(gt_b[:3], dtype=np.float64)
    wrong_c = 0.5 * (np.asarray(m_b[:3], dtype=np.float64) + np.asarray(p_b[:3], dtype=np.float64))

    best_score = -1e9
    best_cam = None

    for el_deg in elevs_deg:
        el = np.deg2rad(el_deg)
        for az in azimuths:
            dir_vec = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            fwd = -dir_vec
            right = np.cross(fwd, up)
            rn = np.linalg.norm(right)
            if rn < 1e-4:
                continue
            right /= rn
            cam_up = np.cross(right, fwd)

            # Analytical minimum distance r so all room + box corners stay in NDC [-0.92, 0.92]
            d_dir = rel_room @ dir_vec
            d_right = np.abs(rel_room @ right) / (0.92 * tan_half_x)
            d_up = np.abs(rel_room @ cam_up) / (0.92 * tan_half_y)
            r_req = float(np.max(d_dir + np.maximum(0.5, np.maximum(d_right, d_up)))) * 1.02
            eye = room_center + r_req * dir_vec

            # True 2D raycast occupancy across 10x7 grid
            g_dirs = (
                fwd[None, :]
                + (grid_ndc[:, 0:1] * tan_half_x) * right[None, :]
                + (grid_ndc[:, 1:2] * tan_half_y) * cam_up[None, :]
            )
            g_dirs /= np.linalg.norm(g_dirs, axis=1, keepdims=True)
            g_rays = np.hstack([
                np.broadcast_to(eye.astype(np.float32), g_dirs.shape),
                g_dirs.astype(np.float32),
            ])
            g_ans = rscene.cast_rays(o3d.core.Tensor(g_rays, dtype=o3d.core.Dtype.Float32))
            ray_fill = float(np.isfinite(g_ans['t_hit'].numpy()).mean())

            # Raycast visibility to GT and baseline wrong boxes
            dirs = vis_pts - eye.astype(np.float32)[None, :]
            dists = np.linalg.norm(dirs, axis=1)
            dirs_u = dirs / np.maximum(dists[:, None], 1e-6)
            rays = np.hstack([
                np.broadcast_to(eye.astype(np.float32), dirs_u.shape),
                dirs_u.astype(np.float32),
            ])
            ans = rscene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
            t_hit = ans['t_hit'].numpy()
            visible = (t_hit >= dists * 0.78) | np.isinf(t_hit)
            gt_vis = float(visible[:n_gt].mean())
            wrong_vis = float(visible[n_gt:].mean())

            p_gt_x = float(np.dot(gt_c - eye, right)) / (float(np.dot(gt_c - eye, fwd)) * tan_half_x)
            p_wr_x = float(np.dot(wrong_c - eye, right)) / (float(np.dot(wrong_c - eye, fwd)) * tan_half_x)
            horiz_sep = abs(p_gt_x - p_wr_x)

            score = (
                4.5 * gt_vis
                + 2.5 * wrong_vis
                + 4.0 * ray_fill
                + 0.6 * min(horiz_sep, 0.8)
                - 0.15 * abs(el_deg - 50.0) / 10.0
            )
            if score > best_score:
                best_score = score
                best_cam = (eye.copy(), room_center.copy())

    if best_cam is None:
        return _select_best_camera(mesh, gt_b, m_b, width=width, height=height, fov_deg=fov_deg)

    diag = float(np.linalg.norm(room_hi[:2] - room_lo[:2]))
    radius = float(np.clip(0.0100 * diag, 0.044, 0.076))
    return best_cam[0], best_cam[1], radius


def _tight_crop_column(imgs, target_w=1000, target_h=680, pad_frac=0.025):
    """Shared tight crop across all 5 rows of a column to eliminate white borders."""
    h, w = imgs[0].shape[:2]
    union_mask = np.zeros((h, w), dtype=bool)
    for im in imgs:
        union_mask |= (im.mean(axis=2) < 252.0)

    if not np.any(union_mask):
        return imgs

    ys, xs = np.where(union_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    bw = x1 - x0
    bh = y1 - y0
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    target_aspect = float(target_w) / float(target_h)
    if (bw / max(bh, 1)) >= target_aspect:
        crop_w = bw * (1.0 + 2.0 * pad_frac)
        crop_h = crop_w / target_aspect
    else:
        crop_h = bh * (1.0 + 2.0 * pad_frac)
        crop_w = crop_h * target_aspect

    nx0 = int(round(cx - 0.5 * crop_w))
    nx1 = int(round(cx + 0.5 * crop_w))
    ny0 = int(round(cy - 0.5 * crop_h))
    ny1 = int(round(cy + 0.5 * crop_h))

    cw = max(nx1 - nx0, 1)
    ch = max(ny1 - ny0, 1)

    # Intersection with valid image bounds
    sx0, sx1 = max(0, nx0), min(w, nx1)
    sy0, sy1 = max(0, ny0), min(h, ny1)
    dx0, dy0 = sx0 - nx0, sy0 - ny0

    out = []
    for im in imgs:
        canvas = np.full((ch, cw, 3), 255, dtype=np.uint8)
        canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = im[sy0:sy1, sx0:sx1]
        resized = Image.fromarray(canvas).resize((target_w, target_h), Image.Resampling.LANCZOS)
        out.append(np.asarray(resized))
    return out


def _render_column_5rows(case, align_mats, mesh_dir, width=1000, height=680):
    """Render 5 rows (MCLN, Ours MCLN, PV-Ground, Ours PV-Ground, GT) for one case."""
    sid = case['scan_id']
    mesh_path = os.path.join(mesh_dir, f'{sid}_vh_clean_2.ply')
    agg_path = os.path.join(mesh_dir, f'{sid}.aggregation.json')
    segs_path = os.path.join(mesh_dir, f'{sid}_vh_clean_2.0.010000.segs.json')
    mat = np.array(align_mats[sid], dtype=np.float64).reshape(4, 4)
    mesh = _load_aligned_mesh(mesh_path, mat, mirrored=False)
    mesh = _strip_ceiling(mesh, agg_path, segs_path, case['target_cat'], case['gt_box'])
    cam = _select_full_room_camera(mesh, case, width=width, height=height, fov_deg=46.0)
    if len(cam) == 3:
        eye, look_at, radius = cam
    else:
        eye, look_at = cam
        radius = 0.044

    # Linear RGB tuned for Filament defaultUnlit
    RED = [0.88, 0.08, 0.08]
    GREEN = [0.06, 0.65, 0.16]

    specs = [
        (case['mcln_base_box'], RED),
        (case['mcln_ours_box'], RED),
        (case['pv_base_box'], RED),
        (case['pv_ours_box'], RED),
        (case['gt_box'], GREEN),
    ]
    imgs = []
    for box, color in specs:
        img = _render_scene_view(
            mesh, [(box, color, radius, 0.004)], eye, look_at,
            width=width, height=height, fov_deg=46.0,
        )
        imgs.append(img)
    return _tight_crop_column(imgs, target_w=width, target_h=height, pad_frac=0.025)


def _tokenize_utterance(utterance, target_cat):
    clean = re.sub(r'\s+([,.;!?])', r'\1', utterance).strip()
    clean = re.sub(r'"\s+', '"', clean)
    clean = re.sub(r'\s+"', '"', clean)
    target_words = set(re.findall(r'[a-z]+', str(target_cat).lower()))
    tokens = clean.split(' ')
    tagged = []
    for tok in tokens:
        bare = re.sub(r'^[^a-zA-Z]+|[^a-zA-Z]+$', '', tok).lower()
        if bare in SPATIAL_WORDS:
            tagged.append((tok, 'spatial'))
        elif bare and (bare in target_words or (bare.endswith('s') and bare[:-1] in target_words)):
            tagged.append((tok, 'target'))
        else:
            tagged.append((tok, 'normal'))
    return tagged


def _wrap_utterance_lines(ax, tagged_words, fontsize=20.0, max_frac=0.98):
    """Wrap utterance tokens into centered lines at the given font size."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    ax_w_px = ax.get_window_extent(renderer=renderer).width

    def _measure(txt, weight='normal'):
        t = ax.text(0, 0, txt, fontsize=fontsize, fontweight=weight, fontfamily='serif', alpha=0.0, transform=ax.transAxes)
        bb = t.get_window_extent(renderer=renderer)
        w = float(bb.width)
        t.remove()
        return w

    space_px = max(_measure('a b', weight='normal') - _measure('ab', weight='normal'), 4.0)

    word_widths = [_measure(tok, weight='normal') for tok, _ in tagged_words]

    max_line_px = ax_w_px * max_frac
    lines = []
    cur_line = []
    cur_w = 0.0
    for (tok, role), ww in zip(tagged_words, word_widths):
        add_w = ww if not cur_line else (space_px + ww)
        if cur_line and (cur_w + add_w) > max_line_px:
            lines.append((cur_line, cur_w))
            cur_line = [(tok, role, ww)]
            cur_w = ww
        else:
            cur_line.append((tok, role, ww))
            cur_w += add_w
    if cur_line:
        lines.append((cur_line, cur_w))

    return lines, space_px, ax_w_px


def _draw_centered_wrapped_utterance(ax, tagged_words, fontsize=20.0, line_height=0.215, max_frac=0.98):
    """Draw centered word-wrapped utterance with semantic color highlights."""
    lines, space_px, ax_w_px = _wrap_utterance_lines(ax, tagged_words, fontsize=fontsize, max_frac=max_frac)

    y_top = 0.96
    for li, (line_items, line_w_px) in enumerate(lines[:4]):
        cur_x_px = 0.5 * (ax_w_px - line_w_px)
        y = y_top - li * line_height
        for tok, role, ww in line_items:
            color = '#111827'
            if role == 'target':
                color = '#128226'
            elif role == 'spatial':
                color = '#1D4ED8'
            ax.text(
                cur_x_px / ax_w_px, y, tok,
                fontsize=fontsize, fontweight='normal', color=color,
                fontfamily='serif', va='top', ha='left', transform=ax.transAxes,
            )
            cur_x_px += ww + space_px


def _compose_grid(columns_imgs, chosen_cases, out_png, out_pdf):
    """Compose a pure 5x5 image-only grid (zero text/legend; LaTeX places labels)."""
    n_rows = 5
    n_cols = len(chosen_cases)
    fig = plt.figure(figsize=(20.0, 13.6), dpi=150, facecolor='white')

    gs = fig.add_gridspec(
        nrows=n_rows,
        ncols=n_cols,
        hspace=0.030,
        wspace=0.020,
        left=0.002, right=0.998, top=0.998, bottom=0.002,
    )

    row_axes = []
    col_axes = []
    for ci, imgs in enumerate(columns_imgs):
        for ri, img in enumerate(imgs):
            ax = fig.add_subplot(gs[ri, ci])
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor('#CBD5E1')
                spine.set_linewidth(0.9)
            ax.set_aspect('auto')
            if ci == 0:
                row_axes.append(ax)
            if ri == 0:
                col_axes.append(ax)

    fig.canvas.draw()
    row_centers = [0.5 * (ax.get_position().y0 + ax.get_position().y1) for ax in row_axes]
    col_centers = [0.5 * (ax.get_position().x0 + ax.get_position().x1) for ax in col_axes]
    print('[Compose] Normalized row centers (top->bottom):', [round(v, 4) for v in row_centers])
    print('[Compose] Normalized col centers (left->right):', [round(v, 4) for v in col_centers])

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(
        out_png, dpi=150, facecolor='white',
        bbox_inches='tight', pad_inches=0.015,
        pil_kwargs={'optimize': True, 'compress_level': 9},
    )
    tmp_pdf = out_pdf + '.tmp.pdf'
    fig.savefig(tmp_pdf, facecolor='white', bbox_inches='tight', pad_inches=0.015)
    plt.close(fig)

    # Exact ink-based tight crop on PNG (~1pt = 2px @ 150 DPI)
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
            im_cropped = im_png.crop((cx0, cy0, cx1, cy1))
            im_cropped.save(out_png, optimize=True, compress_level=9)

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
        'gs',
        '-sDEVICE=pdfwrite',
        '-dCompatibilityLevel=1.5',
        '-dNOPAUSE', '-dQUIET', '-dBATCH',
    ]
    distiller_ps = (
        '<< /ColorImageDict << /QFactor 0.25 /Blend 1 '
        '/HSamples [1 1 1 1] /VSamples [1 1 1 1] >> >> setdistillerparams'
    )
    if m_bb:
        llx, lly, urx, ury = [float(v) for v in m_bb.groups()]
        pad_pt = 1.0
        x0 = llx - pad_pt
        y0 = lly - pad_pt
        w = (urx - llx) + 2.0 * pad_pt
        h = (ury - lly) + 2.0 * pad_pt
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

    print(f'[Compose] Saved {out_png} and {out_pdf}')


def cmd_render(args):
    if not os.path.exists(args.cache):
        raise FileNotFoundError(f'Missing cache {args.cache}; run `mine` first.')
    with open(args.cache, 'rb') as f:
        payload = pickle.load(f)
    cases = payload.get('raw_cases', payload['cases']) if args.mode == 'preview' or args.use_raw else payload['cases']

    with open(args.align_json, 'r') as f:
        align_mats = json.load(f)

    # Deduplicate by scan_id preserving rank order
    unique_cases = []
    seen_scans = set()
    for c in cases:
        if c['scan_id'] not in seen_scans:
            seen_scans.add(c['scan_id'])
            unique_cases.append(c)

    if args.mode == 'preview':
        os.makedirs(args.preview_dir, exist_ok=True)
        selected = unique_cases[:args.num_preview]
        cols_imgs = [
            _render_column_5rows(c, align_mats, args.mesh_dir, width=900, height=610)
            for c in selected
        ]
        # Render two 5-row x 5-col preview sheets (0..4, 5..9)
        for sheet_idx in range(0, len(selected), 5):
            chunk_c = selected[sheet_idx:sheet_idx + 5]
            chunk_imgs = cols_imgs[sheet_idx:sheet_idx + 5]
            n_c = len(chunk_c)
            fig, axes = plt.subplots(5, n_c, figsize=(4.0 * n_c + 1.8, 13.0), dpi=140, facecolor='white')
            if n_c == 1:
                axes = axes[:, None]
            row_names = ['MCLN', 'Ours(MCLN)', 'PV-Ground', 'Ours(PV)', 'GT']
            for ci, (c, col) in enumerate(zip(chunk_c, chunk_imgs)):
                ious = [
                    c['mcln_base_iou'], c['mcln_ours_iou'],
                    c['pv_base_iou'], c['pv_ours_iou'], 1.0,
                ]
                for ri in range(5):
                    ax = axes[ri, ci]
                    ax.imshow(col[ri])
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if ci == 0:
                        ax.set_ylabel(row_names[ri], fontsize=11, fontweight='bold')
                    if ri == 0:
                        ax.set_title(
                            f"[{sheet_idx + ci}] {c['scan_id']} ({c['target_cat']})\n"
                            f"M:{c['mcln_base_iou']:.2f}->{c['mcln_ours_iou']:.2f} | "
                            f"P:{c['pv_base_iou']:.2f}->{c['pv_ours_iou']:.2f}",
                            fontsize=9.5,
                        )
                    else:
                        ax.set_xlabel(f'IoU={ious[ri]:.2f}', fontsize=8.5) if ri < 4 else None
                axes[4, ci].set_xlabel(f"{c['utterance'][:65]}", fontsize=8.5)
            fig.tight_layout()
            out_p = os.path.join(args.preview_dir, f'preview_sheet_{sheet_idx // 5}.png')
            fig.savefig(out_p, dpi=140, facecolor='white')
            plt.close(fig)
            print(f'[Preview] Saved {out_p}')
    else:
        idxs = [int(x) for x in args.indices.split(',') if x.strip()]
        chosen = [unique_cases[i] for i in idxs]
        cols_imgs = [
            _render_column_5rows(c, align_mats, args.mesh_dir, width=1000, height=680)
            for c in chosen
        ]
        out_png = os.path.join(args.out_dir, 'nr3d_qualitative_5x5.png')
        out_pdf = os.path.join(args.out_dir, 'nr3d_qualitative_5x5.pdf')
        _compose_grid(cols_imgs, chosen, out_png, out_pdf)


def main():
    parser = argparse.ArgumentParser(description='Mine and render 5x5 NR3D qualitative figure.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_mine = sub.add_parser('mine')
    p_mine.add_argument('--cache', default=DEFAULT_CACHE)
    p_mine.add_argument('--mesh_dir', default=DEFAULT_MESH_DIR)
    p_mine.add_argument('--pv_base_ckpt', default=DEFAULT_PV_BASE_CKPT)
    p_mine.add_argument('--pv_ours_ckpt', default=DEFAULT_PV_OURS_CKPT)
    p_mine.add_argument('--mcln_base_ckpt', default=DEFAULT_MCLN_BASE_CKPT)
    p_mine.add_argument('--mcln_ours_ckpt', default=DEFAULT_MCLN_OURS_CKPT)
    p_mine.add_argument('--max_scan', type=int, default=0)
    p_mine.add_argument('--batch_size', type=int, default=12)
    p_mine.add_argument('--fail_iou', type=float, default=0.25)
    p_mine.add_argument('--pass_iou', type=float, default=0.38)
    p_mine.add_argument('--min_gain', type=float, default=0.30)

    p_ren = sub.add_parser('render')
    p_ren.add_argument('--mode', choices=['preview', 'final'], default='preview')
    p_ren.add_argument('--cache', default=DEFAULT_CACHE)
    p_ren.add_argument('--mesh_dir', default=DEFAULT_MESH_DIR)
    p_ren.add_argument('--align_json', default=DEFAULT_ALIGN_JSON)
    p_ren.add_argument('--preview_dir', default=DEFAULT_PREVIEW_DIR)
    p_ren.add_argument('--out_dir', default=DEFAULT_OUT_DIR)
    p_ren.add_argument('--num_preview', type=int, default=10)
    p_ren.add_argument('--indices', default='0,1,2,3,4')
    p_ren.add_argument('--use_raw', action='store_true')

    args = parser.parse_args()
    if args.cmd == 'mine':
        cmd_mine(args)
    else:
        cmd_render(args)


if __name__ == '__main__':
    main()
