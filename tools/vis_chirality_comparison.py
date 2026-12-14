#!/usr/bin/env python3
"""Qualitative chirality-mirror comparison figure generator (NR3D).

Mines real NR3D validation Bucket-A cases (utterances with left/right cues)
where PV-Ground fails onto a same-class distractor under x -> -x scene
mirroring + left <-> right swap while Ours predicts the true target, then
renders high-resolution ScanNet triangle meshes with Open3D Filament and
composes a publication-grade comparison figure.

Usage:
    # Step 1: Mine & cache candidate cases on GPU 3 (BATCH_SIZE=1, 1 ckpt at a time)
    CUDA_VISIBLE_DEVICES=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python tools/vis_chirality_comparison.py mine

    # Step 2: Render preview contact sheet for top candidates
    python tools/vis_chirality_comparison.py render --mode preview

    # Step 3: Compose final 3-row publication figure (png + pdf)
    python tools/vis_chirality_comparison.py render --mode final --indices 0,1,2
"""

import argparse
import copy
import gc
import json
import os
import pickle
import re
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import open3d as o3d
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from datasets.joint_det_dataset import (
    DC,
    MAX_NUM_OBJ,
    Joint3DDataset,
    _has_chirality_word,
    _swap_chirality_words,
)
from main_utils import _align_state_dict_prefix, parse_option
from models import PVGround
from models.losses.set_criterion import _iou3d_par, box_cxcyczwhd_to_xyzxyz
from pcdet.config import cfg as model_cfg
from pcdet.config import cfg_from_yaml_file
from prepare_data import DataProcessor
from train_dist_mod import voxel_collate


DEFAULT_CACHE = (
    '/home/c_zhang/.gemini/antigravity/brain/'
    '97174270-d998-41e3-9fe4-e90acb2dd18b/scratch/chirality_cases.pkl'
)
DEFAULT_BASELINE_CKPT = os.path.join(ROOT_DIR, 'data/PV-Ground_NR3D_single.pth')
DEFAULT_OURS_CKPT = os.path.join(
    ROOT_DIR,
    'logs/nr3d/PVGround_nr3d_routeA_cos_relu_decay3_6ep/1797150882/ckpt_epoch_3.pth',
)
DEFAULT_MESH_DIR = os.path.join(ROOT_DIR, 'data/scannetv2/val')
DEFAULT_ALIGN_JSON = os.path.join(
    ROOT_DIR, 'data/meta_data/scans_axis_alignment_matrices.json'
)
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, 'reports')
DEFAULT_PREVIEW_DIR = (
    '/home/c_zhang/.gemini/antigravity/brain/'
    '97174270-d998-41e3-9fe4-e90acb2dd18b/scratch/chirality_previews'
)


def _norm_caption(text):
    return ' '.join(text.replace(',', ' ,').split())


def _build_eval_sample(dataset, index, mirrored=False):
    """Build a deterministic clean or pure x->-x chirality-mirrored sample."""
    orig_anno = dataset.annos[index]
    anno = dict(orig_anno)
    scan = dataset.scans[anno['scan_id']]
    scan.pc = np.copy(scan.orig_pc)
    superpoint = dataset.superpoints[anno['scan_id']]

    mirror_shifts = []
    if mirrored:
        cap = _norm_caption(anno['utterance'])
        new_cap, mirror_shifts = _swap_chirality_words(cap)
        if not mirror_shifts:
            return None
        anno['utterance'] = new_cap
        anno = dataset._move_anno_spans(anno, mirror_shifts)
        scan.pc[:, 0] = -scan.pc[:, 0]

    try:
        color = scan.color - dataset.mean_rgb if dataset.use_color else None
        point_cloud = scan.pc
        if color is not None:
            point_cloud = np.concatenate((point_cloud, color), 1)

        gt_bboxes, box_label_mask, point_instance_label, gt_masks = \
            dataset._get_target_boxes(anno, scan)
        class_ids, all_bboxes, all_bbox_label_mask = dataset._get_scene_objects(scan)
        auxi_box = dataset._get_auxi_boxes(
            anno, class_ids, all_bboxes, all_bbox_label_mask, gt_bboxes
        )

        tokens_positive, positive_map, modify_positive_map, pron_positive_map, \
            other_entity_map, auxi_entity_positive_map, rel_positive_map = \
            dataset._get_token_positive_map_by_parse(anno, auxi_box)

        if auxi_box is None:
            auxi_box = np.zeros((1, 6))
        else:
            auxi_box = np.expand_dims(auxi_box, axis=0)

        _labels = np.zeros(MAX_NUM_OBJ)
        ret_dict = {
            'box_label_mask': box_label_mask.astype(np.float32),
            'center_label': gt_bboxes[:, :3].astype(np.float32),
            'sem_cls_label': _labels.astype(np.int64),
            'size_gts': gt_bboxes[:, 3:].astype(np.float32),
            'gt_masks': gt_masks,
            'scan_ids': anno['scan_id'],
            'point_clouds': point_cloud.astype(np.float32),
            'utterances': _norm_caption(anno['utterance']) + ' . not mentioned',
            'language_dataset': dataset.test_dataset,
            'anno_dataset': anno['dataset'],
            'tokens_positive': tokens_positive.astype(np.int64),
            'positive_map': positive_map.astype(np.float32),
            'modify_positive_map': modify_positive_map.astype(np.float32),
            'pron_positive_map': pron_positive_map.astype(np.float32),
            'other_entity_map': other_entity_map.astype(np.float32),
            'rel_positive_map': rel_positive_map.astype(np.float32),
            'auxi_entity_positive_map': auxi_entity_positive_map.astype(np.float32),
            'auxi_box': auxi_box.astype(np.float32),
            'target_id': (
                anno['target_id'] if isinstance(anno['target_id'], int)
                else anno['target_id'][0]
            ),
            'point_instance_label': point_instance_label.astype(np.int64),
            'is_view_dep': dataset._is_view_dep(anno['utterance']),
            'is_hard': len(anno['distractor_ids']) > 1,
            'is_unique': len(anno['distractor_ids']) == 0,
            'dual_sym_op': np.array([int(mirrored), 0, 0], dtype=np.int64),
            'superpoint': torch.from_numpy(superpoint),
        }
        if dataset.voxelize:
            ret_dict['voxel_data'] = dataset._voxelize(ret_dict['point_clouds'])

        extra = {
            'gt_box': gt_bboxes[0].copy(),
            'utterance': _norm_caption(anno['utterance']),
            'shifts': mirror_shifts,
            'target_cat': orig_anno.get('target', ''),
            'distractor_ids': list(orig_anno.get('distractor_ids', [])),
            'distractor_boxes': _get_distractor_boxes(scan, orig_anno),
            'target_spans': list(anno['graph_node'][0].get('target_char_span', [])),
            'rel_spans': list(anno['graph_node'][0].get('rel_char_span', [])),
        }
        return ret_dict, extra
    finally:
        scan.pc = np.copy(scan.orig_pc)


def _get_distractor_boxes(scan, anno):
    """Return all distractor boxes (and object ids) in the current scan frame."""
    dists = []
    for did in anno.get('distractor_ids', []):
        b = scan.get_object_bbox(did).reshape(-1)  # xyzxyz
        c = 0.5 * (b[:3] + b[3:])
        s = b[3:] - b[:3]
        dists.append((did, np.concatenate([c, s]).astype(np.float32)))
    return dists


def _batch_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def _predict_pos_top1(end_points, batch, prefix='last_'):
    """Reproduce GroundingEvaluator.evaluate_bbox_by_pos_align Top-1 prediction."""
    positive_map = batch['positive_map'].clone()
    positive_map[positive_map > 0] = 1
    pmap = positive_map[0, :1]
    pmap_modi = batch['modify_positive_map'][0, :1]
    pmap_pron = batch['pron_positive_map'][0, :1]
    pmap_other = batch['other_entity_map'][0, :1]
    pmap_rel = batch['rel_positive_map'][0, :1]

    sem_scores = end_points[f'{prefix}sem_cls_scores'].softmax(-1)
    if sem_scores.shape[-1] != pmap.shape[-1]:
        pad = torch.zeros(
            sem_scores.shape[0], sem_scores.shape[1], pmap.shape[-1],
            device=sem_scores.device, dtype=sem_scores.dtype,
        )
        pad[:, :, :sem_scores.shape[-1]] = sem_scores
        sem_scores = pad

    s_b = sem_scores[0].unsqueeze(0)
    scores = (
        (s_b * pmap.unsqueeze(1)).sum(-1)
        + (s_b * pmap_modi.unsqueeze(1)).sum(-1)
        + (s_b * pmap_pron.unsqueeze(1)).sum(-1)
        + (s_b * pmap_rel.unsqueeze(1)).sum(-1)
        - (s_b * pmap_other.unsqueeze(1)).sum(-1)
    )
    top1 = int(scores[0].argmax().item())
    pred_center = end_points[f'{prefix}center'][0, top1]
    pred_size = end_points[f'{prefix}pred_size'][0, top1]
    return torch.cat([pred_center, pred_size], dim=-1).detach().cpu().numpy()


def _box_iou_np(box_a, box_b):
    """Exact 3D axis-aligned IoU matching GroundingEvaluator."""
    t_a = torch.from_numpy(np.asarray(box_a, dtype=np.float32)).view(1, 6)
    t_b = torch.from_numpy(np.asarray(box_b, dtype=np.float32)).view(1, 6)
    ious, _ = _iou3d_par(box_cxcyczwhd_to_xyzxyz(t_a), box_cxcyczwhd_to_xyzxyz(t_b))
    return float(ious[0, 0].item())


def _build_pvground_tester(args):
    """Initialize PVGround config and NR3D val dataset without DDP overhead."""
    old_argv = sys.argv
    data_dir = os.path.join(ROOT_DIR, 'data') + '/'
    sys.argv = [
        old_argv[0],
        '--model', 'PVGround',
        '--dataset', 'nr3d',
        '--test_dataset', 'nr3d',
        '--data_root', data_dir,
        '--use_color',
        '--joint_det',
        '--use_soft_token_loss',
        '--use_contrastive_align',
        '--self_attend',
        '--num_decoder_layers', '6',
        '--num_target', '256',
        '--batch_size', '1',
        '--eval',
    ]
    try:
        opt = parse_option()
    finally:
        sys.argv = old_argv

    cfg_from_yaml_file(os.path.join(ROOT_DIR, 'wandb_config.yaml'), model_cfg)
    base_cfg = copy.deepcopy(model_cfg)
    pc_range = np.asarray(base_cfg.DATA_CONFIG.POINT_CLOUD_RANGE)
    num_point_features = len(base_cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list)
    data_processor = DataProcessor(base_cfg.DATA_PROCESSOR, pc_range, False, num_point_features)
    val_dataset = Joint3DDataset(
        dataset_dict={'nr3d': 1, 'scannet': 10},
        test_dataset='nr3d',
        split='val',
        use_color=True,
        overfit=False,
        data_path=data_dir,
        wo_obj_name='None',
        voxelize=True,
        voxelizer_cfg=base_cfg.DATA_PROCESSOR,
        pc_range=pc_range,
        num_point_features=num_point_features,
    )
    return opt, base_cfg, val_dataset


def _get_pvground_inputs(batch_data):
    voxel_batch = {
        key: batch_data[key]
        for key in ('voxels', 'points', 'voxel_coords', 'voxel_num_points')
    }
    voxel_batch['batch_size'] = batch_data['batch_size']
    device = batch_data['point_clouds'].device
    for key in ('voxels', 'points', 'voxel_coords', 'voxel_num_points'):
        val = voxel_batch[key]
        if isinstance(val, np.ndarray):
            val = torch.from_numpy(val)
        if isinstance(val, torch.Tensor):
            voxel_batch[key] = val.float().to(device, non_blocking=True)
    return {
        'voxels': voxel_batch['voxels'],
        'points': voxel_batch['points'],
        'voxel_coords': voxel_batch['voxel_coords'],
        'voxel_num_points': voxel_batch['voxel_num_points'],
        'batch_size': voxel_batch['batch_size'],
        'text': batch_data['utterances'],
        'superpoint': batch_data['superpoint'],
        'positive_map': batch_data.get('positive_map', None),
    }


def _load_pvground_model(opt, base_cfg, ckpt_path, device):
    model = PVGround(
        copy.deepcopy(base_cfg),
        num_class=256,
        input_feature_dim=3,
        num_queries=opt.num_target,
        num_decoder_layers=opt.num_decoder_layers,
        self_position_embedding=opt.self_position_embedding,
        contrastive_align_loss=opt.use_contrastive_align,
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
    filtered = dict(state)
    info = model.load_state_dict(filtered, strict=False)
    print(f'[Load] {os.path.basename(ckpt_path)} -> missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}')
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _run_one(model, dataset, idx, mirrored, device):
    built = _build_eval_sample(dataset, idx, mirrored=mirrored)
    if built is None:
        return None
    sample, extra = built
    batch = voxel_collate([sample])
    batch = _batch_to_device(batch, device)
    inputs = _get_pvground_inputs(batch)
    end_points = model(inputs)
    pred_box = _predict_pos_top1(end_points, batch)
    gt_iou = _box_iou_np(pred_box, extra['gt_box'])

    best_dist_id, best_dist_box, best_dist_iou = None, None, 0.0
    for did, dbox in extra['distractor_boxes']:
        diou = _box_iou_np(pred_box, dbox)
        if diou > best_dist_iou:
            best_dist_iou = diou
            best_dist_id = did
            best_dist_box = dbox

    return {
        'pred_box': pred_box,
        'gt_iou': gt_iou,
        'best_dist_id': best_dist_id,
        'best_dist_box': best_dist_box,
        'best_dist_iou': best_dist_iou,
        'extra': extra,
    }


def cmd_mine(args):
    """Mine NR3D Val Bucket-A cases where PV-Ground fails and Ours succeeds."""
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for model mining.')
    device = torch.device('cuda:0')

    opt, base_cfg, val_dataset = _build_pvground_tester(args)

    # Collect Bucket-A indices with distractors and valid ScanNet val meshes,
    # ordered round-robin by scan_id for diverse rooms & object types.
    by_scan = {}
    for idx, anno in enumerate(val_dataset.annos):
        if len(anno.get('distractor_ids', [])) < 1:
            continue
        cap = _norm_caption(anno['utterance'])
        if not _has_chirality_word(cap):
            continue
        mesh_path = os.path.join(args.mesh_dir, f"{anno['scan_id']}_vh_clean_2.ply")
        if not os.path.exists(mesh_path):
            continue
        by_scan.setdefault(anno['scan_id'], []).append(idx)

    scan_ids = sorted(by_scan.keys())
    bucket_a_indices = []
    pos = 0
    while True:
        added = False
        for sid in scan_ids:
            if pos < len(by_scan[sid]):
                bucket_a_indices.append(by_scan[sid][pos])
                added = True
        if not added:
            break
        pos += 1

    if args.offset > 0:
        bucket_a_indices = bucket_a_indices[args.offset:]
    if args.max_scan > 0:
        bucket_a_indices = bucket_a_indices[:args.max_scan]

    print(
        f'[Mine] Scanning {len(bucket_a_indices)} NR3D Val Bucket-A multi-distractor '
        f'samples (offset={args.offset}) across {len(scan_ids)} scans.'
    )

    # Phase 1: PV-Ground on mirrored samples (single model on GPU at a time)
    print('[Mine Phase 1/2] Loading baseline PV-Ground checkpoint...')
    pv_model = _load_pvground_model(opt, base_cfg, args.baseline_ckpt, device)
    pv_results = {}
    fail_indices = []
    for k, idx in enumerate(bucket_a_indices):
        res_m = _run_one(pv_model, val_dataset, idx, mirrored=True, device=device)
        if res_m is None:
            continue
        pv_results[idx] = {'mirr': res_m}
        # Track candidates where PV-Ground hits a wrong distractor on mirrored
        if res_m['gt_iou'] < 0.15 and res_m['best_dist_iou'] >= 0.35:
            res_c = _run_one(pv_model, val_dataset, idx, mirrored=False, device=device)
            pv_results[idx]['clean'] = res_c
            fail_indices.append(idx)
        if (k + 1) % 100 == 0:
            print(f'  PV-Ground scanned {k + 1}/{len(bucket_a_indices)} | distractor-fooled={len(fail_indices)}')

    print(f'[Mine Phase 1/2] Done. Unloading PV-Ground ({len(fail_indices)} distractor-fooled candidates)...')
    del pv_model
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Ours on filtered fail_indices
    print('[Mine Phase 2/2] Loading Ours checkpoint...')
    ours_model = _load_pvground_model(opt, base_cfg, args.ours_ckpt, device)
    cases = []
    for k, idx in enumerate(fail_indices):
        res_om = _run_one(ours_model, val_dataset, idx, mirrored=True, device=device)
        res_oc = _run_one(ours_model, val_dataset, idx, mirrored=False, device=device)
        if res_om is None or res_oc is None:
            continue
        pv_m = pv_results[idx]['mirr']
        pv_c = pv_results[idx]['clean']
        gt_mirr = res_om['extra']['gt_box']
        vol = float(gt_mirr[3] * gt_mirr[4] * gt_mirr[5])
        dist_sep = float(
            np.linalg.norm(gt_mirr[:2] - pv_m['best_dist_box'][:2])
            if pv_m['best_dist_box'] is not None else 0.0
        )

        anno = val_dataset.annos[idx]
        n_objs = len(val_dataset.scans[anno['scan_id']].three_d_objects)
        # Rank gold-standard cases strongly: 4-way correctness, scene object richness,
        # high Ours mirr IoU, ~0 PV mirr IoU, high PV distractor IoU, clear separation
        score = (
            3.0 * res_om['gt_iou']
            + 2.0 * pv_m['best_dist_iou']
            - 3.0 * pv_m['gt_iou']
            + 0.4 * pv_c['gt_iou']
            + 0.5 * res_oc['gt_iou']
            + 0.025 * min(n_objs, 45)
            + min(dist_sep, 2.5) * 0.25
            + (0.3 if vol >= 0.06 else -0.5)
        )
        cases.append({
            'idx': idx,
            'scan_id': anno['scan_id'],
            'target_id': anno['target_id'],
            'target_cat': res_oc['extra']['target_cat'],
            'n_objs': n_objs,
            'orig_utterance': res_oc['extra']['utterance'],
            'mirr_utterance': res_om['extra']['utterance'],
            'orig_gt_box': res_oc['extra']['gt_box'],
            'mirr_gt_box': gt_mirr,
            'orig_distractor_boxes': res_oc['extra']['distractor_boxes'],
            'mirr_distractor_boxes': res_om['extra']['distractor_boxes'],
            'pv_clean_box': pv_c['pred_box'],
            'pv_clean_iou': pv_c['gt_iou'],
            'pv_mirr_box': pv_m['pred_box'],
            'pv_mirr_iou': pv_m['gt_iou'],
            'pv_mirr_dist_box': pv_m['best_dist_box'],
            'pv_mirr_dist_iou': pv_m['best_dist_iou'],
            'ours_clean_box': res_oc['pred_box'],
            'ours_clean_iou': res_oc['gt_iou'],
            'ours_mirr_box': res_om['pred_box'],
            'ours_mirr_iou': res_om['gt_iou'],
            'orig_target_spans': res_oc['extra']['target_spans'],
            'mirr_target_spans': res_om['extra']['target_spans'],
            'box_vol': vol,
            'dist_sep': dist_sep,
            'rank_score': score,
        })

    del ours_model
    gc.collect()
    torch.cuda.empty_cache()

    if args.merge and os.path.exists(args.cache):
        with open(args.cache, 'rb') as f:
            prev = pickle.load(f)
        by_idx = {c['idx']: c for c in prev.get('all_cases', [])}
        for c in cases:
            by_idx[c['idx']] = c
        cases = list(by_idx.values())
        for c in cases:
            if 'n_objs' not in c:
                c['n_objs'] = len(val_dataset.scans[c['scan_id']].three_d_objects)

    cases.sort(key=lambda c: c['rank_score'], reverse=True)
    # Filter strict top quality for display (accurate in both original & mirrored for Ours,
    # accurate in original -> distractor failure in mirrored for PV-Ground)
    gold = [
        c for c in cases
        if (
            c['pv_clean_iou'] >= 0.50
            and c['ours_clean_iou'] >= 0.50
            and c['ours_mirr_iou'] >= 0.60
            and c['pv_mirr_iou'] < 0.10
            and c['pv_mirr_dist_iou'] >= 0.40
        )
    ]

    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    with open(args.cache, 'wb') as f:
        pickle.dump({'all_cases': cases, 'gold_cases': gold}, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f'[Mine] Cached {len(cases)} total cases ({len(gold)} gold-standard) -> {args.cache}')
    print('\nTop 15 candidates:')
    for rank, c in enumerate((gold if len(gold) >= 6 else cases)[:15]):
        print(
            f"  [{rank}] idx={c['idx']} {c['scan_id']} objs={c.get('n_objs', '?')} cls={c['target_cat']} "
            f"Orig(PV={c['pv_clean_iou']:.2f},Ours={c['ours_clean_iou']:.2f}) "
            f"Mirr(PV={c['pv_mirr_iou']:.2f}/dist={c['pv_mirr_dist_iou']:.2f},Ours={c['ours_mirr_iou']:.2f}) "
            f"sep={c['dist_sep']:.2f}m vol={c['box_vol']:.3f}\n"
            f"      Orig: {c['orig_utterance']}\n"
            f"      Mirr: {c['mirr_utterance']}"
        )


# ---------------------------------------------------------------------------
# Open3D Textured Mesh + Crisp 3D Wireframe Box Rendering
# ---------------------------------------------------------------------------

def _load_aligned_mesh(mesh_path, align_mat, mirrored=False):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    verts = np.asarray(mesh.vertices)
    hom = np.concatenate([verts, np.ones((len(verts), 1), dtype=verts.dtype)], axis=1)
    verts = (hom @ align_mat.T)[:, :3].copy()
    tris = np.asarray(mesh.triangles).copy()
    if mirrored:
        verts[:, 0] = -verts[:, 0]
        tris = tris[:, [0, 2, 1]]
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    mesh.compute_vertex_normals()
    return mesh


def _make_box_wireframe(box_cxyzwhd, color_rgb, radius=0.018, expand=0.0):
    """Build crisp 3D cylinder + corner sphere wireframe for an AABB box."""
    cx, cy, cz, l, w, h = [float(x) for x in box_cxyzwhd]
    hx, hy, hz = 0.5 * l + expand, 0.5 * w + expand, 0.5 * h
    corners = np.array([
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz + expand],
        [cx + hx, cy - hy, cz + hz + expand],
        [cx + hx, cy + hy, cz + hz + expand],
        [cx - hx, cy + hy, cz + hz + expand],
    ], dtype=np.float64)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    wire = o3d.geometry.TriangleMesh()
    z_axis = np.array([0.0, 0.0, 1.0])

    for i, j in edges:
        p0, p1 = corners[i], corners[j]
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            continue
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length, resolution=12)
        d = vec / length
        axis = np.cross(z_axis, d)
        axis_norm = np.linalg.norm(axis)
        if axis_norm < 1e-6:
            if d[2] < 0:
                R = np.diag([1.0, -1.0, -1.0])
            else:
                R = np.eye(3)
        else:
            axis /= axis_norm
            angle = np.arccos(np.clip(np.dot(z_axis, d), -1.0, 1.0))
            R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)
        cyl.rotate(R, center=(0, 0, 0))
        cyl.translate(0.5 * (p0 + p1))
        wire += cyl

    for c in corners:
        sph = o3d.geometry.TriangleMesh.create_sphere(radius=radius * 1.12, resolution=10)
        sph.translate(c)
        wire += sph

    wire.compute_vertex_normals()
    wire.paint_uniform_color(color_rgb)
    return wire


def _box_sample_pts(box):
    cx, cy, cz, l, w, h = [float(x) for x in box]
    pts = [[cx, cy, cz]]
    for sx in (-0.32, 0.32):
        for sy in (-0.32, 0.32):
            for sz in (-0.28, 0.32):
                pts.append([cx + sx * l, cy + sy * w, cz + sz * h])
    return np.asarray(pts, dtype=np.float32)


def _select_best_camera(mesh, gt_box, dist_box, width=1200, height=760, fov_deg=52.0):
    """Pick camera (eye, center) minimizing occlusion & maximizing horizontal separation."""
    gt_c = np.asarray(gt_box[:3], dtype=np.float64)
    if dist_box is None:
        dist_box = gt_box
    dt_c = np.asarray(dist_box[:3], dtype=np.float64)

    look_at = 0.52 * gt_c + 0.48 * dt_c
    look_at[2] += 0.08
    d_pair = float(np.linalg.norm(gt_c - dt_c))

    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    rscene = o3d.t.geometry.RaycastingScene()
    rscene.add_triangles(tmesh)

    gt_pts = _box_sample_pts(gt_box)
    dt_pts = _box_sample_pts(dist_box)
    all_pts = np.vstack([gt_pts, dt_pts])

    base_angle = float(np.arctan2(dt_c[1] - gt_c[1], dt_c[0] - gt_c[0])) + np.pi * 0.5
    az_offsets = np.linspace(-np.pi, np.pi, 24, endpoint=False)
    elevs_deg = [30.0, 38.0, 46.0, 52.0]
    radii = [
        float(np.clip(max(1.75 * d_pair, 2.35), 2.35, 4.3)),
        float(np.clip(max(2.15 * d_pair, 2.90), 2.90, 5.1)),
    ]

    verts_np = np.asarray(mesh.vertices)
    z_ceil = float(np.percentile(verts_np[:, 2], 98.5))
    is_low_wall = z_ceil < 1.80
    z_limit = max(z_ceil + 1.2, look_at[2] + 2.4) if is_low_wall else (z_ceil - 0.08)
    if is_low_wall:
        look_at[2] -= 0.10
    best_score = -1e9
    best_cam = None

    tan_half_y = np.tan(np.deg2rad(fov_deg * 0.5))
    aspect = float(width) / float(height)
    tan_half_x = tan_half_y * aspect
    up = np.array([0.0, 0.0, 1.0])

    for r in radii:
        for el_deg in elevs_deg:
            el = np.deg2rad(el_deg)
            for off in az_offsets:
                az = base_angle + off
                dir_vec = np.array([
                    np.cos(el) * np.cos(az),
                    np.cos(el) * np.sin(az),
                    np.sin(el),
                ])
                eye = look_at + r * dir_vec
                if eye[2] > z_limit:
                    eye[2] = z_limit

                fwd = look_at - eye
                fwd_norm = np.linalg.norm(fwd)
                if fwd_norm < 1e-3:
                    continue
                fwd /= fwd_norm
                right = np.cross(fwd, up)
                if np.linalg.norm(right) < 1e-4:
                    continue
                right /= np.linalg.norm(right)
                cam_up = np.cross(right, fwd)

                # Project GT center & Distractor center into NDC
                def _proj(p):
                    v = p - eye
                    z = float(np.dot(v, fwd))
                    if z <= 0.35:
                        return None
                    x = float(np.dot(v, right)) / (z * tan_half_x)
                    y = float(np.dot(v, cam_up)) / (z * tan_half_y)
                    return x, y, z

                p_gt = _proj(gt_c)
                p_dt = _proj(dt_c)
                if p_gt is None or p_dt is None:
                    continue
                if max(abs(p_gt[0]), abs(p_dt[0])) > 0.78 or max(abs(p_gt[1]), abs(p_dt[1])) > 0.76:
                    continue

                # Cast rays from eye to box points to detect wall / furniture occlusion
                dirs = all_pts - eye.astype(np.float32)[None, :]
                dists = np.linalg.norm(dirs, axis=1)
                dirs_u = dirs / np.maximum(dists[:, None], 1e-6)
                rays = np.hstack([
                    np.broadcast_to(eye.astype(np.float32), dirs_u.shape),
                    dirs_u.astype(np.float32),
                ])
                ans = rscene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
                t_hit = ans['t_hit'].numpy()
                # Clear if ray hits near target (>= 80% of distance to interior point)
                visible = (t_hit >= dists * 0.78) | np.isinf(t_hit)
                vis_ratio = float(visible.mean())
                center_vis = float(visible[0] and visible[len(gt_pts)])

                # Penalize near-camera wall clipping directly in front of camera
                min_hit = float(np.min(t_hit[np.isfinite(t_hit)])) if np.any(np.isfinite(t_hit)) else r
                wall_ok = 1.0 if min_hit > 0.40 * r else -2.0

                horiz_sep = abs(p_gt[0] - p_dt[0])
                target_el = 48.0 if is_low_wall else (40.0 if d_pair > 2.2 else 35.0)
                el_pref = -0.18 * abs(el_deg - target_el) / 10.0
                score = (
                    4.0 * vis_ratio
                    + 1.5 * center_vis
                    + 1.2 * min(horiz_sep, 0.9)
                    + wall_ok
                    + el_pref
                )
                if score > best_score:
                    best_score = score
                    best_cam = (eye.copy(), look_at.copy())

    if best_cam is None:
        eye = look_at + np.array([2.4, 2.4, 2.1])
        best_cam = (eye, look_at)
    return best_cam[0], best_cam[1]


def _render_scene_view(mesh, boxes_and_colors, eye, look_at, width=1200, height=760, fov_deg=52.0):
    """Render ScanNet textured mesh + crisp cylinder wireframe boxes via Open3D Filament."""
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1.0, 1.0, 1.0, 1.0])

    # Crisp smooth lighting: strong even diffuse lighting without harsh dark shadows
    scene.scene.set_sun_light([0.35, 0.45, -0.82], [1.0, 1.0, 0.98], 75000.0)
    scene.scene.enable_sun_light(True)
    scene.scene.enable_indirect_light(True)
    scene.scene.set_indirect_light_intensity(28000.0)
    try:
        scene.set_lighting(
            o3d.visualization.rendering.Open3DScene.LightingProfile.NO_SHADOWS,
            np.array([0.2, 0.3, -0.9]),
        )
    except Exception:
        pass

    mesh_mat = o3d.visualization.rendering.MaterialRecord()
    mesh_mat.shader = 'defaultLit'
    mesh_mat.base_roughness = 0.92
    mesh_mat.base_metallic = 0.0
    mesh_mat.base_reflectance = 0.15
    scene.add_geometry('room_mesh', mesh, mesh_mat)

    wire_mat = o3d.visualization.rendering.MaterialRecord()
    wire_mat.shader = 'defaultUnlit'

    for bi, (box, rgb, radius, expand) in enumerate(boxes_and_colors):
        wire = _make_box_wireframe(box, rgb, radius=radius, expand=expand)
        scene.add_geometry(f'box_{bi}', wire, wire_mat)

    renderer.setup_camera(
        fov_deg,
        look_at.astype(np.float64),
        eye.astype(np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    img = renderer.render_to_image()
    arr = np.asarray(img).copy()
    try:
        depth = np.asarray(renderer.render_to_depth_image(z_in_view_space=False))
        bg_mask = depth >= 0.99999
        arr[bg_mask] = 255
    except Exception:
        pass
    del renderer
    return arr


def _trim_white_margin(img, pad=6):
    """Gently trim outer pure-white margins only if huge empty border surrounds room."""
    gray = img.mean(axis=2)
    mask = gray < 252
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    h, w = img.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    # Only crop if it still preserves >=70% aspect cleanly; better keep exact projected framing
    return img


def _render_case_quad(case, align_mats, mesh_dir, width=1200, height=760):
    """Render (Orig PV, Orig Ours, Mirr PV, Mirr Ours) with symmetric cameras."""
    sid = case['scan_id']
    mesh_path = os.path.join(mesh_dir, f'{sid}_vh_clean_2.ply')
    mat = np.array(align_mats[sid], dtype=np.float64).reshape(4, 4)

    mesh_orig = _load_aligned_mesh(mesh_path, mat, mirrored=False)
    mesh_mirr = _load_aligned_mesh(mesh_path, mat, mirrored=True)

    # Pick optimal camera on Original Scene using Original GT and Original Best Distractor
    orig_dist_box = None
    if case['pv_mirr_dist_box'] is not None:
        orig_dist_box = case['pv_mirr_dist_box'].copy()
        orig_dist_box[0] = -orig_dist_box[0]

    eye_orig, look_orig = _select_best_camera(
        mesh_orig, case['orig_gt_box'], orig_dist_box, width=width, height=height
    )
    eye_mirr = eye_orig.copy()
    eye_mirr[0] = -eye_mirr[0]
    look_mirr = look_orig.copy()
    look_mirr[0] = -look_mirr[0]

    BLUE = [0.10, 0.40, 0.94]
    GREEN = [0.08, 0.76, 0.18]
    RED = [0.91, 0.09, 0.09]

    def _pred_color(iou):
        return GREEN if iou >= 0.50 else RED

    img_orig_pv = _render_scene_view(
        mesh_orig,
        [
            (case['orig_gt_box'], BLUE, 0.017, 0.0),
            (case['pv_clean_box'], _pred_color(case['pv_clean_iou']), 0.017, 0.011),
        ],
        eye_orig, look_orig, width=width, height=height,
    )
    img_orig_ours = _render_scene_view(
        mesh_orig,
        [
            (case['orig_gt_box'], BLUE, 0.017, 0.0),
            (case['ours_clean_box'], _pred_color(case['ours_clean_iou']), 0.017, 0.011),
        ],
        eye_orig, look_orig, width=width, height=height,
    )
    img_mirr_pv = _render_scene_view(
        mesh_mirr,
        [
            (case['mirr_gt_box'], BLUE, 0.018, 0.0),
            (case['pv_mirr_box'], _pred_color(case['pv_mirr_iou']), 0.018, 0.008),
        ],
        eye_mirr, look_mirr, width=width, height=height,
    )
    img_mirr_ours = _render_scene_view(
        mesh_mirr,
        [
            (case['mirr_gt_box'], BLUE, 0.017, 0.0),
            (case['ours_mirr_box'], _pred_color(case['ours_mirr_iou']), 0.017, 0.011),
        ],
        eye_mirr, look_mirr, width=width, height=height,
    )
    return img_orig_pv, img_mirr_pv, img_orig_ours, img_mirr_ours


# ---------------------------------------------------------------------------
# Rich Serif Typography & Wireframe Legend Helpers
# ---------------------------------------------------------------------------

def _draw_wireframe_cube_icon(ax, cx, cy, size, color, lw=2.4):
    """Draw a clean 9-edge exterior 3D isometric cube icon in equal-aspect coords."""
    s = size
    dx, dy = s * 0.34, s * 0.28
    x0, x1 = cx - s * 0.45, cx + s * 0.35
    y0, y1 = cy - s * 0.44, cy + s * 0.36
    kw = dict(color=color, lw=lw, solid_joinstyle='round', solid_capstyle='round', clip_on=False)
    # Front square (4 edges)
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], **kw)
    # Top face exterior (3 edges)
    ax.plot([x0, x0 + dx, x1 + dx, x1], [y1, y1 + dy, y1 + dy, y1], **kw)
    # Right face exterior (2 edges)
    ax.plot([x1, x1 + dx, x1 + dx], [y0, y0 + dy, y1 + dy], **kw)


def _tokenize_with_roles(utterance, target_cat):
    """Return list of (word, role) where role in {'normal', 'target', 'chirality'}."""
    clean = re.sub(r'\s+([,.;!?])', r'\1', utterance).strip()
    target_words = set(re.findall(r'[a-z]+', str(target_cat).lower()))
    tokens = clean.split(' ')
    tagged = []
    for tok in tokens:
        bare = re.sub(r'^[^a-zA-Z]+|[^a-zA-Z]+$', '', tok).lower()
        if bare in {'left', 'right', 'leftmost', 'rightmost'}:
            tagged.append((tok, 'chirality'))
        elif bare and (bare in target_words or (bare.endswith('s') and bare[:-1] in target_words)):
            tagged.append((tok, 'target'))
        else:
            tagged.append((tok, 'normal'))
    return tagged


def _draw_highlighted_sentence(
    ax, x0, y0, max_width_px, prefix, tagged_words,
    fontsize=13.8, line_height=0.118, chirality_color='#155EEF',
    body_x=None, dry_run=False,
):
    """Render word-wrapped rich serif text with vertical alignment between rows."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    space_w = 0.0115 * (fontsize / 13.5)
    bbox_ax = ax.get_window_extent(renderer=renderer)
    ax_w_px = bbox_ax.width
    wrap_x = body_x if body_x is not None else x0

    # Render bold prefix label at x0, then start body cleanly at wrap_x
    if not dry_run and prefix:
        ax.text(
            x0, y0, prefix,
            fontsize=fontsize, fontweight='bold', color='#111111',
            fontfamily='serif', va='top', ha='left', transform=ax.transAxes,
        )

    cur_x = wrap_x
    cur_y = y0
    line_idx = 0

    for tok, role in tagged_words:
        color = '#111111'
        weight = 'normal'
        if role == 'target':
            color = '#E01B1B'
        elif role == 'chirality':
            color = chirality_color

        t = ax.text(
            0, 0, tok,
            fontsize=fontsize, fontweight=weight, fontfamily='serif',
            alpha=0.0, transform=ax.transAxes,
        )
        bb = t.get_window_extent(renderer=renderer)
        w_axes = (bb.width / ax_w_px) if ax_w_px > 0 else 0.06
        t.remove()

        if cur_x > wrap_x + 1e-4 and (cur_x + w_axes) * ax_w_px > max_width_px:
            line_idx += 1
            cur_x = wrap_x
            cur_y = y0 - line_idx * line_height

        if not dry_run:
            ax.text(
                cur_x, cur_y, tok,
                fontsize=fontsize, fontweight=weight, color=color,
                fontfamily='serif', va='top', ha='left', transform=ax.transAxes,
            )
        cur_x += w_axes + space_w

    return cur_y - line_height, line_idx + 1


def _compose_figure(rendered_rows, cases, out_png, out_pdf):
    """Compose crisp CVPR-style 2x4 (or Nx4) + aligned Original/Mirror prompt panel."""
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']

    n_rows = len(cases)
    fig = plt.figure(figsize=(20.8, 3.25 * n_rows + 0.88), dpi=300, facecolor='white')

    # Grid: top header row + n_rows image/text rows
    gs = fig.add_gridspec(
        nrows=n_rows + 1,
        ncols=5,
        height_ratios=[0.24] + [1.0] * n_rows,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 1.48],
        hspace=0.075,
        wspace=0.032,
        left=0.010, right=0.990, top=0.96, bottom=0.025,
    )

    col_titles = [
        'Original Scene — PV-Ground',
        'Mirrored Scene — PV-Ground',
        'Original Scene — Ours',
        'Mirrored Scene — Ours',
    ]
    for ci, title in enumerate(col_titles):
        ax_h = fig.add_subplot(gs[0, ci])
        ax_h.axis('off')
        ax_h.text(
            0.5, 0.25, title,
            ha='center', va='bottom', fontsize=13.5, fontweight='bold',
            fontfamily='serif', color='#111111', transform=ax_h.transAxes,
        )

    # Top-right legend with large, crisp 9-edge 3D wireframe cubes
    ax_leg = fig.add_subplot(gs[0, 4])
    ax_leg.set_aspect('equal')
    ax_leg.set_xlim(0.0, 7.6)
    ax_leg.set_ylim(0.0, 1.15)
    ax_leg.axis('off')
    _draw_wireframe_cube_icon(ax_leg, 0.35, 0.46, 0.60, '#1A66F0', lw=2.3)
    ax_leg.text(0.86, 0.48, ': GT', va='center', ha='left', fontsize=14.0, fontfamily='serif', color='#111111')
    _draw_wireframe_cube_icon(ax_leg, 2.10, 0.46, 0.60, '#14A82E', lw=2.3)
    ax_leg.text(2.61, 0.48, ': Correct', va='center', ha='left', fontsize=14.0, fontfamily='serif', color='#111111')
    _draw_wireframe_cube_icon(ax_leg, 4.75, 0.46, 0.60, '#E01B1B', lw=2.3)
    ax_leg.text(5.26, 0.48, ': Wrong', va='center', ha='left', fontsize=14.0, fontfamily='serif', color='#111111')

    text_axes = []
    for ri, (imgs, case) in enumerate(zip(rendered_rows, cases)):
        for ci, img in enumerate(imgs):
            ax = fig.add_subplot(gs[ri + 1, ci])
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor('#1A1A1A')
                spine.set_linewidth(1.0)
            ax.set_aspect('auto')

        ax_txt = fig.add_subplot(gs[ri + 1, 4])
        ax_txt.set_xlim(0, 1)
        ax_txt.set_ylim(0, 1)
        ax_txt.axis('off')
        text_axes.append((ax_txt, case))

    fig.canvas.draw()
    for ax_txt, case in text_axes:
        renderer = fig.canvas.get_renderer()
        ax_w_px = ax_txt.get_window_extent(renderer=renderer).width

        orig_tags = _tokenize_with_roles(case['orig_utterance'], case['target_cat'])
        mirr_tags = _tokenize_with_roles(case['mirr_utterance'], case['target_cat'])
        n_words = len(orig_tags)
        fsize = 13.8 if n_words > 20 else 15.0
        lh = 0.118 if n_words > 20 else 0.135
        para_gap = 0.068

        # Measure width of "Original:" label so both Original and Mirror bodies share exact body_x
        t_lbl = ax_txt.text(
            0, 0, 'Original:', fontsize=fsize, fontweight='bold',
            fontfamily='serif', alpha=0.0, transform=ax_txt.transAxes,
        )
        w_lbl = (t_lbl.get_window_extent(renderer=renderer).width / ax_w_px) if ax_w_px > 0 else 0.19
        t_lbl.remove()
        x_label = 0.01
        body_x = x_label + w_lbl + 0.024

        _, n_orig_lines = _draw_highlighted_sentence(
            ax_txt, x_label, 0.90, ax_w_px * 0.985,
            'Original:', orig_tags,
            fontsize=fsize, line_height=lh, chirality_color='#155EEF',
            body_x=body_x, dry_run=True,
        )
        _, n_mirr_lines = _draw_highlighted_sentence(
            ax_txt, x_label, 0.50, ax_w_px * 0.985,
            'Mirror:', mirr_tags,
            fontsize=fsize, line_height=lh, chirality_color='#9333EA',
            body_x=body_x, dry_run=True,
        )
        total_h = (n_orig_lines + n_mirr_lines) * lh + para_gap
        y_start = min(max(0.50 + 0.50 * total_h, 0.72), 0.95)

        y_next, _ = _draw_highlighted_sentence(
            ax_txt, x_label, y_start, ax_w_px * 0.985,
            'Original:', orig_tags,
            fontsize=fsize, line_height=lh, chirality_color='#155EEF',
            body_x=body_x, dry_run=False,
        )
        _draw_highlighted_sentence(
            ax_txt, x_label, y_next - para_gap, ax_w_px * 0.985,
            'Mirror:', mirr_tags,
            fontsize=fsize, line_height=lh, chirality_color='#9333EA',
            body_x=body_x, dry_run=False,
        )

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300, facecolor='white')
    fig.savefig(out_pdf, facecolor='white')
    plt.close(fig)
    print(f'[Compose] Saved {out_png} and {out_pdf}')


def cmd_render(args):
    """Render candidate contact sheets or final publication comparison figure."""
    if not os.path.exists(args.cache):
        raise FileNotFoundError(f'Missing cache {args.cache}; run `mine` first.')
    with open(args.cache, 'rb') as f:
        payload = pickle.load(f)
    pool = payload['gold_cases'] if len(payload['gold_cases']) >= 3 else payload['all_cases']

    with open(args.align_json, 'r') as f:
        align_mats = json.load(f)

    if args.mode == 'preview':
        # Select diverse scan_ids among top candidates so preview shows variety
        selected = []
        seen_scans = set()
        for c in pool:
            if c['scan_id'] in seen_scans:
                continue
            selected.append(c)
            seen_scans.add(c['scan_id'])
            if len(selected) >= args.num_preview:
                break
        if len(selected) < args.num_preview:
            for c in pool:
                if c not in selected:
                    selected.append(c)
                if len(selected) >= args.num_preview:
                    break

        os.makedirs(args.preview_dir, exist_ok=True)
        for rank, c in enumerate(selected):
            img_op, img_mp, img_oo, img_mo = _render_case_quad(
                c, align_mats, args.mesh_dir, width=1000, height=640
            )
            fig, axes = plt.subplots(1, 4, figsize=(19, 3.4), dpi=160, facecolor='white')
            for ax, im, t in zip(
                axes, [img_op, img_mp, img_oo, img_mo],
                [
                    f'[{rank}] Orig PV (IoU={c["pv_clean_iou"]:.2f})',
                    f'Mirr PV (IoU={c["pv_mirr_iou"]:.2f}, dist={c["pv_mirr_dist_iou"]:.2f})',
                    f'Orig Ours (IoU={c["ours_clean_iou"]:.2f})',
                    f'Mirr Ours (IoU={c["ours_mirr_iou"]:.2f})',
                ],
            ):
                ax.imshow(im)
                ax.set_title(t, fontsize=9.0)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(
                f"{c['scan_id']} ({c['target_cat']}) | Orig: {c['orig_utterance']}\nMirr: {c['mirr_utterance']}",
                fontsize=8.8, y=0.99,
            )
            fig.tight_layout()
            out_p = os.path.join(args.preview_dir, f'preview_{rank:02d}_{c["scan_id"]}.png')
            fig.savefig(out_p, dpi=160, facecolor='white')
            plt.close(fig)
            print(f'[Preview] [{rank}] idx={c["idx"]} {c["scan_id"]} cls={c["target_cat"]} -> {out_p}')
    else:
        idxs = [int(x) for x in args.indices.split(',') if x.strip()]
        # If --by_scan_unique, pick by rank in unique-scan list; else direct pool index
        if args.by_scan_unique:
            unique_pool = []
            seen = set()
            for c in pool:
                if c['scan_id'] not in seen:
                    unique_pool.append(c)
                    seen.add(c['scan_id'])
            chosen = [unique_pool[i] for i in idxs]
        else:
            chosen = [pool[i] for i in idxs]

        rendered_rows = [
            _render_case_quad(c, align_mats, args.mesh_dir, width=1200, height=760)
            for c in chosen
        ]
        out_png = os.path.join(args.out_dir, 'chirality_comparison.png')
        out_pdf = os.path.join(args.out_dir, 'chirality_comparison.pdf')
        _compose_figure(rendered_rows, chosen, out_png, out_pdf)


def main():
    parser = argparse.ArgumentParser(description='Mine and render NR3D chirality comparisons.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_mine = sub.add_parser('mine')
    p_mine.add_argument('--cache', default=DEFAULT_CACHE)
    p_mine.add_argument('--baseline_ckpt', default=DEFAULT_BASELINE_CKPT)
    p_mine.add_argument('--ours_ckpt', default=DEFAULT_OURS_CKPT)
    p_mine.add_argument('--mesh_dir', default=DEFAULT_MESH_DIR)
    p_mine.add_argument('--max_scan', type=int, default=800)
    p_mine.add_argument('--offset', type=int, default=0)
    p_mine.add_argument('--merge', action='store_true')

    p_ren = sub.add_parser('render')
    p_ren.add_argument('--mode', choices=['preview', 'final'], default='preview')
    p_ren.add_argument('--cache', default=DEFAULT_CACHE)
    p_ren.add_argument('--mesh_dir', default=DEFAULT_MESH_DIR)
    p_ren.add_argument('--align_json', default=DEFAULT_ALIGN_JSON)
    p_ren.add_argument('--preview_dir', default=DEFAULT_PREVIEW_DIR)
    p_ren.add_argument('--out_dir', default=DEFAULT_OUT_DIR)
    p_ren.add_argument('--num_preview', type=int, default=8)
    p_ren.add_argument('--indices', default='0,1,2')
    p_ren.add_argument('--by_scan_unique', action='store_true')

    args = parser.parse_args()
    if args.cmd == 'mine':
        cmd_mine(args)
    else:
        cmd_render(args)


if __name__ == '__main__':
    main()
