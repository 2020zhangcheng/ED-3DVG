#!/usr/bin/env python3
"""Verify deterministic PVGround inference and measure ScanRefer Top-1 flip rate
under 3-bucket symmetry augmentation (Buckets A/B/C matching posttrain_pvground.sh).

Usage:
    CUDA_VISIBLE_DEVICES=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python tools/eval_scanrefer_flip_rate.py --batch_size 4
"""

import argparse
import copy
import json
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from datasets.joint_det_dataset import (
    _NR3D_VIEW_SYN_RE,
    _NR3D_VIEW_SYNONYMS,
    MAX_NUM_OBJ,
    Joint3DDataset,
    _has_chirality_word,
    _swap_chirality_words,
    _swap_view_synonyms,
)
from main_utils import _align_state_dict_prefix, parse_option
from models import PVGround
from models.losses.set_criterion import _iou3d_par, box_cxcyczwhd_to_xyzxyz
from pcdet.config import cfg as model_cfg
from pcdet.config import cfg_from_yaml_file
from train_dist_mod import voxel_collate


def _norm_caption(text):
    return ' '.join(text.replace(',', ' ,').split())


def _classify_bucket(dataset, utterance):
    """Classify sample into Bucket A (chirality), B (other view-dep), or C (view-indep)."""
    if dataset._augment_nr3d(utterance):
        return 'C'
    if _has_chirality_word(_norm_caption(utterance)):
        return 'A'
    return 'B'


class CleanOrThreeBucketDataset(Dataset):
    """Wrap Joint3DDataset to serve either clean or pure 3-bucket symmetry samples."""

    def __init__(self, base_dataset, mode='clean', seed_base=20260000):
        assert mode in ('clean', 'three_bucket')
        self.base = base_dataset
        self.mode = mode
        self.seed_base = int(seed_base)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        orig_anno = self.base.annos[index]
        bucket = _classify_bucket(self.base, orig_anno['utterance'])

        if self.mode == 'clean':
            sample = self.base._build_sample(index)
            sample['meta_bucket'] = bucket
            sample['meta_rewritten'] = False
            sample['meta_idx'] = index
            return sample

        # Deterministic pure 3-bucket symmetry transform (no small random jitter)
        np_state = np.random.get_state()
        py_state = random.getstate()
        np.random.seed(self.seed_base + index)
        random.seed(self.seed_base + index)

        anno = dict(orig_anno)
        scan = self.base.scans[anno['scan_id']]
        scan.pc = np.copy(scan.orig_pc)
        superpoint = self.base.superpoints[anno['scan_id']]
        rewritten = False

        try:
            cap = _norm_caption(anno['utterance'])
            rotate = (bucket == 'C')
            mirror = (bucket == 'A')
            mirror_x = (bucket == 'B')

            if mirror:
                new_cap, shifts = _swap_chirality_words(cap)
                if shifts:
                    anno['utterance'] = new_cap
                    anno = self.base._move_anno_spans(anno, shifts)
                    rewritten = True
                else:
                    mirror = False
            elif mirror_x:
                if anno.get('dataset') == 'nr3d':
                    new_cap, shifts = _swap_view_synonyms(
                        cap, 1.0, table=_NR3D_VIEW_SYNONYMS, pattern=_NR3D_VIEW_SYN_RE,
                    )
                else:
                    new_cap, shifts = _swap_view_synonyms(cap, 1.0)
                if shifts:
                    anno['utterance'] = new_cap
                    anno = self.base._move_anno_spans(anno, shifts)
                    rewritten = True

            color = scan.color - self.base.mean_rgb if self.base.use_color else None
            pc, augmentations = self.base._augment_dual(
                scan.pc, rotate=rotate, mirror=mirror, mirror_x=mirror_x
            )
            scan.pc = pc
            point_cloud = scan.pc
            if color is not None:
                point_cloud = np.concatenate((point_cloud, color), 1)

            gt_bboxes, box_label_mask, point_instance_label, gt_masks = \
                self.base._get_target_boxes(anno, scan)
            class_ids, all_bboxes, all_bbox_label_mask = self.base._get_scene_objects(scan)
            auxi_box = self.base._get_auxi_boxes(
                anno, class_ids, all_bboxes, all_bbox_label_mask, gt_bboxes
            )
            tokens_positive, positive_map, modify_positive_map, pron_positive_map, \
                other_entity_map, auxi_entity_positive_map, rel_positive_map = \
                self.base._get_token_positive_map_by_parse(anno, auxi_box)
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
                'language_dataset': self.base.test_dataset,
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
                'is_view_dep': self.base._is_view_dep(anno['utterance']),
                'is_hard': len(anno['distractor_ids']) > 1,
                'is_unique': len(anno['distractor_ids']) == 0,
                'dual_sym_op': np.array([
                    int(bool(augmentations.get('yz_flip', False)) ^ bool(augmentations.get('chirality_flip', False))),
                    int(bool(augmentations.get('xz_flip', False))),
                    int(round(float(augmentations.get('theta_z', 0.0)) / 90.0)) % 4,
                ], dtype=np.int64),
                'superpoint': torch.from_numpy(superpoint),
                'meta_bucket': bucket,
                'meta_rewritten': rewritten,
                'meta_idx': index,
            }
            if self.base.voxelize:
                ret_dict['voxel_data'] = self.base._voxelize(ret_dict['point_clouds'])
            return ret_dict
        finally:
            scan.pc = np.copy(scan.orig_pc)
            np.random.set_state(np_state)
            random.setstate(py_state)


def _collate_with_meta(batch):
    buckets = [s.pop('meta_bucket') for s in batch]
    rewritten = [s.pop('meta_rewritten') for s in batch]
    idxs = [s.pop('meta_idx') for s in batch]
    out = voxel_collate(batch)
    out['meta_bucket'] = buckets
    out['meta_rewritten'] = rewritten
    out['meta_idx'] = idxs
    return out


def _get_inputs(batch_data, device):
    for k, v in batch_data.items():
        if isinstance(v, torch.Tensor):
            batch_data[k] = v.to(device, non_blocking=True)
    voxel_batch = {
        key: batch_data[key]
        for key in ('voxels', 'points', 'voxel_coords', 'voxel_num_points')
    }
    voxel_batch['batch_size'] = batch_data['batch_size']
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


def _eval_batch_pos_top1(end_points, batch):
    """Return per-sample Top-1 query index, box, score vector, and IoU with GT."""
    positive_map = batch['positive_map'].clone()
    positive_map[positive_map > 0] = 1
    pmap_all = positive_map[:, :1]
    pmap_modi_all = batch['modify_positive_map'][:, :1]
    pmap_pron_all = batch['pron_positive_map'][:, :1]
    pmap_other_all = batch['other_entity_map'][:, :1]
    pmap_rel_all = batch['rel_positive_map'][:, :1]

    sem_scores = end_points['last_sem_cls_scores'].softmax(-1)
    if sem_scores.shape[-1] != pmap_all.shape[-1]:
        pad = torch.zeros(
            sem_scores.shape[0], sem_scores.shape[1], pmap_all.shape[-1],
            device=sem_scores.device, dtype=sem_scores.dtype,
        )
        pad[:, :, :sem_scores.shape[-1]] = sem_scores
        sem_scores = pad

    pred_bbox = torch.cat([end_points['last_center'], end_points['last_pred_size']], dim=-1)
    gt_bbox = torch.cat([batch['center_label'][:, 0:1, :3], batch['size_gts'][:, 0:1, :]], dim=-1)

    top1_ious = []
    top1_boxes = []
    top1_scores = []
    top1_idxs = []
    bsz = len(pmap_all)
    for bid in range(bsz):
        s_b = sem_scores[bid].unsqueeze(0)
        scores = (
            (s_b * pmap_all[bid].unsqueeze(1)).sum(-1)
            + (s_b * pmap_modi_all[bid].unsqueeze(1)).sum(-1)
            + (s_b * pmap_pron_all[bid].unsqueeze(1)).sum(-1)
            + (s_b * pmap_rel_all[bid].unsqueeze(1)).sum(-1)
            - (s_b * pmap_other_all[bid].unsqueeze(1)).sum(-1)
        )  # (1, 256)
        top1_idx = int(scores[0].argmax().item())
        pbox = pred_bbox[bid, top1_idx:top1_idx + 1]
        ious, _ = _iou3d_par(
            box_cxcyczwhd_to_xyzxyz(gt_bbox[bid]),
            box_cxcyczwhd_to_xyzxyz(pbox),
        )
        top1_ious.append(float(ious[0, 0].item()))
        top1_boxes.append(pbox[0].detach().cpu().numpy())
        top1_scores.append(scores[0].detach().cpu().numpy())
        top1_idxs.append(top1_idx)
    return top1_idxs, top1_boxes, top1_scores, top1_ious


def _build_model_and_dataset(ckpt_path, device, dataset_name='scanrefer'):
    data_dir = os.path.join(ROOT_DIR, 'data') + '/'
    old_argv = sys.argv
    sys.argv = [
        old_argv[0],
        '--model', 'PVGround',
        '--dataset', dataset_name,
        '--test_dataset', dataset_name,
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
    val_dataset = Joint3DDataset(
        dataset_dict={dataset_name: 1, 'scannet': 10},
        test_dataset=dataset_name,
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
    state = ckpt.get('model', ckpt.get('state_dict', ckpt))
    state = _align_state_dict_prefix(model, state)
    info = model.load_state_dict(state, strict=False)
    print(f'[Load] {os.path.basename(ckpt_path)} -> missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}')
    model.to(device)
    model.eval()
    return model, val_dataset


@torch.no_grad()
def _verify_determinism(model, clean_ds, device, batch_size=2, n_samples=16):
    subset = torch.utils.data.Subset(clean_ds, list(range(n_samples)))
    loader = DataLoader(
        subset, batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=_collate_with_meta,
    )
    run_outputs = []
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(2):
        idxs_all, boxes_all, scores_all = [], [], []
        for batch in loader:
            inputs = _get_inputs(batch, device)
            end_points = model(inputs)
            q_idxs, boxes, scores, _ = _eval_batch_pos_top1(end_points, batch)
            idxs_all.extend(q_idxs)
            boxes_all.extend(boxes)
            scores_all.extend(scores)
        run_outputs.append((idxs_all, np.stack(boxes_all), np.stack(scores_all)))

    (i1, b1, s1), (i2, b2, s2) = run_outputs
    max_box_diff = float(np.max(np.abs(b1 - b2)))
    max_score_diff = float(np.max(np.abs(s1 - s2)))
    q_mismatches = sum(a != b for a, b in zip(i1, i2))
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(
        f'[Determinism Check] n={n_samples} bsz={batch_size} | '
        f'query_mismatches={q_mismatches}/{n_samples} | '
        f'max_box_diff={max_box_diff:.2e} | max_score_diff={max_score_diff:.2e} | '
        f'peak_VRAM={peak_gb:.2f} GiB'
    )
    assert q_mismatches == 0, f'Determinism failed: {q_mismatches} query mismatches'
    assert max_box_diff < 1e-4, f'Determinism failed: max_box_diff={max_box_diff}'
    assert max_score_diff < 1e-4, f'Determinism failed: max_score_diff={max_score_diff}'


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _make_worker_init_fn(base_seed):
    def _worker_init(worker_id):
        s = base_seed + worker_id
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
    return _worker_init


@torch.no_grad()
def _run_pass(model, ds, device, batch_size, num_workers, desc, base_seed=111, total_len=None):
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=_collate_with_meta,
        worker_init_fn=_make_worker_init_fn(base_seed),
        pin_memory=True,
    )
    n_run = len(ds)
    n_tot = int(total_len) if total_len is not None else n_run
    ious = np.zeros(n_tot, dtype=np.float32)
    buckets = [''] * n_tot
    rewritten = np.zeros(n_tot, dtype=bool)
    is_unique = np.zeros(n_tot, dtype=bool)
    is_hard = np.zeros(n_tot, dtype=bool)
    is_view_dep = np.zeros(n_tot, dtype=bool)
    utts = [''] * n_tot
    seen_mask = np.zeros(n_tot, dtype=bool)

    t0 = time.time()
    for step, batch in enumerate(loader):
        m_idxs = batch['meta_idx']
        m_bkts = batch['meta_bucket']
        m_rew = batch['meta_rewritten']
        m_utts = batch['utterances']
        u_flags = batch['is_unique'].cpu().numpy().astype(bool)
        h_flags = batch['is_hard'].cpu().numpy().astype(bool)
        v_flags = batch['is_view_dep'].cpu().numpy().astype(bool)

        inputs = _get_inputs(batch, device)
        end_points = model(inputs)
        _, _, _, b_ious = _eval_batch_pos_top1(end_points, batch)

        for k, idx in enumerate(m_idxs):
            ious[idx] = b_ious[k]
            buckets[idx] = m_bkts[k]
            rewritten[idx] = bool(m_rew[k])
            is_unique[idx] = bool(u_flags[k])
            is_hard[idx] = bool(h_flags[k])
            is_view_dep[idx] = bool(v_flags[k])
            u = str(m_utts[k])
            if u.endswith(' . not mentioned'):
                u = u[:-len(' . not mentioned')]
            utts[idx] = u
            seen_mask[idx] = True

        if (step + 1) % 300 == 0 or (step + 1) == len(loader):
            done = min((step + 1) * batch_size, n_run)
            el = time.time() - t0
            print(
                f'  [{desc}] {done}/{n_run} ({el:.1f}s) | '
                f'running Pos@0.25={100.0 * (ious[seen_mask] > 0.25).mean():.2f}%',
                flush=True,
            )

    return {
        'ious': ious,
        'buckets': np.array(buckets),
        'rewritten': rewritten,
        'is_unique': is_unique,
        'is_hard': is_hard,
        'is_view_dep': is_view_dep,
        'utterances': utts,
    }


def _summarize(name, mask, c_ious, a_ious):
    cnt = int(mask.sum())
    if cnt == 0:
        return {'count': 0}
    c25 = c_ious[mask] > 0.25
    a25 = a_ious[mask] > 0.25
    c50 = c_ious[mask] > 0.50
    a50 = a_ious[mask] > 0.50

    n_c25 = int(c25.sum())
    n_a25 = int(a25.sum())
    n_flip25 = int((c25 & ~a25).sum())
    n_rev25 = int((~c25 & a25).sum())

    n_c50 = int(c50.sum())
    n_a50 = int(a50.sum())
    n_flip50 = int((c50 & ~a50).sum())
    n_rev50 = int((~c50 & a50).sum())

    flip_rate25 = (100.0 * n_flip25 / n_c25) if n_c25 > 0 else 0.0
    flip_rate50 = (100.0 * n_flip50 / n_c50) if n_c50 > 0 else 0.0
    overall_drop25 = 100.0 * n_flip25 / cnt

    return {
        'name': name,
        'count': cnt,
        'clean_acc25': 100.0 * n_c25 / cnt,
        'aug_acc25': 100.0 * n_a25 / cnt,
        'n_clean_correct25': n_c25,
        'n_aug_correct25': n_a25,
        'n_flip_correct_to_wrong_25': n_flip25,
        'n_flip_wrong_to_correct_25': n_rev25,
        'flip_rate_25_pct': flip_rate25,
        'all_sample_flip_25_pct': overall_drop25,
        'clean_acc50': 100.0 * n_c50 / cnt,
        'aug_acc50': 100.0 * n_a50 / cnt,
        'n_clean_correct50': n_c50,
        'n_flip_correct_to_wrong_50': n_flip50,
        'n_flip_wrong_to_correct_50': n_rev50,
        'flip_rate_50_pct': flip_rate50,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='scanrefer', choices=['scanrefer', 'nr3d'])
    parser.add_argument('--ckpt', default=None)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=111)
    parser.add_argument('--out_json', default=None)
    parser.add_argument('--only_clean_correct_for_aug', action='store_true')
    parser.add_argument('--save_samples_json', default=None)
    args = parser.parse_args()

    if args.ckpt is None:
        fname = 'PV-Ground_NR3D_single.pth' if args.dataset == 'nr3d' else 'PV-Ground_ScanRefer_single.pth'
        args.ckpt = os.path.join(ROOT_DIR, 'data', fname)
    if args.out_json is None:
        args.out_json = os.path.join(ROOT_DIR, f'reports/{args.dataset}_flip_rate_pvground.json')

    _seed_all(args.seed)
    print(f'[Seed] Fixed random/numpy/torch/cudnn deterministic seed={args.seed} (dataset={args.dataset})')

    device = torch.device('cuda:0')
    model, val_dataset = _build_model_and_dataset(args.ckpt, device, args.dataset)
    clean_ds = CleanOrThreeBucketDataset(val_dataset, mode='clean')
    aug_ds = CleanOrThreeBucketDataset(val_dataset, mode='three_bucket')

    _verify_determinism(model, clean_ds, device, batch_size=args.batch_size, n_samples=16)

    clean_res = _run_pass(model, clean_ds, device, args.batch_size, args.num_workers, 'Clean', base_seed=args.seed)
    if args.only_clean_correct_for_aug:
        cc_idxs = np.where(clean_res['ious'] > 0.25)[0].tolist()
        print(f'[Subset] Running 3-Bucket pass only on {len(cc_idxs)}/{len(clean_ds)} Clean@0.25-correct samples')
        aug_target_ds = torch.utils.data.Subset(aug_ds, cc_idxs)
        aug_res = _run_pass(
            model, aug_target_ds, device, args.batch_size, args.num_workers,
            '3-Bucket (Clean-Correct)', base_seed=args.seed, total_len=len(clean_ds),
        )
    else:
        aug_res = _run_pass(model, aug_ds, device, args.batch_size, args.num_workers, '3-Bucket', base_seed=args.seed)

    c_ious = clean_res['ious']
    a_ious = aug_res['ious']
    bkts = clean_res['buckets']
    rew = aug_res['rewritten']
    uniq = clean_res['is_unique']
    hard = clean_res['is_hard']
    vd = clean_res['is_view_dep']

    if args.save_samples_json:
        records = []
        for idx in np.where(c_ious > 0.25)[0].tolist():
            anno = val_dataset.annos[idx]
            records.append({
                'idx': int(idx),
                'scan_id': anno['scan_id'],
                'target_cat': str(anno.get('target', '')),
                'bucket': str(bkts[idx]),
                'rewritten': bool(rew[idx]),
                'is_unique': bool(uniq[idx]),
                'is_hard': bool(hard[idx]),
                'is_view_dep': bool(vd[idx]),
                'n_distractors': int(len(anno.get('distractor_ids', []))),
                'orig_utterance': str(clean_res['utterances'][idx]),
                'aug_utterance': str(aug_res['utterances'][idx]),
                'clean_iou': float(c_ious[idx]),
                'aug_iou': float(a_ious[idx]),
                'flipped25': bool(c_ious[idx] > 0.25 and a_ious[idx] <= 0.25),
                'flipped50': bool(c_ious[idx] > 0.50 and a_ious[idx] <= 0.50),
            })
        os.makedirs(os.path.dirname(args.save_samples_json), exist_ok=True)
        with open(args.save_samples_json, 'w') as f:
            json.dump({'dataset': args.dataset, 'ckpt': args.ckpt, 'samples': records}, f, indent=2)
        print(f'Saved {len(records)} Clean@0.25-correct samples -> {args.save_samples_json}')

    all_mask = np.ones(len(c_ious), dtype=bool)
    splits = [
        ('Overall', all_mask),
        ('Bucket A (Chirality)', bkts == 'A'),
        ('Bucket B (View-Dep, All)', bkts == 'B'),
        ('Bucket B (With Synonym Rewrite)', (bkts == 'B') & rew),
        ('Bucket B (Mirror Only)', (bkts == 'B') & ~rew),
        ('Bucket C (D4 View-Indep)', bkts == 'C'),
    ]
    if args.dataset == 'nr3d':
        splits += [
            ('Easy', ~hard),
            ('Hard', hard),
            ('View-Dep (VD)', vd),
            ('View-Indep (VID)', ~vd),
        ]
    else:
        splits += [
            ('Unique', uniq),
            ('Multiple', ~uniq),
        ]

    summary = [_summarize(name, m, c_ious, a_ious) for name, m in splits]
    print(f'\n=== {args.dataset.upper()} Val Top-1 Flip Rate under 3-Bucket Augmentation ===')
    for s in summary:
        if s['count'] == 0:
            continue
        print(
            f"  {s['name']:32s} | N={s['count']:4d} | "
            f"Clean@0.25={s['clean_acc25']:5.2f}% ({s['n_clean_correct25']}) -> "
            f"Aug@0.25={s['aug_acc25']:5.2f}% ({s['n_aug_correct25']}) | "
            f"Flip(C->W)={s['n_flip_correct_to_wrong_25']:4d}/{s['n_clean_correct25']:4d} "
            f"= {s['flip_rate_25_pct']:5.2f}% (rev W->C={s['n_flip_wrong_to_correct_25']:3d}) | "
            f"Flip@0.50={s['flip_rate_50_pct']:5.2f}%"
        )

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, 'w') as f:
        json.dump({'dataset': args.dataset, 'ckpt': args.ckpt, 'summary': summary}, f, indent=2)
    print(f'\nSaved report -> {args.out_json}')


if __name__ == '__main__':
    main()
