"""Symmetry-equivariant minimal dual consensus distillation (Route A).

Distills two architecture-agnostic invariants from an EMA teacher across
symmetry-paired views:
1. Where (g-equivariant): target 3D box consensus with detached one-sided
   ReLU IoU gain gate ``ReLU(cons_box_iou - stu_iou)``.
2. Which (g-invariant): target-only unit-sphere Cosine consensus on
   ``proj_queries[q0]`` with detached one-sided ReLU positive-token score gain
   ``ReLU(c_cons - c_stu)``, leaving ``sem_cls_scores``, ``proj_tokens``,
   and all non-target queries untouched.
"""

import torch
import torch.nn.functional as F

from .set_criterion import box_cxcyczwhd_to_xyzxyz, generalized_box_iou3d


def aabb_iou(pred, gt, eps=1e-9):
    """Axis-aligned 3D IoU of ``pred`` [B, Q, 6] against ``gt`` [B, 6]."""
    plo, phi = pred[:, :, :3] - pred[:, :, 3:] * 0.5, pred[:, :, :3] + pred[:, :, 3:] * 0.5
    glo, ghi = gt[:, None, :3] - gt[:, None, 3:] * 0.5, gt[:, None, :3] + gt[:, None, 3:] * 0.5
    lo, hi = torch.max(plo, glo), torch.min(phi, ghi)
    inter = (hi - lo).clamp(min=0).prod(-1)
    pvol = (phi - plo).clamp(min=0).prod(-1)
    gvol = (ghi - glo).clamp(min=0).prod(-1)
    return inter / (pvol + gvol - inter).clamp(min=eps)


def _extract_target_match_idx(end_points, gt_target, boxes, fallback_scores,
                              pos_thr=0.5):
    """Return matched query index for target slot 0 (prefer Hungarian matcher)."""
    batch_size = boxes.shape[0]
    device = boxes.device
    match_indices = end_points.get('last_match_indices')
    if match_indices is not None and len(match_indices) == batch_size:
        out = torch.zeros(batch_size, dtype=torch.long, device=device)
        for b, (src_idx, tgt_idx) in enumerate(match_indices):
            pos0 = (tgt_idx == 0).nonzero(as_tuple=False).squeeze(-1)
            if pos0.numel() > 0:
                out[b] = src_idx[pos0[0]].to(device=device, dtype=torch.long)
            else:
                ious = aabb_iou(boxes[b:b + 1], gt_target[b:b + 1])[0]
                out[b] = ious.argmax()
        return out

    ious = aabb_iou(boxes, gt_target)
    matched = ious >= pos_thr
    has_m = matched.any(dim=-1)
    sc = fallback_scores.masked_fill(~matched, float('-inf'))
    sc = torch.where(has_m.unsqueeze(-1), sc, torch.zeros_like(sc))
    q_m = sc.argmax(dim=-1)
    q_fb = ious.argmax(dim=-1)
    return torch.where(has_m, q_m, q_fb)


def _signed_token_weights(end_points):
    """Return detached token alignment weights matching GroundingEvaluator."""
    signed_w = (end_points['positive_map'][:, 0] > 0).float()
    for key in ('modify_positive_map', 'pron_positive_map', 'rel_positive_map'):
        val = end_points.get(key)
        if val is not None:
            signed_w = signed_w + val[:, 0].float()
    other = end_points.get('other_entity_map')
    if other is not None:
        signed_w = signed_w - other[:, 0].float()
    return signed_w.detach()


def _aggregate_signed_probs(probs, signed_w):
    """Align trailing token dimension and project token probs onto signed_w."""
    t_probs, t_w = probs.shape[-1], signed_w.shape[-1]
    if t_probs < t_w:
        probs = F.pad(probs, (0, t_w - t_probs))
    elif t_probs > t_w:
        probs = probs[..., :t_w]
    return torch.einsum('bqt,bt->bq', probs, signed_w)


def _evaluator_pos_scores(end_points, prefix='last_', detach=True):
    """Pos query scores matching GroundingEvaluator."""
    signed_w = _signed_token_weights(end_points)
    logits = end_points[f'{prefix}sem_cls_scores']
    if detach:
        logits = logits.detach()
    pos_probs = F.softmax(logits.float(), dim=-1)
    scores = _aggregate_signed_probs(pos_probs, signed_w)
    return scores.detach() if detach else scores


def _evaluator_sem_scores(end_points, prefix='last_', detach=True):
    """Contrastive Sem query scores matching GroundingEvaluator (tokens always detached)."""
    q_key = f'{prefix}proj_queries'
    if q_key not in end_points or 'proj_tokens' not in end_points:
        return None
    signed_w = _signed_token_weights(end_points)
    pq = end_points[q_key]
    if detach:
        pq = pq.detach()
    pt = end_points['proj_tokens'].detach().float()
    sem_logits = torch.matmul(pq.float(), pt.transpose(-1, -2)) / 0.07
    sem_probs = F.softmax(sem_logits, dim=-1)
    scores = _aggregate_signed_probs(sem_probs, signed_w)
    return scores.detach() if detach else scores


def _outside_margin(scores, q0, out_mask):
    """Margin between matched target ``q0`` and hardest external query (IoU < neg_thr)."""
    b_arange = torch.arange(scores.shape[0], device=scores.device)
    has_out = out_mask.any(dim=-1)
    s_out = scores.masked_fill(~out_mask, float('-inf'))
    s_out_max = torch.where(
        has_out, s_out.max(dim=-1).values, scores.new_zeros(scores.shape[0])
    )
    return scores[b_arange, q0] - s_out_max


def _target_pos_token_score(unit_q, proj_tokens, pos_mask, temp=0.07):
    """Positive-token softmax probability mass in [0, 1] for a target vector."""
    logits = torch.einsum(
        'bd,bld->bl', unit_q.float(), proj_tokens.detach().float()
    ) / temp
    probs = F.softmax(logits, dim=-1)
    t_probs, t_mask = probs.shape[-1], pos_mask.shape[-1]
    if t_probs < t_mask:
        probs = F.pad(probs, (0, t_mask - t_probs))
    elif t_probs > t_mask:
        probs = probs[..., :t_mask]
    return (probs * pos_mask).sum(dim=-1)


def apply_sym_to_boxes(boxes, sym_op):
    """Apply discrete D4 transform ``sym_op = (flip_x, flip_y, rot_k)`` to boxes."""
    if sym_op is None:
        return boxes
    flip_x = sym_op[:, 0].bool()
    flip_y = sym_op[:, 1].bool()
    rot_k = sym_op[:, 2].long() % 4
    while flip_x.dim() < boxes.dim() - 1:
        flip_x = flip_x.unsqueeze(-1)
        flip_y = flip_y.unsqueeze(-1)
        rot_k = rot_k.unsqueeze(-1)

    cx = torch.where(flip_x, -boxes[..., 0], boxes[..., 0])
    cy = torch.where(flip_y, -boxes[..., 1], boxes[..., 1])
    cz = boxes[..., 2]
    dx = boxes[..., 3]
    dy = boxes[..., 4]
    dz = boxes[..., 5]

    ncx = torch.where(rot_k == 1, -cy, torch.where(rot_k == 2, -cx, torch.where(rot_k == 3, cy, cx)))
    ncy = torch.where(rot_k == 1, cx, torch.where(rot_k == 2, -cy, torch.where(rot_k == 3, -cx, cy)))
    swap = (rot_k == 1) | (rot_k == 3)
    ndx = torch.where(swap, dy, dx)
    ndy = torch.where(swap, dx, dy)
    return torch.stack([ncx, ncy, cz, ndx, ndy, dz], dim=-1)


def invert_sym_on_boxes(boxes, sym_op):
    """Exact inverse ``g^-1`` mapping transformed boxes back to clean view."""
    if sym_op is None:
        return boxes
    flip_x = sym_op[:, 0].bool()
    flip_y = sym_op[:, 1].bool()
    inv_k = (4 - (sym_op[:, 2].long() % 4)) % 4
    while flip_x.dim() < boxes.dim() - 1:
        flip_x = flip_x.unsqueeze(-1)
        flip_y = flip_y.unsqueeze(-1)
        inv_k = inv_k.unsqueeze(-1)

    cx = boxes[..., 0]
    cy = boxes[..., 1]
    cz = boxes[..., 2]
    dx = boxes[..., 3]
    dy = boxes[..., 4]
    dz = boxes[..., 5]

    rcx = torch.where(inv_k == 1, -cy, torch.where(inv_k == 2, -cx, torch.where(inv_k == 3, cy, cx)))
    rcy = torch.where(inv_k == 1, cx, torch.where(inv_k == 2, -cy, torch.where(inv_k == 3, -cx, cy)))
    swap = (inv_k == 1) | (inv_k == 3)
    rdx = torch.where(swap, dy, dx)
    rdy = torch.where(swap, dx, dy)

    ocx = torch.where(flip_x, -rcx, rcx)
    ocy = torch.where(flip_y, -rcy, rcy)
    return torch.stack([ocx, ocy, cz, rdx, rdy, dz], dim=-1)


def extract_dual_cons_view(end_points, neg_iou_thresh=0.25, pos_thr=0.5,
                           prefix='last_', is_teacher=True):
    """Extract target 3D box and target unit semantic vector for one view."""
    pred_boxes_live = torch.cat([
        end_points[f'{prefix}center'],
        end_points[f'{prefix}pred_size'].clamp(min=1e-6),
    ], dim=-1)
    boxes = pred_boxes_live.detach()
    gt_target = torch.cat([
        end_points['center_label'][:, 0],
        end_points['size_gts'][:, 0].clamp(min=1e-6),
    ], dim=-1).detach()
    pmap = end_points['positive_map'][:, 0]
    valid_tgt = (end_points['box_label_mask'][:, 0] > 0) & (pmap > 0).any(dim=-1)

    batch_size = boxes.shape[0]
    device = boxes.device
    b_arange = torch.arange(batch_size, device=device)
    q_key = f'{prefix}proj_queries'

    if is_teacher:
        out_mask = (aabb_iou(boxes, gt_target) < float(neg_iou_thresh)).detach()
        s_pos = _evaluator_pos_scores(end_points, prefix=prefix, detach=True)
        q0 = _extract_target_match_idx(
            end_points, gt_target, boxes, s_pos, pos_thr=pos_thr
        )
        margin_pos = _outside_margin(s_pos, q0, out_mask).detach()
        top1_q = s_pos.argmax(dim=-1)
        top1_iou = aabb_iou(
            boxes[b_arange, top1_q].unsqueeze(1), gt_target
        ).squeeze(1).detach()
        tgt_box = boxes[b_arange, q0].float()
        u_tgt = (
            F.normalize(
                end_points[q_key][b_arange, q0].detach().float(), p=2, dim=-1
            )
            if q_key in end_points else None
        )
        sym_op = end_points.get('dual_sym_op')
        if sym_op is None:
            sym_op = torch.zeros((batch_size, 3), dtype=torch.long, device=device)
        else:
            sym_op = sym_op.to(device=device, dtype=torch.long)
        return dict(
            tgt_box=tgt_box,
            gt_target=gt_target,
            sym_op=sym_op,
            u_tgt=u_tgt,
            margin_pos=margin_pos,
            top1_iou=top1_iou,
            usable=valid_tgt,
        )

    zero_scores = boxes.new_zeros((batch_size, boxes.shape[1]))
    q0 = _extract_target_match_idx(
        end_points, gt_target, boxes, zero_scores, pos_thr=pos_thr
    )
    tgt_box = pred_boxes_live[b_arange, q0].float()
    has_sem = (q_key in end_points) and ('proj_tokens' in end_points)
    u_tgt = (
        end_points[q_key][b_arange, q0].float()
        if has_sem else None
    )
    proj_tokens = (
        end_points['proj_tokens'].detach().float()
        if has_sem else None
    )
    pos_mask = (pmap > 0).float().detach() if has_sem else None
    return dict(
        tgt_box=tgt_box,
        u_tgt=u_tgt,
        proj_tokens=proj_tokens,
        pos_mask=pos_mask,
        usable=valid_tgt,
    )


def build_dual_cons(v0, v1, usable_both, margin_temp=0.2, gate_iou=0.5):
    """Build equivariant box consensus (Where) and target prototype (Which)."""
    temp = max(float(margin_temp), 1e-6)
    alpha = torch.sigmoid((v0['margin_pos'] - v1['margin_pos']) / temp)

    b0 = v0['tgt_box'].detach()
    b1_in_v0 = invert_sym_on_boxes(v1['tgt_box'].detach(), v1['sym_op'])
    b_bar_v0 = (alpha[:, None] * b0 + (1.0 - alpha[:, None]) * b1_in_v0).detach()
    b_bar_v1 = apply_sym_to_boxes(b_bar_v0, v1['sym_op']).detach()
    gt_v0 = v0['gt_target'].detach()
    gt_v1 = apply_sym_to_boxes(gt_v0, v1['sym_op']).detach()
    cons_box_iou = aabb_iou(b_bar_v0.unsqueeze(1), gt_v0).squeeze(1).detach()

    u_bar = (
        F.normalize(
            alpha[:, None] * v0['u_tgt'] + (1.0 - alpha[:, None]) * v1['u_tgt'],
            p=2, dim=-1,
        ).detach()
        if (v0['u_tgt'] is not None and v1['u_tgt'] is not None)
        else None
    )

    if gate_iou > 0:
        hit0 = v0['top1_iou'] > gate_iou
        hit1 = v1['top1_iou'] > gate_iou
        geo_ok = hit0 | hit1
        box_iou_ok = cons_box_iou >= gate_iou
        rescued_raw = hit0 ^ hit1
    else:
        geo_ok = usable_both
        box_iou_ok = usable_both
        rescued_raw = torch.zeros_like(usable_both)

    hit_box = usable_both & geo_ok & box_iou_ok
    hit_sem = (
        usable_both & geo_ok
        if u_bar is not None else torch.zeros_like(usable_both)
    )
    rescued = hit_box & rescued_raw
    return dict(
        b_bar_v0=b_bar_v0,
        b_bar_v1=b_bar_v1,
        gt_v0=gt_v0,
        gt_v1=gt_v1,
        cons_box_iou=cons_box_iou,
        u_bar=u_bar,
        usable_base=usable_both,
        hit_box=hit_box,
        hit_sem=hit_sem,
        rescued=rescued,
        alpha=alpha.detach(),
        margin0=v0['margin_pos'].detach(),
        margin1=v1['margin_pos'].detach(),
    )


def dual_cons_loss(stu_view, cons_ref, usable_stu, view_idx=0, denom=None,
                   w_box=1.0, w_id_sem=1.0):
    """Compute Where (3D box ReLU) + Which (target-only Cosine ReLU) losses."""
    zero = stu_view['tgt_box'].sum() * 0.0

    def _scale(vals):
        if denom is not None:
            s = torch.as_tensor(
                denom, device=vals.device, dtype=vals.dtype
            ).clamp(min=1.0)
            return vals.sum() / s
        return vals.mean()

    gt_exact = cons_ref['gt_v0'] if int(view_idx) == 0 else cons_ref['gt_v1']
    stu_iou = aabb_iou(
        stu_view['tgt_box'].detach().unsqueeze(1), gt_exact
    ).squeeze(1)
    gap_iou = F.relu(cons_ref['cons_box_iou'] - stu_iou).detach()
    active_box = usable_stu & cons_ref['hit_box'] & (gap_iou > 0.0)
    if float(w_box) > 0 and bool(active_box.any()):
        b_tgt_all = cons_ref['b_bar_v0'] if int(view_idx) == 0 else cons_ref['b_bar_v1']
        sb = stu_view['tgt_box'][active_box]
        tb = b_tgt_all[active_box].detach()
        l1 = (
            F.l1_loss(sb[:, :3], tb[:, :3], reduction='none').sum(-1)
            + 0.5 * F.l1_loss(sb[:, 3:], tb[:, 3:], reduction='none').sum(-1)
        )
        giou = generalized_box_iou3d(
            box_cxcyczwhd_to_xyzxyz(sb),
            box_cxcyczwhd_to_xyzxyz(tb),
        ).diagonal()
        per_box = gap_iou[active_box] * (l1 + 0.2 * (1.0 - giou))
        l_box = _scale(per_box)
    else:
        l_box = zero

    if (float(w_id_sem) > 0 and stu_view['u_tgt'] is not None
            and cons_ref['u_bar'] is not None):
        u_bar = cons_ref['u_bar'].detach()
        u_stu_live = F.normalize(stu_view['u_tgt'], p=2, dim=-1)
        c_cons = _target_pos_token_score(
            u_bar, stu_view['proj_tokens'], stu_view['pos_mask']
        ).detach()
        c_stu = _target_pos_token_score(
            u_stu_live.detach(), stu_view['proj_tokens'], stu_view['pos_mask']
        ).detach()
        gap_sem = F.relu(c_cons - c_stu).detach()
        cos_sim_live = (u_stu_live * u_bar).sum(dim=-1)
        active_sem = usable_stu & cons_ref['hit_sem'] & (gap_sem > 0.0)
        l_id_sem = (
            _scale(gap_sem[active_sem] * (1.0 - cos_sim_live[active_sem]))
            if bool(active_sem.any()) else zero
        )
        cos_sim = cos_sim_live.detach()
    else:
        active_sem = torch.zeros_like(usable_stu)
        l_id_sem = zero
        c_cons = torch.zeros_like(stu_iou)
        c_stu = torch.zeros_like(stu_iou)
        cos_sim = torch.zeros_like(stu_iou)

    total = float(w_box) * l_box + float(w_id_sem) * l_id_sem
    diag = dict(
        l_box=l_box.detach(),
        l_id_sem=l_id_sem.detach(),
        active_box=active_box.detach(),
        active_sem=active_sem.detach(),
        stu_iou=stu_iou.detach(),
        c_cons=c_cons,
        c_stu=c_stu,
        cos_sim=cos_sim,
    )
    return total, diag
