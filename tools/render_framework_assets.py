#!/usr/bin/env python3
"""Render clean scene assets for the ED-3DVG framework figure (Fig. 2).

Generates five 1200x800 (or tightly shared-cropped) PNGs from ScanNet
validation scene ``scene0643_00`` (NR3D target_id=2: "Facing the AC,
the chair in the top right.") into ``assets/framework_assets/``:
    - input_point_cloud.png
    - view0_original.png
    - view0_original_box.png
    - view1_symmetric.png
    - view1_symmetric_box.png
"""

import json
import os
import sys

import numpy as np
import open3d as o3d
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from tools.vis_chirality_comparison import (
    _load_aligned_mesh,
    _make_box_wireframe,
    _render_scene_view,
    _select_best_camera,
)


def compute_object_boxes(mesh_orig, agg_path, segs_path):
    """Compute aligned AABB [cx, cy, cz, dx, dy, dz] per ScanNet objectId."""
    with open(agg_path, 'r') as f:
        agg = json.load(f)
    with open(segs_path, 'r') as f:
        seg_indices = np.asarray(json.load(f)['segIndices'], dtype=np.int64)

    verts = np.asarray(mesh_orig.vertices)
    boxes = {}
    for grp in agg['segGroups']:
        oid = int(grp['objectId'])
        segs = set(int(s) for s in grp['segments'])
        mask = np.isin(seg_indices, list(segs))
        if not np.any(mask):
            continue
        pts = verts[mask]
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        c = 0.5 * (lo + hi)
        s = hi - lo
        boxes[oid] = {
            'label': grp['label'],
            'box': np.concatenate([c, s]).astype(np.float32),
        }
    return boxes


def render_point_cloud_view(
    mesh_orig,
    eye,
    look_at,
    num_points=32000,
    point_size=4.5,
    width=1200,
    height=800,
    fov_deg=52.0,
):
    """Subsample mesh vertices+colors and render a crisp colored 3D point cloud."""
    verts = np.asarray(mesh_orig.vertices)
    colors = np.asarray(mesh_orig.vertex_colors)
    rng = np.random.default_rng(42)
    n_avail = len(verts)
    replace = n_avail < num_points
    idx = rng.choice(n_avail, size=min(num_points, n_avail) if not replace else num_points, replace=replace)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(verts[idx])
    if len(colors) == n_avail:
        pcd.colors = o3d.utility.Vector3dVector(colors[idx])

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    scene.set_background([1.0, 1.0, 1.0, 1.0])

    pcd_mat = o3d.visualization.rendering.MaterialRecord()
    pcd_mat.shader = 'defaultUnlit'
    pcd_mat.point_size = float(point_size)
    scene.add_geometry('point_cloud', pcd, pcd_mat)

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
        arr[depth >= 0.99999] = 255
    except Exception:
        pass
    del renderer
    return arr


def shared_tight_crop(v0_imgs, v1_imgs, pad=16):
    """Trim outer pure-white margins while preserving exact aspect & mirror symmetry."""
    h, w = v0_imgs[0].shape[:2]
    ys_all, xs_all = [], []
    for img in v0_imgs:
        mask = img.mean(axis=2) < 252
        if np.any(mask):
            ys, xs = np.where(mask)
            ys_all.extend([int(ys.min()), int(ys.max())])
            xs_all.extend([int(xs.min()), int(xs.max())])
    if not ys_all:
        return v0_imgs, v1_imgs

    y0 = max(0, min(ys_all) - pad)
    y1 = min(h, max(ys_all) + pad + 1)
    x0 = max(0, min(xs_all) - pad)
    x1 = min(w, max(xs_all) + pad + 1)

    # Mirror crop horizontally for v1 so both views share identical dimensions & framing
    mx0 = w - x1
    mx1 = w - x0
    v0_out = [im[y0:y1, x0:x1] for im in v0_imgs]
    v1_out = [im[y0:y1, mx0:mx1] for im in v1_imgs]
    return v0_out, v1_out


def main():
    scan_id = 'scene0643_00'
    target_oid = 2
    width, height, fov_deg = 1200, 800, 52.0

    mesh_path = os.path.join(ROOT_DIR, 'data/scannetv2/val', f'{scan_id}_vh_clean_2.ply')
    agg_path = os.path.join(ROOT_DIR, 'data/scannetv2/val', f'{scan_id}.aggregation.json')
    segs_path = os.path.join(ROOT_DIR, 'data/scannetv2/val', f'{scan_id}_vh_clean_2.0.010000.segs.json')
    align_path = os.path.join(ROOT_DIR, 'data/meta_data/scans_axis_alignment_matrices.json')
    out_dir = os.path.join(ROOT_DIR, 'assets/framework_assets')
    os.makedirs(out_dir, exist_ok=True)

    with open(align_path, 'r') as f:
        align_mat = np.array(json.load(f)[scan_id], dtype=np.float64).reshape(4, 4)

    mesh_orig = _load_aligned_mesh(mesh_path, align_mat, mirrored=False)
    mesh_mirr = _load_aligned_mesh(mesh_path, align_mat, mirrored=True)

    boxes = compute_object_boxes(mesh_orig, agg_path, segs_path)
    assert target_oid in boxes, f'Target objectId={target_oid} not found in {agg_path}'
    gt_box_orig = boxes[target_oid]['box']

    # Frame target chair (objectId=2) with nearby counterpart chair (objectId=6)
    # near the AC/window wall, matching the utterance viewpoint.
    dist_box_orig = boxes[6]['box'] if 6 in boxes else gt_box_orig

    eye_orig, look_orig = _select_best_camera(
        mesh_orig, gt_box_orig, dist_box_orig, width=width, height=height, fov_deg=fov_deg
    )
    eye_mirr = eye_orig.copy()
    eye_mirr[0] = -eye_mirr[0]
    look_mirr = look_orig.copy()
    look_mirr[0] = -look_mirr[0]

    gt_box_mirr = gt_box_orig.copy()
    gt_box_mirr[0] = -gt_box_mirr[0]

    # Linear RGB tuned for Filament defaultUnlit tone-mapping to match
    # Steel Blue (#3B7EA1) for View 0 and Amber Orange (#D97724) for View 1
    STEEL_BLUE = [0.06, 0.28, 0.54]
    AMBER_ORANGE = [0.80, 0.28, 0.03]

    img_pcd = render_point_cloud_view(
        mesh_orig, eye_orig, look_orig,
        num_points=55000, point_size=6.5, width=width, height=height, fov_deg=fov_deg,
    )
    img_v0 = _render_scene_view(
        mesh_orig, [], eye_orig, look_orig, width=width, height=height, fov_deg=fov_deg,
    )
    img_v0_box = _render_scene_view(
        mesh_orig, [(gt_box_orig, STEEL_BLUE, 0.020, 0.004)],
        eye_orig, look_orig, width=width, height=height, fov_deg=fov_deg,
    )
    img_v1 = _render_scene_view(
        mesh_mirr, [], eye_mirr, look_mirr, width=width, height=height, fov_deg=fov_deg,
    )
    img_v1_box = _render_scene_view(
        mesh_mirr, [(gt_box_mirr, AMBER_ORANGE, 0.020, 0.004)],
        eye_mirr, look_mirr, width=width, height=height, fov_deg=fov_deg,
    )

    v0_cropped, v1_cropped = shared_tight_crop(
        [img_pcd, img_v0, img_v0_box],
        [img_v1, img_v1_box],
        pad=16,
    )
    outputs = [
        ('input_point_cloud.png', v0_cropped[0]),
        ('view0_original.png', v0_cropped[1]),
        ('view0_original_box.png', v0_cropped[2]),
        ('view1_symmetric.png', v1_cropped[0]),
        ('view1_symmetric_box.png', v1_cropped[1]),
    ]
    for fname, arr in outputs:
        out_path = os.path.join(out_dir, fname)
        Image.fromarray(arr).save(out_path)
        print(f'[Saved] {out_path} shape={arr.shape}')


if __name__ == '__main__':
    main()
