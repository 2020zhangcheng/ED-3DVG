# ConsensusDistillation: Symmetry-Equivariant Multi-View Consensus for 3D Visual Grounding

3D 视觉定位（3DVG）旨在根据自然语言在 3D 场景中定位目标物体。尽管近年来取得了显著进展，现有方法在对称视图变换下依然十分脆弱：在镜像场景的同时互换空间方位词（如 “left” 与 “right”），往往会使原本正确的预测偏移至干扰物体。数据增强仅在每个视图上独立施加硬监督，既无法约束跨视图一致性，也容易过拟合视角相关的局部噪声。而多视图集成虽能缓解这一问题，却带来了沉重的推理开销。
为此，我们提出多视图共识蒸馏（Multi-View Consensus Distillation），一种架构无关的后训练框架，将多视图共识内化至单次前向推理中。首先，我们通过语言条件化的对称变换构造语义合法的配对场景–文本视图。接着，指数移动平均（EMA）教师模型聚合这些视图上的预测，生成更平滑的共识监督信号：等变 3D 边界框与不变语义原型。最后，我们设计了一种门控蒸馏策略，仅当该共识优于学生预测时，才将其迁移至学生模型。推理阶段学生模型独立运行，无需任何额外计算开销。在 ScanRefer、Nr3D 和 Sr3D 上基于多种强3DVG 方法的实验表明，我们的方法显著提升了定位精度、增强了多视图预测一致性，并以单视图推理开销超越了多视图集成的性能。

Built upon single-stage [PV-Ground](https://github.com/AaNnWwTt/PV-Ground), this repository implements symmetry-equivariant multi-view 3D box consensus distillation (`L_box`) for **ScanRefer** and **NR3D** with zero extra inference overhead.

![Qualitative Comparison under Chirality Word Swap and Scene Mirroring](assets/chirality_comparison.png)

*Qualitative comparison on NR3D validation scenes under chirality word swapping (`left` ↔ `right`) and horizontal scene mirroring ($x \to -x$). Both PV-Ground and Ours accurately localize the target in the original scene; after mirroring, PV-Ground shifts to a same-category distractor, whereas Ours consistently grounds the mirrored target.*

---

## 1. Installation

1. Create environment and install dependencies:
```bash
conda create -n 3dgrounding python=3.12 -y
conda activate 3dgrounding

pip install torch torchvision
pip install numpy scipy plyfile tqdm easydict pyyaml transformers termcolor tensorboardX einops six spacy
python -m spacy download en_core_web_sm
```

2. Build custom CUDA operators (obtain `pointnet2/` from [PV-Ground](https://github.com/AaNnWwTt/PV-Ground)):
```bash
cd pointnet2
pip install . --no-build-isolation
cd ..
```

3. Install `spconv` and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet):
```bash
pip install spconv-cu124
git clone https://github.com/open-mmlab/OpenPCDet.git
cd OpenPCDet
pip install -e . --no-build-isolation
cd ..
```

---

## 2. Data Preparation & Pretrained Weights

Organize all datasets, `roberta-base`, and pretrained checkpoints under `./data/`:

```text
data/
├── train_v3scans.pkl
├── val_v3scans.pkl
├── meta_data/
├── ScanRefer/
│   ├── ScanRefer_filtered_train.json
│   ├── ScanRefer_filtered_val.json
│   └── ...
├── ReferIt3D/
│   └── nr3d.csv
├── superpoints/
├── roberta-base/
├── PV-Ground_ScanRefer_single.pth
└── PV-Ground_NR3D_single.pth
```

- **Data & `roberta-base`**: Follow the [official PV-Ground README](https://github.com/AaNnWwTt/PV-Ground/blob/main/README.md) to prepare ScanNet (`Pack_scan_files.py`), ScanRefer, NR3D, `superpoints/` (`superpoint_maker.py`), and `roberta-base/`, then place them under `./data/`.
- **Pretrained weights**: Download the official single-stage pretrained checkpoints (`PV-Ground_ScanRefer_single.pth`, `PV-Ground_NR3D_single.pth`) from the [official PV-Ground repository](https://github.com/AaNnWwTt/PV-Ground) ([HuggingFace](https://huggingface.co/AaNnWwTt/PV-Ground)) and put them under `./data/`.

---

## 3. Training & Post-Training

### Stage 1: Full Training from Scratch (Original Single-View Augmentation)
- **MCLN (ScanRefer / NR3D)**:
```bash
CUDA_VISIBLE_DEVICES=0,1 BATCH_SIZE=10 ACCUM_STEPS=2 bash tools/train_mcln.sh
DATASET=nr3d CUDA_VISIBLE_DEVICES=0,1 BATCH_SIZE=10 ACCUM_STEPS=2 bash tools/train_mcln.sh
```
- **PVGround (ScanRefer / NR3D)**:
```bash
CUDA_VISIBLE_DEVICES=0,1 BATCH_SIZE=10 ACCUM_STEPS=2 bash tools/train_pvground.sh
DATASET=nr3d CUDA_VISIBLE_DEVICES=0,1 BATCH_SIZE=10 ACCUM_STEPS=2 bash tools/train_pvground.sh
```

### Stage 2: Dual-View Consensus Post-Training
- **MCLN (ScanRefer / NR3D)**:
```bash
CUDA_VISIBLE_DEVICES=0,1 INIT_CKPT=./data/MCLN_ScanRefer_single.pth bash tools/posttrain_mcln.sh
DATASET=nr3d CUDA_VISIBLE_DEVICES=0,1 INIT_CKPT=./data/MCLN_NR3D_single.pth bash tools/posttrain_mcln.sh
```
- **PVGround (ScanRefer / NR3D)**:
```bash
CUDA_VISIBLE_DEVICES=0,1 bash tools/posttrain_pvground.sh
DATASET=nr3d CUDA_VISIBLE_DEVICES=0,1 bash tools/posttrain_pvground.sh
```

---

## 4. Evaluation

- **MCLN (ScanRefer / NR3D)**:
```bash
CKPT=./logs/scanrefer/<exp>/<ts>/ckpt_epoch_last.pth bash tools/test_mcln.sh
DATASET=nr3d CKPT=./logs/nr3d/<exp>/<ts>/ckpt_epoch_last.pth bash tools/test_mcln.sh
```
- **PVGround (ScanRefer / NR3D)**:
```bash
bash tools/test_pvground.sh
DATASET=nr3d bash tools/test_pvground.sh
```

---

## 5. Acknowledgements

Built upon [PV-Ground](https://github.com/AaNnWwTt/PV-Ground), [EDA](https://github.com/yanmin-wu/EDA), [MCLN](https://github.com/qzp2018/MCLN), [BUTD-DETR](https://github.com/nickgkan/butd_detr), and [OpenPCDet](https://github.com/open-mmlab/OpenPCDet).
