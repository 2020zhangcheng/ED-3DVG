# Multi-View Consensus in a Single Pass: Equivariant Distillation for 3D Visual Grounding

**ED-3DVG** is an architecture-agnostic post-training framework that internalizes multi-view consensus into a single forward pass with zero extra inference overhead. Using language-conditioned symmetry transformations to construct semantically equivalent scene–text views, an EMA teacher aggregates predictions into an equivariant 3D consensus box and a view-invariant semantic prototype, which are distilled to the student through a one-sided gate.

This repository provides the **full training (Stage 1, from scratch)** and **equivariant distillation post-training (Stage 2)** code for single-stage **MCLN** and **PV-Ground** on **ScanRefer** and **Nr3D**.

![Qualitative Comparison under Chirality Word Swap and Scene Mirroring](assets/chirality_comparison.png)

*Qualitative comparison on Nr3D validation scenes under chirality word swapping (`left` ↔ `right`) and lateral scene mirroring ($x \to -x$). Both PV-Ground and Ours localize the target correctly in the original scene; after mirroring, PV-Ground shifts to a same-category distractor, whereas Ours consistently grounds the mirrored target.*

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

### Stage 1: Full Training from Scratch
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

### Stage 2: Post-Training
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
