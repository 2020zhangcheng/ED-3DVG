# 对称等变多视图共识蒸馏框架
3D 视觉定位（3DVG）旨在根据自然语言在 3D 场景中定位目标物体。尽管近年来取得了显著进展，现有方法在对称视图变换下依然十分脆弱：在镜像场景的同时互换空间方位词（如 “left” 与 “right”），往往会使原本正确的预测偏移至干扰物体。数据增强仅在每个视图上独立施加硬监督，既无法约束跨视图一致性，也容易过拟合视角相关的局部噪声。而多视图集成虽能缓解这一问题，却带来了沉重的推理开销。
为此，我们提出多视图共识蒸馏（Multi-View Consensus Distillation），一种架构无关的后训练框架，将多视图共识内化至单次前向推理中。首先，我们通过语言条件化的对称变换构造语义合法的配对场景–文本视图。接着，指数移动平均（EMA）教师模型聚合这些视图上的预测，生成更平滑的共识监督信号：等变 3D 边界框与不变语义原型。最后，我们设计了一种门控蒸馏策略，仅当该共识优于学生预测时，才将其迁移至学生模型。推理阶段学生模型独立运行，无需任何额外计算开销。在 ScanRefer、Nr3D 和 Sr3D 上基于多种强3DVG 方法的实验表明，我们的方法显著提升了定位精度、增强了多视图预测一致性，并以单视图推理开销超越了多视图集成的性能。

结果：
1. Scanrefer: Top1定位指标平均超越PV-Ground 2.7%
2. Nr3D：Top1定位指标平均超越PV-Ground 2.1%
3. Sr3D


3D visual grounding (3DVG) localizes target objects in 3D scenes from natural language. Despite recent progress, existing methods remain fragile under valid transformations: rotating a scene or mirroring it while swapping spatial terms like ``left'' and ``right'' often shifts correct predictions to distractors. Data augmentation supervises each view independently without enforcing cross-view consistency. Multi-view ensembling improves consistency but incurs heavy inference cost. To address this, we propose \textbf{Multi-View Consensus Distillation}, an architecture-agnostic post-training framework that internalizes multi-view consensus into a single forward pass. First, we construct semantically valid paired scene-text views via language-conditioned symmetry transformations. Next, an Exponential Moving Average (EMA) teacher aggregates predictions across these views into consensus supervision: an equivariant 3D bounding box and an invariant semantic prototype. Finally, the consensus is distilled to the student only when it is more accurate than the student's prediction. During inference, the student runs alone with no extra cost. Experiments on ScanRefer, Nr3D, and Sr3D with N strong 3DVG methods show that our method improves grounding accuracy by up to A%, reduces cross-view inconsistency by Z%, and outperforms multi-view ensembling at single-view inference cost.

第二段：
通常，现有 3DVG 方法大多遵循如下范式：先将点云和文本描述编码为视觉与文本 token，再通过多模态 Transformer 进行融合，最后预测一组候选框（proposal 或 object query）及其与文本的对齐分数，并选择得分最高的候选作为目标。尽管多数现有工作致力于通过更复杂的注意力机制和多任务学习策略来增强点云与文本的深度交互，却往往忽视了模型在同一场景等价视图下的预测一致性。

具体而言，3D 场景存在语义合法的变换，例如旋转场景，或者镜像场景并同时互换描述中的“left”与“right”。这些变换改变了物体坐标，但不会改变指代目标。然而我们观察到，现有模型在这类变换下十分脆弱，常将原本正确的预测偏移到干扰物上（图 1）。例如，PV-Ground [shang2026pv] 在 ScanRefer Multiple 子集上的不一致率达到 29.4%，即 29.4% 的原本正确预测在变换后变为错误。这表明当前模型并没有一致地理解空间关系，而是在一定程度上依赖特定视图的线索。一种直接的补救思路是采用标准数据增强，将上述视图变换引入训练过程。然而，即便经过此类增强训练，模型的不一致率仍高达 25.6%，因为标准数据增强仅孤立地监督每个视图，并未约束跨视图一致性。另一种思路是在模型结构或推理阶段利用多视图信息。多视图与视角感知方法 [huang2022mvt, guo2023viewrefer, shi2024vppnet] 通过融合多朝向特征或预测说话人视角来缓解视角敏感性，但需要修改网络结构或引入辅助的视角监督；测试时集成 [unal2024concretenet, puny2022frame] 通过对变换视图的预测取平均来直接提升跨视图一致性，但推理开销会随视图数量线性增长。

为解决上述问题，我们提出 ED-3DVG，一种架构无关的等变蒸馏框架，将多视图共识内化到单次前向推理中。ED-3DVG 可对预训练的 3DVG 模型进行轻量级后训练，无需修改网络结构，也不增加推理开销。具体而言，我们首先通过语言条件化的对称变换构造语义合法的场景–文本视图，同时变换 3D 场景与描述中对应的空间方位词。接着，指数移动平均（EMA）教师 [tarvainen2017meanteacher] 对齐并聚合各视图上的预测，生成共识监督：一个等变 3D 边界框和一个不变语义原型。一方面，等变 3D 共识框显式约束了框回归的几何等变性，同时降低了单视图定位方差，提供比硬真值框更平滑的回归目标。另一方面，不变语义原型在归一化跨模态嵌入空间中聚合跨视图的目标表示，促使模型学习跨视图一致的目标语义，从而更有效地将目标与同类干扰物区分开来。此外，只有当共识相对真值比学生自身的预测更准确时，才将其蒸馏给学生；这不仅防止了弱视图拖累强视图，也使学生在单次前向推理中超越测试时集成的性能。



```mermaid
flowchart LR
    In["输入场景与文本 (P, T)"] --> Jitter["共享随机微扰 ξ (双视图一致)"]
    Jitter --> V0["Clean 视图 (P^(0), T^(0))"]
    Jitter --> Sym["三桶对称变换 (g, φ_g) (含 B 桶同义改写)"]
    Sym --> V1["对称视图 (P^(1), T^(1))"]
    V0 --> Tea["EMA 教师 f_θ̄ (no_grad, 合并前向)"]
    V1 --> Tea
    Tea --> Cons["目标外 Margin 定权 α + 框等变融合 b̄ + 单位球面原型 ū + 质量门控"]
    V0 --> Stu["学生模型 f_θ (顺序反传 + 梯度隔离)"]
    V1 --> Stu
    Cons --> Loss["L_main + λ_t (w_b L_box + w_s L_sem)"]
    Loss --> Stu
    Stu -.-> Infer["推理期丢弃教师: 单视图前向 (零额外开销)"]
```

---

1. **Where — 等变 3D 框共识损失（$\mathcal{L}_{\text{box}}$）**：
   以视图 $v$ 下精确真值框 $b_{\text{gt}}^{(v)}$ 的 IoU 作为客观裁判计算无梯度门控权重：
   $$g_{\text{box}}^{(v)} = \mathrm{ReLU}\!\Big(\mathrm{IoU}(\bar{b}^{(0)}, b_{\text{gt}}^{(0)}) - \mathrm{IoU}\big(b_{q_0,\text{stu}}^{(v)}, b_{\text{gt}}^{(v)}\big)\Big).\mathrm{detach}()$$
   $$\mathcal{L}_{\text{box}}^{(v)} = g_{\text{box}}^{(v)} \cdot \Big(\big\|c_{q_0}^{(v)} - \bar{c}^{(v)}\big\|_1 + 0.5\,\big\|d_{q_0}^{(v)} - \bar{d}^{(v)}\big\|_1 + 0.2\,\big(1 - \mathrm{GIoU}_{3\text{D}}(b_{q_0}^{(v)}, \bar{b}^{(v)})\big)\Big)$$

2. **Which — 目标语义 Cosine 共识损失（$\mathcal{L}_{\text{sem}}$）**：
   先定义任意单位向量 $u \in \mathbb{S}^{63}$ 在当前视图 $v$ 上针对目标真值词元掩码 $M_{\text{tgt}}^{(v)}$ 的跨模态正目标对齐得分（使用与评测一致的对比温度 $\tau_c = 0.07$，严格在 $[0, 1]$ 有界）：
   $$c\big(u, T^{(v)}\big) = \sum_{j \in M_{\text{tgt}}^{(v)}} \mathrm{softmax}\!\left(\frac{\langle u,\, \text{proj\_tokens}_{\text{detach}}^{(v)} \rangle}{\tau_c}\right)_j \in [0, 1]$$
   以“共识原型 $\bar{u}$ 是否比学生当前 $u_{q_0,\text{stu}}^{(v)}$ 更好地对齐当前视图正目标词元”构造无梯度单侧 ReLU 门控，并拉近单位球面余弦距离：
   $$g_{\text{sem}}^{(v)} = \mathrm{ReLU}\!\Big(c(\bar{u}, T^{(v)}) - c(u_{q_0,\text{stu}}^{(v)}, T^{(v)})\Big).\mathrm{detach}()$$
   $$\mathcal{L}_{\text{sem}}^{(v)} = g_{\text{sem}}^{(v)} \cdot \Big(1 - \big\langle u_{q_0,\text{stu}}^{(v)},\, \bar{u} \big\rangle\Big)$$


### 3.3 为什么等变共识框 $\bar{b}$ 与语义原型 $\bar{u}$ 有效？
1. **共识框是模型“够得着”的平滑目标（抗标注噪声）**：ScanNet 的 GT 框是从实例点云提取的轴对齐外接框，容易受到扫描残缺、离群点和分割边缘误差的影响。用含噪 GT 持续硬拉，容易迫使学生拟合从特征中本不可观测的标注噪声；而 EMA 教师预测落在模型可表达的几何流形内，监督信号更平滑，并隐含框边界的不确定性信息。
2. **显式压低视角敏感方差与表达偏差**：学生在两个对称视图上被单向门控拉向同一个物理 3D 框 $\bar{b}^{(0)} / \bar{b}^{(1)}$ 与不变单位原型 $\bar{u}$，直接惩罚模型对观测朝向与合法同义改写的敏感性，同时通过客观真值单侧门控保证绝对不把好视角拉坏。

### 3.4 与双视图对称 KL 及纯 EMA 权重平均的区别
- **对比双视图对称 KL**：直接在 `sem_cls_scores` 上拉齐两视图预测分布，会破坏 DETR 稀疏分类头的 `no_object` 校准，导致 Pos 分类头直接塌陷（Pos@0.25 跌至 `14.66%`）。
- **对比纯 EMA 权重平均**：权重平均只是给参数“防抖”，模型每次依然只看单一视角，无法利用另一视角的纠偏信息；而共识 EMA 让教师同时观察两个对称视图，按 Margin 定权取长补短，将跨视角互补优势提前蒸馏到单次前向推理中。


## 五、实验结果与 Baseline 对比（ScanRefer Val）

在 ScanRefer 验证集（9,508 样本，其中 Unique 1,419 条占 14.92%、Multiple 8,089 条占 85.08%）上，所有模型均采用**标准单视图前向推理**（零额外推理开销）。下表数值均为百分比（%），括号内为相对官方 Baseline（`PV-Ground_ScanRefer_single.pth`）的百分点变化。


## 五、实验结果与 Baseline 对比（ScanRefer Val）

在 ScanRefer 验证集（9,508 样本）上，所有模型均采用**单视图前向推理**（零额外推理开销）。下表数值均为百分比（%），括号内为相对官方 Baseline（`PV-Ground_ScanRefer_single.pth`）的百分点提升（按原始 5 位小数作差后四舍五入）。

### 5.1 3D 视觉定位结果（Pos Top-1）

| 方法 / 实验 | Pos@0.25 | Pos@0.50 | Unique@0.25 | Unique@0.50 | Multi@0.25 | Multi@0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`PV-Ground_ScanRefer_single.pth`) | 58.93 | 47.43 | 86.05 | 72.52 | 54.51 | 43.19 |
| **Step-1** | 59.75 | 48.98  | 87.65| 74.62  | 54.56  | 44.21 |
| **双视图KL** | 14.66 | 12.54  | -- | -- | --  | -- |
| **EMA 权重平均** | 59.23 | 48.56  | 87.05 | 74.22  | 54.10  | 43.89 |
| **Ours** | **61.05(+2.12)**  | **50.66(+3.23)**  | **88.79(+2.75)** | **77.17(+4.65)** | **56.19(+1.68)**  | **46.01(+2.82)** |

### 5.2 NR3D 验证集 3D 视觉定位结果（Top-1）

在 NR3D 验证集（7,899 样本，100% 含同类干扰物 / Multiple）上采用单视图前向推理，合并展示整体定位指标（Pos Top-1）与 3D Box 细分子集：

| 方法 | Pos@0.25 | Pos@0.50 | Easy@0.25 | Easy@0.50 | Hard@0.25 | Hard@0.50 | VD@0.25 | VD@0.50 | VID@0.25 | VID@0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PV-Ground (`PV-Ground_NR3D_single.pth`) | 50.91 | 38.09 | 55.09 | 40.73 | 47.29 | 35.97 | 48.24 | 35.10 | 52.65 | 39.97 |
| **Ours** | **52.62(+1.72)** | **40.42(+2.33)** | **56.52(+1.43)** | **42.51(+1.78)** | **48.84(+1.55)** | **38.35(+2.38)** | **50.25(+2.00)** | **37.40(+2.30)** | **53.87(+1.23)** | **41.94(+1.97)** |

*(注：括号内为相对 `PV-Ground` Baseline 按原始 5 位小数作差四舍五入后的百分点提升；同时 `Ours` 的 Pos Top-5 与 Top-10 召回同步提升 `+3.23% ~ +3.52%`。)*

### 5.3 定性可视化对比（手性词互换 + 场景镜像）

下图展示 NR3D 验证集复杂场景（`scene0231_00`、`scene0643_00`）在手性方位词互换（`left ↔ right`）与场景水平镜像（$x \to -x$）前后的预测对比：原始场景下 `PV-Ground` 与 `Ours` 均准确命中目标；镜像后 `PV-Ground` 偏移至同类干扰物，而 `Ours` 保持稳定的对称等变定位。

![手性词互换与场景镜像定性对比](assets/chirality_comparison.png)


**共识框为什么有效**
共识框是模型“够得着”的目标（定位蒸馏的经典结论）

第一，ScanNet 的 GT 框是从实例点云取的轴对齐外接框，会受扫描残缺、离群点和分割标错的点影响。
用 GT 做目标，学生会被持续拉向这些从特征里学不出来的标注噪声。
教师预测落在模型能表达的范围内，监督信号更平滑，而且带有“框边界哪里不确定”的信息。这和检测领域的定位蒸馏（如 LD）、mean teacher 回归里观察到的现象一致。
第二，会将跟视角相关的误差平均掉。学生在两个视图上被拉向同一个物理框，相当于直接惩罚模型对视角的敏感性，压低的是方差

**一句话总结**：纯 EMA 权重平均只是**“让同一个考生的发挥稳一点”**；共识 EMA 共识蒸馏是**“让考生从两个角度各做一遍卷子，挑更靠谱的那份整理成错题本，专门补齐弱视角的短板”**。


ScanRefer contains 51,583 manually annotated descriptions of 3D objects in indoor scenes (9,508 validation samples). The benchmark is divided into unique (no same-category distractors in the scene) and multiple (at least one same-category distractor present) subsets. Following the official evaluation protocol of BUTD-DETR, EDA, and PV-Ground—which determines distractors across all scene instances under the 18-class ScanNet taxonomy—the validation split comprises 14.9% unique (1,419) and 85.1% multiple (8,089) samples. We report Acc@0.25IoU and Acc@0.5IoU as the primary evaluation metrics.

