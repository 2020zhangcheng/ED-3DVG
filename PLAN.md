1. 跑一个MCLN在SceneRefer数据集上的baseline，优化器参考MCLN源代码,不启用双视图共识
2. 挑选MCLN最强baseline，启用双视图共识，在SceneRefer上post-training 6 ep
3. 基于./data/PV-Ground_NR3D_single.pth，启用双视图共识，在NR3D上finetune 6 ep