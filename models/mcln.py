"""Single-stage Multi-branch Collaborative Learning Network (MCLN).

This module keeps the official single-stage MCLN forward contract while using
the model components already available in this repository.  It intentionally
does not implement the BUTD/two-stage detected-box stream.
"""

import contextlib
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, RobertaTokenizerFast

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_POINTNET2_DIR = os.path.join(_REPO_ROOT, 'pointnet2')
if _POINTNET2_DIR not in sys.path:
    sys.path.insert(0, _POINTNET2_DIR)

from .backbones.pointnet2_backbone import Pointnet2Backbone
from .heads.mcln_attention import MultiheadAttention
from .heads.prediction_heads import ClsAgnosticPredictHead
from .heads.spatial_encoding import PositionEmbeddingLearned, calc_pairwise_locs
from .heads.transformer_layers import BiDecoderLayer, BiEncoder, BiEncoderLayer
from utils.scatter_util import scatter_mean
import pointnet2_utils


__all__ = ['MCLN']


def _fp32_ctx(device):
    """Disable AMP for PointNet++ CUDA operators that require float32."""
    if device.type == 'cuda':
        return torch.autocast(device_type='cuda', enabled=False)
    return contextlib.nullcontext()


class PointsObjClsModule(nn.Module):
    """Predict objectness logits for seed points."""

    def __init__(self, seed_feature_dim):
        super().__init__()
        self.conv1 = nn.Conv1d(seed_feature_dim, seed_feature_dim, 1)
        self.bn1 = nn.BatchNorm1d(seed_feature_dim)
        self.conv2 = nn.Conv1d(seed_feature_dim, seed_feature_dim, 1)
        self.bn2 = nn.BatchNorm1d(seed_feature_dim)
        self.conv3 = nn.Conv1d(seed_feature_dim, 1, 1)

    def forward(self, seed_features):
        net = F.relu(self.bn1(self.conv1(seed_features)))
        net = F.relu(self.bn2(self.conv2(net)))
        return self.conv3(net)


class GeneralSamplingModule(nn.Module):
    """Gather seed coordinates and features by sampled indices."""

    def forward(self, xyz, features, sample_inds):
        new_xyz = pointnet2_utils.gather_operation(
            xyz.transpose(1, 2).contiguous(), sample_inds
        ).transpose(1, 2).contiguous()
        new_features = pointnet2_utils.gather_operation(
            features, sample_inds
        ).contiguous()
        return new_xyz, new_features, sample_inds


class SWA(nn.Module):
    """Sliding-window attention used by the official MCLN text decoder."""

    def __init__(self, d_model=256, nhead=8, dropout=0.0):
        super().__init__()
        self.attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.nhead = nhead
        self._reset_parameters()

    def _reset_parameters(self):
        for param in self.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, source, query, attn_mask=None, pe=None):
        query = self.with_pos_embed(query, pe)
        batch_size = query.shape[1]
        key = value = source
        if attn_mask is not None:
            attn_mask = (
                attn_mask.unsqueeze(1)
                .repeat(1, self.nhead, 1, 1)
                .view(batch_size * self.nhead, query.shape[0], key.shape[0])
            )
            output, output_weight, src_weight = self.attn(
                query, key, value, key_padding_mask=None, attn_mask=attn_mask
            )
        else:
            output, output_weight, src_weight = self.attn(query, key, value)
        output = output + query
        return output.transpose(0, 1), output_weight, src_weight


class FFN(nn.Module):
    """Feed-forward block used after each SWA layer."""

    def __init__(self, d_model, hidden_dim, dropout=0.0, activation_fn='relu'):
        super().__init__()
        if activation_fn == 'relu':
            self.net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
                nn.Dropout(dropout),
            )
        elif activation_fn == 'gelu':
            self.net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, d_model),
                nn.Dropout(dropout),
            )
        else:
            raise ValueError(f'Unsupported activation: {activation_fn}')
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.net(x) + x)


class MCLN(nn.Module):
    """Official single-stage MCLN for training and inference.

    Expected inputs are ``point_clouds``, ``text`` and ``superpoint``.  The
    output dictionary follows the official MCLN/PV-Ground key convention so the
    existing Hungarian criterion and grounding evaluator can consume it.
    """

    def __init__(self, num_class=256, num_obj_class=485,
                 input_feature_dim=3, num_queries=256,
                 num_decoder_layers=6, self_position_embedding='loc_learned',
                 contrastive_align_loss=True, d_model=288, butd=False,
                 pointnet_ckpt=None, data_path=None, self_attend=True):
        super().__init__()

        if butd:
            raise ValueError(
                'This MCLN implementation is single-stage only; set butd=False.'
            )
        if num_decoder_layers < 1:
            raise ValueError('num_decoder_layers must be at least 1')
        if data_path is None:
            raise ValueError('data_path must point to the directory containing roberta-base/')

        self.num_queries = num_queries
        self.num_decoder_layers = num_decoder_layers
        self.self_position_embedding = self_position_embedding
        self.contrastive_align_loss = contrastive_align_loss
        self.butd = False

        self.out_norm = nn.LayerNorm(d_model)
        self.out_score = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1)
        )
        self.swa_layers = nn.ModuleList()
        self.swa_ffn_layers = nn.ModuleList()
        self.rel_encoder = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, d_model)
        )
        for _ in range(3):
            self.swa_layers.append(SWA(d_model, nhead=8, dropout=0.2))
            self.swa_ffn_layers.append(
                FFN(d_model, hidden_dim=128, dropout=0.2, activation_fn='relu')
            )

        self.backbone_net = Pointnet2Backbone(
            input_feature_dim=input_feature_dim, width=1
        )
        if input_feature_dim == 3 and pointnet_ckpt is not None:
            state = torch.load(
                pointnet_ckpt, map_location='cpu', weights_only=False
            )
            if isinstance(state, dict) and 'model' in state:
                state = state['model']
            state = {
                key[7:] if key.startswith('module.') else key: value
                for key, value in state.items()
            }
            if any(key.startswith('backbone_net.') for key in state):
                state = {
                    key[len('backbone_net.'):]: value
                    for key, value in state.items()
                    if key.startswith('backbone_net.')
                }
            target_sd = self.backbone_net.state_dict()
            filtered = {
                key: value
                for key, value in state.items()
                if key in target_sd
                and getattr(value, 'shape', None) == target_sd[key].shape
            }
            skipped = sum(
                1 for key, value in state.items()
                if key in target_sd
                and getattr(value, 'shape', None) != target_sd[key].shape
            )
            self.backbone_net.load_state_dict(filtered, strict=False)
            print(
                f"=> loaded PointNet++ backbone from '{pointnet_ckpt}' "
                f"({len(filtered)}/{len(target_sd)} matched, "
                f"{skipped} skipped shape mismatch)"
            )

        text_path = os.path.join(data_path, 'roberta-base')
        self.tokenizer = RobertaTokenizerFast.from_pretrained(
            text_path, local_files_only=True
        )
        self.text_encoder = RobertaModel.from_pretrained(
            text_path, local_files_only=True
        )
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        self.text_projector = nn.Sequential(
            nn.Linear(self.text_encoder.config.hidden_size, d_model),
            nn.LayerNorm(d_model, eps=1e-12),
            nn.Dropout(0.1),
        )

        self.pos_embed = PositionEmbeddingLearned(3, d_model)
        bi_layer = BiEncoderLayer(
            d_model, dropout=0.1, activation='relu', n_heads=8,
            dim_feedforward=256,
            self_attend_lang=self_attend, self_attend_vis=self_attend,
        )
        self.cross_encoder = BiEncoder(bi_layer, 3)

        self.x_mask = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model, 1),
        )
        self.x_query = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model * 2, 1),
            nn.ReLU(),
            nn.Conv1d(d_model * 2, d_model, 1),
        )
        self.super_grouper = pointnet2_utils.QueryAndGroup(
            radius=0.2, nsample=2, use_xyz=False, normalize_xyz=True
        )

        self.points_obj_cls = PointsObjClsModule(d_model)
        self.gsample_module = GeneralSamplingModule()
        self.decoder_query_proj = nn.Conv1d(d_model, d_model, kernel_size=1)

        self.proposal_head = ClsAgnosticPredictHead(
            num_class, 1, num_queries, d_model,
            objectness=False, heading=False, compute_sem_scores=True,
        )
        self.decoder = nn.ModuleList([
            BiDecoderLayer(
                d_model, n_heads=8, dim_feedforward=256, dropout=0.1,
                activation='relu',
                self_position_embedding=self_position_embedding,
            )
            for _ in range(self.num_decoder_layers)
        ])
        self.prediction_heads = nn.ModuleList([
            ClsAgnosticPredictHead(
                num_class, 1, num_queries, d_model,
                objectness=False, heading=False, compute_sem_scores=True,
            )
            for _ in range(self.num_decoder_layers)
        ])

        if contrastive_align_loss:
            self.contrastive_align_projection_image = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 64),
            )
            self.contrastive_align_projection_text = nn.Sequential(
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, d_model), nn.ReLU(),
                nn.Linear(d_model, 64),
            )

        self.init_bn_momentum()

    def _run_backbones(self, inputs):
        with _fp32_ctx(inputs['point_clouds'].device):
            end_points = self.backbone_net(
                inputs['point_clouds'], end_points={}
            )

        end_points['seed_inds'] = end_points['fp2_inds']
        end_points['seed_xyz'] = end_points['fp2_xyz']
        end_points['seed_features'] = end_points['fp2_features']

        tokenized = self.tokenizer(
            inputs['text'], padding='longest', return_tensors='pt',
            max_length=256, truncation=True,
        ).to(inputs['point_clouds'].device)
        encoded_text = self.text_encoder(**tokenized)
        text_feats = self.text_projector(encoded_text.last_hidden_state)
        text_padding_mask = tokenized.attention_mask.ne(1).bool()

        end_points['text_feats'] = text_feats
        end_points['text_attention_mask'] = text_padding_mask
        end_points['tokenized'] = tokenized
        return end_points

    def _generate_queries(self, xyz, features, end_points):
        points_obj_cls_logits = self.points_obj_cls(features)
        end_points['seeds_obj_cls_logits'] = points_obj_cls_logits

        sample_inds = torch.topk(
            torch.sigmoid(points_obj_cls_logits).squeeze(1),
            self.num_queries,
        )[1].int()
        query_xyz, query_features, sample_inds = self.gsample_module(
            xyz, features, sample_inds
        )

        end_points['query_points_xyz'] = query_xyz
        end_points['query_points_feature'] = query_features
        end_points['query_points_sample_inds'] = sample_inds
        return end_points

    @staticmethod
    def _seg_seeds_prediction(query, mask_feats, end_points, prefix=''):
        pred_mask_seeds = torch.einsum('bnd,bdm->bnm', query, mask_feats)
        end_points[f'{prefix}pred_mask_seeds'] = pred_mask_seeds
        return pred_mask_seeds

    @staticmethod
    def get_mask(query, mask_feats):
        pred_masks = torch.einsum('bnd,bmd->bnm', query, mask_feats)
        attn_masks = (pred_masks.sigmoid() < 0.5).bool()
        attn_masks[torch.where(
            attn_masks.sum(-1) == attn_masks.shape[-1]
        )] = False
        return pred_masks, attn_masks.detach()

    def prediction_head(self, query, superpoint_feats):
        query = self.out_norm(query)
        pred_scores = self.out_score(query)
        pred_masks, attn_masks = self.get_mask(query, superpoint_feats)
        return pred_scores, pred_masks, attn_masks

    def forward(self, inputs):
        required = ('point_clouds', 'text', 'superpoint')
        missing = [key for key in required if key not in inputs]
        if missing:
            raise KeyError(f'MCLN inputs missing: {missing}')

        end_points = self._run_backbones(inputs)
        points_xyz = end_points['fp2_xyz']
        points_features = end_points['fp2_features']
        text_feats = end_points['text_feats']
        text_padding_mask = end_points['text_attention_mask']
        end_points['coords'] = inputs['point_clouds'][..., 0:3].contiguous()
        end_points['num_vis_tokens'] = int(points_xyz.size(1))

        spatial_point_xyz = calc_pairwise_locs(points_xyz)
        points_features, text_feats = self.cross_encoder(
            vis_feats=points_features.transpose(1, 2).contiguous(),
            pos_feats=self.pos_embed(points_xyz).transpose(1, 2).contiguous(),
            padding_mask=torch.zeros(
                len(points_xyz), points_xyz.size(1),
                device=points_xyz.device, dtype=torch.bool,
            ),
            text_feats=text_feats,
            text_padding_mask=text_padding_mask,
            end_points=end_points,
            spatial_point_xyz=spatial_point_xyz,
        )
        points_features = points_features.transpose(1, 2).contiguous()
        end_points['text_memory'] = text_feats
        end_points['seed_features'] = points_features

        if self.contrastive_align_loss:
            end_points['proj_tokens'] = F.normalize(
                self.contrastive_align_projection_text(text_feats),
                p=2, dim=-1,
            )

        mask_feats = self.x_mask(points_features)
        superpoint = inputs['superpoint']
        end_points['superpoints'] = superpoint
        source_xyz = inputs['point_clouds'][..., 0:3].contiguous()
        super_features = []
        super_xyz_list = []
        with _fp32_ctx(source_xyz.device):
            for bs in range(source_xyz.shape[0]):
                super_xyz = scatter_mean(
                    source_xyz[bs], superpoint[bs], dim=0
                ).unsqueeze(0)
                super_xyz_list.append(super_xyz)
                grouped_feature, ball_idx = self.super_grouper(
                    points_xyz[bs].unsqueeze(0), super_xyz,
                    mask_feats[bs].float().unsqueeze(0),
                )
                grouped_xyz = points_xyz[bs][
                    ball_idx.long().squeeze(0)
                ].unsqueeze(0)
                rel_coord = grouped_xyz - super_xyz.unsqueeze(2)
                rel_feat = self.rel_encoder(rel_coord).permute(0, 3, 1, 2)
                grouped_feature = grouped_feature + rel_feat
                super_feature = F.max_pool2d(
                    grouped_feature,
                    kernel_size=[1, grouped_feature.size(3)],
                ).squeeze(-1).squeeze(0)
                super_features.append(super_feature)

        end_points = self._generate_queries(
            points_xyz, points_features, end_points
        )
        cluster_feature = end_points['query_points_feature']
        cluster_xyz = end_points['query_points_xyz']
        query = self.decoder_query_proj(cluster_feature)
        query = query.transpose(1, 2).contiguous()

        if self.contrastive_align_loss:
            end_points['proposal_proj_queries'] = F.normalize(
                self.contrastive_align_projection_image(query), p=2, dim=-1
            )

        proposal_center, proposal_size = self.proposal_head(
            cluster_feature, base_xyz=cluster_xyz,
            end_points=end_points, prefix='proposal_',
        )
        base_xyz = proposal_center.detach().clone()
        base_size = proposal_size.detach().clone()
        query_last = None
        prefix = 'last_'

        for layer_idx in range(self.num_decoder_layers):
            prefix = (
                'last_' if layer_idx == self.num_decoder_layers - 1
                else f'{layer_idx}head_'
            )
            if self.self_position_embedding == 'none':
                query_pos = None
            elif self.self_position_embedding == 'xyz_learned':
                query_pos = base_xyz
            elif self.self_position_embedding == 'loc_learned':
                query_pos = torch.cat([base_xyz, base_size], dim=-1)
            else:
                raise NotImplementedError(
                    f'Unsupported position embedding: {self.self_position_embedding}'
                )

            query = self.decoder[layer_idx](
                query, points_features.transpose(1, 2).contiguous(),
                text_feats, query_pos, None, text_padding_mask,
            )
            if self.contrastive_align_loss:
                end_points[f'{prefix}proj_queries'] = F.normalize(
                    self.contrastive_align_projection_image(query),
                    p=2, dim=-1,
                )

            base_xyz, base_size = self.prediction_heads[layer_idx](
                query.transpose(1, 2).contiguous(),
                base_xyz=cluster_xyz, end_points=end_points, prefix=prefix,
            )
            base_xyz = base_xyz.detach().clone()
            base_size = base_size.detach().clone()
            query_last = query

        query_last = self.x_query(
            query_last.transpose(1, 2)
        ).transpose(1, 2)

        text_query = text_feats
        prediction_masks = []
        sp_pred_masks = []
        adaptive_weight_lists = []
        for bs in range(query.shape[0]):
            bs_text_query = text_query[bs].unsqueeze(0)
            bs_super_features = super_features[bs].unsqueeze(0)
            _, _, attn_masks = self.prediction_head(
                bs_text_query, bs_super_features.transpose(1, 2)
            )
            for layer_idx in range(3):
                bs_text_query, _, src_weight = self.swa_layers[layer_idx](
                    bs_super_features.transpose(1, 2).transpose(0, 1),
                    bs_text_query.transpose(0, 1),
                    attn_mask=attn_masks,
                )
                bs_text_query = self.swa_ffn_layers[layer_idx](bs_text_query)
                _, _, attn_masks = self.prediction_head(
                    bs_text_query, bs_super_features.transpose(1, 2)
                )

            src_weight = src_weight.softmax(1)
            src_weight = torch.where(
                torch.isnan(src_weight), torch.zeros_like(src_weight), src_weight
            )
            q_score = (
                src_weight * ~text_padding_mask[bs].unsqueeze(-1)
            ).sum(-1)
            q_idx = q_score[0].argmax(dim=-1, keepdim=True)
            pred_scores, pred_masks, _ = self.prediction_head(
                bs_text_query[:, q_idx, :],
                bs_super_features.transpose(1, 2),
            )
            prediction_masks.append(
                pred_masks.expand(1, self.num_queries, pred_masks.shape[-1])
            )
            adaptive_weight_lists.append(torch.sigmoid(pred_scores.squeeze()))
            sp_pred_masks.append(self._seg_seeds_prediction(
                query_last[bs].unsqueeze(0), bs_super_features,
                end_points=end_points, prefix=prefix,
            ).squeeze(0))

        end_points['sp_last_pred_masks'] = sp_pred_masks
        end_points['last_pred_masks'] = prediction_masks
        end_points['adaptive_weights'] = adaptive_weight_lists
        end_points['super_xyz_list'] = super_xyz_list
        return end_points

    def init_bn_momentum(self):
        for module in self.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.momentum = 0.1
