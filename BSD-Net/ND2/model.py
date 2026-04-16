import sys
import torch
import logging
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Union, Literal
from .utils import GNN, PositionalEncoding
from .GDExpr import GDExpr
import warnings

warnings.filterwarnings("ignore", message="Converting mask without torch.bool dtype to bool")
logger = logging.getLogger('ND2.Model')


class Encoder(nn.Module):
    def __init__(self, d_emb, dropout, d_data_feat, n_node_vars, n_edge_vars,
                 n_transformer_layers, n_GNN_layers, max_sample_num, split, **kwargs):
        super().__init__()
        self.d_emb = d_emb
        self.d_ff = d_emb * 4
        self.n_head = d_emb // 64
        self.dropout = dropout
        self.d_data_feat = d_data_feat
        self.max_node_vars_n = n_node_vars
        self.max_edge_vars_n = n_edge_vars
        self.n_transformer_layers = n_transformer_layers
        self.n_GNN_layers = n_GNN_layers
        self.max_sample_num = max_sample_num
        self.split = split

        self.GNN = GNN(self.d_emb,
                       self.n_GNN_layers,
                       self.max_node_vars_n * self.d_data_feat,
                       self.max_edge_vars_n * self.d_data_feat,
                       self.dropout)
        self.Transformer = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d_model=self.d_emb,
            nhead=self.n_head,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            batch_first=True
        ), self.n_transformer_layers)

    def forward(self, v_bits, e_bits, G, A, root_type, mask=None):
        v_bits = F.pad(v_bits, (0, 0, 0, self.max_node_vars_n - v_bits.shape[2]), value=0.)
        e_bits = F.pad(e_bits, (0, 0, 0, self.max_edge_vars_n - e_bits.shape[2]), value=0.)
        v_emb = v_bits.flatten(-2, -1)
        e_emb = e_bits.flatten(-2, -1)

        tmp = []
        if self.split:
            for n in range(v_bits.shape[0]):
                tmp.append(self.GNN(v_emb[(n,), ...], e_emb[(n,), ...], G, A))
            v_emb, e_emb = zip(*tmp)
            v_emb, e_emb = torch.concatenate(v_emb, axis=0), torch.concatenate(e_emb, axis=0)
        else:
            v_emb, e_emb = self.GNN(v_emb, e_emb, G, A)
        data_emb = v_emb if root_type == 'node' else e_emb
        if mask is not None:
            data_emb = data_emb[mask, :]
        else:
            data_emb = data_emb.flatten(0, 1)
        if data_emb.shape[0] > self.max_sample_num:
            data_emb = data_emb[torch.randperm(data_emb.shape[0])[:self.max_sample_num]]
        data_emb = self.Transformer(data_emb)
        return data_emb


class Decoder(nn.Module):
    def __init__(self, use_aux_input, n_words, d_emb, dropout,
                 n_transformer_layers, max_seq_len):
        super().__init__()
        self.use_aux_input = use_aux_input
        self.d_emb = d_emb
        self.d_ff = d_emb * 4
        self.n_head = d_emb // 64
        self.dropout = dropout
        self.n_words = n_words
        self.n_decoder_layers = n_transformer_layers
        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(self.n_words, self.d_emb)
        self.index_embedding = nn.Embedding(self.max_seq_len, self.d_emb)
        self.pe = PositionalEncoding(self.d_emb, self.dropout)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            d_model=self.d_emb,
            nhead=self.n_head,
            dim_feedforward=self.d_ff,
            batch_first=True,
            dropout=self.dropout
        ), self.n_decoder_layers)
        self.value_head = nn.Linear(self.d_emb, 1)

    def forward(self, data_emb, expr_ids, parents=None, types=None):
        expr_ids = F.pad(expr_ids, (1, 0), value=5)  # query_index
        expr_ids = F.pad(expr_ids, (1, 0), value=4)  # query_policy
        expr_ids = F.pad(expr_ids, (1, 0), value=3)  # query_value
        formula_emb = self.token_embedding(expr_ids)
        if self.use_aux_input and parents is not None:
            formula_emb[:, 3:, :] = formula_emb[:, 3:, :] + self.index_embedding(parents)
        if self.use_aux_input and types is not None:
            formula_emb[:, 3:, :] = formula_emb[:, 3:, :] + self.token_embedding(types)
        formula_emb[:, 3:, :] = self.pe(formula_emb[:, 3:, :])

        if data_emb.dim() == 2:
            data_emb = data_emb.unsqueeze(0).expand(expr_ids.shape[0], -1, -1)

        key_padding_mask = (expr_ids == 0)
        tgt_mask = torch.full((expr_ids.shape[1], expr_ids.shape[1]),
                              fill_value=False, device=expr_ids.device)
        tgt_mask[:, :3] = True
        tgt_mask[:3, :3].diagonal()[:] = False
        out = self.decoder(formula_emb, data_emb, tgt_mask=tgt_mask,
                           tgt_key_padding_mask=key_padding_mask)

        value = self.value_head(out[:, 0, :]).squeeze(-1)
        policy = F.linear(out[:, 1, :], self.token_embedding.weight)
        index = F.linear(out[:, 2, :], self.index_embedding.weight)
        return value, policy, index


class NDformer(nn.Module):
    def __init__(self,
                 d_emb=512,
                 dropout=0.1,
                 d_data_feat=16,
                 n_node_vars=6,
                 n_edge_vars=6,
                 n_transformer_encoder_layers=2,
                 n_GNN_layers=2,
                 max_sample_num=3000,
                 split=False,
                 use_aux_input=True,
                 n_words=60,
                 n_transformer_decoder_layers=2,
                 max_seq_len=100,
                 device='cpu'):
        super().__init__()
        self.encoder = Encoder(d_emb=d_emb,
                               dropout=dropout,
                               d_data_feat=d_data_feat,
                               n_node_vars=n_node_vars,
                               n_edge_vars=n_edge_vars,
                               n_transformer_layers=n_transformer_encoder_layers,
                               n_GNN_layers=n_GNN_layers,
                               max_sample_num=max_sample_num,
                               split=split)
        self.decoder = Decoder(use_aux_input=use_aux_input,
                               d_emb=d_emb,
                               dropout=dropout,
                               n_words=n_words,
                               n_transformer_layers=n_transformer_decoder_layers,
                               max_seq_len=max_seq_len)

        self.optimizer = None
        self.scheduler = None
        self.device = device
        self.to(self.device)

    def to(self, device):
        super().to(device)
        self.device = device
        return self

    def save(self, path, optimizer=None, scheduler=None):
        torch.save(dict(
            encoder=self.encoder.state_dict(),
            decoder=self.decoder.state_dict(),
            optimizer=optimizer.state_dict() if optimizer is not None else None,
            scheduler=scheduler.state_dict() if scheduler is not None else None,
        ), path)

    def load(self, path, optimizer=None, scheduler=None, weights_only=False):
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=weights_only)
        except ModuleNotFoundError:
            from io import BytesIO
            content = open(path, 'rb').read()
            content = content.replace(b'src', b'ND2')
            ckpt = torch.load(BytesIO(content), map_location=self.device, weights_only=weights_only)

        try:
            self.encoder.load_state_dict(ckpt['encoder'])
            self.decoder.load_state_dict(ckpt['decoder'])
            if optimizer is not None and ckpt.get('optimizer') is not None:
                optimizer.load_state_dict(ckpt['optimizer'])
            if scheduler is not None and ckpt.get('scheduler') is not None:
                scheduler.load_state_dict(ckpt['scheduler'])
        except Exception as e:
            logger.warning(f'Load checkpoint failed: {e}')