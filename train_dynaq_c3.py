# Import required models here
from model.multimodal_dynaq_cate import MODEL_REGISTRY, create_model #, LateFusionWrapper
# from data.dataset import MyDataset, my_collate_fn # import at initialization time
from data.dataset import EvalDataset, my_eval_collate_fn
from utils.distributed import setup, cleanup, info_nce_loss_global_optimized

import torch
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import functools
from tqdm import tqdm
# from pyspark.sql import SparkSession
import os
import random
import logging

import transformers

from typing import Dict, List, Iterable, Tuple
import json
import time
from datetime import timedelta
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
import torchvision
from torchvision.utils import save_image
from tqdm import tqdm

logger = logging.getLogger(__name__)

@torch.no_grad()
def evaluate_gallery_pairs(model, gallery_csv, pairs_csv, processor, device, 
                          batch_size_gallery=64, topk_list=[1,2,5], cate_dict=None):
    """
    Compute Recall@K (Hit Rate @ K).
    topk_list: list of K values to evaluate, e.g. [1, 5, 10]
    """
    model.eval()
    from data.dataset_withcate import EvalDataset_with_cate, my_eval_collate_fn_with_cate

    # ==========================
    # 1. Gallery Extraction
    # ==========================
    gallery_ds = EvalDataset_with_cate(gallery_csv, dict=cate_dict, mode='gallery')
    gallery_loader = DataLoader(
        gallery_ds,
        batch_size=batch_size_gallery,
        shuffle=False,
        collate_fn=functools.partial(my_eval_collate_fn_with_cate, processor=processor, text_only=False),
        num_workers=4, 
        pin_memory=True
    )

    all_gallery_vecs = []
    all_gallery_skus = []

    for batch in tqdm(gallery_loader, desc="Extracting Gallery"):
        if batch is None: continue
        
        image_inputs = batch['item_image_inputs'].to(device)
        text_inputs = batch['item_text_fields']
        sku_ids = text_inputs['sku_id']
        
        outs = model(image_inputs.pixel_values, text_inputs, infer=True)
        repr = outs['multimodal_representations']
        
        all_gallery_vecs.append(repr.detach().cpu())
        all_gallery_skus.extend(sku_ids)

    if len(all_gallery_vecs) == 0:
        return None

    # Concatenate matrices
    gallery_matrix = torch.cat(all_gallery_vecs, dim=0)  # [N, D]
    gallery_matrix = F.normalize(gallery_matrix, p=2, dim=1).to(device)  # move back to GPU

    # Build SKU -> Index mapping for faster lookup
    # This avoids expensive repeated string comparisons over large galleries
    gallery_sku_to_idx = {str(sku).strip(): i for i, sku in enumerate(all_gallery_skus)}

    # ==========================
    # 2. Pairs Evaluation (Recall@K)
    # ==========================
    pairs_ds = EvalDataset_with_cate(pairs_csv,  dict=cate_dict, mode='pairs')
    pairs_loader = DataLoader(
        pairs_ds,
        batch_size=32,
        shuffle=False,
        collate_fn=lambda b, processor=None, text_only=False: {
            'left_imgs': [item['left']['img'] for item in b],
            'left_texts': [item['left'] for item in b],
            'right_skus': [str(item.get('right_sku','')).strip() for item in b]
        },
        num_workers=2, 
        pin_memory=True
    )

    # Initialize counters
    hits_count = {k: 0 for k in topk_list}
    total = 0
    max_k = max(topk_list) # only compute top max_k results

    for batch in tqdm(pairs_loader, desc="Evaluating Recall@K"):
        left_imgs = batch['left_imgs']
        left_raw_texts = batch['left_texts']
        right_skus = batch['right_skus']

        # Batch Inputs
        proc = processor(images=left_imgs, return_tensors='pt')
        image_inputs = proc.to(device)
        
        left_text_fields = {}
        if len(left_raw_texts) > 0:
            for k in ['text','sku_id','sku_name','brand_name','cate1','cate2','cate3','cate1_id','cate2_id','cate3_id']:
                if k in left_raw_texts[0]:
                    left_text_fields[k] = [x[k] for x in left_raw_texts]

        # Inference
        outs = model(image_inputs.pixel_values, left_text_fields, infer=True)
        left_vec = outs['multimodal_representations']
        left_vec = F.normalize(left_vec, p=2, dim=1)

        # Similarity computation [B, N]
        sims = left_vec @ gallery_matrix.t()
        
        # Key: directly take the top max_k most similar indices
        # values, indices = torch.topk(...)
        _, top_indices = sims.topk(k=max_k, dim=1) # [B, max_k]
        top_indices = top_indices.cpu().numpy()

        # Count hit statistics
        for i in range(len(right_skus)):
            gt_sku = right_skus[i]
            
            # 1. Find the ground-truth index in the gallery
            if gt_sku not in gallery_sku_to_idx:
                # This should not normally happen (pairs should be in gallery), but guard defensively
                total += 1
                continue
                
            gt_idx = gallery_sku_to_idx[gt_sku]
            
            # 2. Check whether this index appears in the predicted top-K
            # Get the predicted top max_k indices for current sample
            pred_indices = top_indices[i] # array of shape (max_k,)
            
            # Check if the ground-truth index is in the predicted top-K and its rank
            # np.where returns a tuple; index is at [0][0]
            try:
                # list.index may be slower in general, but with small max_k (e.g., 10 or 50) it's fine
                rank = list(pred_indices).index(gt_idx) + 1 # rank is 1-based
            except ValueError:
                rank = float('inf') # not found within top max_k

            # 3. Update counters for each K
            for k in topk_list:
                if rank <= k:
                    hits_count[k] += 1
            
            total += 1

    # Compute final metrics
    results = {}
    log_str = "Evaluate Result: "
    for k in topk_list:
        acc = hits_count[k] / total if total > 0 else 0.0
        results[f'R@{k}'] = acc
        log_str += f"R@{k}={acc:.4f} "
    
    logger.info(log_str)
    
    # Free CUDA memory
    del gallery_matrix
    torch.cuda.empty_cache()

    # Compatible with previous return format: return R@1 as primary metric, or the full dict
    results['top1'] = results[f'R@{topk_list[0]}']  # default: use the first K as the main metric
    return results


@torch.no_grad()
def _unnormalize_pixels(pixels: torch.Tensor, processor) -> torch.Tensor:
    """
    Un-normalize pixel tensors processed by the processor back to [0,1].
    Input: [B,3,H,W]
    Output: [B,3,H,W]
    """
    try:
        ip = getattr(processor, 'image_processor', None)
        mean = torch.tensor(ip.image_mean, device=pixels.device).view(1, 3, 1, 1)
        std = torch.tensor(ip.image_std, device=pixels.device).view(1, 3, 1, 1)
    except Exception:
        # Fallback to default CLIP mean/std
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=pixels.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=pixels.device).view(1, 3, 1, 1)
    imgs = pixels * std + mean
    imgs = imgs.clamp(0, 1)
    return imgs

# TODO: currently only supports dynaq visualization
@torch.no_grad()
def visualize_query_attention(model, eval_loader, device_forward, save_dir: str, max_batches: int = 2, max_queries_each: int = 4, attn_layer: int = -1):
    """
    Visualize cross-attention from queries for the first few batches of an eval dataset.
    - Save heatmaps for learnable queries and text-initialized queries separately.
    - For each image save up to `max_queries_each` query heatmaps.
    Output images are written to `save_dir`.
    """
    if plt is None:
        logger.warning("matplotlib is not installed, skipping attention visualization")
        return
    os.makedirs(save_dir, exist_ok=True)
    # Only supports models with QFormer cross-attention outputs (e.g., dynaq/dynaqCoRA)
    if not hasattr(model, 'encode_image') or not hasattr(model, 'query_tokens'):
        logger.warning("Model does not support cross-attention visualization, skipping")
        return
    model.eval()
    processed = 0

    for batch in eval_loader:
        if batch is None:
            continue
        image_inputs = batch['item_image_inputs'].to(device_forward)
        text_inputs = batch['item_text_fields']
        sku_ids = text_inputs.get('sku_id', None)

        outs = model(
            image_inputs.pixel_values,
            text_inputs,
            return_attn=True,
            attn_layer=attn_layer,
        )
        # [B,Q,K], K=patches, grid x grid
        attn = outs['query_cross_attn']
        query_mask = outs['query_mask']   # [B, Q_all]
        num_learnable = outs['num_learnable_queries']
        grid = int(outs['patch_grid'])
        if grid <= 0:
            continue

        B, Q, K = attn.shape
        H, W = image_inputs.pixel_values.shape[-2:]
        # Un-normalize pixels for visualization
        imgs = _unnormalize_pixels(image_inputs.pixel_values, processor=model.processor).cpu()

        # Process per-sample
        for b in range(B):
            # valid query mask
            qmask = query_mask[b].bool().cpu()
            # Keep only valid queries
            attn_b = attn[b][qmask]  # [Qeff, K]
            # Split into two query types
            qeff = attn_b.shape[0]
            n_learnable_eff = min(max(num_learnable, 0), qeff)
            # print(f"Sample {b} valid queries {qeff}, learnable queries {n_learnable_eff}")
            learnable_attn = attn_b[:n_learnable_eff]
            text_attn = attn_b[n_learnable_eff:]

            def save_group(attn_group: torch.Tensor, group_name: str):
                qn = min(attn_group.size(0), max_queries_each)
                for qi in range(qn):
                    a = attn_group[qi]  # [K]
                    amap = a.view(1, 1, grid, grid)
                    amap = torch.nn.functional.interpolate(amap, size=(H, W), mode='bilinear', align_corners=False)[0, 0]
                    amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-6)
                    # Generate pseudocolor heatmap (matplotlib)
                    plt.figure(figsize=(4, 4))
                    plt.axis('off')
                    plt.imshow(imgs[b].permute(1, 2, 0).numpy())
                    plt.imshow(amap.cpu().numpy(), cmap='jet', alpha=0.45)
                    sku_str = str(sku_ids[b]) if isinstance(sku_ids, list) else str(b)
                    fname = f"sku_{sku_str}_b{processed}_q{qi}_{group_name}.png"
                    fpath = os.path.join(save_dir, fname)
                    plt.savefig(fpath, bbox_inches='tight', pad_inches=0)
                    plt.close()

            def save_group_ensemble(attn_group: torch.Tensor, group_name: str):
                """Save the averaged attention heatmap for a group of queries"""
                if attn_group.numel() == 0:
                    return
                # Average attention across all queries
                ensemble_attn = attn_group.mean(dim=0)  # [K]
                amap = ensemble_attn.view(1, 1, grid, grid)
                amap = torch.nn.functional.interpolate(amap, size=(H, W), mode='bilinear', align_corners=False)[0, 0]
                amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-6)
                
                # Generate overall heatmap
                plt.figure(figsize=(4, 4))
                plt.axis('off')
                plt.imshow(imgs[b].permute(1, 2, 0).numpy())
                plt.imshow(amap.cpu().numpy(), cmap='jet', alpha=0.45)
                sku_str = str(sku_ids[b]) if isinstance(sku_ids, list) else str(b)
                fname = f"sku_{sku_str}_b{processed}_ensemble_{group_name}.png"
                fpath = os.path.join(save_dir, fname)
                plt.savefig(fpath, bbox_inches='tight', pad_inches=0)
                plt.close()

            # Save individual query attention heatmaps
            if learnable_attn.numel() > 0:
                # print(learnable_attn.numel()) # 588
                save_group(learnable_attn, 'learnable')
                save_group_ensemble(learnable_attn, 'learnable')
            if text_attn.numel() > 0:
                # print(text_attn.numel()) # >588, ~1k+
                save_group(text_attn, 'text')
                save_group_ensemble(text_attn, 'text')

            processed += 1
        if processed >= max_batches * eval_loader.batch_size:
            break

def get_attr(module, name):
    # Compatible with DataParallel / DistributedDataParallel wrappers
    if hasattr(module, name):
        return getattr(module, name)
    elif hasattr(module, 'module') and hasattr(module.module, name):
        return getattr(module.module, name)
    else:
        return None

# 1. Helper: freeze LLM parameters
def freeze_llm(model):
    for param in model.module.llm.parameters():
        param.requires_grad = False

def unfreeze_llm(model, use_lora=False):
    llm = get_attr(model, 'llm')
    if use_lora:
        for name, param in llm.named_parameters():
            if 'lora' in name:
                param.requires_grad = True
    else:
        for name, param in llm.named_parameters():
            param.requires_grad = True

# 2. Helper to build optimizers (QFormer and LLM can have separate learning rates)
def build_optimizer_s1(model, lr_qformer=1e-4):
    decay, no_decay = [], []
    # QFormer
    qformer = get_attr(model, 'qformer')
    if qformer is not None:
        for name, param in qformer.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    # q_proj
    q_proj = get_attr(model, 'q_proj')
    if q_proj is not None:
        for name, param in q_proj.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    optimizer = AdamW([
        {"params": decay, "weight_decay": 1e-3, "lr": lr_qformer},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr_qformer}
    ], betas=(0.9, 0.999), eps=1e-8)
    return optimizer

def build_optimizer_s2(model, lr_qformer=1e-4, lr_llm=3e-5, use_lora=False):
    decay, no_decay, llm_decay, llm_no_decay = [], [], [], []
    
    # QFormer
    qformer = get_attr(model, 'qformer')
    if qformer is not None:
        for name, param in qformer.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    query_tokens = get_attr(model, 'query_tokens')
    if query_tokens is not None:
        if query_tokens.requires_grad:
            no_decay.append(query_tokens)

    # q_proj
    q_proj_object = get_attr(model, 'q_proj_object')
    if q_proj_object is not None:
        for name, param in q_proj_object.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    q_proj_texture = get_attr(model, 'q_proj_texture')
    if q_proj_texture is not None:
        for name, param in q_proj_texture.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    cate1_head = get_attr(model, 'cate1_head')
    if cate1_head is not None:
        for name, param in cate1_head.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    cate2_head = get_attr(model, 'cate2_head')
    if cate2_head is not None:
        for name, param in cate2_head.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    cate3_head = get_attr(model, 'cate3_head')
    if cate3_head is not None:
        for name, param in cate3_head.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    # conv
    conv = get_attr(model, 'conv')
    if conv is not None:
        for name, param in conv.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    # vision_proj
    vision_proj = get_attr(model, 'vision_proj')
    if vision_proj is not None:
        for name, param in vision_proj.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    # LLM
    llm = get_attr(model, 'llm')
    if use_lora:
        for name, param in llm.named_parameters():
            if param.requires_grad:
                llm_no_decay.append(param)
    else:
        for name, param in llm.named_parameters():
            if 'bias' in name or 'LayerNorm.weight' in name:
                llm_no_decay.append(param)
            else:
                llm_decay.append(param)

    # down
    image_proj = get_attr(model, 'image_proj')
    if image_proj is not None:
        for name, param in image_proj.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    mm_proj = get_attr(model, 'mm_proj')
    if mm_proj is not None:
        for name, param in mm_proj.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    #wrapper
    clip_proj = get_attr(model, 'clip_proj')
    if clip_proj is not None:
        for name, param in clip_proj.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    fusion_linear = get_attr(model, 'fusion_linear')
    if fusion_linear is not None:
        for name, param in fusion_linear.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    mm_fusion_linear = get_attr(model, 'mm_fusion_linear')
    if mm_fusion_linear is not None:
        for name, param in mm_fusion_linear.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    # gate modules (dynaqc3v2)
    gate_txt = get_attr(model, 'gate_txt')
    if gate_txt is not None:
        for name, param in gate_txt.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    gate_rnd = get_attr(model, 'gate_rnd')
    if gate_rnd is not None:
        for name, param in gate_rnd.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    # token-wise gate modules for current dynaqc3v2 implementation
    gate_txt_tok = get_attr(model, 'gate_txt_tok')
    if gate_txt_tok is not None:
        for name, param in gate_txt_tok.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)
    gate_rnd_tok = get_attr(model, 'gate_rnd_tok')
    if gate_rnd_tok is not None:
        for name, param in gate_rnd_tok.named_parameters():
            if not param.requires_grad:
                continue
            if 'bias' in name or 'LayerNorm.weight' in name:
                no_decay.append(param)
            else:
                decay.append(param)

    optimizer = AdamW([
        {"params": decay, "weight_decay": 1e-3, "lr": lr_qformer},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr_qformer},
        {"params": llm_decay, "weight_decay": 1e-3, "lr": lr_llm},
        {"params": llm_no_decay, "weight_decay": 0.0, "lr": lr_llm}
    ], betas=(0.9, 0.999), eps=1e-8)

    # Safety check: warn if any trainable params are accidentally omitted.
    opt_param_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
    missing_trainable = [
        n for n, p in model.named_parameters()
        if p.requires_grad and id(p) not in opt_param_ids
    ]
    if missing_trainable:
        preview = missing_trainable[:20]
        logger.warning(
            "Found %s trainable params not included in optimizer. sample=%s",
            len(missing_trainable),
            preview,
        )

    return optimizer

def train_one_epoch_dynaqc3(
    model, train_loader, optimizer, scheduler, device, epoch, total_epochs,
    train_sampler, log_interval=100, writer=None, global_epoch_offset=0,
    freeze_llm=False, args=None
):
    model.train()
    if freeze_llm:
        model.module.llm.eval()
    model.module.clip_model.eval()
    train_sampler.set_epoch(epoch)

    total_loss = 0.0
    loss_buffer = []
    lr_buffer = []
    total_steps = len(train_loader)

    for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}", disable=True)):
        if batch is None:
            continue
        left_image_inputs = batch['left_image_inputs'].to(device)
        left_text_inputs = batch['left_text_fields']
        right_image_inputs = batch['right_image_inputs'].to(device)
        right_text_inputs = batch['right_text_fields']
        domain = batch['domain']

        if epoch >= 1:
            left_outs = model(left_image_inputs.pixel_values, left_text_inputs, domain, infer=True)
            right_outs = model(right_image_inputs.pixel_values, right_text_inputs, domain, infer=True)
        else:
            left_outs = model(left_image_inputs.pixel_values, left_text_inputs, domain)
            right_outs = model(right_image_inputs.pixel_values, right_text_inputs, domain)
        left_fused_image_repr = left_outs['image_representations']
        left_fused_mm_repr = left_outs['multimodal_representations']
        right_fused_image_repr = right_outs['image_representations']
        right_fused_mm_repr = right_outs['multimodal_representations']
        if args.model == 'dynaqc3v2':
            left_cate1_logits = left_outs['cate1_logits']
            left_cate2_logits = left_outs['cate2_logits']
            left_cate3_logits = left_outs['cate3_logits']
            left_name_logits = left_outs['name_logits']
            right_cate1_logits = right_outs['cate1_logits']
            right_cate2_logits = right_outs['cate2_logits']
            right_cate3_logits = right_outs['cate3_logits']
            right_name_logits = right_outs['name_logits']

        # InfoNCE loss
        loss1 = info_nce_loss_global_optimized(left_fused_image_repr, right_fused_image_repr)
        loss2 = info_nce_loss_global_optimized(left_fused_mm_repr, right_fused_mm_repr)
        loss = (loss1 + loss2) / 2

        # 4. Compute classification losses (assume cate3_id is LongTensor, shape [B])
        if args.model == 'dynaqc3v2':
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = loss + 0.00*loss_fn(left_cate1_logits, torch.tensor(left_text_inputs['cate1_id'], dtype=torch.long).to(left_cate1_logits.device))
            loss = loss + 0.00*loss_fn(right_cate1_logits, torch.tensor(right_text_inputs['cate1_id'], dtype=torch.long).to(right_cate1_logits.device))
            loss = loss + 0.00*loss_fn(left_cate2_logits, torch.tensor(left_text_inputs['cate2_id'], dtype=torch.long).to(left_cate2_logits.device))
            loss = loss + 0.00*loss_fn(right_cate2_logits, torch.tensor(right_text_inputs['cate2_id'], dtype=torch.long).to(right_cate2_logits.device))
            loss = loss + 0.00*loss_fn(left_cate3_logits, torch.tensor(left_text_inputs['cate3_id'], dtype=torch.long).to(left_cate3_logits.device))
            loss = loss + 0.00*loss_fn(right_cate3_logits, torch.tensor(right_text_inputs['cate3_id'], dtype=torch.long).to(right_cate3_logits.device))
            loss = loss + 0.00*loss_fn(left_name_logits, torch.tensor(left_text_inputs['cate3_id'], dtype=torch.long).to(left_cate3_logits.device))
            loss = loss + 0.00*loss_fn(right_name_logits, torch.tensor(right_text_inputs['cate3_id'], dtype=torch.long).to(right_cate3_logits.device))
            loss = loss + 0.1*left_outs["loss_rr"] + 0.1*right_outs["loss_rr"]
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        loss_buffer.append(loss.item())
        current_lr = optimizer.param_groups[0]['lr']
        lr_buffer.append(current_lr)

        # Periodic logging
        if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == total_steps:
            avg_loss = sum(loss_buffer) / len(loss_buffer)
            avg_lr = sum(lr_buffer) / len(lr_buffer)
            msg = (f"Step {batch_idx + 1}/{total_steps} | "
                   f"Avg Loss (last {len(loss_buffer)}): {avg_loss:.4f} | "
                   f"Avg LR: {avg_lr:.6f}")
            if writer is not None:
                global_step = (global_epoch_offset + epoch) * total_steps + batch_idx
                writer.add_scalar('Train/Loss', avg_loss, global_step)
                writer.add_scalar('Train/LearningRate', avg_lr, global_step)
            tqdm.write(msg)
            loss_buffer.clear()
            lr_buffer.clear()
    return total_loss


# Currently not using scaler
def train_one_epoch(
    model_name, model, train_loader, optimizer, scheduler, device, epoch, total_epochs,
    train_sampler, scaler, log_interval=100, writer=None, global_epoch_offset=0,
    freeze_llm=False
):
    model.train()
    if freeze_llm:
        model.module.llm.eval()
    model.module.clip_model.eval()
    train_sampler.set_epoch(epoch)

    total_loss = 0.0
    loss_buffer = []
    lr_buffer = []
    total_steps = len(train_loader)
    start_time = time.time()

    for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}", disable=True)):
        if batch is None:
            continue
        left_image_inputs = batch['left_image_inputs'].to(device)
        left_text_inputs = batch['left_text_fields']
        right_image_inputs = batch['right_image_inputs'].to(device)
        right_text_inputs = batch['right_text_fields']

        # with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        if model_name == 'dynaqCoRA' or model_name == 'dynaqCoRAv2':
            # logger.info("dynaqCoRA")
            left_outs = model(left_image_inputs.pixel_values, left_text_inputs)
            right_outs = model(right_image_inputs.pixel_values, right_text_inputs)
            loss = info_nce_loss_global_optimized(left_outs['multimodal_representations'], right_outs['multimodal_representations'])
        else: 
            left_outs = model(left_image_inputs.pixel_values, left_text_inputs)
            right_outs = model(right_image_inputs.pixel_values, right_text_inputs)
            left_fused_image_repr = left_outs['image_representations']
            left_fused_mm_repr = left_outs['multimodal_representations']
            right_fused_image_repr = right_outs['image_representations']
            right_fused_mm_repr = right_outs['multimodal_representations']

            # InfoNCE loss for image and multimodal representations
            loss1 = info_nce_loss_global_optimized(left_fused_image_repr, right_fused_image_repr)
            loss2 = info_nce_loss_global_optimized(left_fused_mm_repr, right_fused_mm_repr)
            loss = (loss1 + loss2) / 2

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # scaler.scale(loss).backward()
        # scaler.unscale_(optimizer)
        # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # scaler.step(optimizer)
        # scaler.update()
        

        total_loss += loss.item()
        loss_buffer.append(loss.item())
        current_lr = optimizer.param_groups[0]['lr']
        lr_buffer.append(current_lr)

        # Periodic logging
        is_main_rank = (not dist.is_initialized()) or (dist.get_rank() == 0)
        
        if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == total_steps:
            elapsed_time = time.time() - start_time
            steps_per_sec = (batch_idx + 1) / elapsed_time
            remaining_steps = total_steps - (batch_idx + 1)
            eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
            
            avg_loss = sum(loss_buffer) / len(loss_buffer)
            avg_lr = sum(lr_buffer) / len(lr_buffer)

            if writer is not None:
                global_step = (global_epoch_offset + epoch) * total_steps + batch_idx
                writer.add_scalar('Train/Loss', avg_loss, global_step)
                writer.add_scalar('Train/LearningRate', avg_lr, global_step)
            
            # Only print messages on the main process
            if is_main_rank:
                msg = (f"Epoch {epoch+1}/{total_epochs} | "
                   f"Step {batch_idx + 1}/{total_steps} | "
                   f"Avg Loss: {avg_loss:.4f} | "
                   f"Avg LR: {avg_lr:.6f} | "
                   f"Speed: {steps_per_sec:.1f} steps/s | "
                   f"ETA: {timedelta(seconds=int(eta_seconds))}")
                # tqdm.write(msg)
                logger.info(msg)
            
            loss_buffer.clear()
            lr_buffer.clear()

        # Clear caches every 50 batches
        if batch_idx % 50 == 0:
            torch.cuda.empty_cache()
    return total_loss

# Legacy rank parsing removed. We only support gallery/pairs evaluation via
# `evaluate_gallery_pairs` which reads the gallery CSV and pairs CSV directly.

def train_model(rank, world_size, config, args):
    setup(rank, world_size)
    device = f"cuda:{rank}"
    logger.info("Distributed initialization complete | rank=%s world_size=%s device=%s", rank, world_size, device)

    SEED = 42
    transformers.set_seed(SEED)
    
    if rank == 0:
        # TODO: make this an absolute path
        tb_log_dir = os.path.join("/data/guoyufei/TGQformer/tb/logs", f"multimodal_{os.getpid()}")
        writer = SummaryWriter(log_dir=tb_log_dir)
        logger.info("TensorBoard writer created: %s", tb_log_dir)
    else:
        writer = None

    
    # Support merging multiple jsonl training datasets: match *_train_data_path with corresponding *_image_dir
    multi_train_datasets = []
    for key, path in config.items():
        if isinstance(key, str) and key.endswith('_train_data_path') and isinstance(path, str):
            prefix = key[:-len('_train_data_path')]
            img_key = f"{prefix}_image_dir"
            if img_key in config and isinstance(config[img_key], str):
                if args.model == 'notellm' or args.model == 'dynaqc3v2':
                    from data.dataset_withcate import MyDataset_with_cate
                    ds = MyDataset_with_cate(
                        dataset_path=path,
                        exist_image_dir=config[img_key],
                        max_samples=config.get('num_samples'),
                        text_only=False # args.text_only
                    )
                else:
                    from data.dataset import MyDataset
                    ds = MyDataset(
                        dataset_path=path,
                        exist_image_dir=config[img_key],
                        max_samples=config.get('num_samples'),
                        text_only=False # args.text_only
                    )
                logger.info("Loaded training sub-dataset %s | num_samples=%s", key, len(ds))
                multi_train_datasets.append(ds)

    if len(multi_train_datasets) > 1:
        # TODO: >0 seems incorrect; should likely be >1, but it doesn't affect behavior
        train_dataset = ConcatDataset(multi_train_datasets)
        logger.info("Merged training datasets | total_samples=%s", len(train_dataset))
    else:
        # Single-dataset mode: check for standard training data configuration
        if 'train_data_path' in config and 'image_dir' in config:
            if args.model == 'notellm' or args.model == 'dynaqc3v2':
                from data.dataset_withcate import MyDataset_with_cate
                train_dataset = MyDataset_with_cate(
                    dataset_path=config['train_data_path'], 
                    exist_image_dir=config['image_dir'], 
                    max_samples=config.get('num_samples'), 
                    text_only=False # args.text_only
                )
            else:
                from data.dataset import MyDataset
                train_dataset = MyDataset(
                    dataset_path=config['train_data_path'], 
                    exist_image_dir=config['image_dir'], 
                    max_samples=config.get('num_samples'), 
                    text_only=False # args.text_only
                )
            logger.info("Loaded single training dataset | num_samples=%s", len(train_dataset))
        else:
            # If none are configured, try the first found *_train_data_path with matching *_image_dir
            found_configs = []
            for key, path in config.items():
                if isinstance(key, str) and key.endswith('_train_data_path') and isinstance(path, str):
                    prefix = key[:-len('_train_data_path')]
                    img_key = f"{prefix}_image_dir"
                    if img_key in config and isinstance(config[img_key], str):
                        found_configs.append((prefix, path, config[img_key]))
            
            if found_configs:
                # Use the first found configuration
                prefix, data_path, img_dir = found_configs[0]
                if args.model == 'notellm' or args.model == 'dynaqc3v2':
                    from data.dataset_withcate import MyDataset_with_cate
                    train_dataset = MyDataset_with_cate(
                        dataset_path=data_path,
                        exist_image_dir=img_dir,
                        max_samples=config.get('num_samples'),
                        text_only=False # args.text_only
                    )
                else:
                    from data.dataset import MyDataset
                    train_dataset = MyDataset(
                        dataset_path=data_path,
                        exist_image_dir=img_dir,
                        max_samples=config.get('num_samples'),
                        text_only=False # args.text_only
                    )
                logger.info("Loaded training dataset using config %s | num_samples=%s", prefix, len(train_dataset))
            else:
                raise ValueError("No valid training data configuration found. Please set *_train_data_path and matching *_image_dir, or set train_data_path and image_dir in config.")
    
    # test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    # val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    # test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    logger.info("Data loading complete, creating model")
    # Load model
    model = create_model(args.model, config).to(device)
    logger.info("Model created: %s | late_fusion=%s", args.model, args.late_fusion)

    #calculate_model_flops(model, device)
    #exit(-1)

    # Single-GPU evaluation: load from specified checkpoint
    if getattr(args, 'eval_ckpt_path', None):
        ckpt_path = args.eval_ckpt_path
        # Load checkpoint file
        checkpoint = torch.load(ckpt_path, map_location=device)
        # Check if this is a LoRA-finetuned checkpoint
        if 'lora_save_path' in checkpoint:
            lora_path = checkpoint['lora_save_path']
            logger.info("Detected LoRA-finetuned model, loading LoRA weights: %s", lora_path)
            adapter_name = 'lll'
            adapter_loaded = False
            if hasattr(model.llm, 'load_adapter'):
                try:
                    model.llm.load_adapter(lora_path, adapter_name=adapter_name)
                    adapter_loaded = True
                except Exception as e:
                    logger.warning("load_adapter failed, attempting fallback: %s", e)
            if not adapter_loaded:
                try:
                    from peft import PeftModel
                    base_model = getattr(model.llm, 'base_model', model.llm)
                    model.llm = PeftModel.from_pretrained(base_model, lora_path, is_trainable=False)
                    adapter_loaded = True
                except Exception as e:
                    logger.error("PeftModel.from_pretrained failed to load: %s", e)
                    adapter_loaded = False
            if adapter_loaded:
                # Ensure the adapter is enabled and activated
                if hasattr(model.llm, 'set_adapter'):
                    model.llm.set_adapter(adapter_name)
                if hasattr(model.llm, 'enable_adapters'):
                    try:
                        model.llm.enable_adapters()
                    except ValueError:
                        # Some versions may raise when adapter is not registered; ignore
                        pass
                logger.info("LoRA weights loaded and activated")
            if 'non_lora_state_dict' in checkpoint:
                non_lora_state = checkpoint['non_lora_state_dict']
                model.load_state_dict(non_lora_state, strict=False)
                logger.info("Non-LoRA component weights loaded")
            else:
                logger.warning("Non-LoRA component weights not found; this may affect model performance")
        else:
            logger.info("Detected full-finetuned model, loading full weights")
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info("Model weights loaded")
        logger.info("Loading evaluation model weights: %s", ckpt_path)

    model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
    
    if args.model == 'notellm' or args.model == 'dynaqc3v2':
        from data.dataset_withcate import my_collate_fn_with_cate
        train_loader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=config['batch_size'],
            collate_fn=functools.partial(my_collate_fn_with_cate, processor=model.module.processor, text_only=args.text_only),
            num_workers=config['num_workers'], pin_memory=True
        )
    else:
        from data.dataset import my_collate_fn
        train_loader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=config['batch_size'],
            collate_fn=functools.partial(my_collate_fn, processor=model.module.processor, text_only=args.text_only, model=args.model),
            num_workers=config['num_workers'], pin_memory=True
        )

    
    if getattr(args, 'eval_ckpt_path', None):
        # Single-GPU evaluation: only supports gallery/pairs evaluation. If config contains gallery+pairs paths, run evaluation.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        gallery_path = (
            config.get('sku_embed_txt_path')
            or config.get('gallery_sku_embed_txt_path')
            or config.get('10700_sku_embed_txt_path')
        )
        pairs_path = (
            config.get('sku_pair_txt_path')
            or config.get('pairs_sku_pair_txt_path')
            or config.get('10700_sku_pair_txt_path')
        )
        if gallery_path and pairs_path:
            hit_res = evaluate_gallery_pairs(
                model.module,
                gallery_path,
                pairs_path,
                processor=model.module.processor,
                device=device,
                cate_dict=train_dataset.get_dict(),
                batch_size_gallery=config.get('test_batch_size', 512)
            )
            logger.info("Gallery evaluation result: %s", hit_res)
        else:
            logger.warning("No gallery/pairs config found for single-checkpoint evaluation. Skipping evaluation.")
        return
    
    first_stage_epochs = config['first_stage_epochs']
    second_stage_epochs = config['second_stage_epochs']
    total_epochs = first_stage_epochs + second_stage_epochs

    # Phase 1
    # freeze_llm(model)
    # model = DDP(model.module, device_ids=[rank], output_device=rank, find_unused_parameters=True)
    
    #optimizer = build_optimizer_s1(model, lr_qformer=config['lr_qformer'])
    #scheduler = get_linear_schedule_with_warmup(
    #    optimizer,
    #    num_warmup_steps=int(first_stage_epochs * len(train_loader) * 0.1),
    #    num_training_steps=first_stage_epochs * len(train_loader)
    #)

    output_dir = f"{config.get('output_dir', '/home/dept-algo-gp-offline-lm/majing.192/model_output')}/{args.model}"
    os.makedirs(output_dir, exist_ok=True)
    logger.info("output_dir: %s", output_dir)

    # Phase 2 [currently only Phase 2]
    unfreeze_llm(model, config['use_lora'])
    model = DDP(model.module, device_ids=[rank], output_device=rank)
    # model = DDP(model.module, device_ids=[rank], output_device=rank) # when using gate img/dynaq set find_unused_parameters=False
    optimizer = build_optimizer_s2(model, lr_qformer=config['lr_qformer'], lr_llm=config['lr_llm'], use_lora=config['use_lora'])  # QFormer and LLM can use separate learning rates
    if args.scheduler == 'linear':
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(second_stage_epochs * len(train_loader) * 0.1),
            num_training_steps=second_stage_epochs * len(train_loader)
        )
    elif args.scheduler == 'cosine':
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(second_stage_epochs * len(train_loader) * 0.1),
            num_training_steps=second_stage_epochs * len(train_loader)
        )
    
    for epoch in range(first_stage_epochs, total_epochs):
        if args.model == 'notellm' or args.model == 'dynaqc3v2':
            total_loss = train_one_epoch_dynaqc3(
                model, train_loader, optimizer, scheduler, device, epoch, total_epochs,
                train_sampler, 
                log_interval=100, writer=writer, global_epoch_offset=0, freeze_llm=False, args=args
            )
        else:
            total_loss = train_one_epoch(
                args.model, model, train_loader, optimizer, scheduler, device, epoch, total_epochs,
                train_sampler, None, 
                log_interval=100, writer=writer, global_epoch_offset=0, freeze_llm=False
            )
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        # After training, evaluate specified datasets with evaluate_v1
        # Read the list of datasets to evaluate from config
        eval_datasets = config.get('eval_datasets', ['10700'])  # default: evaluate only 10700
        eval_configs = []
        
        for dataset_name in eval_datasets:
            pair_key = f'{dataset_name}_sku_pair_txt_path'
            embed_key = f'{dataset_name}_sku_embed_txt_path'
            if pair_key in config and embed_key in config:
                eval_configs.append((dataset_name, config[pair_key], config[embed_key]))
                logger.info(f"Adding evaluation dataset: {dataset_name}")
            else:
                logger.warning(f"Configuration for dataset {dataset_name} is incomplete, skipping")
        
        if not eval_configs:
            logger.warning("No valid evaluation dataset configuration found")
            return
        
        all_results = {}
        
        for dataset_name, pair_txt_path, embed_txt_path in eval_configs:
            logger.info(f"Starting evaluation for dataset: {dataset_name}")

            # Key point 1: Let all GPUs synchronize here to avoid some finishing too early
            if dist.is_initialized():
                dist.barrier()

            # Initialize variables to avoid 'variable not defined' errors on Rank > 0
            hitrate_dict = None

            # Key point 2: Only let Rank 0 perform the evaluation work
            if rank == 0:
                logger.info(f"Starting evaluation for dataset: {dataset_name} (Only on Rank 0)")
                
                # If embed_txt_path looks like a gallery CSV
                if isinstance(embed_txt_path, str) and ('gallery' in os.path.basename(embed_txt_path)):
                    from data.dataset_withcate import EvalDataset_with_cate
                    
                    # Note: passing model.module is correct here because this is single-GPU inference; DDP gradient sync isn't needed
                    hit_res = evaluate_gallery_pairs(
                        model.module,  
                        embed_txt_path,
                        pair_txt_path,
                        processor=model.module.processor,
                        device=device,
                        cate_dict=train_dataset.get_dict(),
                        # Batch size can be larger here because only a single GPU is running and has exclusive memory
                        batch_size_gallery=config.get('test_batch_size', 64) 
                    )
                    hitrate_dict = { "HR@1": hit_res['R@1'], "HR@2": hit_res['R@2'], "HR@5": hit_res['R@5'] } if hit_res is not None else None
                else:
                    logger.warning("embed_txt_path is not a gallery CSV...")
                    hitrate_dict = None
                
                # Record results
                all_results[dataset_name] = hitrate_dict
                logger.info(f"Evaluation for dataset {dataset_name} completed")

            # Key point 3: Other ranks must wait here for Rank 0 to finish
            # Otherwise they may try to start the next epoch or exit, causing DDP to crash
            if dist.is_initialized():
                dist.barrier()
        
        # Save results and logs only on rank 0
        if rank == 0:
            # Save all results
            result_dir = f"{config.get('result_dir', '/data/guoyufei/TGQformer/model_output')}/{args.model}"
            os.makedirs(result_dir, exist_ok=True)
            logger.info("result_dir: %s", result_dir)
            
            # Save aggregated results (dump structured results dict)
            with open(os.path.join(result_dir, f"all_datasets_hitrate_epoch{epoch+1}.json"), "w", encoding='utf-8') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
            # 分别保存每个数据集的结果（原样保存）
            for dataset_name, hitrate_dict in all_results.items():
                with open(os.path.join(result_dir, f"{dataset_name}_hitrate_epoch{epoch+1}.json"), "w", encoding='utf-8') as f:
                    json.dump(hitrate_dict, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info("epoch %s/%s, total_loss=%.4f, all dataset evaluations completed", epoch+1, total_epochs, total_loss)
            save_path = os.path.join(output_dir, f"model_epoch{epoch+1}.pt")
            
            # 根据是否使用LoRA选择不同的保存方式
            if config.get('use_lora', False):
                # LoRA微调：分别保存LoRA权重和其他训练状态
                lora_save_path = os.path.join(output_dir, f"lora_weights_epoch{epoch+1}")
                model.module.llm.save_pretrained(lora_save_path)
                logger.info("LoRA weights saved to %s", lora_save_path)
                
                # 提取并保存非LoRA组件的权重（QFormer、投影层等）
                non_lora_state = {}
                for name, param in model.module.named_parameters():
                    # 排除LoRA相关的参数
                    if 'lora' not in name.lower() and param.requires_grad:
                        non_lora_state[name] = param.detach().cpu()
                
                # 保存训练状态（包含非LoRA组件权重）
                torch.save({
                    'epoch': epoch + 1,
                    'optimizer_state_dict': optimizer.state_dict(),
                    'total_loss': total_loss,
                    'lora_save_path': lora_save_path,  # 记录LoRA权重路径
                    'non_lora_state_dict': non_lora_state,  # 保存非LoRA组件权重
                }, save_path)
            else:
                # 全参数微调：保存完整模型状态
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'total_loss': total_loss,
                }, save_path)
            
            logger.info("Model saved to %s", save_path)

        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            
    if writer is not None:
        writer.close()
    cleanup()
