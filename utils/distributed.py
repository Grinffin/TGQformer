import os

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather

from datetime import timedelta

def setup(rank, world_size):
    # NCCL is the recommended backend for NVIDIA GPUs
    os.environ['NCCL_BLOCKING_WAIT'] = '0'  # not to enforce timeout
    #'nccl' if dist.is_nccl_available() else 'gloo'
    dist.init_process_group('nccl',
                                timeout=timedelta(seconds=9000000), # was 1800000
                                rank=rank,
                                world_size=world_size)
    
def cleanup():
    dist.destroy_process_group()

def all_gather_tensor(tensor):
    """
    Gather tensors from all GPUs
    Args:
        tensor: [local_batch_size, dim]
    Returns:
        gathered_tensor: [world_size * local_batch_size, dim]
    """
    if not dist.is_initialized():
        return tensor
    
    return torch.cat(all_gather(tensor), dim=0)

def info_nce_loss_single(left, right, temperature=0.07, nce_threshold=0.99):
    """
    Compute one-sided InfoNCE loss (left -> right)
    """
    left = F.normalize(left, dim=-1)
    right = F.normalize(right, dim=-1)
    
    # Compute similarity matrix
    similarity_matrix_l2r = torch.matmul(left, right.t())  # [batch_size, batch_size] left to right
    # similarity_matrix_r2l = torch.matmul(right, left.t())  # [batch_size, batch_size] right to left
    
    logits_l2r = similarity_matrix_l2r / temperature
    # logits_r2l = similarity_matrix_r2l * self.logit_scale
    batch_size = left.size(0)
    device = left.device
    labels = torch.arange(batch_size, device=device)
        
    # Exclude potential false negatives with excessively high similarity
    mask_l2r = torch.ones((batch_size, batch_size), device=device, dtype=torch.bool)
    low_sim_mask_l2r = similarity_matrix_l2r < nce_threshold
    mask_l2r = low_sim_mask_l2r | mask_l2r
        
    # Set positions that cannot serve as negatives to -inf
    logits_l2r = logits_l2r.masked_fill(~mask_l2r, float('-inf'))
    loss_l2r = F.cross_entropy(logits_l2r, labels)
    return loss_l2r


def info_nce_loss_global_optimized_v0(left_local, right_local, temperature=0.07):
    """
    Optimized global InfoNCE loss to avoid gradient propagation issues
    """
    if not dist.is_initialized():
        return info_nce_loss(left_local, right_local, temperature)
    
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    local_batch_size = left_local.size(0)
    
    # Gather features from all GPUs
    left_global = all_gather_tensor(left_local)
    right_global = all_gather_tensor(right_local)
    
    # Normalize
    left_global = F.normalize(left_global, dim=-1)
    right_global = F.normalize(right_global, dim=-1)
    
    # Compute global similarity logits
    logits = torch.matmul(left_global, right_global.t()) / temperature
    
    # Only compute loss for samples local to this GPU
    start_idx = rank * local_batch_size
    end_idx = start_idx + local_batch_size
    
    local_logits = logits[start_idx:end_idx]  # [local_batch_size, global_batch_size]
    local_labels = torch.arange(start_idx, end_idx, device=left_local.device)

    # print(f"rank{rank}:local logits:{local_logits}, local_labels:{local_labels}")
    
    loss = F.cross_entropy(local_logits, local_labels)
    return loss
    
def info_nce_loss_global_optimized(left_local, right_local, temperature=0.07, nce_threshold=0.99):
    """
    Optimized global InfoNCE loss with masking of hard false negatives
    """
    if not dist.is_initialized():
        # TODO: single-GPU mode falls back to single-sided InfoNCE
        return info_nce_loss_single(left_local, right_local, temperature, nce_threshold)
    
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    local_batch_size = left_local.size(0)
    
    # Gather features from all ranks
    left_global = all_gather_tensor(left_local)
    right_global = all_gather_tensor(right_local)
    
    # Normalize
    left_global = F.normalize(left_global, dim=-1)
    right_global = F.normalize(right_global, dim=-1)
    
    # Compute global similarity matrix
    similarity_matrix = torch.matmul(left_global, right_global.t())  # [global_B, global_B] left to right
        
    logits = similarity_matrix / temperature
    # logits = torch.matmul(left_global, right_global.t()) / temperature
    
    # Compute loss only for the samples on this GPU
    start_idx = rank * local_batch_size
    end_idx = start_idx + local_batch_size
    
    local_logits = logits[start_idx:end_idx]  # [local_batch_size, global_batch_size]
    local_labels = torch.arange(start_idx, end_idx, device=left_local.device)

    # Exclude potential false negatives with very high similarity
    mask = torch.ones((local_batch_size, len(right_global)), device=left_local.device, dtype=torch.bool)
    local_similarity = similarity_matrix[start_idx:end_idx]  # [local_batch, global_B]
    low_sim_mask = local_similarity < nce_threshold
    mask = mask | low_sim_mask
    
    local_logits = local_logits.masked_fill(~mask, float('-inf'))

    # print(f"rank{rank}:local logits:{local_logits}, local_labels:{local_labels}")
    
    loss = F.cross_entropy(local_logits, local_labels)
    return loss

def save_checkpoint(model, save_dir, prefix, ckpt_num=None):
    if ckpt_num is not None:
        save_path = os.path.join(save_dir, f"{prefix}-{ckpt_num}.pth")
    else:
        save_path = os.path.join(save_dir, f"{prefix}.pth")

    state_dict = model.state_dict()
    torch.save(state_dict, save_path)