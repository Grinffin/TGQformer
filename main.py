import torch
import os
import argparse
import yaml
import argparse
import logging

# Initialize logging in a way that's friendly to distributed setups
def _is_main_process_env():
    rank_env = os.environ.get("RANK")
    if rank_env is None:
        return True
    try:
        return int(rank_env) == 0
    except ValueError:
        return True

if _is_main_process_env():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]
    )
else:
    logging.basicConfig(
        level=logging.WARNING,
        handlers=[logging.NullHandler()]
    )

logger = logging.getLogger(__name__)
logger.info("main.py logging initialized")

# from train import train_model
# from train_fp32_lora import train_model
# from inference import get_embeddings


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--mllm', action='store_true')

    parser.add_argument('--sku_pair_txt_path', type=str)
    parser.add_argument('--scheduler', type=str, default='cosine', help='learning rate scheduler type: linear, cosine')
    parser.add_argument('--model', type=str, default='dynaq')
    parser.add_argument('--late_fusion', action='store_true')
    parser.add_argument('--text_only', default=False, action='store_true')

    parser.add_argument('--use_lora', action='store_true') 
    parser.add_argument('--use_static_lora', action='store_true')
    parser.add_argument('--use_dynamic_lora', action='store_true')

    parser.add_argument('--lora_r', type=int)
    parser.add_argument('--lora_alpha', type=int)
    parser.add_argument('--lora_dropout', type=float)
    parser.add_argument('--num_query_tokens', type=int)
    
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--test_batch_size', type=int)
    parser.add_argument('--lr_qformer', type=float)
    parser.add_argument('--lr_llm', type=float)
    
    parser.add_argument('--eval', action='store_true', help='Run in eval mode')
    parser.add_argument('--model_path', type=str)

    parser.add_argument('--inference', action='store_true', help='Inference embeddings')
    # Output directory / checkpoint save configuration
    parser.add_argument('--output_dir', type=str, help='checkpoint save dir')
    # ...more args
    parser.add_argument('--eval_ckpt_path', type=str, default=None)
    parser.add_argument('--eval_datasets', type=str, nargs='+', help='Specify datasets to evaluate, e.g. --eval_datasets 10700 10703')

    parser.add_argument('--fsdp', action='store_true', help='Use FSDP for distributed training')
    parser.add_argument('--accelerate', action='store_true', help='Use Accelerate for distributed training')
    args = parser.parse_args()
    logger.info("Args parsed: %s", vars(args))
    return args

def load_config(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    logger.info("Config loaded: %s", path)
    return cfg

def run(rank, world_size, config, args):
    # Support both Accelerate/DeepSpeed launches and plain single-node runs
    world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
    try:
        rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    except ValueError:
        rank = 0
    # if args.inference:
    #     logger.info("Entering inference mode | rank=%s world_size=%s", rank, world_size)
    #     get_embeddings(rank, world_size, config, args)
    #     return
    if args.eval:
        logger.info("Entering evaluation mode | rank=%s world_size=%s", rank, world_size)
        if not args.eval_ckpt_path:
            raise ValueError("--eval requires --eval_ckpt_path to be specified")
        if args.mllm:
            from train_mllm import train_model
        else:
            if args.model == "notellm" or args.model == "dynaqc3v2" or args.model == "InstrcutBLIP":
                from train_dynaq_c3 import train_model
            else:
                from train_v1 import train_model
        train_model(rank, world_size, config, args)
        return
    logger.info("Entering training mode | rank=%s world_size=%s", rank, world_size)
    if args.mllm:
        from train_mllm import train_model
    else:
        if args.model == "notellm" or args.model == "dynaqc3v2" or args.model == "InstrcutBLIP":
            from train_dynaq_c3 import train_model
        else:
            from train_v1 import train_model
    train_model(rank, world_size, config, args)

if __name__ == '__main__':
    args = parse_args()
    config = load_config(args.config)
    # Override config file parameters
    if args.fsdp is not None:
        config['fsdp'] = args.fsdp
    if args.accelerate is not None:
        config['accelerate'] = args.accelerate
    if args.use_lora is not None:
        config['use_lora'] = args.use_lora
    if args.use_static_lora is not None:
        config['use_static_lora'] = args.use_static_lora
    if args.use_dynamic_lora is not None:
        config['use_dynamic_lora'] = args.use_dynamic_lora 
    
    if args.lora_r is not None:
        config['lora_r'] = args.lora_r
    if args.lora_alpha is not None:
        config['lora_alpha'] = args.lora_alpha
    if args.lora_dropout is not None:
        config['lora_dropout'] = args.lora_dropout
    if args.num_query_tokens is not None:
        config['num_query_tokens'] = args.num_query_tokens
        
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    if args.test_batch_size is not None:
        config['test_batch_size'] = args.test_batch_size
    if args.lr_qformer is not None:
        config['lr_qformer'] = args.lr_qformer
    if args.lr_llm is not None:
        config['lr_llm'] = args.lr_llm
    if args.output_dir is not None:
        config['output_dir'] = args.output_dir
    if args.eval_datasets is not None:
        config['eval_datasets'] = args.eval_datasets
        
    world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
    try:
        rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    except ValueError:
        rank = 0
    logger.info("lora_r=%s, lora_alpha=%s, lora_dropout=%s, num_query_tokens=%s", config.get('lora_r'), config.get('lora_alpha'), config.get('lora_dropout'), config.get('num_query_tokens'))
    logger.info("Startup complete | LOCAL_RANK=%s WORLD_SIZE=%s", rank, world_size)
    run(rank, world_size, config, args)