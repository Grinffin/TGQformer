## DynaQ C3 model implementation

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoTokenizer, AutoModel, ChineseCLIPModel, ChineseCLIPProcessor, CLIPModel, CLIPProcessor,
    Blip2QFormerConfig, Blip2QFormerModel
)

def centered_sigmoid(x):
    # 2*sigmoid(x)-1 in (-1,1)
    return 2.0 * torch.sigmoid(x) - 1.0

class NoteLLMModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        # Initialize CLIP vision encoder
        self.clip_model = CLIPModel.from_pretrained(config['clip_path'])
        self.processor = CLIPProcessor.from_pretrained(config['clip_path'])
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
            
        # Initialize QFormer
        self.qformer_config = Blip2QFormerConfig(
            vocab_size=0,
            num_hidden_layers=6,
            num_attention_heads=12,
            encoder_hidden_size=768,  # output dim of CLIP ViT-B/32
            hidden_size=768
        )
        self.qformer = Blip2QFormerModel(self.qformer_config)
        
        # Initialize Qwen tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(config['llm_path'], padding_side='right')
        self.llm = AutoModel.from_pretrained(config['llm_path'])

        # ==== LoRA configuration and wrapping ====
        if config['use_lora']:
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,  # Qwen is a causal language model
                r=config['lora_r'],
                lora_alpha=config['lora_alpha'],
                lora_dropout=config['lora_dropout'],
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]  # Targets depend on Qwen architecture
            )
            self.llm = get_peft_model(self.llm, lora_config)
        
        # Set number of query tokens
        self.num_query_tokens = config['num_query_tokens']
        self.query_tokens = nn.Parameter(torch.zeros(1, self.num_query_tokens, 768))
        torch.nn.init.normal_(self.query_tokens, std=0.02)
        
        # Projection: map QFormer outputs to LLM hidden size
        self.llm_hidden_size = self.llm.config.hidden_size
        self.vision_proj = nn.Linear(768, self.llm_hidden_size)

        # Project image and multimodal representations to 256-dim
        self.image_proj = nn.Linear(self.llm_hidden_size, 256)
        self.mm_proj = nn.Linear(self.llm_hidden_size, 256)
        
        # Add special tokens to tokenizer
        self.special_token_id = None
        if '<special_token>' not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_special_tokens({'additional_special_tokens': ['<special_token>']})
            if num_added > 0:
                self.llm.resize_token_embeddings(len(self.tokenizer))
            self.special_token_id = self.tokenizer.convert_tokens_to_ids('<special_token>')
        else:
            self.special_token_id = self.tokenizer.convert_tokens_to_ids('<special_token>')
        
        # Add image feature placeholder token
        if '<img_feature>' not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_special_tokens({'additional_special_tokens': ['<img_feature>']})
            if num_added > 0:
                self.llm.resize_token_embeddings(len(self.tokenizer))
            self.img_feature_token_id = self.tokenizer.convert_tokens_to_ids('<img_feature>')
        else:
            self.img_feature_token_id = self.tokenizer.convert_tokens_to_ids('<img_feature>')

        self._prepare_template_and_indices()
    
    def encode_image(self, image):
        # Encode image using CLIP
        with torch.no_grad():
            vision_outputs = self.clip_model.vision_model(
                pixel_values=image,
                output_hidden_states=True
            )
            image_embeds = vision_outputs.last_hidden_state[:, 1:, :]
            # image_embeds = self.clip_model.visual_projection(image_embeds)
            # Use CLIP's first token as clip_feature
            clip_feature = image_embeds[:, 0, :]  # [batch_size, hidden_size]

        
        # Process image features through QFormer
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            return_dict=True
        )
        
        # Obtain QFormer outputs and map to LLM hidden dimension
        image_features = query_outputs.last_hidden_state
        image_features = self.vision_proj(image_features)  # [batch_size, num_query_tokens, hidden_size]
        return image_features, clip_feature
    
    def _prepare_template_and_indices(self):
        # Prepare a single template and record special token indices
        dummy_text = "txt"
        template = f"Product image: <img_feature><special_token>. Product text: {dummy_text}"
        tokenized = self.tokenizer(
            template,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
        )
        input_ids = tokenized.input_ids[0]  # take first batch
        # record special token positions
        self.img_feature_index = (input_ids == self.img_feature_token_id).nonzero(as_tuple=True)[0].item()
        self.special_token_index = (input_ids == self.special_token_id).nonzero(as_tuple=True)[0].item()
        self.template_prefix = template.split("Product text:")[0]  # for convenient template concatenation

    def forward(self, images, text_inputs, domain=None, infer=False):
        image_features, clip_feature = self.encode_image(images)  # [B, num_query_tokens, H], [B, H]
        batch_size = image_features.shape[0]
        # Build templates for each input text
        templates = [
            f"{self.template_prefix}{text} represent the product with one token."
            for text in text_inputs["text"]
        ]
        tokenized = self.tokenizer(
            templates,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
        ).to(image_features.device)
        input_ids = tokenized.input_ids
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)

        # new sequence length
        num_query_tokens = image_features.shape[1]
        old_seq_len = inputs_embeds.size(1)
        new_seq_len = old_seq_len + num_query_tokens - 1  # -1 because we replace <img_feature>

        # Create new embeddings with batch operations
        new_inputs_embeds = torch.zeros(batch_size, new_seq_len, self.llm_hidden_size, device=inputs_embeds.device)
        new_attention_mask = torch.zeros(batch_size, new_seq_len, dtype=torch.long, device=tokenized.attention_mask.device)

        img_idx = self.img_feature_index
        spec_idx = self.special_token_index

        # Batch operations only, no for-loop
        # 1. copy tokens before <img_feature>
        new_inputs_embeds[:, :img_idx] = inputs_embeds[:, :img_idx]
        new_attention_mask[:, :img_idx] = tokenized.attention_mask[:, :img_idx]
        # 2. Insert image_features
        new_inputs_embeds[:, img_idx:img_idx+num_query_tokens] = image_features
        new_attention_mask[:, img_idx:img_idx+num_query_tokens] = 1
        
        # 3. Copy everything after <img_feature>
        new_inputs_embeds[:, img_idx+num_query_tokens:] = inputs_embeds[:, img_idx+1:]
        new_attention_mask[:, img_idx+num_query_tokens:] = tokenized.attention_mask[:, img_idx+1:]

        # Adjust special_token positions in batch (if original index > img_idx, shift by num_query_tokens-1)
        new_special_token_indices = torch.full((batch_size,), spec_idx, device=inputs_embeds.device)
        if spec_idx > img_idx:
            new_special_token_indices += num_query_tokens - 1
        
        # LLM
        outputs = self.llm(
            inputs_embeds=new_inputs_embeds,
            attention_mask=new_attention_mask,
            return_dict=True
        )

        last_hidden_states = outputs.last_hidden_state

        # Extract representation at the <special_token> position
        image_representations = last_hidden_states[torch.arange(batch_size), new_special_token_indices]

        # Extract the last token position
        sequence_lengths = new_attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        multimodal_representations = last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

        # Map to 256-dim via linear layers
        image_representations = self.image_proj(image_representations)
        multimodal_representations = self.mm_proj(multimodal_representations)
        
        return {
            'image_representations': image_representations,
            'multimodal_representations': multimodal_representations,
            'clip_features': clip_feature
        }

class DynaQwithC3LossModelV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.override_s_cate = config.get('override_s_cate', None)
        self.gate_alpha = float(config.get('gate_alpha', 0.5))
        
        # Initialize CLIP vision encoder
        self.clip_model = CLIPModel.from_pretrained(config['clip_path'])
        self.processor = CLIPProcessor.from_pretrained(config['clip_path'])
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False

        self.visual_proj = self.clip_model.visual_projection
        self.text_proj = self.clip_model.text_projection
            
        # Initialize QFormer
        self.qformer_config = Blip2QFormerConfig(
            vocab_size=0,
            num_hidden_layers=6,
            num_attention_heads=12,
            encoder_hidden_size=768,  # CLIP ViT-B/32 output dimension
            hidden_size=768
        )
        self.qformer = Blip2QFormerModel(self.qformer_config)
        
        # Initialize Qwen tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(config['llm_path'], padding_side='right',trust_remote_code=True)
        self.llm = AutoModel.from_pretrained(config['llm_path'])

        # ==== LoRA configuration and wrapping ====
        if config['use_lora']:
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,  # Qwen is a causal language model
                r=config['lora_r'],
                lora_alpha=config['lora_alpha'],
                lora_dropout=config['lora_dropout'],
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]  # Exact targets depend on the Qwen architecture
            )
            self.llm = get_peft_model(self.llm, lora_config)
        
        self.q_proj_object = nn.Linear(512, 768)
        # self.q_proj_texture = nn.Linear(768, 768)
        self.cate1_head = nn.Linear(1024, 20)
        self.cate2_head = nn.Linear(1024, 195)
        self.cate3_head = nn.Linear(1024, 766)
        #self.brand_head = nn.Linear(1024, 2820)
        # Set number of query tokens
        self.num_query_tokens = config['num_query_tokens']
        self.query_tokens = nn.Parameter(torch.zeros(1, self.num_query_tokens, 768))
        torch.nn.init.normal_(self.query_tokens, std=0.02)

        # 1D conv: create a simple average-pooling-like convolution layer
        self.conv = nn.Conv1d(
            in_channels=512,
            out_channels=512,
            kernel_size=5,
            stride=5,
            padding=0,
            bias=False,
            groups=512  # Use grouped convolution so each channel is convolved independently
        )
        
        # Initialize conv weights to average pooling (weights = 1/kernel_size)
        with torch.no_grad():
            self.conv.weight.fill_(1.0 / 5)
        
        # Projection: map QFormer outputs to LLM hidden size
        self.llm_hidden_size = self.llm.config.hidden_size
        self.vision_proj = nn.Linear(768, self.llm_hidden_size)

        # Project image and multimodal representations to 256-dim
        self.image_proj = nn.Linear(self.llm_hidden_size, 256)
        self.mm_proj = nn.Linear(self.llm_hidden_size, 256)
        
        # Add special tokens to the tokenizer
        self.special_token_id = None
        if '<special_token>' not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_special_tokens({'additional_special_tokens': ['<special_token>']})
            if num_added > 0:
                self.llm.resize_token_embeddings(len(self.tokenizer))
            self.special_token_id = self.tokenizer.convert_tokens_to_ids('<special_token>')
        else:
            self.special_token_id = self.tokenizer.convert_tokens_to_ids('<special_token>')
        
        # Add the image feature placeholder token
        if '<img_feature>' not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_special_tokens({'additional_special_tokens': ['<img_feature>']})
            if num_added > 0:
                self.llm.resize_token_embeddings(len(self.tokenizer))
            self.img_feature_token_id = self.tokenizer.convert_tokens_to_ids('<img_feature>')
        else:
            self.img_feature_token_id = self.tokenizer.convert_tokens_to_ids('<img_feature>')
        # Gate design: centered sigmoid + semantic category gating, including qtxt/qr
        self.clip_global_dim = self.visual_proj.out_features
        self.llm_hidden_size = self.llm.config.hidden_size

        # # semantic gate input: [img_global; cate_global; s_cate; qtxt_pool; qr_pool]
        # txt_gate_in_dim = 2 * self.clip_global_dim + 1 + 2 * self.llm_hidden_size
        # # rnd gate input: [img_global; qr_pool]
        # rnd_gate_in_dim = self.clip_global_dim + self.llm_hidden_size

        # hidden_gate = self.llm_hidden_size

        # self.gate_txt = nn.Sequential(
        #     nn.Linear(txt_gate_in_dim, hidden_gate),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(hidden_gate, self.llm_hidden_size)
        # )

        # self.gate_rnd = nn.Sequential(
        #     nn.Linear(rnd_gate_in_dim, hidden_gate),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(hidden_gate, self.llm_hidden_size)
        # )
        # Token-wise gates: input contains token features + global conditions
        txt_tok_gate_in = self.llm_hidden_size + 2*self.clip_global_dim + 1 + 2*self.llm_hidden_size
        rnd_tok_gate_in = self.llm_hidden_size + self.clip_global_dim + self.llm_hidden_size

        self.gate_txt_tok = nn.Sequential(
            nn.Linear(txt_tok_gate_in, self.llm_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.llm_hidden_size, self.llm_hidden_size),
        )

        self.gate_rnd_tok = nn.Sequential(
            nn.Linear(rnd_tok_gate_in, self.llm_hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.llm_hidden_size, self.llm_hidden_size),
        )
        nn.init.zeros_(self.gate_txt_tok[-1].weight)
        nn.init.zeros_(self.gate_txt_tok[-1].bias)
        nn.init.zeros_(self.gate_rnd_tok[-1].weight)
        nn.init.zeros_(self.gate_rnd_tok[-1].bias)
        
        self._setup_special_tokens()
        self._prepare_template_and_indices()
    
    def _setup_special_tokens(self):
        # Ensure special tokens are present in tokenizer
        tokens_to_add = []
        if '<special_token>' not in self.tokenizer.get_vocab():
            tokens_to_add.append('<special_token>')
        if '<img_feature>' not in self.tokenizer.get_vocab():
            tokens_to_add.append('<img_feature>')
            
        if tokens_to_add:
            self.tokenizer.add_special_tokens({'additional_special_tokens': tokens_to_add})
            self.llm.resize_token_embeddings(len(self.tokenizer))
            
        self.special_token_id = self.tokenizer.convert_tokens_to_ids('<special_token>')
        self.img_feature_token_id = self.tokenizer.convert_tokens_to_ids('<img_feature>')

    # run_qformer: accept precomputed image_embeds
    def run_qformer(self, image_embeds, query_tokens, attention_mask):
        """
        image_embeds: [B, Seq_len, H] (CLIP vision output)
        query_tokens: [B, Num_Query, H] (Mixed queries)
        """
        # Process image features through the QFormer
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Map QFormer outputs to the LLM hidden dimension
        image_features = query_outputs.last_hidden_state
        image_features = self.vision_proj(image_features)  # [B, num_query_tokens, H_llm]
        return image_features
    
    # Prepare template and special token indices for this model
    def _prepare_template_and_indices(self):
        dummy_text = "placeholder"
        template = f"Product image: <img_feature><special_token>. Product text: {dummy_text}"
        tokenized = self.tokenizer(template, padding=True, truncation=True, max_length=8192, return_tensors="pt")
        input_ids = tokenized.input_ids[0]
        self.img_feature_index = (input_ids == self.img_feature_token_id).nonzero(as_tuple=True)[0].item()
        self.special_token_index = (input_ids == self.special_token_id).nonzero(as_tuple=True)[0].item()
        self.template_prefix = template.split("Product text:")[0]

    def batch_conv_pooling(self, token_embeddings, attention_mask, kernel_size=5, stride=5):
        # Original implementation omitted for brevity.
        batch_size, seq_len, hidden_dim = token_embeddings.shape
        batch_indices = torch.arange(batch_size, device=token_embeddings.device)
        valid_lengths = attention_mask.sum(dim=1)
        max_valid_len = valid_lengths.max().item()
        if max_valid_len == 0:
            return [torch.zeros(0, hidden_dim, device=token_embeddings.device) for _ in range(batch_size)]
        pad_len = kernel_size - 1
        padded_len = max_valid_len + pad_len
        valid_embeddings = torch.zeros(batch_size, padded_len, hidden_dim, device=token_embeddings.device)
        for i in range(batch_size):
            if valid_lengths[i] > 0:
                valid_embeddings[i, :valid_lengths[i]] = token_embeddings[i, :valid_lengths[i]]
        valid_embeddings = valid_embeddings.transpose(1, 2)
        conv_output = self.conv(valid_embeddings)
        conv_output = conv_output.transpose(1, 2)
        results = []
        for i in range(batch_size):
            if valid_lengths[i] > 0:
                new_len = math.ceil((valid_lengths[i] - kernel_size) / stride + 1)
                results.append(conv_output[i, :new_len])
            else:
                results.append(torch.zeros(0, hidden_dim, device=token_embeddings.device))
        return results

    def pad_pooled_embeddings(self, pooled_list, target_len=11):
        # Original implementation omitted for brevity.
        batch_size = len(pooled_list)
        hidden_dim = pooled_list[0].shape[1]
        padded_tensor = torch.zeros((batch_size, target_len, hidden_dim), device=pooled_list[0].device, dtype=pooled_list[0].dtype)
        pooled_mask = torch.zeros((batch_size, target_len), device=pooled_list[0].device, dtype=torch.long)
        for i, tensor in enumerate(pooled_list):
            cur_len = tensor.shape[0]
            effective_len = min(cur_len, target_len)
            padded_tensor[i, :effective_len] = tensor[:effective_len]
            pooled_mask[i, :effective_len] = 1
        return padded_tensor, pooled_mask

    def get_text_embedding(self, texts: list, target_len=11):
        # Original implementation omitted for brevity.
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=50).to(self.clip_model.device)
        with torch.no_grad():
            outputs = self.clip_model.text_model(**inputs)
            token_embeddings = outputs.last_hidden_state
        pooled_list = self.batch_conv_pooling(token_embeddings[:, 1:, :], inputs.attention_mask[:, 1:])
        padded_tensor, pooled_mask = self.pad_pooled_embeddings(pooled_list, target_len)
        return padded_tensor, pooled_mask

    # [Added] Compute text features used for gate consistency scoring
    def get_global_text_feature_for_gate(self, texts: list):
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=50).to(self.clip_model.device)
        with torch.no_grad():
            outputs = self.clip_model.text_model(**inputs)
            # Take the [CLS] token (hidden_state index 0) and project it into CLIP space
            cls_token = outputs.last_hidden_state[:, 0, :] 
            text_embeds = self.text_proj(cls_token) # [B, 512/768] (depends on the CLIP version)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True) # Normalize
        return text_embeds

    def get_global_cate_feature_for_gate(self, cate_texts: list):
        """
        cate_texts: list[str], e.g., 'cate1 / cate2 / cate3' per item
        Return: normalized projected embedding in CLIP joint space, shape [B, clip_dim]
        """
        inputs = self.processor(
            text=cate_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=50
        ).to(self.clip_model.device)

        with torch.no_grad():
            outputs = self.clip_model.text_model(**inputs)
            cls_token = outputs.last_hidden_state[:, 0, :]              # [B, hidden]
            text_embeds = self.text_proj(cls_token)                     # [B, clip_dim]
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        return text_embeds


    def redundancy_reduction_loss(self, guided_tokens, rnd_tokens, eps=1e-5):
        """
        guided_tokens: [B, Tg, D]
        rnd_tokens:    [B, Tr, D]
        Return: scalar loss (tensor)
        
        Idea: pool -> [B, D], normalize across the batch -> cross-correlation -> ||C||_F^2
        """
        # 1) Pool to vectors
        g = guided_tokens.mean(dim=1)  # [B, D]
        r = rnd_tokens.mean(dim=1)     # [B, D]
    
        # 2) Standardize across batch (zero-mean, unit-std per dimension)
        g = g - g.mean(dim=0, keepdim=True)
        r = r - r.mean(dim=0, keepdim=True)
    
        g_std = g.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
        r_std = r.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    
        g = g / g_std
        r = r / r_std
    
        # 3) Cross-correlation matrix: C = (g^T r) / B
        B = g.size(0)
        C = (g.T @ r) / B  # [D, D]
    
        # 4) Penalize redundancy (full Frobenius norm)
        loss = (torch.diagonal(C) ** 2).mean()
    
        return loss
    
    def forward(self, images, text_inputs, domain=None, infer=False):
        batch_size = len(text_inputs["text"])

        # ==========================================
        # 1. Visual encoding & consistency computation (Innovation A)
        # ==========================================
        
        # A. Obtain CLIP vision features
        with torch.no_grad():
            vision_outputs = self.clip_model.vision_model(
                pixel_values=images,
                output_hidden_states=True
            )
            # Raw ViT features (used for QFormer interaction)
            image_embeds_raw = vision_outputs.last_hidden_state[:, 1:, :] # [B, L, H]
            # CLS features (used for consistency computation)
            image_cls_raw = vision_outputs.last_hidden_state[:, 0, :] 
            
            # Project into the CLIP joint space and normalize
            clip_img_global = self.visual_proj(image_cls_raw) 
            clip_img_global = clip_img_global / clip_img_global.norm(dim=-1, keepdim=True)
            
            # This is the clip_feature returned by the original code (usually the unprojected CLS; keep the original logic)
            clip_feature_return = image_cls_raw 

        # B. Obtain global text features (using sku_name as the semantic representative)
        # === [Changed] Only use S_cate (category-only) ===
        cate_concat = [
            f"{c3}"
            for c1, c2, c3 in zip(text_inputs["cate1"], text_inputs["cate2"], text_inputs["sku_name"])
        ]
        clip_cate_global = self.get_global_cate_feature_for_gate(cate_concat)   # [B, clip_dim]

        # S_cate in [-1,1], shape [B,1]
        s_cate = F.cosine_similarity(clip_img_global, clip_cate_global, dim=-1).unsqueeze(1)
        if self.override_s_cate is not None:
            s_cate = torch.full_like(s_cate, float(self.override_s_cate))



        # ==========================================
        # 2. Build queries
        # ==========================================

        # A. Semantic queries (Qtxt)
        text_query_tokens_name, query_mask_name = self.get_text_embedding(text_inputs["sku_name"], 4)
        text_query_tokens_name = self.q_proj_object(text_query_tokens_name)
        
        text_query_tokens_cate1, query_mask_c1 = self.get_text_embedding(text_inputs["cate1"], 1)
        text_query_tokens_cate1 = self.q_proj_object(text_query_tokens_cate1)
        
        text_query_tokens_cate2, query_mask_c2 = self.get_text_embedding(text_inputs["cate2"], 1)
        text_query_tokens_cate2 = self.q_proj_object(text_query_tokens_cate2)
        
        text_query_tokens_cate3, query_mask_c3 = self.get_text_embedding(text_inputs["cate3"], 1)
        text_query_tokens_cate3 = self.q_proj_object(text_query_tokens_cate3)
        
        # Concatenate all text queries
        # The current order is: [Cate1, Cate2, Cate3, Name] (we combine text first here for unified scaling)
        # We can restore the original order later if needed
        
        # B. Random queries (Qrnd)
        learnable_query_tokens = self.query_tokens.expand(batch_size, -1, -1)
        
        # Concatenate in the original physical order: Cate1, Cate2, Cate3, Random, Name
        all_query_tokens = torch.cat([
            text_query_tokens_cate1, 
            text_query_tokens_cate2, 
            text_query_tokens_cate3,  
            text_query_tokens_name,
            learnable_query_tokens
        ], dim=1)

        # Build the mask
        attn_mask_rnd = torch.ones(batch_size, self.num_query_tokens, dtype=query_mask_name.dtype, device=query_mask_name.device)
        new_query_mask = torch.cat([query_mask_c1, query_mask_c2, query_mask_c3, query_mask_name, attn_mask_rnd], dim=1)
        
        # ==========================================
        # 4. QFormer & LLM flow (unchanged)
        # ==========================================
        
        # Call the extracted run_qformer helper
        image_features = self.run_qformer(image_embeds_raw, all_query_tokens, attention_mask=new_query_mask)

        # ==========================================
        # 4. [Added] Dual-gated vector modulation (post-QFormer, residual)
        # ==========================================
        # image_features: [B, (cate1+cate2+cate3+name+rnd), H_llm]
        # Fixed slicing logic: guided = first 14 tokens (3 cate + 11 name), rnd starts at index 14
        rnd_start = 7
        rnd_end = 7 + self.num_query_tokens

        guided_tokens_all = image_features[:, :rnd_start, :]          # [B, 14, H]
        rnd_tokens_all    = image_features[:, rnd_start:rnd_end, :]  # [B, Tr, H]
        guided_mask = new_query_mask[:, :rnd_start].unsqueeze(-1).float()    # [B, 7, 1]
        rnd_mask    = new_query_mask[:, rnd_start:rnd_end].unsqueeze(-1).float()  # [B, Tr, 1]

        # ==========================================
        # 4. [Updated] Dual-gated vector modulation (centered sigmoid, S_cate, add qtxt/qr)
        # ==========================================
        def masked_mean(x, m, eps=1e-6):
            # x: [B,T,H], m: [B,T,1]
            denom = m.sum(dim=1).clamp_min(eps)  # [B,1]
            return (x * m).sum(dim=1) / denom    # [B,H]

        qtxt_pool = masked_mean(guided_tokens_all, guided_mask)  # [B,H]
        qr_pool   = masked_mean(rnd_tokens_all, rnd_mask)        # [B,H]

        # # ---- semantic gate input: [img_global; cate_global; s_cate; qtxt_pool; qr_pool]
        # gate_txt_in = torch.cat(
        #     [clip_img_global, clip_cate_global, s_cate, qtxt_pool, qr_pool],
        #     dim=-1
        # )  # [B, 2*clip_dim + 1 + 2*H]
        # ---- Build condition vectors
        # cond_txt: [B, 2*clip_dim + 1 + 2*H]
        cond_txt = torch.cat([clip_img_global, clip_cate_global, s_cate, qtxt_pool, qr_pool], dim=-1)
        # cond_rnd: [B, clip_dim + H]
        cond_rnd = torch.cat([clip_img_global, qr_pool], dim=-1)

        # ---- Token-wise gate
        # Expand the conditions to token length and concatenate with the token itself
        B, Tg, H = guided_tokens_all.shape
        Tr = rnd_tokens_all.shape[1]

        cond_txt_exp = cond_txt.unsqueeze(1).expand(B, Tg, cond_txt.shape[-1])  # [B,Tg,C]
        cond_rnd_exp = cond_rnd.unsqueeze(1).expand(B, Tr, cond_rnd.shape[-1])  # [B,Tr,C]

        gate_txt_in_tok = torch.cat([guided_tokens_all, cond_txt_exp], dim=-1)  # [B,Tg,H+C]
        gate_rnd_in_tok = torch.cat([rnd_tokens_all,    cond_rnd_exp], dim=-1)  # [B,Tr,H+C]

        # beta in (-1,1)
        beta_txt_tok = torch.tanh(self.gate_txt_tok(gate_txt_in_tok))           # [B,Tg,H]
        beta_rnd_tok = torch.tanh(self.gate_rnd_tok(gate_rnd_in_tok))           # [B,Tr,H]

        # Gate strength summaries for monitoring/ablation analysis
        gate_txt_strength = beta_txt_tok.abs().mean(dim=(1, 2))
        gate_rnd_strength = beta_rnd_tok.abs().mean(dim=(1, 2))
        gate_txt_signed = beta_txt_tok.mean(dim=(1, 2))
        gate_rnd_signed = beta_rnd_tok.mean(dim=(1, 2))

        # beta_txt = centered_sigmoid(self.gate_txt(gate_txt_in))   # [B, H] in (-1,1)
        # beta_txt = beta_txt.unsqueeze(1)                               # [B,1,H]
        # guided_tokens_all = guided_tokens_all * (1.0 + beta_txt)       # can attenuate/amplify
        
        # # ---- rnd gate input: [img_global; qr_pool]
        # gate_rnd_in = torch.cat([clip_img_global, qr_pool], dim=-1)    # [B, clip_dim + H]
        # beta_rnd = centered_sigmoid(self.gate_rnd(gate_rnd_in))   # [B, H] in (-1,1)
        # beta_rnd = beta_rnd.unsqueeze(1)
        # rnd_tokens_all = rnd_tokens_all * (1.0 + beta_rnd)
        alpha = self.gate_alpha
        guided_tokens_all = guided_tokens_all * (1.0 + alpha * beta_txt_tok) * guided_mask + guided_tokens_all * (1.0 - guided_mask)
        rnd_tokens_all    = rnd_tokens_all    * (1.0 + alpha * beta_rnd_tok) * rnd_mask    + rnd_tokens_all    * (1.0 - rnd_mask)

        # Write back (preserve order/length)
        image_features = image_features.clone()
        image_features[:, :rnd_start, :] = guided_tokens_all
        image_features[:, rnd_start:rnd_end, :] = rnd_tokens_all

        # Monitoring scalar (optional)
        alpha = beta_txt_tok.mean(dim=-1)   # [B,1]
        #print(f"beta_txt:{beta_txt}")
        #print(f"beta_rnd:{beta_rnd}")


        rnd_tokens = image_features[:, rnd_start:rnd_end, :]  # [B, Tr, D]
        guided_tokens = image_features[:, :7, :]
        
        loss_rr = self.redundancy_reduction_loss(guided_tokens, rnd_tokens, eps=1e-5)

        # ... The classification loss computation below (logic unchanged) ...
        # Note: if your category heads depend on specific indices, make sure the concatenation order above has not changed
        # index 0: cate1, index 1: cate2, index 2: cate3, index 3..N: random, index N+1..M: name
        
        cate1_tokens = image_features[:, 0, :]
        cate1_logits = self.cate1_head(cate1_tokens)
        
        cate2_tokens = image_features[:, 1, :]
        cate2_logits = self.cate2_head(cate2_tokens)
        
        cate3_tokens = image_features[:, 2, :]
        cate3_logits = self.cate3_head(cate3_tokens)
        
        # name tokens start after the random tokens
        name_tokens = image_features[:, 3:7, :] 
        name_tokens = name_tokens.mean(dim=1)
        name_logits = self.cate3_head(name_tokens)
        
        # ... Build the LLM input (logic unchanged) ...
        templates = [f"{self.template_prefix}{text}" for text in text_inputs["text"]]
        tokenized = self.tokenizer(templates, padding=True, truncation=True, max_length=8192, return_tensors="pt").to(image_features.device)
        input_ids = tokenized.input_ids
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)

        num_query_tokens_total = image_features.shape[1]
        old_seq_len = inputs_embeds.size(1)
        new_seq_len = old_seq_len + num_query_tokens_total - 1

        new_inputs_embeds = torch.zeros(batch_size, new_seq_len, self.llm_hidden_size, device=inputs_embeds.device)
        new_attention_mask = torch.zeros(batch_size, new_seq_len, dtype=torch.long, device=tokenized.attention_mask.device)

        img_idx = self.img_feature_index
        spec_idx = self.special_token_index

        new_inputs_embeds[:, :img_idx] = inputs_embeds[:, :img_idx]
        new_attention_mask[:, :img_idx] = tokenized.attention_mask[:, :img_idx]
        
        new_inputs_embeds[:, img_idx:img_idx+num_query_tokens_total] = image_features
        new_attention_mask[:, img_idx:img_idx+num_query_tokens_total] = new_query_mask

        new_inputs_embeds[:, img_idx+num_query_tokens_total:] = inputs_embeds[:, img_idx+1:]
        new_attention_mask[:, img_idx+num_query_tokens_total:] = tokenized.attention_mask[:, img_idx+1:]

        new_special_token_indices = torch.full((batch_size,), spec_idx, device=inputs_embeds.device)
        if spec_idx > img_idx:
            new_special_token_indices += num_query_tokens_total - 1
        
        outputs = self.llm(
            inputs_embeds=new_inputs_embeds,
            attention_mask=new_attention_mask,
            return_dict=True
        )

        last_hidden_states = outputs.last_hidden_state
        image_representations = last_hidden_states[torch.arange(batch_size), new_special_token_indices]
        
        sequence_lengths = new_attention_mask.sum(dim=1) - 1
        multimodal_representations = last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

        image_representations = self.image_proj(image_representations)
        multimodal_representations = self.mm_proj(multimodal_representations)

        return {
            'image_representations': image_representations,
            'multimodal_representations': multimodal_representations,
            'clip_features': clip_feature_return,
            'cate1_logits': cate1_logits,
            'cate2_logits': cate2_logits,
            'cate3_logits': cate3_logits,
            'name_logits': name_logits,
            'alpha_gate': alpha, # optional: return alpha for monitoring or loss regularization
            'gate_txt_strength': gate_txt_strength,
            'gate_rnd_strength': gate_rnd_strength,
            'gate_txt_signed': gate_txt_signed,
            'gate_rnd_signed': gate_rnd_signed,
            'loss_rr': loss_rr
        }

class InstructBlip(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        # Initialize the CLIP vision encoder
        self.clip_model = ChineseCLIPModel.from_pretrained(config['clip_path'])
        self.processor = ChineseCLIPProcessor.from_pretrained(config['clip_path'])
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
            
        # Initialize QFormer
        self.qformer_config = Blip2QFormerConfig(
            vocab_size=0,
            num_hidden_layers=6,
            encoder_hidden_size=768,  # output dimension of CLIP ViT-B/32
            hidden_size=768
        )
        self.qformer = Blip2QFormerModel(self.qformer_config)
        
        # Initialize the Qwen model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config['llm_path'], padding_side='right')
        self.llm = AutoModel.from_pretrained(config['llm_path'])

        # ==== LoRA configuration and wrapping ====
        if config['use_lora']:
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,  # Qwen is a causal language model
                r=config['lora_r'],
                lora_alpha=config['lora_alpha'],
                lora_dropout=config['lora_dropout'],
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]  # Exact targets depend on the Qwen architecture
            )
            self.llm = get_peft_model(self.llm, lora_config)
        
        # Set the number of query tokens
        self.num_query_tokens = config['num_query_tokens']
        self.query_tokens = nn.Parameter(torch.zeros(1, self.num_query_tokens, 768))
        torch.nn.init.normal_(self.query_tokens, std=0.02)
        
        # Projection layer: map QFormer outputs to the LLM hidden size
        self.llm_hidden_size = self.llm.config.hidden_size
        self.vision_proj = nn.Linear(768, self.llm_hidden_size)

        # Project image_representations and multimodal_representations to 256 dimensions
        self.image_proj = nn.Linear(self.llm_hidden_size, 256)
        self.mm_proj = nn.Linear(self.llm_hidden_size, 256)
        
        # Add special tokens to the tokenizer
        self.special_token_id = None
        if '<special_token>' not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_special_tokens({'additional_special_tokens': ['<special_token>']})
            if num_added > 0:
                self.llm.resize_token_embeddings(len(self.tokenizer))
            self.special_token_id = self.tokenizer.convert_tokens_to_ids('<special_token>')
        else:
            self.special_token_id = self.tokenizer.convert_tokens_to_ids('<special_token>')
        
        # Add the image feature placeholder token
        if '<img_feature>' not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_special_tokens({'additional_special_tokens': ['<img_feature>']})
            if num_added > 0:
                self.llm.resize_token_embeddings(len(self.tokenizer))
            self.img_feature_token_id = self.tokenizer.convert_tokens_to_ids('<img_feature>')
        else:
            self.img_feature_token_id = self.tokenizer.convert_tokens_to_ids('<img_feature>')

        self._prepare_template_and_indices()
    
    def encode_image(self, image, query_tokens, attention_mask):
        # Process the image with CLIP
        with torch.no_grad():
            vision_outputs = self.clip_model.vision_model(
                pixel_values=image,
                output_hidden_states=True
            )
            image_embeds = vision_outputs.last_hidden_state[:, 1:, :]
            # image_embeds = self.clip_model.visual_projection(image_embeds)
            # Use CLIP's first token as clip_feature
            clip_feature = image_embeds[:, 0, :]  # [batch_size, hidden_size]
        
        # Process image features through QFormer
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Map QFormer outputs to the LLM hidden dimension
        image_features = query_outputs.last_hidden_state
        image_features = self.vision_proj(image_features)  # [batch_size, num_query_tokens, hidden_size]
        return image_features, clip_feature
    
    def _prepare_template_and_indices(self):
        # Prepare a single template using a dummy text
        dummy_text = "placeholder"
        template = f"Product image: <img_feature><special_token>. Product text: {dummy_text}"
        tokenized = self.tokenizer(
            template,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
        )
        input_ids = tokenized.input_ids[0]  # take first batch
        # Record special token positions
        self.img_feature_index = (input_ids == self.img_feature_token_id).nonzero(as_tuple=True)[0].item()
        self.special_token_index = (input_ids == self.special_token_id).nonzero(as_tuple=True)[0].item()
        self.template_prefix = template.split("Product text:")[0]

    def pad_pooled_embeddings(self, pooled_list, target_len=11):
        """
        Args:
                pooled_list: List[Tensor], each tensor has shape [cur_len, hidden_dim]
        Returns:
                - padded_tensor: [batch, target_len, hidden_dim]
                - pooled_mask:   [batch, target_len
        Pads or truncates each sequence to fixed length `target_len`.
        """
        batch_size = len(pooled_list)
        hidden_dim = pooled_list[0].shape[1]
    
        padded_tensor = torch.zeros((batch_size, target_len, hidden_dim), 
                                   device=pooled_list[0].device, 
                                   dtype=pooled_list[0].dtype)
    
        pooled_mask = torch.zeros((batch_size, target_len), 
                                 device=pooled_list[0].device, 
                                 dtype=torch.long)
        
        for i, tensor in enumerate(pooled_list):
            cur_len = tensor.shape[0]
            effective_len = min(cur_len, target_len)  # Truncate or pad as needed
            padded_tensor[i, :effective_len] = tensor[:effective_len]
            pooled_mask[i, :effective_len] = 1
    
        return padded_tensor, pooled_mask
    
    def get_text_embedding(self, texts: list, target_len=11):
        # Use CLIPProcessor to tokenize and encode
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=50
        ).to(self.clip_model.device)

        with torch.no_grad():
            # Obtain text features, already pooled to [batch, hidden_size]
            outputs = self.clip_model.text_model(**inputs)
            token_embeddings = outputs.last_hidden_state  # [batch, seq_len, hidden_dim]
            token_embeddings = self.clip_model.text_projection(token_embeddings)
        padded_tensor, pooled_mask = self.pad_pooled_embeddings(token_embeddings, target_len)
        return padded_tensor, pooled_mask
        
    def forward(self, images, text_inputs, domain=None, infer=False):
        batch_size = len(text_inputs["text"])

        text_query_tokens_name, query_mask = self.get_text_embedding(text_inputs["sku_name"], 50)
        # text_query_tokens_name = self.q_proj_object(text_query_tokens_name)
        
        learnable_query_tokens = self.query_tokens.expand(batch_size, -1, -1)  # [batch_size, 11, 768]
        all_query_tokens = torch.cat([learnable_query_tokens, text_query_tokens_name], dim=1)

        attn_mask = torch.ones(batch_size, self.num_query_tokens + 50, dtype=query_mask.dtype, device=query_mask.device)
        # Concatenate before query_mask
        new_query_mask = attn_mask
        image_features, clip_feature = self.encode_image(images, all_query_tokens, attention_mask=new_query_mask)  # [B, num_query_tokens, H], [B, H]

        # Build the template
        templates = [
            f"{self.template_prefix}{text}"
            for text in text_inputs["sku_name"]
        ]
        tokenized = self.tokenizer(
            templates,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
        ).to(image_features.device)
        input_ids = tokenized.input_ids
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)

        # New sequence length
        num_query_tokens = self.num_query_tokens
        old_seq_len = inputs_embeds.size(1)
        new_seq_len = old_seq_len + num_query_tokens - 1  # -1 because we replace <img_feature>

        # Create new embeddings using batch operations
        new_inputs_embeds = torch.zeros(batch_size, new_seq_len, self.llm_hidden_size, device=inputs_embeds.device)
        new_attention_mask = torch.zeros(batch_size, new_seq_len, dtype=torch.long, device=tokenized.attention_mask.device)

        img_idx = self.img_feature_index
        spec_idx = self.special_token_index


        # Batch operations only, no for-loop
        # 1. Copy tokens before <img_feature>
        new_inputs_embeds[:, :img_idx] = inputs_embeds[:, :img_idx]
        new_attention_mask[:, :img_idx] = tokenized.attention_mask[:, :img_idx]
        # 2. Insert image_features
        new_inputs_embeds[:, img_idx:img_idx+num_query_tokens] = image_features[:, :self.num_query_tokens]
        new_attention_mask[:, img_idx:img_idx+num_query_tokens] = new_query_mask[:, :self.num_query_tokens]
        
        # 3. Copy everything after <img_feature>
        new_inputs_embeds[:, img_idx+num_query_tokens:] = inputs_embeds[:, img_idx+1:]
        new_attention_mask[:, img_idx+num_query_tokens:] = tokenized.attention_mask[:, img_idx+1:]

        # Adjust special_token positions in batch (all original positions after img_idx shift by num_query_tokens - 1)
        new_special_token_indices = torch.full((batch_size,), spec_idx, device=inputs_embeds.device)
        if spec_idx > img_idx:
            new_special_token_indices += num_query_tokens - 1
        
        # LLM
        outputs = self.llm(
            inputs_embeds=new_inputs_embeds,
            attention_mask=new_attention_mask,
            return_dict=True
        )


        last_hidden_states = outputs.last_hidden_state

        # Extract the <special_token> position
        image_representations = last_hidden_states[torch.arange(batch_size), new_special_token_indices]

        # Extract the last token position
        # multimodal_representations = last_hidden_states[:, -1]
        sequence_lengths = new_attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        multimodal_representations = last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

        # Project to 256 dimensions through the linear layers
        image_representations = self.image_proj(image_representations)
        multimodal_representations = self.mm_proj(multimodal_representations)

        return {
            'image_representations': image_representations,
            'multimodal_representations': multimodal_representations,
            'clip_features': clip_feature,
        }

def create_model(model_name, *args, **kwargs):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name: {model_name}")
    model_cls = MODEL_REGISTRY[model_name]
    return model_cls(*args, **kwargs)

# Registry: model name -> model class
MODEL_REGISTRY = {
    "notellm": NoteLLMModel,
    "dynaqc3v2": DynaQwithC3LossModelV2,
    "InstructBlip": InstructBlip
    # More models can be added here
}    