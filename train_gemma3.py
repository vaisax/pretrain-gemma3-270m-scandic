#!/usr/bin/env python3
"""
Training Gemma 3 from Scratch on Real Scandinavian Data
Using publicly available datasets: mC4, Wikipedia, ScandiQA, Swedish Reviews, and more
Full production-ready implementation with proper context length and model size
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import json
import os
import logging
from pathlib import Path
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
import math
import time
from typing import List, Dict, Optional, Iterator
import numpy as np
from tqdm import tqdm
import random
import gc

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Production-ready Gemma 3 Configuration (Medium Size)
GEMMA3_SCANDINAVIAN_CONFIG = {
    "vocab_size": 65536,  # Will be updated after tokenizer training
    "context_length": 4096,  # Full context length
    "emb_dim": 1024,  # Decent model size
    "n_heads": 16,
    "n_layers": 24,
    "hidden_dim": 4096,
    "head_dim": 64,
    "qk_norm": True,
    "n_kv_groups": 8,  # Grouped query attention for efficiency
    "rope_local_base": 10_000.0,
    "rope_base": 1_000_000.0,
    "sliding_window": 1024,
    "layer_types": [
        "sliding_attention" if i % 4 != 3 else "full_attention" 
        for i in range(24)
    ],
    "dtype": torch.bfloat16,
    "query_pre_attn_scalar": 64,
}

# Training configuration for production
TRAINING_CONFIG = {
    "batch_size": 8,  # Per device
    "gradient_accumulation_steps": 16,  # Effective batch size: 128
    "learning_rate": 1e-4,
    "min_learning_rate": 1e-6,
    "weight_decay": 0.1,
    "warmup_steps": 5000,
    "max_steps": 200000,  # Serious training
    "eval_interval": 2500,
    "save_interval": 5000,
    "max_grad_norm": 1.0,
    "dtype": torch.bfloat16,
    "compile_model": True,  # PyTorch 2.0 compilation
}

# ============================================================================
# Enhanced Model Components with Production Optimizations
# ============================================================================

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtype"], bias=False)
        self.dropout = nn.Dropout(0.0)  # No dropout for pretraining

    def forward(self, x):
        x_fc1 = self.fc1(x)
        x_fc2 = self.fc2(x)
        x = F.gelu(x_fc1, approximate="tanh") * x_fc2
        x = self.dropout(x)
        return self.fc3(x)

class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6, bias=False):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim)) if bias else None

    def forward(self, x):
        input_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_f * torch.rsqrt(var + self.eps)
        out = x_norm * (1.0 + self.scale.float())
        if self.shift is not None:
            out = out + self.shift.float()
        return out.to(input_dtype)

def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, dtype=torch.float32):
    assert head_dim % 2 == 0, "Embedding dimension must be even"
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))
    positions = torch.arange(context_length, dtype=dtype)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    return cos, sin

def apply_rope(x, cos, sin):
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dimension must be even"
    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, num_heads, num_kv_groups, head_dim=None, qk_norm=False, query_pre_attn_scalar=None, dtype=None):
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"
        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups
        if head_dim is None:
            assert d_in % num_heads == 0, "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            head_dim = d_in // num_heads
        self.head_dim = head_dim
        self.d_out = num_heads * head_dim
        
        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_value = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)
        
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None
            
        if query_pre_attn_scalar is not None:
            self.scaling = (query_pre_attn_scalar) ** -0.5
        else:
            self.scaling = (head_dim) ** -0.5

    def forward(self, x, mask, cos, sin):
        b, num_tokens, _ = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)
        
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_kv_groups, self.head_dim).transpose(1, 2)
        
        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys = self.k_norm(keys)
            
        queries = apply_rope(queries, cos, sin)
        keys = apply_rope(keys, cos, sin)
        
        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)
        
        queries = queries * self.scaling
        
        # Flash attention if available, otherwise use memory-efficient attention
        if hasattr(F, 'scaled_dot_product_attention'):
            context = F.scaled_dot_product_attention(
                queries, keys, values, 
                attn_mask=mask,
                scale=self.scaling,
                is_causal=False
            ).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        else:
            attn_scores = queries @ keys.transpose(2, 3)
            attn_scores = attn_scores.masked_fill(mask, -torch.inf)
            attn_weights = torch.softmax(attn_scores, dim=-1)
            context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        
        return self.out_proj(context)

class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict, attn_type: str):
        super().__init__()
        self.attn_type = attn_type
        self.att = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            num_kv_groups=cfg["n_kv_groups"],
            head_dim=cfg["head_dim"],
            qk_norm=cfg["qk_norm"],
            query_pre_attn_scalar=cfg["query_pre_attn_scalar"],
            dtype=cfg["dtype"],
        )
        self.ff = FeedForward(cfg)
        self.input_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.post_attention_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.pre_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.post_feedforward_layernorm = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(self, x, mask_global, mask_local, cos_global, sin_global, cos_local, sin_local):
        shortcut = x
        x = self.input_layernorm(x)
        
        if self.attn_type == "sliding_attention":
            attn_mask = mask_local
            cos = cos_local
            sin = sin_local
        else:
            attn_mask = mask_global
            cos = cos_global
            sin = sin_global
            
        x_attn = self.att(x, attn_mask, cos, sin)
        x_attn = self.post_attention_layernorm(x_attn)
        x = shortcut + x_attn
        
        shortcut = x
        x_ffn = self.pre_feedforward_layernorm(x)
        x_ffn = self.ff(x_ffn)
        x_ffn = self.post_feedforward_layernorm(x_ffn)
        x = shortcut + x_ffn
        return x

class Gemma3Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg["layer_types"] is not None and len(cfg["layer_types"]) == cfg["n_layers"]
        
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg, attn_type) for attn_type in cfg["layer_types"]
        ])
        self.final_norm = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])
        self.cfg = cfg
        
        # RoPE parameters
        cos_local, sin_local = compute_rope_params(
            head_dim=cfg["head_dim"],
            theta_base=cfg["rope_local_base"],
            context_length=cfg["context_length"],
            dtype=torch.float32,
        )
        cos_global, sin_global = compute_rope_params(
            head_dim=cfg["head_dim"],
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
            dtype=torch.float32,
        )
        
        self.register_buffer("cos_local", cos_local, persistent=False)
        self.register_buffer("sin_local", sin_local, persistent=False)
        self.register_buffer("cos_global", cos_global, persistent=False)
        self.register_buffer("sin_global", sin_global, persistent=False)
        
        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _create_masks(self, seq_len, device):
        ones = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        mask_global = torch.triu(ones, diagonal=1)
        far_past = torch.triu(ones, diagonal=self.cfg["sliding_window"]).T
        mask_local = mask_global | far_past
        return mask_global, mask_local

    def forward(self, input_ids, targets=None):
        b, seq_len = input_ids.shape
        x = self.tok_emb(input_ids) * (self.cfg["emb_dim"] ** 0.5)
        
        mask_global, mask_local = self._create_masks(seq_len, x.device)
        
        for block in self.blocks:
            x = block(
                x,
                mask_global=mask_global,
                mask_local=mask_local,
                cos_global=self.cos_global,
                sin_global=self.sin_global,
                cos_local=self.cos_local,
                sin_local=self.sin_local,
            )
        
        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        
        if targets is not None:
            # Calculate cross-entropy loss with label smoothing
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                label_smoothing=0.1
            )
            return logits, loss
        
        return logits

# ============================================================================
# Real Scandinavian Data Loading
# ============================================================================

class ScandinavianDataProcessor:
    """Handles loading and processing of real Scandinavian datasets with enhanced robustness"""
    
    def __init__(self, tokenizer, max_length=4096):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.datasets = []
        self.dataset_weights = {}  # For weighted sampling
        
    def load_all_datasets(self):
        """Load all available Scandinavian datasets with config specification"""
        logger.info("Loading real Scandinavian datasets...")
        
        # Load mC4 datasets
        for lang in ["da", "no", "sv"]:
            try:
                dataset = load_dataset("allenai/c4", lang, split="train", streaming=True)
                self.datasets.append((f"mC4_{lang}", dataset))
                self.dataset_weights[f"mC4_{lang}"] = 0.3  # Equal weight for mC4
                logger.info(f"Successfully loaded mC4_{lang}")
            except Exception as e:
                logger.warning(f"Failed to load mC4_{lang}: {e}")
        
        # Load Swedish Reviews
        try:
            swedish_reviews = load_dataset("timpal0l/swedish_reviews", split="train", streaming=True)
            self.datasets.append(("Swedish_Reviews", swedish_reviews))
            self.dataset_weights["Swedish_Reviews"] = 0.1  # Lower weight for reviews
            logger.info("Successfully loaded Swedish_Reviews")
        except Exception as e:
            logger.warning(f"Failed to load Swedish_Reviews: {e}")
        
        # Load ScandiQA with specific configs
        for lang in ["da", "no", "sv"]:
            try:
                scandiqa = load_dataset("alexandrainst/scandi-qa", lang, split="train", streaming=True)
                self.datasets.append((f"ScandiQA_{lang}", scandiqa))
                self.dataset_weights[f"ScandiQA_{lang}"] = 0.1  # Lower weight for QA
                logger.info(f"Successfully loaded ScandiQA_{lang}")
            except Exception as e:
                logger.warning(f"Failed to load ScandiQA_{lang}: {e}")
        
        # Add alternative dataset: Nordic Pile (if available)
        try:
            nordic_pile = load_dataset("NbAiLab/NCC", split="train", streaming=True)
            self.datasets.append(("Nordic_Pile", nordic_pile))
            self.dataset_weights["Nordic_Pile"] = 0.2
            logger.info("Successfully loaded Nordic_Pile")
        except Exception as e:
            logger.warning(f"Failed to load Nordic_Pile: {e}")
        
        # Add alternative dataset: CCAligned (multilingual aligned data)
        try:
            ccaligned = load_dataset("c4", "multilingual", split="train", streaming=True)
            self.datasets.append(("CCAligned", ccaligned))
            self.dataset_weights["CCAligned"] = 0.1
            logger.info("Successfully loaded CCAligned")
        except Exception as e:
            logger.warning(f"Failed to load CCAligned: {e}")
        
        if not self.datasets:
            logger.error("No datasets loaded successfully!")
            raise RuntimeError("No datasets available for training")
        
        logger.info(f"Loaded {len(self.datasets)} datasets successfully: {[name for name, _ in self.datasets]}")
    
    def extract_text(self, example, dataset_name):
        """Extract text from different dataset formats with robustness"""
        try:
            if dataset_name.startswith("mC4"):
                return example.get("text", "") or ""
            elif dataset_name.startswith("ScandiQA"):
                question = example.get("question", "")
                answer = example.get("answer", "")
                return f"Spørsmål: {question}\nSvar: {answer}" if question or answer else ""
            elif dataset_name == "Swedish_Reviews":
                return example.get("text", "") or ""
            elif dataset_name == "Nordic_Pile":
                return example.get("text", "") or ""
            elif dataset_name == "CCAligned":
                return example.get("text", "") or ""
            else:
                return str(example)
        except Exception as e:
            logger.warning(f"Error extracting text from {dataset_name}: {e}")
            return ""
    
    def process_datasets(self):
        """Process all datasets into tokenized chunks with weighted sampling"""
        if not self.datasets:
            self.load_all_datasets()
        
        def text_generator():
            total_weight = sum(self.dataset_weights.values())
            dataset_probs = [self.dataset_weights[name] / total_weight for name, _ in self.datasets]
            
            while True:
                # Weighted random sampling of datasets
                dataset_name, dataset = random.choices(self.datasets, weights=dataset_probs, k=1)[0]
                logger.info(f"Processing {dataset_name}...")
                
                try:
                    iterator = iter(dataset)
                    for example in iterator:
                        text = self.extract_text(example, dataset_name)
                        if text and len(text.strip()) > 20:  # Reduced length filter
                            yield text.strip()
                        # Yield control periodically to prevent memory issues
                        if random.random() < 0.01:  # 1% chance to switch datasets
                            break
                except Exception as e:
                    logger.warning(f"Error processing {dataset_name}: {e}")
                    continue
                
                logger.info(f"Finished batch from {dataset_name}")
        
        return text_generator()

class ScandinavianIterableDataset(IterableDataset):
    """Iterable dataset for streaming large Scandinavian data with robustness"""
    
    def __init__(self, text_generator, tokenizer, max_length=4096, min_length=10):
        self.text_generator = text_generator
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.min_length = min_length
        
    def __iter__(self):
        buffer = []
        buffer_length = 0
        sep_id = self.tokenizer.token_to_id("<sep>")
        
        for text in self.text_generator():
            try:
                # Tokenize text with error handling
                tokens = self.tokenizer.encode(text, add_special_tokens=True).ids
                
                if len(tokens) < self.min_length:
                    continue
                
                # Add to buffer
                buffer.extend(tokens)
                if sep_id is not None:
                    buffer.append(sep_id)
                    buffer_length += 1
                buffer_length += len(tokens)
                
                # Yield chunks when buffer is full
                while buffer_length >= self.max_length:
                    chunk = buffer[:self.max_length]
                    buffer = buffer[self.max_length//2:]  # 50% overlap
                    buffer_length = len(buffer)
                    
                    # Create input and target sequences
                    input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                    targets = torch.tensor(chunk[1:], dtype=torch.long)
                    
                    yield {"input_ids": input_ids, "targets": targets}
                
                # Memory cleanup
                if buffer_length > 2 * self.max_length:
                    buffer = buffer[-self.max_length:]
                    buffer_length = len(buffer)
                    gc.collect()
            
            except Exception as e:
                logger.warning(f"Error processing text: {e}")
                continue

def create_advanced_scandinavian_tokenizer(vocab_size=65536):
    """Create an advanced BPE tokenizer for Scandinavian languages with larger sample"""
    
    logger.info("Creating advanced Scandinavian tokenizer...")
    
    # Load sample texts from available datasets
    sample_texts = []
    max_samples_per_dataset = 10000
    
    # Try loading mC4 datasets for tokenizer training
    for lang in ["da", "no", "sv"]:
        try:
            dataset = load_dataset("allenai/c4", lang, split="train[:1%]")
            for i, example in enumerate(dataset):
                if i >= max_samples_per_dataset:
                    break
                text = example.get("text", "")
                if text and len(text) > 50:
                    sample_texts.append(text[:2000])  # Limit text length
            logger.info(f"Collected {len(sample_texts)} samples from mC4_{lang}")
        except Exception as e:
            logger.warning(f"Could not load mC4_{lang} for tokenizer training: {e}")
    
    # Load Swedish Reviews
    try:
        dataset = load_dataset("timpal0l/swedish_reviews", split="train[:1%]")
        for i, example in enumerate(dataset):
            if i >= max_samples_per_dataset:
                break
            text = example.get("text", "")
            if text and len(text) > 50:
                sample_texts.append(text[:2000])
        logger.info(f"Collected {len(sample_texts)} samples from Swedish_Reviews")
    except Exception as e:
        logger.warning(f"Could not load Swedish_Reviews for tokenizer training: {e}")
    
    # Load ScandiQA
    for lang in ["da", "no", "sv"]:
        try:
            dataset = load_dataset("alexandrainst/scandi-qa", lang, split="train[:1%]")
            for i, example in enumerate(dataset):
                if i >= max_samples_per_dataset:
                    break
                question = example.get("question", "")
                answer = example.get("answer", "")
                text = f"Spørsmål: {question}\nSvar: {answer}"
                if text and len(text) > 50:
                    sample_texts.append(text[:2000])
            logger.info(f"Collected {len(sample_texts)} samples from ScandiQA_{lang}")
        except Exception as e:
            logger.warning(f"Could not load ScandiQA_{lang} for tokenizer training: {e}")
    
    # Fallback samples if none loaded
    if not sample_texts:
        logger.warning("No dataset samples loaded for tokenizer training, using fallback samples")
        sample_texts = [
            "Dette er norsk tekst for å trene tokenizeren.",
            "Detta är svensk text för att träna tokeniseraren.",
            "Dette er dansk tekst til at træne tokeniseren.",
            "Skandinaviske språk har mange fellestrekk og likheter.",
            "Nordic languages share many common features and similarities.",
            "I dag skal vi lære om nordisk språk og kultur.",
            "Idag ska vi lära oss om nordiska språk och kultur.",
            "I dag skal vi lære om nordiske sprog og kultur.",
        ]
    
    # Initialize tokenizer with BPE
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    
    # Special tokens for Scandinavian languages
    special_tokens = [
        "<unk>", "<pad>", "<s>", "</s>", "<sep>",
        "<norwegian>", "<danish>", "<swedish>", "<mask>"
    ]
    
    # Train the tokenizer
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        min_frequency=2,
        show_progress=True,
    )
    
    tokenizer.train_from_iterator(sample_texts, trainer)
    
    # Add post-processing
    tokenizer.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> <s> $B </s>",
        special_tokens=[("<s>", tokenizer.token_to_id("<s>")), ("</s>", tokenizer.token_to_id("</s>"))],
    )
    
    logger.info(f"Tokenizer training completed. Vocabulary size: {tokenizer.get_vocab_size()}")
    return tokenizer

# ============================================================================
# Enhanced Training Functions
# ============================================================================

def train_model(model, data_loader, config, device, resume_from_checkpoint=None):
    """Enhanced training function with all production features"""
    
    model.to(device)
    
    # Compile model for faster training (PyTorch 2.0+)
    if config.get("compile_model", False) and hasattr(torch, 'compile'):
        logger.info("Compiling model for faster training...")
        model = torch.compile(model)
    
    # Optimizer with proper weight decay
    optimizer = AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        betas=(0.9, 0.95),
        eps=1e-8
    )
    
    # Cosine annealing with warm restarts
    scheduler = CosineAnnealingLR(
        optimizer, 
        T_max=config["max_steps"],
        eta_min=config["min_learning_rate"]
    )
    
    # Mixed precision training
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    
    # Training state
    start_step = 0
    if resume_from_checkpoint:
        checkpoint = torch.load(resume_from_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_step = checkpoint['step']
        logger.info(f"Resumed training from step {start_step}")
    
    model.train()
    step = start_step
    total_loss = 0.0
    log_interval = 100
    start_time = time.time()
    
    logger.info(f"Starting training from step {start_step}")
    
    # Training loop
    data_iter = iter(data_loader)
    
    while step < config["max_steps"]:
        accum_loss = 0.0
        for micro_step in range(config["gradient_accumulation_steps"]):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(data_loader)
                batch = next(data_iter)
            
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            
            # Forward pass with mixed precision
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    _, loss = model(input_ids, targets)
                    loss = loss / config["gradient_accumulation_steps"]
                
                scaler.scale(loss).backward()
            else:
                _, loss = model(input_ids, targets)
                loss = loss / config["gradient_accumulation_steps"]
                loss.backward()
            
            accum_loss += loss.item()
        
        # Optimizer step
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            optimizer.step()
        
        scheduler.step()
        optimizer.zero_grad()
        step += 1
        total_loss += accum_loss
        
        # Logging
        if step % log_interval == 0:
            elapsed_time = time.time() - start_time
            avg_loss = total_loss / log_interval
            lr = scheduler.get_last_lr()[0]
            tokens_per_sec = (log_interval * config["batch_size"] * config["gradient_accumulation_steps"] * GEMMA3_SCANDINAVIAN_CONFIG["context_length"]) / elapsed_time
            
            logger.info(
                f"Step {step:6d} | Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                f"Tokens/sec: {tokens_per_sec:.0f}"
            )
            total_loss = 0.0
            start_time = time.time()
        
        # Save checkpoint
        if step % config["save_interval"] == 0:
            save_checkpoint(model, optimizer, scheduler, step, accum_loss, f"checkpoint_step_{step}.pt")
        
        # Memory cleanup
        if step % 1000 == 0:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
    
    logger.info("Training completed!")
    return model

def save_checkpoint(model, optimizer, scheduler, step, loss, filename):
    """Enhanced checkpoint saving"""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'step': step,
        'loss': loss,
        'config': GEMMA3_SCANDINAVIAN_CONFIG,
        'training_config': TRAINING_CONFIG
    }
    
    # Save to temporary file first, then rename (atomic operation)
    temp_filename = f"{filename}.tmp"
    torch.save(checkpoint, temp_filename)
    os.rename(temp_filename, filename)
    logger.info(f"Saved checkpoint: {filename}")

def generate_text(model, tokenizer, prompt, max_length=200, temperature=0.8, top_k=50, device='cpu'):
    """Enhanced text generation with better sampling"""
    model.eval()
    
    # Tokenize prompt
    tokens = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([tokens], device=device)
    
    generated = input_ids
    
    with torch.no_grad():
        for _ in range(max_length):
            # Forward pass
            logits = model(generated)
            next_token_logits = logits[0, -1, :] / temperature
            
            # Top-k sampling
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                next_token_logits = torch.full_like(next_token_logits, -float('inf'))
                next_token_logits.scatter_(-1, top_k_indices, top_k_logits)
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check for end token or max length
            if generated.size(1) >= model.cfg["context_length"] - 1:
                break
            
            # Stop if we generate end token
            if next_token.item() == tokenizer.token_to_id("</s>"):
                break
    
    # Decode generated text
    generated_tokens = generated[0].tolist()
    generated_text = tokenizer.decode(generated_tokens)
    return generated_text

# ============================================================================
# Main Training Pipeline
# ============================================================================

def main():
    """Main training pipeline with full Scandinavian data"""
    
    # Setup
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple Silicon GPU")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU - WARNING: Training will be very slow!")
    
    # Create or load tokenizer
    tokenizer_path = "scandinavian_tokenizer.json"
    if os.path.exists(tokenizer_path):
        logger.info("Loading existing tokenizer...")
        tokenizer = Tokenizer.from_file(tokenizer_path)
    else:
        logger.info("Creating new Scandinavian tokenizer...")
        tokenizer = create_advanced_scandinavian_tokenizer(vocab_size=GEMMA3_SCANDINAVIAN_CONFIG["vocab_size"])
        tokenizer.save(tokenizer_path)
        logger.info(f"Tokenizer saved to {tokenizer_path}")
    
    # Update config with actual vocab size
    actual_vocab_size = tokenizer.get_vocab_size()
    GEMMA3_SCANDINAVIAN_CONFIG["vocab_size"] = actual_vocab_size
    logger.info(f"Final vocabulary size: {actual_vocab_size}")
    
    # Create data processor
    logger.info("Setting up data processor...")
    data_processor = ScandinavianDataProcessor(tokenizer, max_length=GEMMA3_SCANDINAVIAN_CONFIG["context_length"])
    
    # Load datasets
    logger.info("Loading all Scandinavian datasets...")
    data_processor.load_all_datasets()
    
    if not data_processor.datasets:
        logger.error("No datasets loaded! Cannot proceed with training.")
        return
    
    # Create streaming dataset
    logger.info("Creating streaming dataset...")
    text_generator = data_processor.process_datasets()
    dataset = ScandinavianIterableDataset(
        text_generator, 
        tokenizer, 
        max_length=GEMMA3_SCANDINAVIAN_CONFIG["context_length"]
    )
    
    # Create data loader
    data_loader = DataLoader(
        dataset,
        batch_size=TRAINING_CONFIG["batch_size"],
        num_workers=0,  # For iterable datasets, num_workers=0 to avoid issues
        pin_memory=True if device.type == "cuda" else False,
    )
    
    # Initialize model
    logger.info("Initializing Gemma 3 model...")
    model = Gemma3Model(GEMMA3_SCANDINAVIAN_CONFIG)
    
    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Model size: {total_params * 2 / 1e9:.2f} GB (bfloat16)")
    
    # Save model config
    with open("model_config.json", "w") as f:
        # Convert torch.dtype to string for JSON serialization
        config_for_json = GEMMA3_SCANDINAVIAN_CONFIG.copy()
        config_for_json["dtype"] = str(config_for_json["dtype"])
        json.dump(config_for_json, f, indent=2)
    
    # Check for existing checkpoint
    resume_checkpoint = None
    checkpoint_files = [f for f in os.listdir(".") if f.startswith("checkpoint_step_") and f.endswith(".pt")]
    if checkpoint_files:
        latest_checkpoint = max(checkpoint_files, key=lambda x: int(x.split("_")[2].split(".")[0]))
        resume_checkpoint = latest_checkpoint
        logger.info(f"Found existing checkpoint: {resume_checkpoint}")
    
    # Train the model
    logger.info("Starting training...")
    trained_model = train_model(
        model, 
        data_loader, 
        TRAINING_CONFIG, 
        device, 
        resume_from_checkpoint=resume_checkpoint
    )
    
    # Save final model
    final_checkpoint = {
        'model_state_dict': trained_model.state_dict(),
        'config': GEMMA3_SCANDINAVIAN_CONFIG,
        'training_config': TRAINING_CONFIG,
        'vocab_size': actual_vocab_size,
        'total_params': total_params
    }
    torch.save(final_checkpoint, "final_scandinavian_gemma3.pt")
    logger.info("Final model saved!")
    
    # Test text generation
    logger.info("Testing text generation capabilities...")
    test_prompts = [
        "Norge er et land",
        "Sverige är ett vackert",
        "Danmark har mange",
        "Skandinavien er en region",
        "I dag skal vi lære om",
        "Det norske språket",
        "Svenska kulturen",
        "Den danske hovedstad"
    ]
    
    for prompt in test_prompts:
        try:
            generated = generate_text(
                trained_model, 
                tokenizer, 
                prompt, 
                max_length=100, 
                temperature=0.7,
                device=device
            )
            logger.info(f"Prompt: '{prompt}'")
            logger.info(f"Generated: '{generated}'\n")
        except Exception as e:
            logger.error(f"Error generating text for '{prompt}': {e}")
    
    # Save generation script
    generation_script = '''#!/usr/bin/env python3
"""
Text generation script for trained Scandinavian Gemma 3 model
"""
import torch
from tokenizers import Tokenizer
import json

# Note: You need to include the model class definitions here (Gemma3Model, etc.)

def load_model():
    # Load tokenizer
    tokenizer = Tokenizer.from_file("scandinavian_tokenizer.json")
    
    # Load model
    checkpoint = torch.load("final_scandinavian_gemma3.pt", map_location="cpu")
    
    # Recreate model
    model = Gemma3Model(checkpoint['config'])
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, tokenizer

if __name__ == "__main__":
    model, tokenizer = load_model()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    while True:
        prompt = input("Enter prompt (or 'quit'): ")
        if prompt.lower() == 'quit':
            break
        
        generated = generate_text(model, tokenizer, prompt, device=device)
        print(f"Generated: {generated}")
'''
    
    with open("generate_text.py", "w") as f:
        f.write(generation_script)
    
    logger.info("Training pipeline completed successfully!")
    logger.info(f"Model saved as: final_scandinavian_gemma3.pt")
    logger.info(f"Tokenizer saved as: {tokenizer_path}")
    logger.info(f"Total parameters: {total_params:,}")
    
    return trained_model

if __name__ == "__main__":
    # Enable optimizations
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    
    # Run training
    main()
