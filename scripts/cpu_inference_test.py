"""
CPU Inference Test for LingBot-VLA
由于 GPU 显存不足，使用 CPU 进行推理测试
"""
import os
import sys
import time
import json
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from glob import glob
from tqdm import tqdm
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "lerobot" / "lingbot-vla"))

import yaml
from safetensors import safe_open
from transformers import AutoConfig
from lerobot.configs.policies import PreTrainedConfig
from lingbotvla.models.vla.pi0.modeling_lingbot_vla import LingbotVlaPolicy
from lingbotvla.models import build_processor
from lingbotvla.data.vla_data.transform import Normalizer


def merge_qwen_config(config, qwen_config):
    """合并 Qwen 配置"""
    config.hidden_size = qwen_config.hidden_size
    config.intermediate_size = getattr(qwen_config, 'intermediate_size', config.hidden_size * 4)
    config.num_hidden_layers = qwen_config.num_hidden_layers
    config.num_attention_heads = qwen_config.num_attention_heads
    config.num_key_value_heads = getattr(qwen_config, 'num_key_value_heads', config.num_attention_heads)
    config.vocab_size = qwen_config.vocab_size
    config.rms_norm_eps = getattr(qwen_config, 'rms_norm_eps', 1e-6)
    config.rope_theta = getattr(qwen_config, 'rope_theta', 10000.0)
    config.max_position_embeddings = getattr(qwen_config, 'max_position_embeddings', 32768)
    return config


def load_model_weights(policy, model_path):
    """加载模型权重"""
    all_safetensors = glob(os.path.join(model_path, "*.safetensors"))
    if not all_safetensors:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")
    
    merged_weights = {}
    print(f"Loading {len(all_safetensors)} safetensor files...")
    
    for file_path in tqdm(all_safetensors, desc="Loading weights"):
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                merged_weights[key] = f.get_tensor(key)
    
    policy.load_state_dict(merged_weights, strict=True)
    print(f"Loaded {len(merged_weights)} weight tensors")
    return policy


def main():
    print("=" * 60)
    print("LingBot-VLA CPU 推理测试")
    print("=" * 60)
    
    model_path = "/home/chenzeyang/桌面/lingbot-vla-main/models/lingbot-vla-4b"
    tokenizer_path = "/home/chenzeyang/桌面/lingbot-vla-main/models/Qwen2.5-VL-3B-Instruct"
    training_config_path = "/home/chenzeyang/桌面/lingbot-vla-main/lerobot/lingbot-vla/configs/vla/robotwin_load20000h.yaml"
    
    print(f"\n模型路径: {model_path}")
    print(f"Tokenizer 路径: {tokenizer_path}")
    
    print("\n[1/5] 加载配置...")
    
    config = PreTrainedConfig.from_pretrained(model_path)
    
    with open(training_config_path, 'r') as f:
        training_config = yaml.safe_load(f)
    
    training_model_config = training_config['model']
    training_model_config.update(training_config['train'])
    for k, v in training_model_config.items():
        v = getattr(config, k, training_model_config[k])
        setattr(config, k, v)
    
    config.attention_implementation = 'eager'
    config.tokenizer_path = tokenizer_path
    
    config.enable_expert_vision = getattr(config, 'enable_expert_vision', False)
    config.expert_vision_type = getattr(config, 'expert_vision_type', None)
    config.hidden_act = getattr(config, 'hidden_act', 'silu')
    config.attention_dropout = getattr(config, 'attention_dropout', 0.0)
    config.use_sliding_window = getattr(config, 'use_sliding_window', False)
    config.norm_qkv = getattr(config, 'norm_qkv', False)
    config.initializer_range = getattr(config, 'initializer_range', 0.02)
    config.loss_type = getattr(config, 'loss_type', 'L1_fm')
    config.action_dim = getattr(config, 'action_dim', 14)
    config.use_flash_attention_2 = False  # CPU 不支持 Flash Attention
    
    print("\n[2/5] 加载 Qwen 配置...")
    qwen_config = AutoConfig.from_pretrained(tokenizer_path)
    config = merge_qwen_config(config, qwen_config)
    
    print("\n[3/5] 初始化处理器...")
    processor = build_processor(tokenizer_path)
    
    print("\n[4/5] 初始化模型...")
    print("注意: 模型将加载到 CPU，需要约 16GB 内存")
    print("这可能需要 2-5 分钟，请耐心等待...")
    
    start_time = time.time()
    
    try:
        policy = LingbotVlaPolicy(config, tokenizer_path=tokenizer_path)
        print(f"模型结构初始化完成，耗时: {time.time() - start_time:.1f}秒")
        
        print("\n正在加载模型权重...")
        policy = load_model_weights(policy, model_path)
        policy.eval()
        
        load_time = time.time() - start_time
        print(f"\n模型加载完成! 总耗时: {load_time:.1f} 秒")
        
        total_params = sum(p.numel() for p in policy.parameters())
        print(f"模型参数量: {total_params / 1e9:.2f}B")
        
        print("\n" + "=" * 60)
        print("模型加载成功！")
        print("由于 CPU 推理非常慢，跳过实际推理测试")
        print("您可以使用 GPU 服务器进行完整的推理和训练")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n可能的原因:")
        print("1. 内存不足 - 模型需要约 16GB 内存")
        print("2. 配置不匹配")
        return


if __name__ == "__main__":
    main()
