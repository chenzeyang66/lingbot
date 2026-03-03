"""
LingBot-VLA 推理演示脚本
输入：图像 + 语言指令
输出：机器人动作序列

使用方法：
    python scripts/inference_demo.py --task "打开微波炉门"
    python scripts/inference_demo.py --task "pick up the cup" --image path/to/image.jpg
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from glob import glob
from tqdm import tqdm

import torch
from safetensors import safe_open

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent / "lerobot" / "lingbot-vla"))

import yaml
from types import SimpleNamespace
from transformers import AutoConfig
from lerobot.configs.policies import PreTrainedConfig
from lingbotvla.models.vla.pi0.modeling_lingbot_vla import LingbotVlaPolicy
from lingbotvla.models import build_processor
from lingbotvla.data.vla_data.transform import Normalizer, prepare_images, prepare_language, prepare_state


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
    print(f"加载 {len(all_safetensors)} 个权重文件...")
    
    for file_path in tqdm(all_safetensors, desc="加载权重"):
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                merged_weights[key] = f.get_tensor(key)
    
    policy.load_state_dict(merged_weights, strict=True)
    return policy


def create_dummy_images(size=224):
    """创建虚拟图像用于测试"""
    dummy = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
    return {
        "cam_high": dummy.copy(),
        "cam_left_wrist": dummy.copy(), 
        "cam_right_wrist": dummy.copy(),
    }


def load_images(image_path=None, size=224):
    """加载图像，如果没有提供则使用虚拟图像"""
    if image_path and os.path.exists(image_path):
        img = Image.open(image_path).convert("RGB")
        img = img.resize((size, size), Image.BILINEAR)
        img_array = np.array(img)
        return {
            "cam_high": img_array.copy(),
            "cam_left_wrist": img_array.copy(),
            "cam_right_wrist": img_array.copy(),
        }
    else:
        print("未提供图像，使用随机图像进行演示...")
        return create_dummy_images(size)


class LingBotVLAInference:
    """LingBot-VLA 推理类"""
    
    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        config_path: str,
        norm_stats_path: str,
        device: str = "cpu",
    ):
        self.device = device
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        
        print("=" * 60)
        print("LingBot-VLA 推理初始化")
        print("=" * 60)
        print(f"模型路径: {model_path}")
        print(f"设备: {device}")
        
        # 加载配置
        print("\n[1/4] 加载配置...")
        self.config = PreTrainedConfig.from_pretrained(model_path)
        
        with open(config_path, 'r') as f:
            training_config = yaml.safe_load(f)
        
        # 更新配置
        training_model_config = training_config['model']
        training_model_config.update(training_config['train'])
        for k, v in training_model_config.items():
            v = getattr(self.config, k, training_model_config[k])
            setattr(self.config, k, v)
        
        self.config.attention_implementation = 'eager'
        self.config.tokenizer_path = tokenizer_path
        self.config.enable_expert_vision = getattr(self.config, 'enable_expert_vision', False)
        self.config.expert_vision_type = getattr(self.config, 'expert_vision_type', None)
        self.config.hidden_act = getattr(self.config, 'hidden_act', 'silu')
        self.config.attention_dropout = getattr(self.config, 'attention_dropout', 0.0)
        self.config.use_sliding_window = getattr(self.config, 'use_sliding_window', False)
        self.config.norm_qkv = getattr(self.config, 'norm_qkv', False)
        self.config.initializer_range = getattr(self.config, 'initializer_range', 0.02)
        self.config.loss_type = getattr(self.config, 'loss_type', 'L1_fm')
        self.config.action_dim = getattr(self.config, 'action_dim', 14)
        self.config.use_flash_attention_2 = False
        self.config.vlm_causal = getattr(self.config, 'vlm_causal', False)
        
        self.action_dim = training_config['train']['action_dim']
        self.chunk_size = training_config['train'].get('chunk_size', 50)
        
        # 合并 Qwen 配置
        print("\n[2/4] 加载 Qwen 配置...")
        qwen_config = AutoConfig.from_pretrained(tokenizer_path)
        self.config = merge_qwen_config(self.config, qwen_config)
        
        # 初始化处理器
        print("\n[3/4] 初始化处理器...")
        self.processor = build_processor(tokenizer_path)
        self.language_tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.image_processor
        
        # 加载归一化统计
        with open(norm_stats_path) as f:
            norm_stats_data = json.load(f)
        
        self.normalizer = Normalizer(
            norm_stats=norm_stats_data['norm_stats'],
            from_file=True,
            data_type='robotwin',
            norm_type={
                "observation.images.cam_high": "identity",
                "observation.images.cam_left_wrist": "identity",
                "observation.images.cam_right_wrist": "identity",
                "observation.state": "bounds_99_woclip",
                "action": "bounds_99_woclip",
            },
        )
        
        # 初始化模型
        print("\n[4/4] 初始化模型...")
        print(f"注意: 模型将加载到 {device}，这可能需要几分钟...")
        
        start_time = time.time()
        self.policy = LingbotVlaPolicy(self.config, tokenizer_path=tokenizer_path)
        self.policy = load_model_weights(self.policy, model_path)
        self.policy.eval()
        self.policy.action_dim = self.action_dim
        self.policy.chunk_size = self.chunk_size
        self.policy.normalizer = self.normalizer
        
        self.use_cuda = device == "cuda" and torch.cuda.is_available()
        if self.use_cuda:
            self.policy = self.policy.cuda()
        
        # 将模型转换为 float32 以兼容 CPU
        self.policy = self.policy.float()
        
        load_time = time.time() - start_time
        print(f"\n模型加载完成! 耗时: {load_time:.1f} 秒")
        
        total_params = sum(p.numel() for p in self.policy.parameters())
        print(f"模型参数量: {total_params / 1e9:.2f}B")
        print("=" * 60)
    
    def preprocess_observation(self, images: dict, state: np.ndarray, task: str):
        """预处理观测数据"""
        observation = {
            "observation.images.cam_high": images["cam_high"],
            "observation.images.cam_left_wrist": images["cam_left_wrist"],
            "observation.images.cam_right_wrist": images["cam_right_wrist"],
            "observation.state": state,
            "task": task,
        }
        
        # 调整图像大小并归一化
        for key in ["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]:
            img = observation[key]
            if img.shape[:2] != (224, 224):
                img_pil = Image.fromarray(img)
                img_pil = img_pil.resize((224, 224), Image.BILINEAR)
                img = np.array(img_pil)
            img = np.transpose(img, (2, 0, 1)) / 255.0
            observation[key] = img
        
        # 转换为 tensor
        for k, v in observation.items():
            if isinstance(v, np.ndarray):
                observation[k] = torch.from_numpy(v).float()
        
        return observation
    
    @torch.no_grad()
    def infer(self, images: dict, state: np.ndarray, task: str) -> np.ndarray:
        """
        执行推理
        
        Args:
            images: 包含 cam_high, cam_left_wrist, cam_right_wrist 的图像字典
            state: 机器人状态向量 (14维)
            task: 任务指令字符串
            
        Returns:
            actions: 动作序列 (chunk_size, action_dim)
        """
        print(f"\n执行推理...")
        print(f"任务指令: {task}")
        
        # 预处理
        observation = self.preprocess_observation(images, state, task)
        
        # 归一化
        normalized_obs = self.normalizer.normalize(observation)
        
        # 准备输入
        base_image = (normalized_obs["observation.images.cam_high"] * 255).to(torch.uint8)
        left_wrist_image = (normalized_obs["observation.images.cam_left_wrist"] * 255).to(torch.uint8)
        right_wrist_image = (normalized_obs["observation.images.cam_right_wrist"] * 255).to(torch.uint8)
        
        obs_dict = {
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": left_wrist_image,
                "right_wrist_0_rgb": right_wrist_image
            },
            "state": normalized_obs["observation.state"].to(torch.float32),
            "prompt": [task],
        }
        
        # 准备模型输入
        state_tensor = prepare_state(self.config, obs_dict)
        lang_tokens, lang_masks = prepare_language(self.config, self.language_tokenizer, obs_dict)
        images_tensor, img_masks, _ = prepare_images(self.config, self.image_processor, obs_dict)
        
        model_input = {
            'images': images_tensor,
            'img_masks': img_masks,
            'state': state_tensor,
            'lang_tokens': lang_tokens,
            'lang_masks': lang_masks,
        }
        
        # 推理
        print("正在生成动作序列 (CPU 推理较慢，请耐心等待)...")
        start_time = time.time()
        
        # 确定设备和数据类型
        if self.use_cuda:
            device = 'cuda'
            dtype = torch.float32
        else:
            device = 'cpu'
            dtype = torch.float32
        
        # 添加 batch 维度
        if len(model_input['images'].shape) == 4:
            model_input['images'] = model_input['images'].unsqueeze(0)
            model_input['img_masks'] = model_input['img_masks'].unsqueeze(0)
        
        # 调用模型的 sample_actions 方法
        actions = self.policy.model.sample_actions(
            model_input['images'].to(dtype=dtype, device=device), 
            model_input['img_masks'].to(device=device), 
            model_input['lang_tokens'].unsqueeze(0).to(device=device), 
            model_input['lang_masks'].unsqueeze(0).to(device=device), 
            model_input['state'].unsqueeze(0).to(dtype=dtype, device=device), 
            vlm_causal=self.config.vlm_causal
        )
        
        # 后处理
        actions = actions.squeeze(0)[:, :self.action_dim].float().cpu().numpy()
        
        # 反归一化
        action_tensor = torch.from_numpy(actions)
        unnorm_obs = {"action": action_tensor}
        unnorm_data = self.normalizer.unnormalize(unnorm_obs)
        actions = unnorm_data['action'].numpy()
        
        inference_time = time.time() - start_time
        print(f"推理完成! 耗时: {inference_time:.2f} 秒")
        
        return actions


def main():
    parser = argparse.ArgumentParser(description="LingBot-VLA 推理演示")
    parser.add_argument("--task", type=str, default="打开微波炉门", help="任务指令")
    parser.add_argument("--image", type=str, default=None, help="输入图像路径（可选）")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="推理设备")
    args = parser.parse_args()
    
    # 路径配置
    model_path = "/home/chenzeyang/桌面/lingbot-vla-main/models/lingbot-vla-4b"
    tokenizer_path = "/home/chenzeyang/桌面/lingbot-vla-main/models/Qwen2.5-VL-3B-Instruct"
    config_path = "/home/chenzeyang/桌面/lingbot-vla-main/lerobot/lingbot-vla/configs/vla/robotwin_load20000h.yaml"
    norm_stats_path = "/home/chenzeyang/桌面/lingbot-vla-main/lerobot/lingbot-vla/assets/norm_stats/robotwin_50.json"
    
    # 检查路径
    if not os.path.exists(model_path):
        print(f"错误: 模型路径不存在: {model_path}")
        return
    
    # 初始化推理器
    inferencer = LingBotVLAInference(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        config_path=config_path,
        norm_stats_path=norm_stats_path,
        device=args.device,
    )
    
    # 加载图像
    images = load_images(args.image)
    
    # 创建虚拟状态（14维：左臂7维 + 右臂7维）
    state = np.zeros(14, dtype=np.float32)
    
    # 执行推理
    actions = inferencer.infer(images, state, args.task)
    
    # 打印结果
    print("\n" + "=" * 60)
    print("推理结果")
    print("=" * 60)
    print(f"任务: {args.task}")
    print(f"动作序列形状: {actions.shape}")
    print(f"  - 时间步数: {actions.shape[0]}")
    print(f"  - 动作维度: {actions.shape[1]}")
    print(f"\n前 5 步动作:")
    for i in range(min(5, len(actions))):
        print(f"  步骤 {i+1}: {actions[i][:7].round(4)} (左臂) | {actions[i][7:].round(4)} (右臂)")
    
    print("\n动作维度说明:")
    print("  - 维度 0-6: 左臂关节角度")
    print("  - 维度 7-13: 右臂关节角度")
    print("=" * 60)


if __name__ == "__main__":
    main()
