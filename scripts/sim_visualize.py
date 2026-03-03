"""
LingBot-VLA 仿真可视化脚本

这个脚本展示如何在 RoboTwin 仿真环境中运行 LingBot-VLA 模型，
并可视化机器人执行任务的过程。

使用方法：
    # 1. 先安装 RoboTwin 仿真环境依赖
    cd /home/chenzeyang/桌面/lingbot-vla-main/datasets/RoboTwin
    pip install -e .
    
    # 2. 运行可视化
    python scripts/sim_visualize.py --task beat_block_hammer --instruction "敲击木块"
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from PIL import Image

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "lerobot" / "lingbot-vla"))
sys.path.insert(0, str(project_root / "datasets" / "RoboTwin"))

import torch
from glob import glob
from tqdm import tqdm
from safetensors import safe_open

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
    merged_weights = {}
    print(f"加载 {len(all_safetensors)} 个权重文件...")
    for file_path in tqdm(all_safetensors, desc="加载权重"):
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                merged_weights[key] = f.get_tensor(key)
    policy.load_state_dict(merged_weights, strict=True)
    return policy


class LingBotVLAPolicy:
    """LingBot-VLA 策略封装类，用于 RoboTwin 仿真"""
    
    def __init__(self, device="cpu"):
        self.device = device
        
        # 路径配置
        model_path = str(project_root / "models" / "lingbot-vla-4b")
        tokenizer_path = str(project_root / "models" / "Qwen2.5-VL-3B-Instruct")
        config_path = str(project_root / "lerobot" / "lingbot-vla" / "configs" / "vla" / "robotwin_load20000h.yaml")
        norm_stats_path = str(project_root / "lerobot" / "lingbot-vla" / "assets" / "norm_stats" / "robotwin_50.json")
        
        print("=" * 60)
        print("LingBot-VLA 初始化")
        print("=" * 60)
        
        # 加载配置
        print("[1/4] 加载配置...")
        self.config = PreTrainedConfig.from_pretrained(model_path)
        
        with open(config_path, 'r') as f:
            training_config = yaml.safe_load(f)
        
        training_model_config = training_config['model']
        training_model_config.update(training_config['train'])
        for k, v in training_model_config.items():
            v = getattr(self.config, k, training_model_config[k])
            setattr(self.config, k, v)
        
        self.config.attention_implementation = 'eager'
        self.config.tokenizer_path = tokenizer_path
        self.config.enable_expert_vision = False
        self.config.expert_vision_type = None
        self.config.hidden_act = 'silu'
        self.config.attention_dropout = 0.0
        self.config.use_sliding_window = False
        self.config.norm_qkv = False
        self.config.initializer_range = 0.02
        self.config.loss_type = 'L1_fm'
        self.config.action_dim = 14
        self.config.use_flash_attention_2 = False
        self.config.vlm_causal = False
        
        self.action_dim = training_config['train']['action_dim']
        self.chunk_size = training_config['train'].get('chunk_size', 50)
        
        # 合并 Qwen 配置
        print("[2/4] 加载 Qwen 配置...")
        qwen_config = AutoConfig.from_pretrained(tokenizer_path)
        self.config = merge_qwen_config(self.config, qwen_config)
        
        # 初始化处理器
        print("[3/4] 初始化处理器...")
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
        print("[4/4] 初始化模型...")
        start_time = time.time()
        self.policy = LingbotVlaPolicy(self.config, tokenizer_path=tokenizer_path)
        self.policy = load_model_weights(self.policy, model_path)
        self.policy = self.policy.float()
        self.policy.eval()
        
        if device == "cuda" and torch.cuda.is_available():
            self.policy = self.policy.cuda()
            self.use_cuda = True
        else:
            self.use_cuda = False
        
        print(f"模型加载完成! 耗时: {time.time() - start_time:.1f} 秒")
        print("=" * 60)
        
        # 状态
        self.instruction = None
        self.observation_window = None
    
    def set_language(self, instruction):
        """设置任务指令"""
        self.instruction = instruction
        print(f"设置指令: {instruction}")
    
    def reset(self):
        """重置观测窗口"""
        self.instruction = None
        self.observation_window = None
    
    def update_observation_window(self, img_arr, state):
        """更新观测窗口"""
        img_front, img_right, img_left = img_arr[0], img_arr[1], img_arr[2]
        
        # 调整图像大小
        def resize_img(img, size=224):
            if img.shape[:2] != (size, size):
                img_pil = Image.fromarray(img)
                img_pil = img_pil.resize((size, size), Image.BILINEAR)
                img = np.array(img_pil)
            return np.transpose(img, (2, 0, 1)) / 255.0
        
        self.observation_window = {
            "observation.images.cam_high": resize_img(img_front),
            "observation.images.cam_left_wrist": resize_img(img_left),
            "observation.images.cam_right_wrist": resize_img(img_right),
            "observation.state": state.astype(np.float32),
            "task": self.instruction,
        }
    
    @torch.no_grad()
    def get_action(self):
        """获取动作"""
        assert self.observation_window is not None, "请先调用 update_observation_window"
        assert self.instruction is not None, "请先调用 set_language"
        
        # 转换为 tensor
        observation = {}
        for k, v in self.observation_window.items():
            if isinstance(v, np.ndarray):
                observation[k] = torch.from_numpy(v).float()
            else:
                observation[k] = v
        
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
            "prompt": [self.instruction],
        }
        
        # 准备模型输入
        state_tensor = prepare_state(self.config, obs_dict)
        lang_tokens, lang_masks = prepare_language(self.config, self.language_tokenizer, obs_dict)
        images_tensor, img_masks, _ = prepare_images(self.config, self.image_processor, obs_dict)
        
        device = 'cuda' if self.use_cuda else 'cpu'
        dtype = torch.float32
        
        # 添加 batch 维度
        if len(images_tensor.shape) == 4:
            images_tensor = images_tensor.unsqueeze(0)
            img_masks = img_masks.unsqueeze(0)
        
        # 调用模型
        actions = self.policy.model.sample_actions(
            images_tensor.to(dtype=dtype, device=device),
            img_masks.to(device=device),
            lang_tokens.unsqueeze(0).to(device=device),
            lang_masks.unsqueeze(0).to(device=device),
            state_tensor.unsqueeze(0).to(dtype=dtype, device=device),
            vlm_causal=self.config.vlm_causal
        )
        
        # 后处理
        actions = actions.squeeze(0)[:, :self.action_dim].float().cpu().numpy()
        
        # 反归一化
        action_tensor = torch.from_numpy(actions)
        unnorm_data = self.normalizer.unnormalize({"action": action_tensor})
        actions = unnorm_data['action'].numpy()
        
        return actions


def run_simulation_demo():
    """运行仿真演示（不依赖 RoboTwin 环境）"""
    print("\n" + "=" * 60)
    print("LingBot-VLA 仿真演示")
    print("=" * 60)
    
    # 初始化策略
    policy = LingBotVLAPolicy(device="cpu")
    
    # 设置任务指令
    instruction = "打开微波炉门"
    policy.set_language(instruction)
    
    # 模拟观测数据
    print("\n模拟仿真环境观测...")
    dummy_images = [
        np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8),  # head camera
        np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8),  # right wrist
        np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8),  # left wrist
    ]
    dummy_state = np.zeros(14, dtype=np.float32)
    
    # 更新观测
    policy.update_observation_window(dummy_images, dummy_state)
    
    # 获取动作
    print("\n执行推理...")
    start_time = time.time()
    actions = policy.get_action()
    print(f"推理完成! 耗时: {time.time() - start_time:.2f} 秒")
    
    # 显示结果
    print("\n" + "=" * 60)
    print("动作序列")
    print("=" * 60)
    print(f"形状: {actions.shape}")
    print(f"\n前 5 步动作:")
    for i in range(min(5, len(actions))):
        left_arm = actions[i][:7]
        right_arm = actions[i][7:]
        print(f"  步骤 {i+1}:")
        print(f"    左臂: {left_arm.round(4)}")
        print(f"    右臂: {right_arm.round(4)}")
    
    print("\n" + "=" * 60)
    print("演示完成!")
    print("=" * 60)


def print_robotwin_setup_guide():
    """打印 RoboTwin 仿真环境设置指南"""
    guide = """
================================================================================
                    RoboTwin 仿真环境设置指南
================================================================================

要在完整的仿真环境中可视化 LingBot-VLA，请按以下步骤操作：

1. 安装 RoboTwin 依赖
--------------------------------------------------------------------------------
cd /home/chenzeyang/桌面/lingbot-vla-main/datasets/RoboTwin

# 安装 SAPIEN 仿真器 (需要 NVIDIA GPU)
pip install sapien

# 安装其他依赖
pip install opencv-python pyyaml

2. 配置评估参数
--------------------------------------------------------------------------------
创建评估配置文件 eval_config.yml:

task_name: beat_block_hammer          # 任务名称
task_config: demo_clean               # 任务配置
policy_name: policy.pi0.deploy_policy # 策略模块
ckpt_setting: lingbot-vla             # 检查点设置
instruction_type: simple              # 指令类型
seed: 42                              # 随机种子

3. 运行评估
--------------------------------------------------------------------------------
cd /home/chenzeyang/桌面/lingbot-vla-main/datasets/RoboTwin

python script/eval_policy.py --config eval_config.yml

4. 可用的任务列表
--------------------------------------------------------------------------------
- beat_block_hammer    : 用锤子敲击木块
- block_handover       : 积木交接
- container_place      : 容器放置
- diverse_bottles_pick : 多样瓶子抓取
- dual_bottles_pick    : 双瓶抓取
- empty_cup_place      : 空杯放置
- mug_hanging          : 马克杯悬挂
- pick_apple_messy     : 凌乱桌面苹果抓取
- shoe_place           : 鞋子放置
- ...

5. 视频录制
--------------------------------------------------------------------------------
在配置文件中设置 eval_video_log: true 可以录制评估视频。
视频保存在 eval_result/{task_name}/{policy_name}/... 目录下。

================================================================================
"""
    print(guide)


def main():
    parser = argparse.ArgumentParser(description="LingBot-VLA 仿真可视化")
    parser.add_argument("--demo", action="store_true", help="运行演示模式（不需要仿真环境）")
    parser.add_argument("--guide", action="store_true", help="显示 RoboTwin 设置指南")
    parser.add_argument("--task", type=str, default="beat_block_hammer", help="任务名称")
    parser.add_argument("--instruction", type=str, default="敲击木块", help="任务指令")
    args = parser.parse_args()
    
    if args.guide:
        print_robotwin_setup_guide()
        return
    
    if args.demo:
        run_simulation_demo()
        return
    
    # 尝试导入 RoboTwin 环境
    try:
        from envs import CONFIGS_PATH
        print("RoboTwin 环境已安装，可以运行完整仿真")
        # 这里可以添加完整的仿真代码
    except ImportError:
        print("RoboTwin 环境未安装，运行演示模式")
        print("使用 --guide 参数查看安装指南")
        print("-" * 40)
        run_simulation_demo()


if __name__ == "__main__":
    main()
