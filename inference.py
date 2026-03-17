"""
推理部署脚本
运行训练好的 Diffusion Policy 进行闭环控制
"""

import torch
import numpy as np
import yaml
import argparse
from typing import Optional, List, Dict

from diffusion_policy import DiffusionPolicy
from noise_scheduler import DDPMScheduler
from env_setup import make_env_simple


class DiffusionPolicyController:
    """
    Diffusion Policy 闭环控制器
    
    实现 action chunking 机制：
    - 当 action_queue 为空时，采样新的 action chunk
    - 否则直接执行队列中的动作
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        num_inference_steps: int = 20
    ):
        """
        Args:
            model_path: 模型 checkpoint 路径
            device: 计算设备
            num_inference_steps: 推理扩散步数（可少于训练步数以加速）
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_inference_steps = num_inference_steps
        
        # 加载模型
        self._load_model(model_path)
        
        # 创建调度器
        self.scheduler = DDPMScheduler(
            num_train_timesteps=self.model.num_diffusion_steps
        )
        
        # 观测历史缓冲区
        self.history_len = self.model.obs_encoder.history_len
        self.horizon = self.model.horizon
        self.obs_history: List[Dict] = []
        
        # 动作队列（用于 action chunking）
        self.action_queue: List[np.ndarray] = []
    
    def _load_model(self, model_path: str):
        """加载模型和归一化参数"""
        print(f"Loading model from {model_path}...")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 获取配置
        config = checkpoint.get('config', {})
        model_config = config.get('model', {})
        dataset_config = config.get('dataset', {})
        
        # 创建模型
        self.model = DiffusionPolicy(
            action_dim=model_config.get('action_dim', 5),
            horizon=dataset_config.get('horizon', 8),
            history_len=dataset_config.get('history_len', 4),
            cond_dim=model_config.get('cond_dim', 256),
            hidden_dim=model_config.get('hidden_dim', 256),
            num_diffusion_steps=model_config.get('num_diffusion_steps', 100)
        ).to(self.device)
        
        # 加载权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # 加载归一化参数
        self.action_mean = checkpoint['action_mean'].to(self.device)
        self.action_std = checkpoint['action_std'].to(self.device)
        self.ee_mean = checkpoint.get('ee_mean', torch.zeros(4)).to(self.device)
        self.ee_std = checkpoint.get('ee_std', torch.ones(4)).to(self.device)
        
        print(f"✓ Model loaded")
        print(f"  Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  Horizon: {self.horizon}, History: {self.history_len}")
    
    def reset(self):
        """重置控制器状态"""
        self.obs_history = []
        self.action_queue = []
    
    def update_observation(self, obs: Dict):
        """
        添加新观测到历史
        
        Args:
            obs: 原始环境观测，需包含 'image', 'ee_pose', 'gripper'
        """
        # 处理观测
        obs_processed = self._process_observation(obs)
        
        self.obs_history.append(obs_processed)
        
        # 保持固定长度
        if len(self.obs_history) > self.history_len:
            self.obs_history.pop(0)
    
    def _process_observation(self, obs: Dict) -> Dict[str, np.ndarray]:
        """处理原始观测为模型输入格式"""
        # 图像
        image = obs.get('frontview_image', obs.get('image'))
        
        # 末端位姿
        if 'ee_pose' in obs:
            ee_pose = obs['ee_pose']
        else:
            # 从原始观测提取
            ee_pos = obs.get('robot0_eef_pos')
            ee_quat = obs.get('robot0_eef_quat')
            
            if ee_pos is not None and ee_quat is not None:
                # 提取 yaw
                w, x, y, z = ee_quat
                yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                ee_pose = np.array([ee_pos[0], ee_pos[1], ee_pos[2], yaw])
            else:
                ee_pose = np.zeros(4)
        
        # 夹爪状态
        if 'gripper' in obs:
            gripper = obs['gripper']
        else:
            gripper_qpos = obs.get('robot0_gripper_qpos', np.zeros(2))
            gripper = np.array([(gripper_qpos[0] + gripper_qpos[1]) / 2])
        
        return {
            'image': image,
            'ee_pose': ee_pose,
            'gripper': gripper
        }
    
    def _prepare_obs_tensor(self) -> Dict[str, torch.Tensor]:
        """将观测历史转换为模型输入 tensor"""
        images = []
        ee_poses = []
        grippers = []
        
        for obs in self.obs_history:
            images.append(obs['image'])
            ee_poses.append(obs['ee_pose'])
            grippers.append(obs['gripper'])
        
        # 转换为 tensor
        images = torch.tensor(np.array(images), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        images = images.unsqueeze(0).to(self.device)  # (1, H, C, H_img, W_img)
        
        ee_poses = torch.tensor(np.array(ee_poses), dtype=torch.float32)
        ee_poses = (ee_poses - self.ee_mean.cpu()) / self.ee_std.cpu()
        ee_poses = ee_poses.unsqueeze(0).to(self.device)  # (1, H, 4)
        
        grippers = torch.tensor(np.array(grippers), dtype=torch.float32).unsqueeze(-1)
        grippers = grippers.unsqueeze(0).to(self.device)  # (1, H, 1)
        
        return {
            'images': images,
            'ee_poses': ee_poses,
            'gripper': grippers
        }
    
    def _sample_action_chunk(self) -> np.ndarray:
        """采样新的 action chunk"""
        if len(self.obs_history) < self.history_len:
            # 历史不够，返回零动作
            return np.zeros((self.horizon, 5))
        
        # 准备输入
        obs_tensor = self._prepare_obs_tensor()
        
        # 采样
        with torch.no_grad():
            action_chunk_norm = self.scheduler.sample(
                self.model,
                shape=(1, self.horizon, 5),
                obs=obs_tensor,
                device=str(self.device),
                num_inference_steps=self.num_inference_steps
            )
        
        # 反归一化
        action_chunk = action_chunk_norm * self.action_std + self.action_mean
        action_chunk = action_chunk.cpu().numpy()[0]  # (H, 5)
        
        return action_chunk
    
    def get_action(self) -> np.ndarray:
        """
        获取下一个动作
        
        Returns:
            action: [dx, dy, dz, dyaw, gripper] shape (5,)
        """
        # 如果队列有动作，直接返回
        if len(self.action_queue) > 0:
            return self.action_queue.pop(0)
        
        # 需要采样新的 action chunk
        action_chunk = self._sample_action_chunk()
        
        # 存入队列
        self.action_queue = list(action_chunk)
        
        # 返回第一个动作
        return self.action_queue.pop(0)
    
    def run_episode(
        self,
        env,
        max_steps: int = 500,
        render: bool = True
    ) -> Dict:
        """
        运行一个完整 episode
        
        Args:
            env: 环境
            max_steps: 最大步数
            render: 是否渲染
        
        Returns:
            info: 包含 success, steps, reward 等信息
        """
        obs = env.reset()
        self.reset()
        
        episode_reward = 0.0
        steps = 0
        success = False
        
        for step in range(max_steps):
            # 更新观测历史
            self.update_observation(obs)
            
            # 获取动作
            action = self.get_action()
            
            # 执行
            obs, reward, done, info = env.step(action)
            episode_reward += reward
            
            # 检查成功
            if info.get('success', False):
                success = True
                if not done:
                    # 继续到 done
                    pass
            
            # 渲染
            if render:
                env.render()
            
            steps += 1
            
            if done:
                break
        
        return {
            'success': success,
            'steps': steps,
            'reward': episode_reward,
            'info': info
        }


def evaluate_policy(
    model_path: str,
    num_episodes: int = 10,
    max_steps: int = 500,
    num_inference_steps: int = 20,
    device: str = "cuda"
):
    """
    评估策略性能
    
    Args:
        model_path: 模型路径
        num_episodes: 评估 episode 数
        max_steps: 每 episode 最大步数
        num_inference_steps: 推理扩散步数
        device: 计算设备
    """
    # 创建控制器
    controller = DiffusionPolicyController(
        model_path=model_path,
        device=device,
        num_inference_steps=num_inference_steps
    )
    
    # 创建环境
    env = make_env_simple(has_renderer=True)
    
    # 评估
    print(f"\n{'='*50}")
    print(f"Evaluating for {num_episodes} episodes")
    print(f"{'='*50}\n")
    
    results = []
    
    for ep in range(num_episodes):
        print(f"Episode {ep+1}/{num_episodes}...", end=' ')
        
        result = controller.run_episode(env, max_steps=max_steps, render=True)
        results.append(result)
        
        status = "✓ Success" if result['success'] else "✗ Fail"
        print(f"{status} in {result['steps']} steps (reward: {result['reward']:.2f})")
    
    # 统计
    successes = sum(1 for r in results if r['success'])
    avg_steps = np.mean([r['steps'] for r in results])
    avg_reward = np.mean([r['reward'] for r in results])
    
    print(f"\n{'='*50}")
    print("Evaluation Results")
    print(f"{'='*50}")
    print(f"Success rate: {successes}/{num_episodes} ({successes/num_episodes:.1%})")
    print(f"Average steps: {avg_steps:.1f}")
    print(f"Average reward: {avg_reward:.2f}")
    print(f"{'='*50}")
    
    env.close()


def interactive_control(
    model_path: str,
    device: str = "cuda",
    num_inference_steps: int = 20
):
    """
    交互式控制
    运行策略并显示，可手动重置
    """
    controller = DiffusionPolicyController(
        model_path=model_path,
        device=device,
        num_inference_steps=num_inference_steps
    )
    
    env = make_env_simple(has_renderer=True)
    
    print("\n" + "="*50)
    print("Interactive Policy Control")
    print("="*50)
    print("Press Ctrl+C to exit")
    print("="*50 + "\n")
    
    episode_num = 0
    
    try:
        while True:
            episode_num += 1
            print(f"\nRunning Episode {episode_num}...")
            
            result = controller.run_episode(env, max_steps=500, render=True)
            
            status = "✓ Success" if result['success'] else "✗ Fail"
            print(f"{status} in {result['steps']} steps")
            
            input("\nPress Enter for next episode, or Ctrl+C to exit...")
    
    except KeyboardInterrupt:
        print("\n\nExiting...")
    
    env.close()
    print("Done!")


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description="Run Diffusion Policy")
    
    parser.add_argument(
        '--checkpoint', '-c',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--mode', '-m',
        type=str,
        choices=['evaluate', 'interactive'],
        default='evaluate',
        help='Run mode'
    )
    parser.add_argument(
        '--num-episodes', '-n',
        type=int,
        default=10,
        help='Number of episodes for evaluation'
    )
    parser.add_argument(
        '--num-inference-steps',
        type=int,
        default=20,
        help='Number of diffusion steps for inference (fewer = faster)'
    )
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'evaluate':
        evaluate_policy(
            model_path=args.checkpoint,
            num_episodes=args.num_episodes,
            num_inference_steps=args.num_inference_steps,
            device=args.device
        )
    elif args.mode == 'interactive':
        interactive_control(
            model_path=args.checkpoint,
            num_inference_steps=args.num_inference_steps,
            device=args.device
        )


if __name__ == "__main__":
    main()
