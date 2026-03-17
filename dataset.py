"""
数据集处理模块
处理 Zarr 数据并转换为 Diffusion Policy 训练格式
"""

import torch
from torch.utils.data import Dataset, DataLoader
import zarr
import numpy as np
from typing import Dict, Tuple, Optional
import yaml


class DiffusionPolicyDataset(Dataset):
    """
    Diffusion Policy 数据集
    
    将原始演示数据切分为：
    - 输入: 历史观测 (images + ee_poses + gripper)
    - 输出: 未来动作序列 (action chunk)
    """
    
    def __init__(
        self,
        zarr_path: str,
        history_len: int = 4,
        horizon: int = 8,
        train: bool = True,
        train_split: float = 0.9
    ):
        """
        Args:
            zarr_path: Zarr 数据路径
            history_len: 观测历史长度
            horizon: 预测未来动作数
            train: 是否为训练集
            train_split: 训练集比例
        """
        self.root = zarr.open(zarr_path, mode='r')
        self.history_len = history_len
        self.horizon = horizon
        
        # 获取所有 episode
        self.episodes = list(self.root.episodes.keys())
        
        # 划分训练/验证集
        split_idx = int(len(self.episodes) * train_split)
        if train:
            self.episodes = self.episodes[:split_idx]
        else:
            self.episodes = self.episodes[split_idx:]
        
        # 构建样本索引
        self.samples = []
        self._build_index()
        
        print(f"Dataset loaded: {len(self.samples)} samples from {len(self.episodes)} episodes")
        
        # 计算归一化统计
        self._compute_stats()
    
    def _build_index(self):
        """为每个 episode 构建切分索引"""
        for ep_name in self.episodes:
            ep = self.root.episodes[ep_name]
            length = ep.attrs['length']
            
            # 需要足够的历史和未来
            for t in range(self.history_len, length - self.horizon):
                self.samples.append((ep_name, t))
    
    def _compute_stats(self):
        """计算归一化统计量"""
        print("Computing normalization stats...")
        
        all_actions = []
        all_ee_poses = []
        
        for ep_name in self.episodes:
            ep = self.root.episodes[ep_name]
            all_actions.append(ep.actions[:])
            all_ee_poses.append(ep.ee_poses[:])
        
        all_actions = np.concatenate(all_actions, axis=0)
        all_ee_poses = np.concatenate(all_ee_poses, axis=0)
        
        # Action 统计
        self.action_mean = torch.tensor(all_actions.mean(axis=0), dtype=torch.float32)
        self.action_std = torch.tensor(all_actions.std(axis=0) + 1e-8, dtype=torch.float32)
        
        # EE pose 统计
        self.ee_mean = torch.tensor(all_ee_poses.mean(axis=0), dtype=torch.float32)
        self.ee_std = torch.tensor(all_ee_poses.std(axis=0) + 1e-8, dtype=torch.float32)
        
        print(f"  Action mean: {self.action_mean.numpy()}")
        print(f"  Action std: {self.action_std.numpy()}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[Dict, torch.Tensor]:
        ep_name, t = self.samples[idx]
        ep = self.root.episodes[ep_name]
        
        # 获取历史观测
        history_images = []
        history_ee = []
        history_gripper = []
        
        for i in range(t - self.history_len, t):
            history_images.append(ep.images[i])
            history_ee.append(ep.ee_poses[i])
            history_gripper.append(ep.gripper_states[i])
        
        # 获取未来动作序列
        future_actions = []
        for i in range(t, t + self.horizon):
            future_actions.append(ep.actions[i])
        
        # 转换为 tensor
        # 图像: (H, C, H_img, W_img)
        images = torch.tensor(np.array(history_images), dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        
        # EE poses: (H, 4)
        ee_poses = torch.tensor(np.array(history_ee), dtype=torch.float32)
        ee_poses = (ee_poses - self.ee_mean) / self.ee_std
        
        # Gripper: (H, 1)
        gripper = torch.tensor(np.array(history_gripper), dtype=torch.float32).unsqueeze(-1)
        
        # Actions: (H, 5)
        actions = torch.tensor(np.array(future_actions), dtype=torch.float32)
        actions = (actions - self.action_mean) / self.action_std
        
        # 组合观测
        obs = {
            'images': images,
            'ee_poses': ee_poses,
            'gripper': gripper,
        }
        
        return obs, actions
    
    def get_stats(self) -> Dict:
        """获取归一化统计量"""
        return {
            'action_mean': self.action_mean,
            'action_std': self.action_std,
            'ee_mean': self.ee_mean,
            'ee_std': self.ee_std
        }


def create_dataloaders(
    zarr_path: str,
    history_len: int = 4,
    horizon: int = 8,
    batch_size: int = 32,
    num_workers: int = 4,
    train_split: float = 0.9
) -> Tuple[DataLoader, DataLoader, DiffusionPolicyDataset]:
    """
    创建训练和验证 DataLoader
    
    Returns:
        train_loader, val_loader, train_dataset (用于获取统计量)
    """
    # 训练集
    train_dataset = DiffusionPolicyDataset(
        zarr_path=zarr_path,
        history_len=history_len,
        horizon=horizon,
        train=True,
        train_split=train_split
    )
    
    # 验证集
    val_dataset = DiffusionPolicyDataset(
        zarr_path=zarr_path,
        history_len=history_len,
        horizon=horizon,
        train=False,
        train_split=train_split
    )
    
    # DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, train_dataset


def create_dataloaders_from_config(config_path: str = "config.yaml"):
    """从配置文件创建 DataLoader"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    dataset_config = config['dataset']
    data_config = config['data']
    
    return create_dataloaders(
        zarr_path=data_config['output_path'],
        history_len=dataset_config['history_len'],
        horizon=dataset_config['horizon'],
        batch_size=dataset_config['batch_size'],
        num_workers=dataset_config['num_workers'],
        train_split=dataset_config['train_split']
    )


if __name__ == "__main__":
    # 测试数据集
    dataset = DiffusionPolicyDataset(
        zarr_path="demonstrations.zarr",
        history_len=4,
        horizon=8
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # 测试取一个样本
    obs, actions = dataset[0]
    print(f"\nSample observation:")
    print(f"  images shape: {obs['images'].shape}")
    print(f"  ee_poses shape: {obs['ee_poses'].shape}")
    print(f"  gripper shape: {obs['gripper'].shape}")
    print(f"  actions shape: {actions.shape}")
    
    # 测试 DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    for batch_obs, batch_actions in loader:
        print(f"\nBatch shapes:")
        print(f"  images: {batch_obs['images'].shape}")
        print(f"  actions: {batch_actions.shape}")
        break
    
    print("\nDataset test passed!")
