"""
Diffusion Policy 模型定义
包含观测编码器和去噪网络
"""

import torch
import torch.nn as nn
import math


class SinusoidalPositionalEmbedding(nn.Module):
    """
    正弦位置编码，用于时间步 t
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) 时间步
        
        Returns:
            emb: (B, dim) 位置编码
        """
        device = t.device
        half_dim = self.dim // 2
        
        # 计算频率
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        
        # 编码
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        
        return emb


class ObservationEncoder(nn.Module):
    """
    观测编码器
    
    将多模态观测（图像 + 状态）编码为条件向量
    """
    
    def __init__(
        self,
        image_size: int = 84,
        history_len: int = 4,
        state_dim: int = 5,  # 4 (ee_pose) + 1 (gripper)
        hidden_dim: int = 256
    ):
        super().__init__()
        
        self.history_len = history_len
        self.image_channels = 3  # RGB
        
        # 图像编码器 (CNN)
        # 输入: (B, H*3, 84, 84)
        self.image_encoder = nn.Sequential(
            # 84x84 -> 42x42
            nn.Conv2d(self.image_channels * history_len, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            
            # 42x42 -> 21x21
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            
            # 21x21 -> 11x11
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            
            # 11x11 -> 6x6
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.GroupNorm(8, 256),
            nn.ReLU(),
            
            # 全局池化
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        
        # 状态编码器 (MLP)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim * history_len, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(256 + 128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        self.output_dim = hidden_dim
    
    def forward(self, obs: dict) -> torch.Tensor:
        """
        Args:
            obs: dict with keys
                - images: (B, H, C, H_img, W_img)
                - ee_poses: (B, H, 4)
                - gripper: (B, H, 1)
        
        Returns:
            cond: (B, hidden_dim) 条件向量
        """
        B, H = obs['images'].shape[:2]
        
        # 处理图像
        # 合并历史和通道维度: (B, H, C, H, W) -> (B, H*C, H, W)
        images = obs['images'].reshape(B, H * self.image_channels, 84, 84)
        img_feat = self.image_encoder(images)  # (B, 256)
        
        # 处理状态
        ee = obs['ee_poses'].reshape(B, -1)  # (B, H*4)
        gripper = obs['gripper'].reshape(B, -1)  # (B, H*1)
        state = torch.cat([ee, gripper], dim=-1)
        state_feat = self.state_encoder(state)  # (B, 128)
        
        # 融合
        combined = torch.cat([img_feat, state_feat], dim=-1)
        cond = self.fusion(combined)  # (B, hidden_dim)
        
        return cond


class DiffusionPolicy(nn.Module):
    """
    Diffusion Policy 核心模型
    
    预测 action chunk 的噪声
    """
    
    def __init__(
        self,
        action_dim: int = 5,
        horizon: int = 8,
        history_len: int = 4,
        cond_dim: int = 256,
        hidden_dim: int = 256,
        num_diffusion_steps: int = 100,
        image_size: int = 84
    ):
        super().__init__()
        
        self.action_dim = action_dim
        self.horizon = horizon
        self.num_diffusion_steps = num_diffusion_steps
        
        # 观测编码器
        self.obs_encoder = ObservationEncoder(
            image_size=image_size,
            history_len=history_len,
            state_dim=5,  # 4 + 1
            hidden_dim=cond_dim
        )
        
        # 时间步编码
        self.time_embed = SinusoidalPositionalEmbedding(hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # 动作编码
        self.action_proj = nn.Linear(action_dim * horizon, hidden_dim)
        
        # 核心去噪网络
        input_dim = hidden_dim + cond_dim + hidden_dim  # action_emb + cond + time_emb
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            
            nn.Linear(hidden_dim, action_dim * horizon),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(
        self,
        noisy_action: torch.Tensor,
        obs: dict,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        预测噪声
        
        Args:
            noisy_action: (B, H, action_dim) 加噪后的动作序列
            obs: dict 观测
            t: (B,) 时间步
        
        Returns:
            pred_noise: (B, H, action_dim) 预测的噪声
        """
        B = noisy_action.shape[0]
        
        # 编码观测 -> 条件向量
        cond = self.obs_encoder(obs)  # (B, cond_dim)
        
        # 编码时间步
        t_emb = self.time_embed(t)
        t_emb = self.time_mlp(t_emb)  # (B, hidden_dim)
        
        # 编码动作
        action_flat = noisy_action.reshape(B, -1)  # (B, H*action_dim)
        action_emb = self.action_proj(action_flat)  # (B, hidden_dim)
        
        # 合并并预测噪声
        combined = torch.cat([action_emb, cond, t_emb], dim=-1)
        pred_noise_flat = self.network(combined)  # (B, H*action_dim)
        pred_noise = pred_noise_flat.reshape(B, self.horizon, self.action_dim)
        
        return pred_noise
    
    def compute_loss(
        self,
        obs: dict,
        action_target: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        计算训练损失
        
        Args:
            obs: 观测
            action_target: (B, H, action_dim) 目标动作
            noise: (B, H, action_dim) 添加的噪声
            t: (B,) 时间步
        
        Returns:
            loss: MSE 损失
        """
        # 加噪后的动作（前向过程）
        # 注意：实际加噪在 scheduler 中完成，这里直接预测噪声
        noisy_action = action_target + noise  # 简化版本
        
        # 预测噪声
        pred_noise = self.forward(noisy_action, obs, t)
        
        # MSE 损失
        loss = nn.functional.mse_loss(pred_noise, noise)
        
        return loss


if __name__ == "__main__":
    # 测试模型
    print("Testing Diffusion Policy...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 创建模型
    model = DiffusionPolicy(
        action_dim=5,
        horizon=8,
        history_len=4
    ).to(device)
    
    # 测试输入
    B = 4
    obs = {
        'images': torch.randn(B, 4, 3, 84, 84).to(device),
        'ee_poses': torch.randn(B, 4, 4).to(device),
        'gripper': torch.randn(B, 4, 1).to(device),
    }
    
    noisy_action = torch.randn(B, 8, 5).to(device)
    t = torch.randint(0, 100, (B,)).to(device)
    
    # 前向传播
    pred_noise = model(noisy_action, obs, t)
    print(f"✓ Forward pass successful: {pred_noise.shape}")
    
    # 计算损失
    action_target = torch.randn(B, 8, 5).to(device)
    noise = torch.randn(B, 8, 5).to(device)
    loss = model.compute_loss(obs, action_target, noise, t)
    print(f"✓ Loss computation successful: {loss.item():.4f}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    print("\n✓ Model test passed!")
