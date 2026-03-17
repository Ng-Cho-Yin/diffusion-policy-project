"""
DDPM 噪声调度器
实现扩散过程的前向加噪和反向去噪
"""

import torch
import numpy as np
from typing import Optional


class DDPMScheduler:
    """
    DDPM (Denoising Diffusion Probabilistic Models) 调度器
    
    实现标准的扩散调度：
    - 前向：逐步添加高斯噪声
    - 反向：逐步去噪恢复数据
    """
    
    def __init__(
        self,
        num_train_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear"
    ):
        """
        Args:
            num_train_timesteps: 扩散步数 T
            beta_start: β 起始值
            beta_end: β 结束值
            beta_schedule: beta 调度方式 ("linear" or "scaled_linear")
        """
        self.num_train_timesteps = num_train_timesteps
        
        # 创建 beta 调度
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "scaled_linear":
            # 用于更稳定训练
            self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        # 预计算 alpha 相关值
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        
        # 用于前向过程
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # 用于反向过程
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)
        
        # 后验方差
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        
        # 后验均值系数
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )
    
    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        前向加噪：q(x_t | x_0)
        
        Args:
            x0: (B, ...) 原始数据
            noise: (B, ...) 标准高斯噪声
            t: (B,) 时间步
        
        Returns:
            x_t: (B, ...) 加噪后的数据
        """
        # 获取对应时间步的参数
        sqrt_alpha = self.sqrt_alphas_cumprod[t].to(x0.device)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].to(x0.device)
        
        # reshape 用于广播
        while len(sqrt_alpha.shape) < len(x0.shape):
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)
        
        # x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * noise
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise
    
    def q_posterior_mean_variance(
        self,
        x0: torch.Tensor,
        xt: torch.Tensor,
        t: torch.Tensor
    ) -> tuple:
        """
        计算后验分布 q(x_{t-1} | x_t, x_0) 的均值和方差
        """
        coef1 = self.posterior_mean_coef1[t].to(x0.device)
        coef2 = self.posterior_mean_coef2[t].to(x0.device)
        
        while len(coef1.shape) < len(x0.shape):
            coef1 = coef1.unsqueeze(-1)
            coef2 = coef2.unsqueeze(-1)
        
        posterior_mean = coef1 * x0 + coef2 * xt
        posterior_variance = self.posterior_variance[t].to(x0.device)
        posterior_log_variance = self.posterior_log_variance_clipped[t].to(x0.device)
        
        while len(posterior_variance.shape) < len(x0.shape):
            posterior_variance = posterior_variance.unsqueeze(-1)
            posterior_log_variance = posterior_log_variance.unsqueeze(-1)
        
        return posterior_mean, posterior_variance, posterior_log_variance
    
    def predict_x0_from_noise(
        self,
        xt: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        从噪声预测 x_0
        
        x_0 = (x_t - sqrt(1 - alpha_t) * noise) / sqrt(alpha_t)
        """
        sqrt_recip_alpha = self.sqrt_recip_alphas_cumprod[t].to(xt.device)
        sqrt_recipm1_alpha = self.sqrt_recipm1_alphas_cumprod[t].to(xt.device)
        
        while len(sqrt_recip_alpha.shape) < len(xt.shape):
            sqrt_recip_alpha = sqrt_recip_alpha.unsqueeze(-1)
            sqrt_recipm1_alpha = sqrt_recipm1_alpha.unsqueeze(-1)
        
        return sqrt_recip_alpha * xt - sqrt_recipm1_alpha * noise
    
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        return_dict: bool = False
    ) -> torch.Tensor:
        """
        单步去噪：从 x_t 预测 x_{t-1}
        
        Args:
            model_output: 模型预测的噪声
            timestep: 当前时间步 t
            sample: x_t
            return_dict: 是否返回字典
        
        Returns:
            x_{t-1}: 去噪后的样本
        """
        t = torch.tensor([timestep], device=sample.device)
        
        # 预测 x_0
        pred_x0 = self.predict_x0_from_noise(sample, model_output, t)
        
        # 计算后验均值和方差
        pred_prev_mean, pred_prev_var, pred_prev_log_var = self.q_posterior_mean_variance(
            pred_x0, sample, t
        )
        
        # 添加噪声（除了最后一步）
        if timestep > 0:
            noise = torch.randn_like(sample)
            sigma = torch.exp(0.5 * pred_prev_log_var)
            sample = pred_prev_mean + sigma * noise
        else:
            sample = pred_prev_mean
        
        return sample
    
    def sample(
        self,
        model,
        shape: tuple,
        obs: dict,
        device: str = "cuda",
        num_inference_steps: Optional[int] = None
    ) -> torch.Tensor:
        """
        完整的采样过程
        
        Args:
            model: 去噪模型
            shape: 输出形状 (B, H, action_dim)
            obs: 条件观测
            device: 计算设备
            num_inference_steps: 推理步数（可以少于训练步数以加速）
        
        Returns:
            sample: (B, H, action_dim) 生成的动作序列
        """
        if num_inference_steps is None:
            num_inference_steps = self.num_train_timesteps
        
        model.eval()
        
        # 从纯噪声开始
        sample = torch.randn(*shape, device=device)
        
        # 反向扩散
        timesteps = list(range(0, self.num_train_timesteps, 
                              self.num_train_timesteps // num_inference_steps))
        timesteps = sorted(timesteps, reverse=True)
        
        with torch.no_grad():
            for t in timesteps:
                t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
                
                # 预测噪声
                model_output = model(sample, obs, t_batch)
                
                # 去噪一步
                sample = self.step(model_output, t, sample)
        
        return sample


class DDIMScheduler(DDPMScheduler):
    """
    DDIM (Denoising Diffusion Implicit Models) 调度器
    
    确定性采样，更快，适合推理加速
    """
    
    def __init__(self, *args, eta: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.eta = eta  # 0 为完全确定性，1 为标准 DDPM
    
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor
    ) -> torch.Tensor:
        """DDIM 单步去噪"""
        t = torch.tensor([timestep], device=sample.device)
        
        # 预测 x_0
        pred_x0 = self.predict_x0_from_noise(sample, model_output, t)
        
        if timestep > 0:
            # DDIM 确定性方向指向
            alpha_t = self.alphas_cumprod[t].to(sample.device)
            alpha_t_prev = self.alphas_cumprod_prev[t].to(sample.device)
            
            sigma_t = self.eta * torch.sqrt(
                (1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev)
            )
            
            while len(sigma_t.shape) < len(sample.shape):
                sigma_t = sigma_t.unsqueeze(-1)
                alpha_t = alpha_t.unsqueeze(-1)
                alpha_t_prev = alpha_t_prev.unsqueeze(-1)
            
            # 计算方向
            pred_dir = torch.sqrt(1 - alpha_t_prev - sigma_t**2) * model_output
            
            # 更新
            prev_sample = (
                torch.sqrt(alpha_t_prev) * pred_x0 + pred_dir
            )
            
            if self.eta > 0:
                noise = torch.randn_like(sample)
                prev_sample = prev_sample + sigma_t * noise
        else:
            prev_sample = pred_x0
        
        return prev_sample


if __name__ == "__main__":
    # 测试调度器
    print("Testing DDPM Scheduler...")
    
    scheduler = DDPMScheduler(num_train_timesteps=100)
    
    # 测试前向加噪
    x0 = torch.randn(4, 8, 5)
    noise = torch.randn(4, 8, 5)
    t = torch.randint(0, 100, (4,))
    
    xt = scheduler.add_noise(x0, noise, t)
    print(f"✓ Forward diffusion: {xt.shape}")
    
    # 测试反向去噪
    pred_noise = torch.randn(4, 8, 5)
    x_prev = scheduler.step(pred_noise, 50, xt)
    print(f"✓ Reverse denoising: {x_prev.shape}")
    
    # 测试完整采样
    class DummyModel:
        def __call__(self, x, obs, t):
            return torch.randn_like(x)
        def eval(self):
            pass
    
    dummy_obs = {
        'images': torch.randn(2, 4, 3, 84, 84),
        'ee_poses': torch.randn(2, 4, 4),
        'gripper': torch.randn(2, 4, 1),
    }
    
    model = DummyModel()
    sample = scheduler.sample(
        model, (2, 8, 5), dummy_obs, device="cpu", num_inference_steps=20
    )
    print(f"✓ Full sampling: {sample.shape}")
    
    print("\n✓ Scheduler test passed!")
