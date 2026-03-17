"""
训练脚本
训练 Diffusion Policy 模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import yaml
import argparse
from datetime import datetime

from diffusion_policy import DiffusionPolicy
from noise_scheduler import DDPMScheduler
from dataset import create_dataloaders


def train_epoch(
    model,
    scheduler,
    dataloader,
    optimizer,
    device,
    gradient_clip
):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc="Training")
    
    for batch_obs, action_target in pbar:
        # 移动到设备
        batch_obs = {k: v.to(device) for k, v in batch_obs.items()}
        action_target = action_target.to(device)
        
        B = action_target.shape[0]
        
        # 采样时间步
        t = torch.randint(
            0, scheduler.num_train_timesteps, (B,), device=device
        )
        
        # 生成噪声并加噪
        noise = torch.randn_like(action_target)
        noisy_action = scheduler.add_noise(action_target, noise, t)
        
        # 预测噪声
        pred_noise = model(noisy_action, batch_obs, t)
        
        # 计算损失
        loss = nn.functional.mse_loss(pred_noise, noise)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate(
    model,
    scheduler,
    dataloader,
    device
):
    """验证"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch_obs, action_target in tqdm(dataloader, desc="Validation"):
            batch_obs = {k: v.to(device) for k, v in batch_obs.items()}
            action_target = action_target.to(device)
            
            B = action_target.shape[0]
            t = torch.randint(
                0, scheduler.num_train_timesteps, (B,), device=device
            )
            
            noise = torch.randn_like(action_target)
            noisy_action = scheduler.add_noise(action_target, noise, t)
            
            pred_noise = model(noisy_action, batch_obs, t)
            loss = nn.functional.mse_loss(pred_noise, noise)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    return avg_loss


def train(config_path: str = "config.yaml"):
    """主训练函数"""
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 配置
    dataset_config = config['dataset']
    model_config = config['model']
    train_config = config['training']
    data_config = config['data']
    
    # 创建输出目录
    output_dir = train_config.get('output_dir', 'checkpoints')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存配置
    with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)
    
    # 设备
    device = torch.device(train_config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 数据加载
    print("\nLoading dataset...")
    train_loader, val_loader, train_dataset = create_dataloaders(
        zarr_path=data_config['output_path'],
        history_len=dataset_config['history_len'],
        horizon=dataset_config['horizon'],
        batch_size=dataset_config['batch_size'],
        num_workers=dataset_config['num_workers'],
        train_split=dataset_config['train_split']
    )
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # 获取统计量
    stats = train_dataset.get_stats()
    
    # 创建模型
    print("\nInitializing model...")
    model = DiffusionPolicy(
        action_dim=model_config['action_dim'],
        horizon=dataset_config['horizon'],
        history_len=dataset_config['history_len'],
        cond_dim=model_config['cond_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_diffusion_steps=model_config['num_diffusion_steps']
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    # 创建调度器
    scheduler = DDPMScheduler(
        num_train_timesteps=model_config['num_diffusion_steps'],
        beta_start=model_config['beta_start'],
        beta_end=model_config['beta_end']
    )
    
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_config['learning_rate'],
        weight_decay=train_config.get('weight_decay', 0.0)
    )
    
    # 学习率调度器
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_config['num_epochs']
    )
    
    # 训练状态
    best_loss = float('inf')
    start_epoch = 0
    
    # 检查是否有 checkpoint 可恢复
    checkpoint_path = os.path.join(output_dir, 'latest_checkpoint.pt')
    if os.path.exists(checkpoint_path):
        print(f"\nResuming from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint.get('best_loss', float('inf'))
        print(f"Resumed from epoch {start_epoch}")
    
    # 训练循环
    print(f"\n{'='*50}")
    print(f"Training for {train_config['num_epochs']} epochs")
    print(f"{'='*50}\n")
    
    for epoch in range(start_epoch, train_config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{train_config['num_epochs']}")
        
        # 训练
        train_loss = train_epoch(
            model, scheduler, train_loader, optimizer, device,
            train_config.get('gradient_clip', 1.0)
        )
        
        # 验证
        val_loss = validate(model, scheduler, val_loader, device)
        
        # 更新学习率
        lr_scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.6f}")
        
        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_loss': best_loss,
                'action_mean': stats['action_mean'],
                'action_std': stats['action_std'],
                'ee_mean': stats['ee_mean'],
                'ee_std': stats['ee_std'],
                'config': config,
            }, os.path.join(output_dir, 'best_model.pt'))
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
        
        # 定期保存 checkpoint
        if (epoch + 1) % train_config.get('save_every', 10) == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_loss': best_loss,
            }, os.path.join(output_dir, f'checkpoint_epoch_{epoch+1}.pt'))
            print(f"✓ Saved checkpoint at epoch {epoch+1}")
        
        # 保存最新状态（用于恢复）
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_loss': best_loss,
        }, checkpoint_path)
    
    print(f"\n{'='*50}")
    print("Training complete!")
    print(f"Best validation loss: {best_loss:.4f}")
    print(f"Model saved to: {output_dir}")
    print(f"{'='*50}")


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description="Train Diffusion Policy")
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='Output directory (overrides config)'
    )
    
    args = parser.parse_args()
    
    # 如果指定了输出目录，临时修改配置
    if args.output_dir:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        config['training']['output_dir'] = args.output_dir
        
        # 保存临时配置
        temp_config = f'temp_config_{datetime.now().strftime("%Y%m%d_%H%M%S")}.yaml'
        with open(temp_config, 'w') as f:
            yaml.dump(config, f)
        
        train(temp_config)
        os.remove(temp_config)
    else:
        train(args.config)


if __name__ == "__main__":
    main()
