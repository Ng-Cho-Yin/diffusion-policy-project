# Quick Start Guide

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 测试环境

```bash
python env_setup.py
```

如果看到 "Environment test passed!" 说明环境正常。

## 3. 测试键盘控制器

```bash
python teleop_controller.py
```

按 W/A/S/D/Q/E/J/L/O/C 测试控制，按 ESC 退出。

## 4. 收集演示数据

```bash
python collect_demonstrations.py --num_episodes 50
```

控制说明：
- W/S/A/D/Q/E: 移动机械臂
- J/L: 旋转
- O/C: 打开/关闭夹爪
- R: 重置当前 episode
- SPACE: 保存当前 episode
- ESC: 退出

## 5. 训练模型

```bash
python train.py --config config.yaml
```

模型将保存在 `checkpoints/` 目录。

## 6. 运行推理

```bash
# 评估模式
python inference.py --checkpoint checkpoints/best_model.pt --mode evaluate --num_episodes 10

# 交互模式
python inference.py --checkpoint checkpoints/best_model.pt --mode interactive
```

## 项目结构

```
diffusion_policy_project/
├── README.md                 # 项目说明
├── QUICKSTART.md            # 本快速指南
├── requirements.txt        # Python 依赖
├── config.yaml             # 配置文件
├── .gitignore             # Git 忽略文件
│
├── env_setup.py           # 环境初始化
├── teleop_controller.py   # 键盘控制器
├── collect_demonstrations.py # 数据采集
├── dataset.py             # 数据集处理
├── diffusion_policy.py    # Diffusion Policy 模型
├── noise_scheduler.py     # DDPM 噪声调度器
├── train.py               # 训练脚本
└── inference.py           # 推理部署
```

## Git 仓库

已初始化 Git 仓库，提交记录：

```bash
git log --oneline
# 775701b Initial commit
```

如需推送到远程：

```bash
git remote add origin <your-repo-url>
git push -u origin master
```

## 关键参数

在 `config.yaml` 中修改：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| history_len | 观测历史长度 | 4 |
| horizon | 预测未来动作数 | 8 |
| num_episodes | 采集演示数 | 100 |
| batch_size | 训练批次大小 | 32 |
| learning_rate | 学习率 | 1e-4 |
| num_epochs | 训练轮数 | 100 |

## 常见问题

**Q: 采集数据时画面卡顿？**
A: 降低渲染频率或关闭渲染：`has_renderer=False`

**Q: 训练时显存不足？**
A: 减小 `batch_size` 或 `horizon`

**Q: 模型不收敛？**
A: 增加演示数据量，确保数据质量

**Q: 推理时抖动？**
A: 增加 `num_inference_steps` 或减小动作幅度

## 下一步

1. 采集 50-100 条高质量演示
2. 训练模型 50-100 epochs
3. 测试推理性能
4. 调整参数优化效果
5. （可选）扩展到接触丰富的任务（插入、装配）
