# Diffusion Policy for Robot Manipulation

基于 Diffusion Policy 的机械臂模仿学习系统，用于抓取和放置任务。

## 项目结构

```
diffusion_policy_project/
├── README.md
├── requirements.txt
├── config.yaml              # 配置文件
├── env_setup.py            # 环境初始化
├── teleop_controller.py    # 键盘控制器
├── collect_demonstrations.py # 数据采集
├── dataset.py              # 数据集处理
├── diffusion_policy.py     # 模型定义
├── noise_scheduler.py      # 噪声调度器
├── train.py                # 训练脚本
├── inference.py            # 推理部署
└── checkpoints/            # 模型保存目录
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 收集演示数据

```bash
python collect_demonstrations.py
```

控制说明：
- W/S: 前后移动 (X轴)
- A/D: 左右移动 (Y轴)
- Q/E: 上下移动 (Z轴)
- J/L: 旋转 (Yaw)
- O: 打开夹爪
- C: 关闭夹爪

### 3. 训练模型

```bash
python train.py --config config.yaml
```

### 4. 运行策略

```bash
python inference.py --checkpoint checkpoints/best_model.pt
```

## 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| history_len | 4 | 观测历史长度 |
| horizon | 8 | 预测未来动作数 |
| action_dim | 5 | [dx, dy, dz, dyaw, gripper] |
| num_demos | 100 | 演示数据量 |
| batch_size | 32 | 训练批次 |
| lr | 1e-4 | 学习率 |

## 引用

基于 [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) 实现。
