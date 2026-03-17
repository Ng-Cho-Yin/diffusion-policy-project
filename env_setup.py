"""
环境初始化模块
创建 MuJoCo + robosuite 环境
"""

import robosuite as suite
from robosuite.wrappers import GymWrapper
import yaml


def make_env(config_path="config.yaml"):
    """
    创建并包装环境
    
    Args:
        config_path: 配置文件路径
    
    Returns:
        包装后的 gym 环境
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    env_config = config['env']
    
    env = suite.make(
        env_name=env_config['name'],
        robots=env_config['robot'],
        has_renderer=env_config['has_renderer'],
        has_offscreen_renderer=env_config['has_offscreen_renderer'],
        use_camera_obs=True,
        camera_names=env_config['camera_names'],
        camera_heights=env_config['camera_height'],
        camera_widths=env_config['camera_width'],
        control_freq=env_config['control_freq'],
    )
    
    return GymWrapper(env)


def make_env_simple(
    env_name="Lift",
    robot="Panda",
    has_renderer=True,
    camera_height=84,
    camera_width=84
):
    """
    简化版环境创建（不使用配置文件）
    """
    env = suite.make(
        env_name=env_name,
        robots=robot,
        has_renderer=has_renderer,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["frontview"],
        camera_heights=camera_height,
        camera_widths=camera_width,
        control_freq=20,
    )
    
    return GymWrapper(env)


if __name__ == "__main__":
    # 测试环境
    env = make_env_simple()
    obs = env.reset()
    print("Observation keys:", obs.keys())
    print("Image shape:", obs['frontview_image'].shape)
    env.close()
    print("Environment test passed!")
