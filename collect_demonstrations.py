"""
数据采集脚本
使用键盘遥操作收集演示数据
"""

import numpy as np
import zarr
import time
import os
from pynput import keyboard
from typing import Dict, List, Any

from env_setup import make_env_simple
from teleop_controller import KeyboardController, print_controls


class DemoCollector:
    """
    演示数据收集器
    
    收集键盘控制的轨迹并存储为 Zarr 格式
    """
    
    def __init__(
        self,
        env,
        output_path: str = "demonstrations.zarr",
        max_steps: int = 500,
        pos_scale: float = 0.01,
        rot_scale: float = 0.05
    ):
        """
        Args:
            env: robosuite 环境
            output_path: Zarr 存储路径
            max_steps: 每 episode 最大步数
            pos_scale: 位置控制比例
            rot_scale: 旋转控制比例
        """
        self.env = env
        self.controller = KeyboardController(
            pos_scale=pos_scale,
            rot_scale=rot_scale
        )
        self.output_path = output_path
        self.max_steps = max_steps
        
        # 初始化 Zarr 存储
        self._init_storage()
        
        # 统计信息
        self.episode_count = 0
        self.success_count = 0
    
    def _init_storage(self):
        """初始化 Zarr 存储"""
        if os.path.exists(self.output_path):
            import shutil
            shutil.rmtree(self.output_path)
            print(f"Removed existing data at {self.output_path}")
        
        self.store = zarr.DirectoryStore(self.output_path)
        self.root = zarr.group(store=self.store, overwrite=True)
        
        # 创建 episodes 组
        self.episodes = self.root.create_group('episodes')
        
        # 创建元数据组
        self.metadata = self.root.create_group('metadata')
        self.metadata.attrs['created'] = time.strftime('%Y-%m-%d %H:%M:%S')
    
    def _get_observation(self, obs: Dict) -> Dict[str, np.ndarray]:
        """
        从环境观测中提取需要的信息
        
        Returns:
            标准化的观测字典
        """
        # 图像 (H, W, C)
        image = obs['frontview_image']
        
        # 末端执行器位姿
        ee_pos = obs['robot0_eef_pos']  # (3,)
        ee_quat = obs['robot0_eef_quat']  # (4,) - w, x, y, z
        
        # 从四元数提取 yaw (简化)
        yaw = self._quat_to_yaw(ee_quat)
        ee_pose = np.array([ee_pos[0], ee_pos[1], ee_pos[2], yaw])
        
        # 夹爪状态
        gripper_qpos = obs['robot0_gripper_qpos']  # (2,)
        gripper = np.array([(gripper_qpos[0] + gripper_qpos[1]) / 2])
        
        # 可选: 关节状态
        joint_state = obs.get('robot0_joint_pos', np.zeros(7))
        
        return {
            'image': image,
            'ee_pose': ee_pose,
            'gripper': gripper,
            'joint_state': joint_state,
            'ee_pos_raw': ee_pos,
            'ee_quat_raw': ee_quat
        }
    
    def _quat_to_yaw(self, quat: np.ndarray) -> float:
        """从四元数提取 yaw 角 (绕 Z 轴旋转)"""
        w, x, y, z = quat
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return yaw
    
    def _save_episode(
        self,
        episode_id: int,
        episode_data: Dict[str, List],
        success: bool
    ):
        """保存 episode 到 Zarr"""
        length = len(episode_data['actions'])
        
        ep_group = self.episodes.create_group(f'episode_{episode_id}')
        
        # 创建数据集
        ep_group.create_dataset('images', 
                             data=np.array(episode_data['images']),
                             chunks=(1, None, None, None))
        ep_group.create_dataset('ee_poses', 
                             data=np.array(episode_data['ee_poses']))
        ep_group.create_dataset('gripper_states', 
                             data=np.array(episode_data['gripper_states']))
        ep_group.create_dataset('actions', 
                             data=np.array(episode_data['actions']))
        ep_group.create_dataset('joint_states',
                             data=np.array(episode_data.get('joint_states', [])))
        
        # 元数据
        ep_group.attrs['success'] = success
        ep_group.attrs['length'] = length
        ep_group.attrs['episode_id'] = episode_id
    
    def collect_episode(self, episode_id: int) -> bool:
        """
        收集一个完整的 episode
        
        Args:
            episode_id: episode 编号
        
        Returns:
            success: 是否成功完成任务
        """
        obs = self.env.reset()
        
        # Episode 数据缓冲区
        episode_data = {
            'images': [],
            'ee_poses': [],
            'gripper_states': [],
            'actions': [],
            'joint_states': []
        }
        
        print(f"\n{'='*50}")
        print(f"Episode {episode_id}")
        print(f"Controls: R=Reset, SPACE=Save&Next, ESC=Quit")
        print(f"{'='*50}\n")
        
        # 启动键盘监听
        self.controller.start()
        
        step_count = 0
        success = False
        save_episode = False
        reset_episode = False
        quit_flag = False
        
        def on_key_press(key):
            nonlocal save_episode, reset_episode, quit_flag
            if key == keyboard.Key.space:
                save_episode = True
                return False  # 停止监听
            elif key == keyboard.KeyCode.from_char('r'):
                reset_episode = True
                return False
            elif key == keyboard.Key.esc:
                quit_flag = True
                return False
        
        # 主循环
        try:
            while step_count < self.max_steps and not save_episode and not reset_episode:
                # 检查是否需要保存/重置
                if not self.controller.is_running():
                    break
                
                # 获取动作
                action = self.controller.get_action()
                
                # 执行动作
                obs, reward, done, info = self.env.step(action)
                
                # 记录数据
                obs_processed = self._get_observation(obs)
                episode_data['images'].append(obs_processed['image'])
                episode_data['ee_poses'].append(obs_processed['ee_pose'])
                episode_data['gripper_states'].append(obs_processed['gripper'])
                episode_data['actions'].append(action)
                episode_data['joint_states'].append(obs_processed['joint_state'])
                
                # 检查成功
                if info.get('success', False) and not success:
                    success = True
                    print(f"✓ Success detected at step {step_count}!")
                
                # 渲染
                self.env.render()
                
                step_count += 1
                time.sleep(0.05)  # 20Hz
                
                # 检查额外按键
                with keyboard.Listener(on_press=on_key_press) as listener:
                    listener.join(timeout=0.001)
        
        finally:
            self.controller.stop()
        
        # 处理结果
        if quit_flag:
            print("\nQuit requested. Exiting...")
            return None
        
        if reset_episode:
            print(f"\nEpisode {episode_id} reset. Not saved.")
            return False
        
        if save_episode or success:
            # 保存 episode
            if len(episode_data['actions']) > 10:  # 至少 10 步
                self._save_episode(episode_id, episode_data, success)
                self.episode_count += 1
                if success:
                    self.success_count += 1
                
                print(f"\n✓ Episode {episode_id} saved ({step_count} steps, success={success})")
                print(f"  Progress: {self.success_count}/{self.episode_count} successful")
                return success
            else:
                print(f"\n✗ Episode too short ({len(episode_data['actions'])} steps), not saved")
                return False
        
        print(f"\n✗ Episode {episode_id} incomplete")
        return False
    
    def collect_dataset(self, num_episodes: int = 100):
        """
        批量收集数据集
        
        Args:
            num_episodes: 目标收集 episode 数量
        """
        print_controls()
        
        for i in range(num_episodes):
            result = self.collect_episode(i)
            
            if result is None:  # 退出
                break
            
            # 询问是否继续
            if i < num_episodes - 1:
                cont = input("\nContinue to next episode? (y/n): ").strip().lower()
                if cont != 'y':
                    break
        
        # 保存统计信息
        self.metadata.attrs['total_episodes'] = self.episode_count
        self.metadata.attrs['successful_episodes'] = self.success_count
        self.metadata.attrs['success_rate'] = self.success_count / max(1, self.episode_count)
        
        print(f"\n{'='*50}")
        print("Collection Complete!")
        print(f"  Total episodes: {self.episode_count}")
        print(f"  Successful: {self.success_count}")
        print(f"  Success rate: {self.success_count/max(1, self.episode_count):.2%}")
        print(f"  Data saved to: {self.output_path}")
        print(f"{'='*50}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Collect demonstrations via teleoperation")
    parser.add_argument("--output", type=str, default="demonstrations.zarr",
                       help="Output zarr file path")
    parser.add_argument("--num_episodes", type=int, default=100,
                       help="Number of episodes to collect")
    parser.add_argument("--max_steps", type=int, default=500,
                       help="Max steps per episode")
    
    args = parser.parse_args()
    
    # 创建环境
    print("Creating environment...")
    env = make_env_simple(has_renderer=True)
    
    # 创建收集器
    collector = DemoCollector(
        env=env,
        output_path=args.output,
        max_steps=args.max_steps
    )
    
    # 收集数据
    collector.collect_dataset(num_episodes=args.num_episodes)
    
    # 关闭环境
    env.close()
    print("\nDone!")


if __name__ == "__main__":
    main()
