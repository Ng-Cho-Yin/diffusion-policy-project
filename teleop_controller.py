"""
键盘遥操作控制器
将键盘输入映射为机械臂动作
"""

from pynput import keyboard
import numpy as np
from typing import Optional


class KeyboardController:
    """
    键盘到动作的映射
    
    控制映射：
        W/S: Δx（前/后）
        A/D: Δy（左/右）
        Q/E: Δz（上/下）
        J/L: Δyaw（旋转）
        O:   gripper open
        C:   gripper close
    """
    
    def __init__(
        self,
        pos_scale: float = 0.01,
        rot_scale: float = 0.05,
        gripper_scale: float = 1.0
    ):
        """
        Args:
            pos_scale: 位置控制比例 (meters per step)
            rot_scale: 旋转控制比例 (radians per step)
            gripper_scale: 夹爪控制比例
        """
        self.pressed_keys = set()
        self.action_scale = {
            'pos': pos_scale,
            'rot': rot_scale,
            'gripper': gripper_scale
        }
        
        self.listener: Optional[keyboard.Listener] = None
    
    def get_action(self) -> np.ndarray:
        """
        根据当前按键状态生成动作
        
        Returns:
            action: [dx, dy, dz, dyaw, gripper] shape (5,)
        """
        action = np.zeros(5)
        
        # 位置控制 - X轴 (前后)
        if keyboard.KeyCode.from_char('w') in self.pressed_keys:
            action[0] = self.action_scale['pos']
        if keyboard.KeyCode.from_char('s') in self.pressed_keys:
            action[0] = -self.action_scale['pos']
        
        # 位置控制 - Y轴 (左右)
        if keyboard.KeyCode.from_char('a') in self.pressed_keys:
            action[1] = -self.action_scale['pos']
        if keyboard.KeyCode.from_char('d') in self.pressed_keys:
            action[1] = self.action_scale['pos']
        
        # 位置控制 - Z轴 (上下)
        if keyboard.KeyCode.from_char('q') in self.pressed_keys:
            action[2] = self.action_scale['pos']
        if keyboard.KeyCode.from_char('e') in self.pressed_keys:
            action[2] = -self.action_scale['pos']
        
        # 旋转 - Yaw
        if keyboard.KeyCode.from_char('j') in self.pressed_keys:
            action[3] = -self.action_scale['rot']
        if keyboard.KeyCode.from_char('l') in self.pressed_keys:
            action[3] = self.action_scale['rot']
        
        # 夹爪控制
        if keyboard.KeyCode.from_char('o') in self.pressed_keys:
            action[4] = self.action_scale['gripper']  # open
        if keyboard.KeyCode.from_char('c') in self.pressed_keys:
            action[4] = -self.action_scale['gripper']  # close
        
        return action
    
    def on_press(self, key):
        """按键按下回调"""
        self.pressed_keys.add(key)
    
    def on_release(self, key):
        """按键释放回调"""
        self.pressed_keys.discard(key)
        
        # ESC 退出
        if key == keyboard.Key.esc:
            return False
    
    def start(self):
        """启动键盘监听"""
        self.listener = keyboard.Listener(
            on_press=self.on_press,
            on_release=self.on_release
        )
        self.listener.start()
    
    def stop(self):
        """停止键盘监听"""
        if self.listener:
            self.listener.stop()
    
    def is_running(self) -> bool:
        """检查监听器是否仍在运行"""
        return self.listener is not None and self.listener.is_alive()


def print_controls():
    """打印控制说明"""
    print("""
    ╔════════════════════════════════════════════════════════╗
    ║              Keyboard Control Guide                    ║
    ╠════════════════════════════════════════════════════════╣
    ║  Movement:                                             ║
    ║    W/S - Forward/Backward (X-axis)                     ║
    ║    A/D - Left/Right (Y-axis)                           ║
    ║    Q/E - Up/Down (Z-axis)                              ║
    ║                                                        ║
    ║  Rotation:                                             ║
    ║    J/L - Rotate Left/Right (Yaw)                     ║
    ║                                                        ║
    ║  Gripper:                                              ║
    ║    O - Open                                            ║
    ║    C - Close                                           ║
    ║                                                        ║
    ║  Other:                                                ║
    ║    R - Reset Episode                                   ║
    ║    SPACE - Save Episode                                ║
    ║    ESC - Quit                                          ║
    ╚════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    # 测试控制器
    print_controls()
    
    controller = KeyboardController()
    controller.start()
    
    print("\nTest the controller (press keys, see actions)...")
    print("Press ESC to exit\n")
    
    import time
    try:
        while controller.is_running():
            action = controller.get_action()
            if np.any(action != 0):
                print(f"Action: {action}")
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    
    controller.stop()
    print("\nController test complete!")
