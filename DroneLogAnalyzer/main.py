"""
无人机日志分析工具 - 主入口
支持 ArduPilot / PX4 ULog 日志格式
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui.main_window import main

if __name__ == "__main__":
    main()