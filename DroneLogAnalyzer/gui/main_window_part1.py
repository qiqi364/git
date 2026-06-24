'''
主窗口 - PyQt6 图形界面
支持 ArduPilot, PX4, BetaFlight 三种固件
"""

import sys
import os
import logging
from datetime import datetime

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QPushButton, QLabel, QFileDialog, QMessageBox,
    QSplitter, QGroupBox, QTableWidget, QTableWidgetItem,
    QTextEdit, QProgressBar, QStatusBar, QHeaderView,
    QComboBox, QFrame, QScrollArea
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor, QIcon

import pandas as pd
import numpy as np

from parsers.log_parser import ULogParser, ParsedLogData, LogExtractor, UnifiedLogParser, FirmwareType
from analyzers.data_analyzer import DataAnalyzer, BatteryAnalysis, AttitudeAnalysis, PIDAnalysis, GPSAnalysis, NoiseAnalysis, FilterAnalysis, MotorPWMAnalysis, MotorFrequencyAnalysis
from visualizers.chart_generator import ChartGenerator
from visualizers.map_visualizer import MapVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnalysisWorker(QThread):
    """后台分析线程"""
    progress = pyqtSignal(str)
    finished = pyqtSignal(object)
    
    def __init__(self, filepath: str):
        super().__init__()
        self.filepath = filepath
        
    def run(self):
        try:
            self.progress.emit("正在解析日志文件...")
            parser = UnifiedLogParser()
            parsed_data = parser.parse_file(self.filepath)
            
            self.progress.emit("正在提取飞行数据...")
            extractor = LogExtractor(parser)
            flight_data = extractor.extract_all_flight_data(parsed_data)
            
            self.progress.emit("正在进行数据分析...")
            analyzer = DataAnalyzer()
            
            analysis_results = {
                '电池': analyzer.analyze_battery(flight_data.get('电池数据', pd.DataFrame())),
                '姿态': analyzer.analyze_attitude(flight_data.get('姿态数据', pd.DataFrame())),
                'PID': analyzer.analyze_pid(flight_data.get('PID数据', pd.DataFrame())),
                'PID调参': analyzer.analyze_pid_tuning(
                    flight_data.get('PID数据', pd.DataFrame()),
                    flight_data.get('姿态数据', pd.DataFrame())
                ),
                'GPS': analyzer.analyze_gps(flight_data.get('GPS数据', pd.DataFrame())),
                '噪声': analyzer.analyze_noise(
                    flight_data.get('IMU数据', pd.DataFrame()),
                    flight_data.get('IMU数据', pd.DataFrame())
                ),
            }
            
            # 滤波器分析
            imu_df = flight_data.get('IMU数据', pd.DataFrame())
            if not imu_df.empty and 'timestamp' in imu_df.columns and len(imu_df) > 1:
                analysis_results['滤波器'] = analyzer.analyze_filters(
                    imu_df,
                    flight_data.get('PID数据', pd.DataFrame()),
                    parsed_data
                )
            else:
                analysis_results['滤波器'] = FilterAnalysis()
                analysis_results['滤波器'].summary = "未找到足够的 IMU 数据进行滤波器分析"
            
            # 电机和PWM分析
            motor_df = flight_data.get('电机数据', pd.DataFrame())
            rc_df = flight_data.get('RC数据', pd.DataFrame())
            if not motor_df.empty:
                analysis_results['电机PWM'] = analyzer.analyze_motor_speed(motor_df, rc_df)
                analysis_results['电机频率'] = analyzer.analyze_motor_frequency(motor_df)
            else:
                analysis_results['电机PWM'] = MotorPWMAnalysis()
                analysis_results['电机PWM'].summary = "未找到电机数据"
                analysis_results['电机频率'] = MotorFrequencyAnalysis()
                analysis_results['电机频率'].summary = "未找到电机数据"
            
            self.progress.emit("正在生成可视化数据...")
            chart_data = {
                '电池': ChartGenerator.generate_battery_chart(
                    flight_data.get('电池数据', pd.DataFrame()),
                    analysis_results['电池']
                ),
                '姿态': ChartGenerator.generate_attitude_chart(
                    flight_data.get('姿态数据', pd.DataFrame())
                ),
                'PID': ChartGenerator.generate_pid_chart(
                    flight_data.get('PID数据', pd.DataFrame())
                ),
                '位置': ChartGenerator.generate_position_chart(
                    flight_data.get('GPS数据', pd.DataFrame())
                ),
            }
            
            self.finished.emit({
                'parsed_data': parsed_data,
                'flight_data': flight_data,
                'analysis': analysis_results,
                'charts': chart_data
            })
            
        except Exception as e:
            logger.exception("分析过程出错")
            self.finished.emit({'error': str(e)})
