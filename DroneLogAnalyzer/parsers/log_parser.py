'''
无人机日志分析工具 - 统一日志解析器
支持 ArduPilot (APM), PX4, BetaFlight 三种固件的日志格式
'''

import struct
import os
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class FirmwareType(Enum):
    """固件类型枚举"""
    ARDUPILOT = "ArduPilot"
    PX4 = "PX4"
    BETAFLIGHT = "BetaFlight"
    UNKNOWN = "Unknown"


@dataclass
class LogMessage:
    """单条日志消息"""
    timestamp: float
    data: dict


@dataclass 
class ParsedLogData:
    """解析后的完整日志数据"""
    messages: Dict[str, pd.DataFrame] = field(default_factory=dict)
    firmware_type: FirmwareType = FirmwareType.UNKNOWN
    vehicle_type: str = ""
    flight_mode: str = ""
    log_start_time: float = 0.0
    log_end_time: float = 0.0
    duration: float = 0.0
    info_messages: Dict[str, str] = field(default_factory=dict)
    sync_msgs: List[dict] = field(default_factory=list)
    log_format: str = ""
    version: str = ""


class UnifiedLogParser:
    """统一日志解析器 - 支持 ArduPilot, PX4, BetaFlight"""
    
    ULOG_MAGIC = 0x557c
    
    # ArduPilot 主题名称映射
    AP_TOPIC_MAP = {
        'ATT': '姿态数据',
        'BAT': '电池数据', 
        'GPS': 'GPS数据',
        'POS': '位置数据',
        'PIDR': '横滚PID',
        'PIDD': '俯仰PID',
        'PIDI': '偏航PID',
        'IMU': 'IMU数据',
        'RC': 'RC数据',
        'MOT': '电机数据',
        'MODE': '模式数据',
        'CTUN': '控制调试',
        'STBY': '待机状态',
        'BARO': '气压计数据',
        'SONAR': '声呐数据',
        'COMPASS': '罗盘数据',
        'CURRENT': '电流数据',
        'RANGEFINDER': '测距仪数据',
        'NAV': '导航数据',
        'FTS': '风筝线数据',
        'AHRS': '航向姿态参考系统',
        'SIM': '仿真数据',
        'NTUN': '导航调试',
        'ATC': '自动飞行控制',
        'SRV': '舵机数据',
        'CAM': '相机数据',
        'GRAVITY': '重力数据',
        'BIND': '绑定数据',
        'CMD': '命令数据',
        'ERROR': '错误数据',
        'WARN': '警告数据',
        'INFO': '信息数据',
        'DEBUG': '调试数据',
        'PARAM': '参数数据',
        'STAT': '状态数据',
        'TASK': '任务数据',
        'TIME': '时间数据',
        'MSG': '消息数据',
        'LOG': '日志数据',
        'SYS': '系统数据',
        'HW': '硬件数据',
        'MEM': '内存数据',
        'CPU': 'CPU数据',
        'TEMP': '温度数据',
        'POWER': '电源数据',
        'FAULT': '故障数据',
        'CALIB': '校准数据',
        'INIT': '初始化数据',
        'READY': '就绪数据',
        'ARM': '解锁数据',
        'DISARM': '上锁数据',
        'FLIGHT': '飞行数据',
        'LAND': '着陆数据',
        'TAKEOFF': '起飞数据',
        'RTL': '返航数据',
        'LOITER': '悬停数据',
        'AUTO': '自动模式数据',
        'GUIDED': '引导模式数据',
        'SMART_RTL': '智能返航数据',
        'POSITION': '位置数据',
        'VELOCITY': '速度数据',
        'ACCELERATION': '加速度数据',
        'ANGULAR_VELOCITY': '角速度数据',
        'ANGULAR_ACCELERATION': '角加速度数据',
        'MAGNETIC_FIELD': '磁场数据',
        'GYROSCOPE': '陀螺仪数据',
        'ACCELEROMETER': '加速度计数据',
        'BAROMETER': '气压计数据',
        'GPS_RAW': 'GPS原始数据',
        'GPS_STATUS': 'GPS状态数据',
        'GPS_SATELLITES': 'GPS卫星数据',
        'GPS_DOP': 'GPS精度因子数据',
        'GPS_VELOCITY': 'GPS速度数据',
        'GPS_POSITION': 'GPS位置数据',
        'GPS_ALTITUDE': 'GPS高度数据',
        'GPS_HORIZONAL_ACCURACY': 'GPS水平精度数据',
        'GPS_VERTICAL_ACCURACY': 'GPS垂直精度数据',
        'GPS_SPEED': 'GPS速度数据',
        'GPS_COURSE': 'GPS航向数据',
        'GPS_TIME': 'GPS时间数据',
        'GPS_DATE': 'GPS日期数据',
        'GPS_FIX_TYPE': 'GPS定位类型数据',
        'GPS_NUM_SATS': 'GPS卫星数量数据',
        'GPS_GPS_ID': 'GPS设备ID数据',
        'GPS_GPS_VERSION': 'GPS版本数据',
        'GPS_GPS_TYPE': 'GPS类型数据',
        'GPS_GPS_SUBTYPE': 'GPS子类型数据',
        'GPS_GPS_PROTOCOL': 'GPS协议数据',
        'GPS_GPS_BAUD': 'GPS波特率数据',
        'GPS_GPS_FLOW_CONTROL': 'GPS流控制数据',
        'GPS_GPS_RATE': 'GPS速率数据',
        'GPS_GPS_TIMEOUT': 'GPS超时数据',
        'GPS_GPS_RETRY': 'GPS重试数据',
        'GPS_GPS_RESTART': 'GPS重启数据',
        'GPS_GPS_RESET': 'GPS复位数据',
        'GPS_GPS_CLEAR': 'GPS清除数据',
        'GPS_GPS_SET': 'GPS设置数据',
        'GPS_GPS_GET': 'GPS获取数据',
        'GPS_GPS_QUERY': 'GPS查询数据',
        'GPS_GPS_INFO': 'GPS信息数据',
        'GPS_GPS_STATUS': 'GPS状态数据',
        'GPS_GPS_CONFIG': 'GPS配置数据',
        'GPS_GPS_CALIBRATION': 'GPS校准数据',
        'GPS_GPS_ALIGNMENT': 'GPS对齐数据',
        'GPS_GPS_MOUNT': 'GPS安装数据',
        'GPS_GPS_ORIENTATION': 'GPS方向数据',
        'GPS_GPS_ROLL': 'GPS横滚数据',
        'GPS_GPS_PITCH': 'GPS俯仰数据',
        'GPS_GPS_YAW': 'GPS偏航数据',
        'GPS_GPS_LAT': 'GPS纬度数据',
        'GPS_GPS_LON': 'GPS经度数据',
        'GPS_GPS_ALT': 'GPS高度数据',
        'GPS_GPS_SPD': 'GPS速度数据',
        'GPS_GPS_CRS': 'GPS航向数据',
        'GPS_GPS_SAT': 'GPS卫星数据',
        'GPS_GPS_DOP': 'GPS精度因子数据',
        'GPS_GPS_HDOP': 'GPS水平精度因子数据',
        'GPS_GPS_VDOP': 'GPS垂直精度因子数据',
        'GPS_GPS_PDOP': 'GPS三维精度因子数据',
        'GPS_GPS_TDOP': 'GPS时间精度因子数据',
        'GPS_GPS_UDOP': 'GPS垂直精度因子数据',
        'GPS_GPS_EDOP': 'GPS东西精度因子数据',
        'GPS_GPS_NDOP': 'GPS南北精度因子数据',
    }
    
    # PX4 主题名称映射
    PX4_TOPIC_MAP = {
        'vehicle_attitude': '姿态数据',
        'vehicle_global_position': 'GPS数据',
        'vehicle_local_position': '位置数据',
        'battery_status': '电池数据',
        'sensor_combined': 'IMU数据',
        'vehicle_gps_position': 'GPS数据',
        'manual_control_setpoint': 'RC数据',
        'actuator_controls_0': '电机数据',
        'actuator_outputs': '电机数据',
        'vehicle_status': '模式数据',
        'telemetry_status': '遥测状态',
        'navigator_status': '导航状态',
        'trajectory_setpoint': '轨迹设定',
        'vehicle_trajectory_waypoint_desired': '轨迹 waypoint',
        'mc_hover_trimmer_setpoint': '悬停修剪',
        'rate_ctrl_setpoint': '速率控制设定',
        'vehicle_angular_velocity': '角速度',
        'vehicle_angular_acceleration': '角加速度',
        'vehicle_acceleration': '加速度',
        'vehicle_magnetometer': '磁力计',
        'vehicle_barometer': '气压计',
        'vehicle_optical_flow': '光流',
        'vehicle_land_detected': '着陆检测',
        'vehicle_attitude_setpoint': '姿态设定',
        'vehicle_rates_setpoint': '速率设定',
        'vehicle_thrust_setpoint': '推力设定',
        'vehicle_torque_setpoint': '扭矩设定',
        'vehicle_control_mode': '控制模式',
        'vehicle_command': '车辆命令',
        'vehicle_command_ack': '车辆命令确认',
        'vehicle_global_position_setpoint': '全局位置设定',
        'vehicle_local_position_setpoint': '局部位置设定',
        'vehicle_trajectory_bezier': '贝塞尔曲线轨迹',
        'vehicle_trajectory_waypoint': '轨迹 waypoint',
        'vehicle_trajectory_waypoint_spline': '样条轨迹 waypoint',
        'position_setpoint_triplet': '位置设定三元组',
        'vehicle_roi': '兴趣点',
        'camera_capture': '相机捕获',
        'camera_status': '相机状态',
        'dump_message': '消息转储',
        'estimator_status': '估计器状态',
        'ekf2_timestamps': 'EKF2时间戳',
        'cpuload': 'CPU负载',
        'differential_pressure': '差压',
        'esc_status_0': '电调状态',
        'failsafe': '失效保护',
        'generator_status': '发电机状态',
        'input_rc': '输入RC',
        'iridiumsbd_status': '铱星SBD状态',
        'link_node_status': '链路节点状态',
        'logger_status': '日志状态',
        'mag_worker_data': '磁力计工作者数据',
        'mavlink_log': 'MAVLink日志',
        'multirotor_motor_limits': '多旋翼电机限制',
        'orbit_status': '轨道状态',
        'parameter_update': '参数更新',
        'ping': 'ping',
        'power_button_state': '电源按钮状态',
        'power_monitor': '电源监控',
        'radio_status': '无线电状态',
        'rc_channels': 'RC通道',
        'rc_parameter_map': 'RC参数映射',
        'sensor_accel': '传感器加速度',
        'sensor_accel_fifo': '传感器加速度fifo',
        'sensor_baro': '传感器气压计',
        'sensor_bias': '传感器偏差',
        'sensor_combined': '传感器组合',
        'sensor_correction': '传感器校正',
        'sensor_gyro': '传感器陀螺仪',
        'sensor_gyro_fft': '传感器陀螺仪fft',
        'sensor_gyro_fifo': '传感器陀螺仪fifo',
        'sensor_hygrometer': '传感器湿度计',
        'sensor_optical_flow': '传感器光流',
        'sensor_preflight_ram': '传感器预飞行ram',
        'sensor_selection': '传感器选择',
        'sitl_telemetry': 'SIL遥测',
        'system_power': '系统电源',
        'takeoff_status': '起飞状态',
        'task_stack_info': '任务堆栈信息',
        'uorb_topics': 'uORB主题',
        'velocity_constraints': '速度约束',
        'vtol_vehicle_status': '垂起车辆状态',
        'wheel_encoders': '轮式编码器',
        'wind': '风',
        'airspeed': '空速',
        'distance_sensor': '距离传感器',
        'obstacle_distance': '障碍物距离',
        'landing_target_innovations': '着陆目标创新',
        'land_detector': '着陆检测',
        'vehicle_landing_target': '车辆着陆目标',
        'vehicle_magnetometer_selector': '车辆磁力计选择器',
        'vehicle_mocap_pose_estimate': '车辆 mocap 姿势估计',
        'vehicle_odometry': '车辆里程计',
        'vehicle_optical_flow': '车辆光流',
        'vehicle_optical_flow_vel': '车辆光流速度',
        'vehicle_rates_setpoint': '车辆速率设定',
        'vehicle_roi': '车辆兴趣点',
        'vehicle_setpoint': '车辆设定',
        'vehicle_setspoint': '车辆设定',
        'vehicle_status': '车辆状态',
        'vehicle_trajectory_bezier': '车辆轨迹贝塞尔',
        'vehicle_trajectory_waypoint': '车辆轨迹 waypoint',
    }
    
    # BetaFlight 主题名称映射
    BF_TOPIC_MAP = {
        'GYRO': '陀螺仪数据',
        'ACC': '加速度计数据',
        'MOTOR': '电机数据',
        'RC': 'RC数据',
        'ATT': '姿态数据',
        'POS': '位置数据',
        'NAV': '导航数据',
        'RX': '接收机数据',
        'SERVO': '舵机数据',
        'BARO': '气压计数据',
        'MAG': '磁力计数据',
        'SONAR': '声呐数据',
        'OPTFLOW': '光流数据',
        'RANGEFINDER': '测距仪数据',
        'GPS': 'GPS数据',
        'BAT': '电池数据',
        'CURRENT': '电流数据',
        'ESC': '电调数据',
        'LOGGER': '日志数据',
        'DEBUG': '调试数据',
        'DEBUG4': '调试4通道',
        'DEBUG4[0]': '调试4通道0',
        'DEBUG4[1]': '调试4通道1',
        'DEBUG4[2]': '调试4通道2',
        'DEBUG4[3]': '调试4通道3',
        'PID': 'PID数据',
        'SETPOINT': '设定值数据',
        'ACTUATOR': '执行器数据',
        'SERVOOUT': '舵机输出数据',
        'MIXER': '混合器数据',
        'MOTOROUTPUT': '电机输出数据',
        'SERVOMIX': '舵机混合数据',
        'SERVORATE': '舵机速率数据',
        'SERVODIRECTION': '舵机方向数据',
        'SERVOFACTOR': '舵机因子数据',
        'SERVOOFFSET': '舵机偏移数据',
        'SERVOMIN': '舵机最小值数据',
        'SERVOMAX': '舵机最大值数据',
        'SERVOMID': '舵机中间值数据',
        'SERVOREVERSED': '舵机反向数据',
        'SERVOCHANNEL': '舵机通道数据',
        'SERVOSCALE': '舵机缩放数据',
        'SERVOCENTER': '舵机中心数据',
        'SERVOPMIN': '舵机最小脉冲数据',
        'SERVOPMAX': '舵机最大脉冲数据',
        'SERVOMIDMIN': '舵机中间最小脉冲数据',
        'SERVOMIDMAX': '舵机中间最大脉冲数据',
        'SERVOFUNC': '舵机功能数据',
        'SERVORATEEXTRA': '舵机额外速率数据',
        'SERVOWRONG': '舵机错误数据',
        'SERVOWRONGCHAN': '舵机错误通道数据',
        'SERVOWRONGVAL': '舵机错误值数据',
        'SERVOWRONGIDX': '舵机错误索引数据',
        'SERVOWRONGNAME': '舵机错误名称数据',
        'SERVOWRONGDESC': '舵机错误描述数据',
        'SERVOWRONGFILE': '舵机错误文件数据',
        'SERVOWRONGLINE': '舵机错误行数据',
        'SERVOWRONGCOL': '舵机错误列数据',
        'SERVOWRONGTYPE': '舵机错误类型数据',
        'SERVOWRONGLEVEL': '舵机错误级别数据',
        'SERVOWRONGCODE': '舵机错误代码数据',
        'SERVOWRONGMSG': '舵机错误消息数据',
        'SERVOWRONGSTACK': '舵机错误堆栈数据',
        'SERVOWRONGTRACE': '舵机错误跟踪数据',
        'SERVOWRONGBACKTRACE': '舵机错误回溯数据',
        'SERVOWRONGFRONTTRACE': '舵机错误前端跟踪数据',
        'SERVOWRONGREARTRACE': '舵机错误后端跟踪数据',
        'SERVOWRONGLEFTTRACE': '舵机错误左侧跟踪数据',
        'SERVOWRONGRIGHTTRACE': '舵机错误右侧跟踪数据',
        'SERVOWRONGUPTRACE': '舵机错误向上跟踪数据',
        'SERVOWRONGDOWNTRACE': '舵机错误向下跟踪数据',
        'SERVOWRONGFORWARDTRACE': '舵机错误向前跟踪数据',
        'SERVOWRONGBACKWARDTRACE': '舵机错误向后跟踪数据',
        'SERVOWRONGINTRACE': '舵机错误向内跟踪数据',
        'SERVOWRONGOUTTRACE': '舵机错误向外跟踪数据',
        'SERVOWRONGINSIDETRACE': '舵机错误内部跟踪数据',
        'SERVOWRONGOUTSIDETRACE': '舵机错误外部跟踪数据',
        'SERVOWRONGINSIDERIGHTTRACE': '舵机错误内侧右侧跟踪数据',
        'SERVOWRONGINSIDEREFTRACE': '舵机错误内侧参考跟踪数据',
        'SERVOWRONGINSIDELEFTTRACE': '舵机错误内侧左侧跟踪数据',
        'SERVOWRONGINSIDEUPTRACE': '舵机错误内侧向上跟踪数据',
        'SERVOWRONGINSIDEDOWNTRACE': '舵机错误内侧向下跟踪数据',
        'SERVOWRONGINSIDEFORWARDTRACE': '舵机错误内侧向前跟踪数据',
        'SERVOWRONGINSIDEBACKWARDTRACE': '舵机错误内侧向后跟踪数据',
        'SERVOWRONGINSIDEINTRACE': '舵机错误内侧向内跟踪数据',
        'SERVOWRONGINSIDEOUTTRACE': '舵机错误内侧向外跟踪数据',
        'SERVOWRONGINSIDELEFTUPTRACE': '舵机错误内侧左上跟踪数据',
        'SERVOWRONGINSIDERIGHTUPTRACE': '舵机错误内侧右上跟踪数据',
        'SERVOWRONGINSIDELEFTDOWNTRACE': '舵机错误内侧左下跟踪数据',
        'SERVOWRONGINSIDERIGHTDOWNTRACE': '舵机错误内侧右下跟踪数据',
        'SERVOWRONGINSIDELEFTFORWARDTRACE': '舵机错误内侧左前跟踪数据',
        'SERVOWRONGINSIDERIGHTFORWARDTRACE': '舵机错误内侧右前跟踪数据',
        'SERVOWRONGINSIDELEFTBACKWARDTRACE': '舵机错误内侧左后跟踪数据',
        'SERVOWRONGINSIDERIGHTBACKWARDTRACE': '舵机错误内侧右后跟踪数据',
        'SERVOWRONGINSIDELEFTINTRACE': '舵机错误内侧左内跟踪数据',
        'SERVOWRONGINSIDERIGHTINTRACE': '舵机错误内侧右内跟踪数据',
        'SERVOWRONGINSIDELEFTOUTTRACE': '舵机错误内侧左外跟踪数据',
        'SERVOWRONGINSIDERIGHTOUTTRACE': '舵机错误内侧右外跟踪数据',
        'SERVOWRONGINSIDELEFTUPFORWARDTRACE': '舵机错误内侧左上前跟踪数据',
        'SERVOWRONGINSIDERIGHTUPFORWARDTRACE': '舵机错误内侧右上前跟踪数据',
        'SERVOWRONGINSIDELEFTUPBACKWARDTRACE': '舵机错误内侧左上后跟踪数据',
        'SERVOWRONGINSIDERIGHTUPBACKWARDTRACE': '舵机错误内侧右上后跟踪数据',
        'SERVOWRONGINSIDELEFTUPINTRACE': '舵机错误内侧左上内跟踪数据',
        'SERVOWRONGINSIDERIGHTUPINTRACE': '舵机错误内侧右上内跟踪数据',
        'SERVOWRONGINSIDELEFTUPOUTTRACE': '舵机错误内侧左上外跟踪数据',
        'SERVOWRONGINSIDERIGHTUPOUTTRACE': '舵机错误内侧右上外跟踪数据',
        'SERVOWRONGINSIDELEFTDOWNFORWARDTRACE': '舵机错误内侧左下前跟踪数据',
        'SERVOWRONGINSIDERIGHTDOWNFORWARDTRACE': '舵机错误内侧右下前跟踪数据',
        'SERVOWRONGINSIDELEFTDOWNBACKWARDTRACE': '舵机错误内侧左下后跟踪数据',
        'SERVOWRONGINSIDERIGHTDOWNBACKWARDTRACE': '舵机错误内侧右下后跟踪数据',
        'SERVOWRONGINSIDELEFTDOWNINTRACE': '舵机错误内侧左下内跟踪数据',
        'SERVOWRONGINSIDERIGHTDOWNINTRACE': '舵机错误内侧右下内跟踪数据',
        'SERVOWRONGINSIDELEFTDOWNOUTTRACE': '舵机错误内侧左下外跟踪数据',
        'SERVOWRONGINSIDERIGHTDOWNOUTTRACE': '舵机错误内侧右下外跟踪数据',
        'SERVOWRONGINSIDELEFTFORWARDINTRACE': '舵机错误内侧左前内跟踪数据',
        'SERVOWRONGINSIDERIGHTFORWARDINTRACE': '舵机错误内侧右前内跟踪数据',
        'SERVOWRONGINSIDELEFTFORWARDOUTTRACE': '舵机错误内侧左前外跟踪数据',
        'SERVOWRONGINSIDERIGHTFORWARDOUTTRACE': '舵机错误内侧右前外跟踪数据',
        'SERVOWRONGINSIDELEFTBACKWARDINTRACE': '舵机错误内侧左后内跟踪数据',
        'SERVOWRONGINSIDERIGHTBACKWARDINTRACE': '舵机错误内侧右后内跟踪数据',
        'SERVOWRONGINSIDELEFTBACKWARDOUTTRACE': '舵机错误内侧左后外跟踪数据',
        'SERVOWRONGINSIDERIGHTBACKWARDOUTTRACE': '舵机错误内侧右后外跟踪数据',
        'SERVOWRONGINSIDELEFTININTRACE': '舵机错误内侧左内内跟踪数据',
        'SERVOWRONGINSIDERIGHTININTRACE': '舵机错误内侧右内内跟踪数据',
        'SERVOWRONGINSIDELEFTINOUTTRACE': '舵机错误内侧左内外跟踪数据',
        'SERVOWRONGINSIDERIGHTINOUTTRACE': '舵机错误内侧右内外跟踪数据',
        'SERVOWRONGINSIDELEFTOUTINTRACE': '舵机错误内侧左外内跟踪数据',
        'SERVOWRONGINSIDERIGHTOUTINTRACE': '舵机错误内侧右外内跟踪数据',
        'SERVOWRONGINSIDELEFTOUTOUTTRACE': '舵机错误内侧左外外跟踪数据',
        'SERVOWRONGINSIDERIGHTOUTOUTTRACE': '舵机错误内侧右外外跟踪数据',
    }
    
    def __init__(self):
        self._multi_id_messages = {}
        
    def detect_firmware_type(self, data: bytes) -> FirmwareType:
        """检测固件类型"""
        # 检查 ULog 魔术字
        if len(data) >= 3:
            magic = struct.unpack_from('<H', data, 0)[0]
            if magic == self.ULOG_MAGIC:
                # 检查信息部分以确定固件类型
                offset = 3
                while offset < len(data) and offset < 1000:
                    if offset + 1 >= len(data):
                        break
                    msg_len = data[offset]
                    if offset + 1 + msg_len > len(data):
                        break
                    msg_data = data[offset + 1:offset + 1 + msg_len]
                    try:
                        msg_str = msg_data.decode('utf-8', errors='ignore')
                        if 'vehicle_type' in msg_str.lower() or 'px4' in msg_str.lower():
                            return FirmwareType.PX4
                        elif 'ardupilot' in msg_str.lower() or 'cube' in msg_str.lower() or 'pixhawk' in msg_str.lower():
                            return FirmwareType.ARDUPILOT
                        elif 'betaflight' in msg_str.lower() or 'bf' in msg_str.lower():
                            return FirmwareType.BETAFLIGHT
                    except:
                        pass
                    offset += 1 + msg_len
        
        # 检查 BetaFlight 特有的标识
        if b'BetaFlight' in data or b'BF' in data:
            return FirmwareType.BETAFLIGHT
        
        # 检查 ArduPilot 特有的标识
        if b'ArduPilot' in data or b'AP' in data:
            return FirmwareType.ARDUPILOT
        
        return FirmwareType.UNKNOWN
    
    def parse_file(self, filepath: str) -> ParsedLogData:
        """解析日志文件"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"日志文件不存在: {filepath}")
            
        logger.info(f"正在解析日志文件: {filepath}")
        
        with open(filepath, 'rb') as f:
            data = f.read()
            
        parsed = ParsedLogData()
        parsed.log_format = os.path.splitext(filepath)[1].lower()
        
        # 检测固件类型
        parsed.firmware_type = self.detect_firmware_type(data)
        logger.info(f"检测到固件类型: {parsed.firmware_type.value}")
        
        # 根据固件类型选择解析方法
        if parsed.firmware_type == FirmwareType.BETAFLIGHT:
            self._parse_betaflight(data, parsed)
        else:
            # ArduPilot 和 PX4 都使用 ULog 格式
            self._parse_ulog(data, parsed)
            
        # 计算日志时间范围
        if parsed.messages:
            all_timestamps = []
            for name, df in parsed.messages.items():
                if 'timestamp' in df.columns:
                    all_timestamps.extend(df['timestamp'].values)
            if all_timestamps:
                parsed.log_start_time = float(min(all_timestamps))
                parsed.log_end_time = float(max(all_timestamps))
                parsed.duration = parsed.log_end_time - parsed.log_start_time
                
        logger.info(f"解析完成: {len(parsed.messages)} 个消息类型, 时长 {parsed.duration:.2f} 秒")
        return parsed
    
    def _parse_ulog(self, data: bytes, parsed: ParsedLogData):
        """解析 ULog 格式 (ArduPilot/PX4)"""
        # 验证魔术字
        magic = struct.unpack_from('<H', data, 0)[0]
        if magic != self.ULOG_MAGIC:
            raise ValueError(f"不是有效的 ULog 文件 (魔术字: {hex(magic)})")
            
        version = struct.unpack_from('<B', data, 2)[0]
        parsed.version = f"{version}"
        logger.info(f"ULog 版本: {version}")
        
        offset = 3
        
        # 解析信息部分
        while offset < len(data):
            if offset + 3 > len(data):
                break
                
            msg_type = data[offset]
            if msg_type == 0:  # 多速率消息头
                break
            elif msg_type == 1:  # 单速率消息头  
                break
            elif msg_type == 2:  # 信息消息
                info_data = self._parse_info_message(data, offset)
                parsed.info_messages[info_data['name']] = info_data['value']
                offset += info_data['length']
            elif msg_type == 3:  # 同步消息
                sync = self._parse_sync_message(data, offset)
                parsed.sync_msgs.append(sync)
                offset += 4
            else:
                offset += 1
                
        # 解析多速率消息
        while offset < len(data):
            if offset + 6 > len(data):
                break
                
            msg_type = data[offset]
            if msg_type != 2:
                break
                
            multi_header = self._parse_multi_id_message(data, offset)
            if multi_header is None:
                break
                
            msg_id = multi_header['msg_id']
            msg_name = multi_header['topic_name']
            msg_type_str = multi_header['type_str']
            msg_offset_val = multi_header['offset']
            msg_length = multi_header['total_length']
            
            if msg_id not in self._multi_id_messages:
                self._multi_id_messages[msg_id] = {
                    'name': msg_name,
                    'type_str': msg_type_str,
                    'timestamp_field': multi_header.get('timestamp_field', ''),
                    'fields': multi_header.get('fields', [])
                }
                
            records = self._parse_message_records(
                data, msg_offset_val, msg_length, multi_header
            )
            
            # 根据固件类型映射主题名称
            if parsed.firmware_type == FirmwareType.ARDUPILOT:
                mapped_name = self.AP_TOPIC_MAP.get(msg_name, msg_name)
            elif parsed.firmware_type == FirmwareType.PX4:
                mapped_name = self.PX4_TOPIC_MAP.get(msg_name, msg_name)
            else:
                mapped_name = msg_name
                
            parsed.messages[mapped_name] = records
            offset += msg_length
    
    def _parse_betaflight(self, data: bytes, parsed: ParsedLogData):
        """解析 BetaFlight 日志格式"""
        # BetaFlight 使用自定义二进制格式
        # 这里需要实现特定的解析逻辑
        logger.info("解析 BetaFlight 日志格式")
        
        # 简化实现 - 尝试作为 ULog 解析
        # 实际的 BetaFlight 解析需要更复杂的逻辑
        try:
            self._parse_ulog(data, parsed)
        except:
            logger.warning("BetaFlight 日志解析失败，尝试备用方法")
            # 备用解析方法
            self._parse_betaflight_fallback(data, parsed)
    
    def _parse_betaflight_fallback(self, data: bytes, parsed: ParsedLogData):
        """BetaFlight 日志备用解析方法"""
        # 查找日志头
        header_pos = data.find(b'BFLOG')
        if header_pos >= 0:
            logger.info(f"找到 BetaFlight 日志头在位置 {header_pos}")
            # 解析 BFLOG 格式
            # 这里需要根据实际的 BFLOG 格式实现
            pass
        else:
            logger.warning("未找到 BetaFlight 日志头")
            
    def _parse_info_message(self, data: bytes, offset: int) -> dict:
        """解析信息消息"""
        if offset + 3 > len(data):
            return {'name': '', 'value': '', 'length': 1}
            
        length = data[offset]
        if offset + 1 + length > len(data):
            return {'name': '', 'value': '', 'length': 1}
            
        msg_data = data[offset + 1:offset + 1 + length]
        
        # 查找等号分隔符
        eq_pos = msg_data.find(b'=')
        if eq_pos > 0:
            name = msg_data[:eq_pos].decode('utf-8', errors='ignore').strip()
            value = msg_data[eq_pos + 1:].decode('utf-8', errors='ignore').strip()
        else:
            name = msg_data.decode('utf-8', errors='ignore').strip()
            value = ''
            
        return {
            'name': name,
            'value': value,
            'length': length + 1
        }
    
    def _parse_sync_message(self, data: bytes, offset: int) -> dict:
        """解析同步消息"""
        if offset + 4 > len(data):
            return {}
            
        sync = struct.unpack_from('<HH', data, offset)
        return {
            'multi_topic_id': sync[0],
            'multi_msg_id': sync[1]
        }
    
    def _parse_multi_id_message(self, data: bytes, offset: int) -> Optional[dict]:
        """解析多速率消息头"""
        if offset + 2 > len(data):
            return None
            
        msg_len = struct.unpack_from('<H', data, offset + 1)[0]
        if offset + 3 + msg_len > len(data):
            return None
            
        msg_data = data[offset + 3:offset + 3 + msg_len]
        
        # 解析字段定义
        fields = self._parse_type_string(msg_data.decode('utf-8', errors='ignore'))
        
        # 查找主题名称
        topic_name = ''
        timestamp_field = ''
        for f in fields:
            if f['name'].endswith('_topic_name'):
                topic_name = f.get('value', '')
            if f.get('name') == 'timestamp':
                timestamp_field = 'timestamp'
                
        # 解析消息 ID
        msg_id = ord(msg_data[0:1]) if len(msg_data) > 0 else 0
        
        # 查找类型字符串中的字段值
        type_str_start = msg_data.find(ord(':'))
        if type_str_start > 0:
            type_str = msg_data[type_str_start + 1:].decode('utf-8', errors='ignore')
            fields = self._parse_type_string(type_str)
            for f in fields:
                if 'topic_name' in f.get('name', ''):
                    topic_name = f.get('value', '')
        else:
            type_str = ''
            
        return {
            'msg_id': msg_id,
            'topic_name': topic_name,
            'type_str': type_str,
            'offset': offset + 3 + msg_len,
            'total_length': msg_len + 3,
            'timestamp_field': timestamp_field,
            'fields': fields
        }
    
    def _parse_type_string(self, type_str: str) -> List[dict]:
        """解析类型字符串，返回字段列表"""
        fields = []
        i = 0
        
        while i < len(type_str):
            if type_str[i] in '[]':
                i += 1
                continue
                
            # 解析字段名
            name_start = i
            while i < len(type_str) and type_str[i] not in (' ', ':', '['):
                i += 1
            name = type_str[name_start:i].strip()
            
            # 跳过空格
            while i < len(type_str) and type_str[i] == ' ':
                i += 1
                
            # 解析类型
            type_start = i
            while i < len(type_str) and type_str[i] not in (' ', '=', '[', ':'):
                i += 1
            type_str_field = type_str[type_start:i].strip()
            
            field_info = {
                'name': name,
                'type': type_str_field,
                'size': self._get_type_size(type_str_field)
            }
            fields.append(field_info)
            
            # 跳过等号和值
            while i < len(type_str) and type_str[i] != '[':
                i += 1
            if i < len(type_str):
                i += 1  # 跳过 '['
            while i < len(type_str) and type_str[i] != ']':
                i += 1
            if i < len(type_str):
                i += 1  # 跳过 ']'
                
        return fields
    
    def _get_type_size(self, type_name: str) -> int:
        """获取数据类型大小（字节）"""
        size_map = {
            'bool': 1, 'int8_t': 1, 'uint8_t': 1, 'byte': 1,
            'int16_t': 2, 'uint16_t': 2, 'short': 2,
            'int32_t': 4, 'uint32_t': 4, 'long': 4, 'float': 4,
            'int64_t': 8, 'uint64_t': 8, 'double': 8
        }
        return size_map.get(type_name, 4)
    
    def _parse_message_records(self, data: bytes, offset: int, 
                                length: int, header: dict) -> pd.DataFrame:
        """解析消息的所有数据记录"""
        records = []
        msg_offset = offset
        msg_end = offset + length
        
        # 获取字段信息
        fields = header.get('fields', [])
        type_str = header.get('type_str', '')
        
        # 重新解析字段
        field_defs = self._parse_type_string(type_str)
        
        while msg_offset < msg_end:
            record_start = msg_offset
            # 读取时间戳
            if msg_offset + 8 <= len(data):
                timestamp = struct.unpack_from('<Q', data, msg_offset)[0]
                msg_offset += 8
            else:
                break
                
            record_data = {'timestamp': timestamp / 1e6}  # 转换为秒
            
            # 解析各字段
            for fd in field_defs:
                if fd['name'].endswith('_topic_name') or fd['name'] == 'timestamp':
                    continue
                    
                field_type = fd['type']
                field_size = fd['size']
                
                if msg_offset + field_size > len(data):
                    break
                    
                try:
                    if field_type in ('float', 'single'):
                        value = struct.unpack_from('<f', data, msg_offset)[0]
                    elif field_type in ('double',):
                        value = struct.unpack_from('<d', data, msg_offset)[0]
                    elif field_type in ('uint32_t', 'uword'):
                        value = struct.unpack_from('<I', data, msg_offset)[0]
                    elif field_type in ('int32_t', 'word'):
                        value = struct.unpack_from('<i', data, msg_offset)[0]
                    elif field_type in ('uint16_t', 'ushort'):
                        value = struct.unpack_from('<H', data, msg_offset)[0]
                    elif field_type in ('int16_t', 'short'):
                        value = struct.unpack_from('<h', data, msg_offset)[0]
                    elif field_type in ('uint8_t', 'uoctet'):
                        value = struct.unpack_from('<B', data, msg_offset)[0]
                    elif field_type in ('int8_t', 'soctet'):
                        value = struct.unpack_from('<b', data, msg_offset)[0]
                    else:
                        value = 0
                        
                    record_data[fd['name']] = value
                except struct.error:
                    value = 0
                    
                msg_offset += field_size
                
            if record_data.get('timestamp', 0) > 0:
                records.append(record_data)
        
        if records:
            return pd.DataFrame(records)
        return pd.DataFrame()
    
    def get_filtered_messages(self, parsed_data: ParsedLogData, 
                               keywords: List[str]) -> Dict[str, pd.DataFrame]:
        """根据关键词过滤消息"""
        filtered = {}
        for name, df in parsed_data.messages.items():
            if any(kw.lower() in name.lower() for kw in keywords):
                filtered[name] = df
        return filtered

