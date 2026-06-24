
'''
MAVLink消息解析模块 - 解析飞控发送给地面站的信息
包括：心跳、姿态、位置、速度、模式、故障、电池、GPS等
'''

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class MAVLinkMessageType(Enum):
    """MAVLink消息类型枚举"""
    HEARTBEAT = "HEARTBEAT"
    GLOBAL_POSITION_INT = "GLOBAL_POSITION_INT"
    LOCAL_POSITION_NED = "LOCAL_POSITION_NED"
    ATTITUDE = "ATTITUDE"
    BATTERY_STATUS = "BATTERY_STATUS"
    SYSTEM_POWER = "SYSTEM_POWER"
    RC_CHANNELS = "RC_CHANNELS"
    ACTUATOR_OUTPUTS = "ACTUATOR_OUTPUTS"
    VEHICLE_STATUS = "VEHICLE_STATUS"
    NAV_CONTROLLER_OUTPUT = "NAV_CONTROLLER_OUTPUT"
    RAW_IMU = "RAW_IMU"
    SIM_STATE = "SIM_STATE"
    ESC_TELEMETRY = "ESC_TELEMETRY"
    DISTANCE_SENSOR = "DISTANCE_SENSOR"
    OPTICAL_FLOW = "OPTICAL_FLOW"
    SERVO_OUTPUT_RAW = "SERVO_OUTPUT_RAW"
    MANUAL_CONTROL = "MANUAL_CONTROL"
    POSITION_TARGET_LOCAL_NED = "POSITION_TARGET_LOCAL_NED"
    HOME_POSITION = "HOME_POSITION"
    WAYPOINT_CURRENT = "WAYPOINT_CURRENT"
    STATUSTEXT = "STATUSTEXT"
    RANGEFINDER = "RANGEFINDER"
    AIRSPEED = "AIRSPEED"
    GPS_RAW_INT = "GPS_RAW_INT"
    GPS2_RAW = "GPS2_RAW"
    DEBUG = "DEBUG"
    DEBUG_VECT = "DEBUG_VECT"
    UNKNOWN = "UNKNOWN"


@dataclass
class FlightPhase:
    """飞行阶段"""
    phase_name: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    mode: str = ""
    description: str = ""


@dataclass
class MAVLinkHealthStatus:
    """MAVLink健康状态"""
    isHealthy: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    battery_voltage: float = 0.0
    battery_remaining: int = 0
    gps_satellites: int = 0
    gps_hdop: float = 0.0
    imu_status: str = "正常"
    compass_status: str = "正常"
    baro_status: str = "正常"
    rc_link_status: str = "正常"
    mavlink_link_status: str = "正常"
    vibration_level: str = "正常"
    altitude_accuracy: str = "正常"
    summary: str = ""


@dataclass
class FlightSummary:
    """飞行摘要"""
    total_duration: float = 0.0
    max_speed: float = 0.0
    avg_speed: float = 0.0
    max_altitude: float = 0.0
    min_altitude: float = 0.0
    altitude_range: float = 0.0
    max_roll: float = 0.0
    min_roll: float = 0.0
    max_pitch: float = 0.0
    min_pitch: float = 0.0
    max_yaw: float = 0.0
    min_yaw: float = 0.0
    max_acceleration: float = 0.0
    max_g_force: float = 0.0
    total_distance: float = 0.0
    flight_phases: List[FlightPhase] = field(default_factory=list)
    mode_changes: List[dict] = field(default_factory=list)
    emergency_events: List[dict] = field(default_factory=list)
    summary: str = ""


@dataclass
class TelemetryStats:
    """遥测统计数据"""
    heartbeat_count: int = 0
    heartbeat_interval: float = 0.0
    attitude_count: int = 0
    position_count: int = 0
    rc_channels_count: int = 0
    actuator_count: int = 0
    message_types: Dict[str, int] = field(default_factory=dict)
    data_loss_percentage: float = 0.0
    summary: str = ""


class MAVLinkAnalyzer:
    """MAVLink消息分析器 - 解析飞控发送给地面站的信息"""
    
    # 飞控类型映射
    VEHICLE_TYPE_MAP = {
        0: "通用",
        1: "固定翼",
        2: "四旋翼",
        3: "六旋翼",
        4: "八旋翼",
        5: "直升机",
        6: "复合翼",
        7: "垂直起降固定翼",
        8: "飞行器",
        9: "地面车辆",
        10: "船艇",
        11: "无人机",
        12: "系留气球",
    }
    
    # 飞行模式映射 (ArduPilot)
    FLIGHT_MODE_MAP = {
        0: "MANUAL",
        1: "CIRCLE",
        2: "STABILIZE",
        3: "TRAINING",
        4: "ACRO",
        5: "FBWA",
        6: "FBWB",
        7: "CRUISE",
        8: "AUTOTUNE",
        10: "AUTO",
        11: "RTL",
        12: "LOITER",
        13: "LAND",
        14: "OF_LOITER",
        15: "DELAYED",
        16: "HOLD",
        17: "STOP",
        18: "PHOLD",
        19: "SPIRAL",
        20: "POSITION",
        21: "GUIDED",
        22: "INITIALISING",
        23: "QSTABILIZE",
        24: "QHOVER",
        25: "QLOITER",
        26: "QLAND",
        27: "QRTL",
        28: "QAUTOTUNE",
        29: "QACRO",
        30: "THERMAL",
        40: "DOCK",
        45: "SMART_RTL",
        50: "GUIDED_NOGPS",
        80: "POSHOLD",
        82: "BRAKE",
        83: "THROW",
        250: "AVOID_ADSB",
        251: "ADVANCED_RTL",
        252: "ZIGZAG",
        253: "SYSTEMID",
        254: "SAFETYDISABLED",
    }
    
    # PX4飞行模式映射
    PX4_FLIGHT_MODE_MAP = {
        "MANUAL": "手动模式",
        "ALTCTL": "高度控制",
        "POSCTL": "位置控制",
        "AUTO_MISSION": "任务模式",
        "AUTO_LOITER": "悬停模式",
        "AUTO_RTL": "返航模式",
        "AUTO_LAND": "着陆模式",
        "AUTO_RTGS": "避开障碍物返航",
        "OFFBOARD": "外部控制",
        "STABILIZED": "稳定模式",
        "ACRO": "特技模式",
        "DESCEND": "下降模式",
        "TERMINAL": "终止模式",
        "READY": "就绪模式",
        "TAKEOFF": "起飞模式",
        "HOVER": "悬停模式",
        "RETURN_TO_LAUNCH": "返回起飞点",
        "LAND": "着陆模式",
        "LOITER": "悬停模式",
        "RC_FAILSAFE": "遥控失效保护",
    }
    
    # BetaFlight模式映射
    BF_MODE_MAP = {
        "MANUAL": "手动模式",
        "ANGLE": "角度模式",
        "HORIZON": "地平线模式",
        "AIR": "空中模式",
        "HEADFREE": "自由头模式",
        "NAV_RTH": "返航模式",
        "NAV_POSHOLD": "位置保持模式",
        "NAV_WP": "航点模式",
        "NAV_ALTHOLD": "高度保持模式",
        "NAV_CRUISE": "巡航模式",
        "NAV_LAUNCH": "发射模式",
        "FAILSAFE": "失效保护模式",
    }
    
    def __init__(self):
        self._message_counts = {}
        self._flight_phases = []
        self._mode_changes = []
        self._emergency_events = []
        self._last_mode = ""
        self._flight_started = False
        self._flight_start_time = 0.0
        
    def analyze_telemetry(self, parsed_data) -> TelemetryStats:
        """分析遥测数据统计"""
        result = TelemetryStats()
        
        if not parsed_data or not parsed_data.messages:
            result.summary = "未找到遥测数据"
            return result
        
        # 统计消息类型
        for name, df in parsed_data.messages.items():
            if name in result.message_types:
                result.message_types[name] += len(df)
            else:
                result.message_types[name] = len(df)
        
        # 心跳分析
        if '心跳' in result.message_types or 'HEARTBEAT' in result.message_types:
            hb_key = '心跳' if '心跳' in result.message_types else 'HEARTBEAT'
            result.heartbeat_count = result.message_types[hb_key]
            if 'timestamp' in parsed_data.messages[hb_key].columns:
                timestamps = parsed_data.messages[hb_key]['timestamp'].values
                if len(timestamps) > 1:
                    result.heartbeat_interval = float(np.median(np.diff(timestamps)))
        
        # 姿态分析
        attitude_keys = ['姿态数据', 'ATTITUDE', 'vehicle_attitude']
        for key in attitude_keys:
            if key in result.message_types:
                result.attitude_count = result.message_types[key]
                break
        
        # 位置分析
        position_keys = ['GPS数据', 'GLOBAL_POSITION', 'vehicle_global_position']
        for key in position_keys:
            if key in result.message_types:
                result.position_count = result.message_types[key]
                break
        
        # RC通道分析
        rc_keys = ['RC数据', 'MANUAL_CONTROL', 'rc_channels']
        for key in rc_keys:
            if key in result.message_types:
                result.rc_channels_count = result.message_types[key]
                break
        
        # 执行器输出分析
        actuator_keys = ['电机数据', 'ACTUATOR_OUTPUTS', 'actuator_outputs']
        for key in actuator_keys:
            if key in result.message_types:
                result.actuator_count = result.message_types[key]
                break
        
        # 数据丢失百分比估算
        if result.heartbeat_count > 0 and parsed_data.duration > 0:
            expected_hb = parsed_data.duration / 0.1 if result.heartbeat_interval > 0 else parsed_data.duration * 10
            if expected_hb > 0:
                result.data_loss_percentage = max(0, (1 - result.heartbeat_count / expected_hb) * 100)
        
        # 生成摘要
        lines = []
        lines.append("遥测数据统计:")
        lines.append(f"  心跳消息: {result.heartbeat_count} 条 (间隔: {result.heartbeat_interval:.3f}s)")
        lines.append(f"  姿态消息: {result.attitude_count} 条")
        lines.append(f"  位置消息: {result.position_count} 条")
        lines.append(f"  RC通道消息: {result.rc_channels_count} 条")
        lines.append(f"  执行器消息: {result.actuator_count} 条")
        lines.append(f"  消息类型总数: {len(result.message_types)} 种")
        lines.append(f"  数据丢失率: {result.data_loss_percentage:.1f}%")
        lines.append("")
        lines.append("  各类消息数量:")
        for msg_type, count in sorted(result.message_types.items(), key=lambda x: x[1], reverse=True)[:10]:
            lines.append(f"    {msg_type}: {count}")
        
        result.summary = chr(10).join(lines)
        return result
    
    def analyze_flight_summary(self, parsed_data, flight_data: Dict) -> FlightSummary:
        """分析飞行摘要"""
        result = FlightSummary()
        result.total_duration = parsed_data.duration if parsed_data else 0.0
        
        # 从GPS数据获取速度和高度
        if 'GPS数据' in flight_data and not flight_data['GPS数据'].empty:
            gps_df = flight_data['GPS数据']
            alt_cols = [c for c in gps_df.columns if 'alt' in c.lower()]
            spd_cols = [c for c in gps_df.columns if 'spd' in c.lower() or 'speed' in c.lower()]
            
            if alt_cols:
                alts = gps_df[alt_cols[0]].dropna().values
                if len(alts) > 0:
                    result.max_altitude = float(np.max(alts))
                    result.min_altitude = float(np.min(alts))
                    result.altitude_range = result.max_altitude - result.min_altitude
            
            if spd_cols:
                speeds = gps_df[spd_cols[0]].dropna().values
                if len(speeds) > 0:
                    result.max_speed = float(np.max(speeds))
                    result.avg_speed = float(np.mean(speeds))
        
        # 从姿态数据获取角度
        if '姿态数据' in flight_data and not flight_data['姿态数据'].empty:
            att_df = flight_data['姿态数据']
            roll_cols = [c for c in att_df.columns if 'roll' in c.lower()]
            pitch_cols = [c for c in att_df.columns if 'pitch' in c.lower()]
            yaw_cols = [c for c in att_df.columns if 'yaw' in c.lower()]
            
            if roll_cols:
                rolls = att_df[roll_cols[0]].dropna().values
                if len(rolls) > 0:
                    result.max_roll = float(np.max(rolls))
                    result.min_roll = float(np.min(rolls))
            
            if pitch_cols:
                pitches = att_df[pitch_cols[0]].dropna().values
                if len(pitches) > 0:
                    result.max_pitch = float(np.max(pitches))
                    result.min_pitch = float(np.min(pitches))
            
            if yaw_cols:
                yaws = att_df[yaw_cols[0]].dropna().values
                if len(yaws) > 0:
                    result.max_yaw = float(np.max(yaws))
                    result.min_yaw = float(np.min(yaws))
        
        # 从IMU数据获取加速度
        if 'IMU数据' in flight_data and not flight_data['IMU数据'].empty:
            imu_df = flight_data['IMU数据']
            acc_cols = [c for c in imu_df.columns if 'acc' in c.lower() or 'accel' in c.lower()]
            if acc_cols:
                acc_vals = imu_df[acc_cols[0]].dropna().values
                if len(acc_vals) > 0:
                    result.max_acceleration = float(np.max(np.abs(acc_vals)))
                    result.max_g_force = result.max_acceleration / 9.8
        
        # 检测飞行阶段
        result.flight_phases = self._detect_flight_phases(parsed_data, flight_data)
        
        # 检测模式切换
        result.mode_changes = self._detect_mode_changes(parsed_data)
        
        # 检测紧急事件
        result.emergency_events = self._detect_emergency_events(parsed_data, flight_data)
        
        # 生成摘要
        lines = []
        lines.append("飞行摘要:")
        lines.append(f"  飞行时长: {result.total_duration:.1f} 秒")
        lines.append(f"  最大速度: {result.max_speed:.2f} m/s")
        lines.append(f"  平均速度: {result.avg_speed:.2f} m/s")
        lines.append(f"  最大高度: {result.max_altitude:.1f} m")
        lines.append(f"  最小高度: {result.min_altitude:.1f} m")
        lines.append(f"  高度范围: {result.altitude_range:.1f} m")
        lines.append(f"  最大横滚角: {result.max_roll:.1f}° / 最小: {result.min_roll:.1f}°")
        lines.append(f"  最大俯仰角: {result.max_pitch:.1f}° / 最小: {result.min_pitch:.1f}°")
        lines.append(f"  最大偏航角: {result.max_yaw:.1f}° / 最小: {result.min_yaw:.1f}°")
        if result.max_acceleration > 0:
            lines.append(f"  最大加速度: {result.max_acceleration:.2f} m/s² ({result.max_g_force:.2f}G)")
        lines.append(f"  飞行阶段数: {len(result.flight_phases)}")
        lines.append(f"  模式切换次数: {len(result.mode_changes)}")
        lines.append(f"  紧急事件数: {len(result.emergency_events)}")
        
        if result.flight_phases:
            lines.append("")
            lines.append("  飞行阶段:")
            for phase in result.flight_phases[:5]:
                lines.append(f"    [{phase.phase_name}] {phase.mode} ({phase.start_time:.1f}s - {phase.end_time:.1f}s, 持续{phase.duration:.1f}s)")
        
        result.summary = chr(10).join(lines)
        return result
    
    def _detect_flight_phases(self, parsed_data, flight_data: Dict) -> List[FlightPhase]:
        """检测飞行阶段"""
        phases = []
        
        # 简化的飞行阶段检测
        if 'GPS数据' in flight_data and not flight_data['GPS数据'].empty:
            gps_df = flight_data['GPS数据']
            spd_cols = [c for c in gps_df.columns if 'spd' in c.lower() or 'speed' in c.lower()]
            
            if spd_cols:
                speeds = gps_df[spd_cols[0]].values
                timestamps = gps_df['timestamp'].values if 'timestamp' in gps_df.columns else np.arange(len(speeds))
                
                # 检测速度变化阶段
                in_flight = False
                phase_start = 0.0
                phase_mode = "未知"
                
                for i, speed in enumerate(speeds):
                    if pd.notna(speed) and speed > 1.0 and not in_flight:
                        in_flight = True
                        phase_start = float(timestamps[i]) if len(timestamps) > i else 0.0
                        phase_mode = "起飞"
                    elif pd.notna(speed) and speed <= 1.0 and in_flight:
                        in_flight = False
                        phase_end = float(timestamps[i]) if len(timestamps) > i else 0.0
                        phases.append(FlightPhase(
                            phase_name=phase_mode,
                            start_time=phase_start,
                            end_time=phase_end,
                            duration=phase_end - phase_start,
                            mode=phase_mode
                        ))
                        phase_mode = "着陆"
                
                # 如果最后还在飞行中
                if in_flight and parsed_data:
                    phases.append(FlightPhase(
                        phase_name=phase_mode,
                        start_time=phase_start,
                        end_time=float(parsed_data.log_end_time),
                        duration=float(parsed_data.log_end_time) - phase_start,
                        mode=phase_mode
                    ))
        
        return phases
    
    def _detect_mode_changes(self, parsed_data) -> List[dict]:
        """检测模式切换"""
        mode_changes = []
        
        if not parsed_data or not parsed_data.info_messages:
            return mode_changes
        
        # 从信息消息中检测模式变化
        for key, value in parsed_data.info_messages.items():
            if 'mode' in key.lower() or 'flight' in key.lower():
                mode_changes.append({
                    'time': 0.0,
                    'from_mode': self._last_mode,
                    'to_mode': str(value),
                    'description': f"检测到模式变化: {str(value)}"
                })
                self._last_mode = str(value)
        
        return mode_changes
    
    def _detect_emergency_events(self, parsed_data, flight_data: Dict) -> List[dict]:
        """检测紧急事件"""
        events = []
        
        if not parsed_data:
            return events
        
        # 检测低电压事件
        if '电池数据' in flight_data and not flight_data['电池数据'].empty:
            bat_df = flight_data['电池数据']
            volt_cols = [c for c in bat_df.columns if 'volt' in c.lower()]
            if volt_cols:
                voltages = bat_df[volt_cols[0]].values
                timestamps = bat_df['timestamp'].values if 'timestamp' in bat_df.columns else np.arange(len(voltages))
                
                for i, v in enumerate(voltages):
                    if pd.notna(v) and v < 3.3:  # 单节锂电低电压阈值
                        events.append({
                            'time': float(timestamps[i]) if len(timestamps) > i else 0.0,
                            'type': '低电压告警',
                            'value': float(v),
                            'description': f"电池电压过低: {v:.2f}V"
                        })
        
        return events
    
    def analyze_health_status(self, parsed_data, flight_data: Dict) -> MAVLinkHealthStatus:
        """分析飞控健康状态"""
        result = MAVLinkHealthStatus()
        
        # 电池状态
        if '电池数据' in flight_data and not flight_data['电池数据'].empty:
            bat_df = flight_data['电池数据']
            volt_cols = [c for c in bat_df.columns if 'volt' in c.lower()]
            if volt_cols:
                voltages = bat_df[volt_cols[0]].dropna().values
                if len(voltages) > 0:
                    result.battery_voltage = float(np.min(voltages))
                    if result.battery_voltage < 3.3:
                        result.errors.append(f"电池电压过低: {result.battery_voltage:.2f}V")
                        result.isHealthy = False
        
        # GPS状态
        if 'GPS数据' in flight_data and not flight_data['GPS数据'].empty:
            gps_df = flight_data['GPS数据']
            sat_cols = [c for c in gps_df.columns if 'sat' in c.lower() or 'sats' in c.lower()]
            if sat_cols:
                sats = gps_df[sat_cols[0]].dropna().values
                if len(sats) > 0:
                    result.gps_satellites = int(np.mean(sats))
                    if result.gps_satellites < 6:
                        result.warnings.append(f"GPS卫星数量不足: {result.gps_satellites}")
        
        # IMU状态
        if 'IMU数据' in flight_data and not flight_data['IMU数据'].empty:
            imu_df = flight_data['IMU数据']
            gyro_cols = [c for c in imu_df.columns if 'gyro' in c.lower()]
            if gyro_cols:
                gyro_vals = imu_df[gyro_cols[0]].dropna().values
                if len(gyro_vals) > 0:
                    noise = np.std(gyro_vals)
                    if noise > 1.0:
                        result.warnings.append(f"陀螺仪噪声偏高: {noise:.4f}")
                    elif noise > 0.5:
                        result.errors.append(f"陀螺仪噪声严重: {noise:.4f}")
                        result.isHealthy = False
        
        # 振动水平
        if 'IMU数据' in flight_data and not flight_data['IMU数据'].empty:
            imu_df = flight_data['IMU数据']
            acc_cols = [c for c in imu_df.columns if 'acc' in c.lower()]
            if acc_cols:
                acc_vals = imu_df[acc_cols[0]].dropna().values
                if len(acc_vals) > 0:
                    vibration = np.std(acc_vals)
                    if vibration > 1.0:
                        result.vibration_level = "严重"
                        result.errors.append(f"振动水平严重: {vibration:.2f}")
                        result.isHealthy = False
                    elif vibration > 0.5:
                        result.vibration_level = "偏高"
                        result.warnings.append(f"振动水平偏高: {vibration:.2f}")
        
        # 生成健康状态摘要
        lines = []
        lines.append("飞控健康状态:")
        lines.append(f"  总体状态: {'✅ 健康' if result.isHealthy else '⚠️ 异常'}")
        
        if result.errors:
            lines.append("  错误:")
            for err in result.errors:
                lines.append(f"    ❌ {err}")
        
        if result.warnings:
            lines.append("  警告:")
            for warn in result.warnings:
                lines.append(f"    ⚠ {warn}")
        
        lines.append(f"  电池电压: {result.battery_voltage:.2f}V")
        lines.append(f"  GPS卫星: {result.gps_satellites}")
        lines.append(f"  IMU状态: {result.imu_status}")
        lines.append(f"  振动水平: {result.vibration_level}")
        
        result.summary = chr(10).join(lines)
        return result

