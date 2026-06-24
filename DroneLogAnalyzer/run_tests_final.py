# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, "D:/Git/DroneLogAnalyzer")

import pandas as pd
import numpy as np

passed = 0
failed = 0

def run_test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  PASS: {name}")
        passed += 1
    except Exception as e:
        print(f"  FAIL: {name} - {e}")
        failed += 1

def t1():
    from parsers.log_parser import UnifiedLogParser, FirmwareType
    from analyzers.data_analyzer import DataAnalyzer, BatteryAnalysis, AttitudeAnalysis, PIDAnalysis, GPSAnalysis, NoiseAnalysis, FilterAnalysis, MotorPWMAnalysis, MotorFrequencyAnalysis
    from analyzers.mavlink_analyzer import MAVLinkAnalyzer
    from visualizers.chart_generator import ChartGenerator
    from visualizers.map_visualizer import MapVisualizer

def t2():
    from analyzers.data_analyzer import DataAnalyzer
    DataAnalyzer()

def t3():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    df = pd.DataFrame({"timestamp": np.arange(100)*0.01, "Volt": np.random.uniform(3.5, 4.2, 100), "Curr": np.random.uniform(0, 20, 100)})
    r = a.analyze_battery(df)
    assert r.initial_voltage > 0

def t4():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    df = pd.DataFrame({"timestamp": np.arange(100)*0.01, "roll": np.random.normal(0, 5, 100), "pitch": np.random.normal(0, 3, 100), "yaw": np.random.normal(0, 1, 100)})
    r = a.analyze_attitude(df)
    assert r.max_roll >= r.min_roll

def t5():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    df = pd.DataFrame({"timestamp": np.arange(100)*0.01, "ATT_roll_P": np.random.normal(3.5, 0.3, 100), "ATT_roll_I": np.random.normal(0.05, 0.01, 100), "ATT_roll_D": np.random.normal(0.02, 0.005, 100)})
    r = a.analyze_pid(df)
    assert len(r.pid_names) > 0

def t6():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    pid_df = pd.DataFrame({"timestamp": np.arange(100)*0.01, "ATT_roll_P": np.random.normal(3.5, 0.3, 100), "ATT_roll_I": np.random.normal(0.05, 0.01, 100), "ATT_roll_D": np.random.normal(0.02, 0.005, 100)})
    att_df = pd.DataFrame({"timestamp": np.arange(100)*0.01, "roll": np.random.normal(0, 5, 100), "pitch": np.random.normal(0, 3, 100), "yaw": np.random.normal(0, 1, 100)})
    r = a.analyze_pid_tuning(pid_df, att_df)
    assert r.summary
    assert hasattr(r, "recommendations")
    assert hasattr(r, "issues")

def t7():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    df = pd.DataFrame({"timestamp": np.arange(100)*0.1, "Lat": np.random.normal(39.9, 0.01, 100), "Lon": np.random.normal(116.4, 0.01, 100), "Alt": np.random.uniform(50, 100, 100), "Spd": np.random.uniform(0, 15, 100)})
    r = a.analyze_gps(df)
    assert r.total_points == 100

def t8():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    imu = pd.DataFrame({"timestamp": np.arange(1000)*0.002, "gyro_x": np.random.normal(0, 0.1, 1000), "gyro_y": np.random.normal(0, 0.1, 1000), "gyro_z": np.random.normal(0, 0.1, 1000), "acc_x": np.random.normal(0, 0.05, 1000), "acc_y": np.random.normal(0, 0.05, 1000), "acc_z": np.random.normal(9.8, 0.05, 1000)})
    r = a.analyze_noise(imu, imu)
    assert r.gyro_noise_x >= 0
    assert hasattr(r, "filter_recommendations")

def t9():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    imu = pd.DataFrame({"timestamp": np.arange(1000)*0.002, "gyro_x": np.random.normal(0, 0.1, 1000)})
    r = a.analyze_filters(imu, pd.DataFrame(), None)

def t10():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    mot = pd.DataFrame({"timestamp": np.arange(100)*0.01, "MOT_1": np.random.normal(1500, 50, 100), "MOT_2": np.random.normal(1500, 30, 100), "MOT_3": np.random.normal(1500, 60, 100), "MOT_4": np.random.normal(1500, 40, 100)})
    rc = pd.DataFrame({"timestamp": np.arange(100)*0.01, "RCH_1": np.random.normal(1500, 100, 100)})
    r = a.analyze_motor_speed(mot, rc)
    assert r.num_motors == 4

def t11():
    from analyzers.data_analyzer import DataAnalyzer
    a = DataAnalyzer()
    mot = pd.DataFrame({"timestamp": np.arange(100)*0.01, "MOT_1": np.random.normal(1500, 50, 100)})
    r = a.analyze_motor_frequency(mot)

def t12():
    from analyzers.mavlink_analyzer import MAVLinkAnalyzer
    from parsers.log_parser import ParsedLogData, FirmwareType
    m = MAVLinkAnalyzer()
    p = ParsedLogData()
    p.messages = {}
    p.firmware_type = FirmwareType.ARDUPILOT
    r = m.analyze_telemetry(p)
    assert r.summary

def t13():
    from visualizers.chart_generator import ChartGenerator
    df = pd.DataFrame({"timestamp": np.arange(100)*0.01, "Volt": np.random.uniform(3.5, 4.2, 100)})
    c = ChartGenerator.generate_battery_chart(df, None)
    assert "series" in c

def t14():
    from visualizers.map_visualizer import MapVisualizer
    m = MapVisualizer()
    assert m is not None

def t15():
    from gui.main_window import MainWindow


tests = [
    ("??????", t1),
    ("DataAnalyzer???", t2),
    ("????", t3),
    ("????", t4),
    ("PID??", t5),
    ("PID??????", t6),
    ("GPS??", t7),
    ("????", t8),
    ("?????", t9),
    ("??/PWM??", t10),
    ("??????", t11),
    ("MAVLink????", t12),
    ("????", t13),
    ("?????", t14),
    ("GUI??", t15),
]

print("=" * 50)
print("????????? - ????")
print("=" * 50)
for name, fn in tests:
    run_test(name, fn)

print()
print(f"??: {passed} ??, {failed} ??, ? {passed+failed} ?")
