import sys
sys.path.insert(0, 'D:/Git/DroneLogAnalyzer')
try:
    from analyzers.data_analyzer import DataAnalyzer, MotorPWMAnalysis, MotorFrequencyAnalysis
    print('Motor/PWM imports successful')
    analyzer = DataAnalyzer()
    print('DataAnalyzer instantiated')
    
    # 测试电机分析
    import pandas as pd
    import numpy as np
    
    # 创建模拟数据
    motor_data = pd.DataFrame({
        'timestamp': np.arange(100) * 0.01,
        'MOT_1': np.random.normal(1500, 50, 100),
        'MOT_2': np.random.normal(1500, 30, 100),
        'MOT_3': np.random.normal(1500, 60, 100),
        'MOT_4': np.random.normal(1500, 40, 100)
    })
    
    result = analyzer.analyze_motor_speed(motor_data)
    print('Motor analysis result:')
    print(result.summary)
    
    freq_result = analyzer.analyze_motor_frequency(motor_data)
    print('\nFrequency analysis result:')
    print(freq_result.summary)
    
except Exception as e:
    print(f'Error: {e}')
    import traceback
    traceback.print_exc()
