import sys
sys.path.insert(0, 'D:/Git/DroneLogAnalyzer')

# 测试导入
try:
    from analyzers.data_analyzer import DataAnalyzer, MotorPWMAnalysis, MotorFrequencyAnalysis
    print('✅ 所有类导入成功')
    
    # 测试实例化
    analyzer = DataAnalyzer()
    print('✅ DataAnalyzer 实例化成功')
    
    # 测试电机分析
    import pandas as pd
    import numpy as np
    
    motor_data = pd.DataFrame({
        'timestamp': np.arange(100) * 0.01,
        'MOT_1': np.random.normal(1500, 50, 100),
        'MOT_2': np.random.normal(1500, 30, 100),
        'MOT_3': np.random.normal(1500, 60, 100),
        'MOT_4': np.random.normal(1500, 40, 100)
    })
    
    result = analyzer.analyze_motor_speed(motor_data)
    print('✅ 电机分析成功')
    print(result.summary)
    
    freq_result = analyzer.analyze_motor_frequency(motor_data)
    print('✅ 频率分析成功')
    print(freq_result.summary)
    
except Exception as e:
    print(f'❌ 错误: {e}')
    import traceback
    traceback.print_exc()
