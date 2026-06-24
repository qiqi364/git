import sys
sys.path.insert(0, 'D:/Git/DroneLogAnalyzer')
try:
    from analyzers.data_analyzer import DataAnalyzer
    print('Import successful')
    analyzer = DataAnalyzer()
    print('DataAnalyzer instantiated')
except Exception as e:
    print(f'Error: {e}')
