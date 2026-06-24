import sys
sys.path.insert(0, 'D:/Git/DroneLogAnalyzer')
try:
    from gui.main_window import MainWindow
    print('GUI import successful')
except Exception as e:
    print(f'GUI Error: {e}')
    import traceback
    traceback.print_exc()
