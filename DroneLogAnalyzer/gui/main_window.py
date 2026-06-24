import sys
import os
import logging
from datetime import datetime

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QPushButton, QLabel, QFileDialog, QMessageBox,
    QSplitter, QGroupBox, QTableWidget, QTableWidgetItem,
    QTextEdit, QProgressBar, QStatusBar, QHeaderView,
    QComboBox, QFrame
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont

import pandas as pd
import numpy as np

from parsers.log_parser import UnifiedLogParser, FirmwareType

from analyzers.data_analyzer import DataAnalyzer, BatteryAnalysis, AttitudeAnalysis, PIDAnalysis, GPSAnalysis, NoiseAnalysis, FilterAnalysis, MotorPWMAnalysis, MotorFrequencyAnalysis

from visualizers.chart_generator import ChartGenerator
from visualizers.map_visualizer import MapVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AnalysisWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(object)
    
    def __init__(self, filepath):
        super().__init__()
        self.filepath = filepath
        
    def run(self):
        try:
            self.progress.emit("正在解析日志文件...")
            parser = UnifiedLogParser()
            parsed_data = parser.parse_file(self.filepath)
            
            self.progress.emit("正在提取飞行数据...")
            flight_data = self._extract_flight_data(parsed_data)
            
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
            
            # MAVLink遥测分析
            from analyzers.mavlink_analyzer import MAVLinkAnalyzer
            mavlink_analyzer = MAVLinkAnalyzer()
            analysis_results['遥测统计'] = mavlink_analyzer.analyze_telemetry(parsed_data)
            analysis_results['飞行摘要'] = mavlink_analyzer.analyze_flight_summary(parsed_data, flight_data)
            analysis_results['飞控健康'] = mavlink_analyzer.analyze_health_status(parsed_data, flight_data)
            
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

    def _extract_flight_data(self, parsed_data):
        """从解析的数据中提取飞行关键数据"""
        flight_data = {}
        
        # 电池数据
        bat_frames = []
        for name, df in parsed_data.messages.items():
            if any(kw in name.upper() for kw in ['BAT', 'BATT', 'VOLT', 'CURRENT']):
                bat_frames.append(df)
        flight_data['电池数据'] = pd.concat(bat_frames, ignore_index=True) if bat_frames else pd.DataFrame()
        
        # GPS数据
        gps_frames = []
        for name, df in parsed_data.messages.items():
            if any(kw in name.upper() for kw in ['GPS', 'POS', 'LAT', 'LON']):
                gps_frames.append(df)
        flight_data['GPS数据'] = pd.concat(gps_frames, ignore_index=True) if gps_frames else pd.DataFrame()
        
        # 姿态数据
        att_frames = []
        for name, df in parsed_data.messages.items():
            if any(kw in name.upper() for kw in ['ATT', 'ROLL', 'PITCH', 'YAW']):
                att_frames.append(df)
        flight_data['姿态数据'] = pd.concat(att_frames, ignore_index=True) if att_frames else pd.DataFrame()
        
        # PID数据
        pid_frames = []
        for name, df in parsed_data.messages.items():
            if any(kw in name.upper() for kw in ['PID', 'ATC_', 'RATE_']):
                pid_frames.append(df)
        flight_data['PID数据'] = pd.concat(pid_frames, ignore_index=True) if pid_frames else pd.DataFrame()
        
        # IMU数据
        imu_frames = []
        for name, df in parsed_data.messages.items():
            if any(kw in name.upper() for kw in ['IMU', 'GYRO', 'ACC']):
                imu_frames.append(df)
        flight_data['IMU数据'] = pd.concat(imu_frames, ignore_index=True) if imu_frames else pd.DataFrame()
        
        # 电机数据
        motor_frames = []
        for name, df in parsed_data.messages.items():
            if any(kw in name.upper() for kw in ['MOT', 'MIXED', 'SERVO']):
                motor_frames.append(df)
        flight_data['电机数据'] = pd.concat(motor_frames, ignore_index=True) if motor_frames else pd.DataFrame()
        
        # RC数据
        rc_frames = []
        for name, df in parsed_data.messages.items():
            if any(kw in name.upper() for kw in ['RC', 'RCH', 'INPUT']):
                rc_frames.append(df)
        flight_data['RC数据'] = pd.concat(rc_frames, ignore_index=True) if rc_frames else pd.DataFrame()
        
        return flight_data

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_file = None
        self.analysis_result = None
        self.setWindowTitle("无人机日志分析工具 v1.0 - 支持 ArduPilot/PX4/BetaFlight")
        self.setMinimumSize(1200, 800)
        self._init_ui()
        
    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # 工具栏
        toolbar = QWidget()
        layout = QHBoxLayout(toolbar)
        title_label = QLabel("无人机日志分析工具")
        title_font = QFont("Microsoft YaHei", 14, QFont.Weight.Bold)
        title_label.setFont(title_font)
        layout.addWidget(title_label)
        layout.addStretch()
        
        open_btn = QPushButton("打开日志文件")
        open_btn.clicked.connect(self._open_file)
        open_btn.setStyleSheet("background-color: #3498DB; color: white; padding: 8px 20px; border-radius: 5px;")
        layout.addWidget(open_btn)
        
        export_btn = QPushButton("导出分析报告")
        export_btn.clicked.connect(self._export_report)
        export_btn.setEnabled(False)
        export_btn.setObjectName("exportBtn")
        layout.addWidget(export_btn)
        
        main_layout.addWidget(toolbar)
        
        # 标签页
        self.tab_widget = QTabWidget()
        
        # 概览页
        overview_tab = QWidget()
        overview_layout = QVBoxLayout(overview_tab)
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        overview_layout.addWidget(self.info_text)
        self.tab_widget.addTab(overview_tab, "概览")
        
        # 电池分析页
        battery_tab = QWidget()
        battery_layout = QVBoxLayout(battery_tab)
        self.battery_result_text = QTextEdit()
        self.battery_result_text.setReadOnly(True)
        battery_layout.addWidget(self.battery_result_text)
        self.tab_widget.addTab(battery_tab, "电池分析")
        
        # GPS页
        gps_tab = QWidget()
        gps_layout = QVBoxLayout(gps_tab)
        
        # GPS????
        self.gps_result_text = QTextEdit()
        self.gps_result_text.setReadOnly(True)
        gps_layout.addWidget(self.gps_result_text)
        
        # ????
        self.map_label = QLabel("?????????????????...")
        self.map_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.map_label.setMinimumHeight(400)
        self.map_label.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ccc; border-radius: 5px;")
        gps_layout.addWidget(self.map_label)
        
        # ????
        self.show_map_btn = QPushButton("???????????")
        self.show_map_btn.setEnabled(False)
        self.show_map_btn.setObjectName("showMapBtn")
        self.show_map_btn.clicked.connect(self._display_full_map)
        self.show_map_btn.setStyleSheet("background-color: #2ECC71; color: white; padding: 8px; border-radius: 5px;")
        gps_layout.addWidget(self.show_map_btn)
        
        self.tab_widget.addTab(gps_tab, "GPS???")
        
        attitude_tab = QWidget()
        attitude_layout = QVBoxLayout(attitude_tab)
        self.attitude_result_text = QTextEdit()
        self.attitude_result_text.setReadOnly(True)
        attitude_layout.addWidget(self.attitude_result_text)
        self.tab_widget.addTab(attitude_tab, "姿态分析")
        
        # PID页
        pid_tab = QWidget()
        pid_layout = QVBoxLayout(pid_tab)
        self.pid_result_text = QTextEdit()
        self.pid_result_text.setReadOnly(True)
        pid_layout.addWidget(self.pid_result_text)
        self.tab_widget.addTab(pid_tab, "PID分析")
        
        # 噪声页
        noise_tab = QWidget()
        noise_layout = QVBoxLayout(noise_tab)
        self.noise_result_text = QTextEdit()
        self.noise_result_text.setReadOnly(True)
        noise_layout.addWidget(self.noise_result_text)
        self.tab_widget.addTab(noise_tab, "噪声分析")
        
        # 滤波器页
        filter_tab = QWidget()
        filter_layout = QVBoxLayout(filter_tab)
        self.filter_result_text = QTextEdit()
        self.filter_result_text.setReadOnly(True)
        filter_layout.addWidget(self.filter_result_text)
        self.tab_widget.addTab(filter_tab, "滤波器调试")
        
        # 电机页
        motor_tab = QWidget()
        motor_layout = QVBoxLayout(motor_tab)
        self.motor_pwm_result_text = QTextEdit()
        self.motor_pwm_result_text.setReadOnly(True)
        motor_layout.addWidget(self.motor_pwm_result_text)
        self.tab_widget.addTab(motor_tab, "电机与PWM")
        
        # 频率页
        freq_tab = QWidget()
        freq_layout = QVBoxLayout(freq_tab)
        self.motor_freq_result_text = QTextEdit()
        self.motor_freq_result_text.setReadOnly(True)
        freq_layout.addWidget(self.motor_freq_result_text)
        self.tab_widget.addTab(freq_tab, "电机频率")
        
        main_layout.addWidget(self.tab_widget)
        
        # 状态栏
        self.status_bar = QStatusBar()
        self.status_label = QLabel("就绪 - 请打开日志文件")
        self.status_bar.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)
        main_layout.addWidget(self.status_bar)
        
    def _open_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "选择日志文件", "", "ULog 文件 (*.ulg);;所有文件 (*)"
        )
        
        if not filepath:
            return
            
        self.current_file = filepath
        self.progress_bar.setVisible(True)
        
        self.worker = AnalysisWorker(filepath)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_analysis_finished)
        self.worker.start()
        
    def _on_progress(self, message):
        self.status_label.setText(message)
        
    def _on_analysis_finished(self, result):
        self.progress_bar.setVisible(False)
        
        if "error" in result:
            QMessageBox.critical(self, "错误", f"分析失败:\n{result['error']}")
            self.status_label.setText("分析失败")
            return
            
        self.analysis_result = result
        self._update_ui(result)
        
        # ??????
        self._show_flight_map()
        
        parsed_data = result["parsed_data"]
        firmware_icon = "🚁"
        if parsed_data.firmware_type == FirmwareType.ARDUPILOT:
            firmware_name = "ArduPilot (APM)"
        elif parsed_data.firmware_type == FirmwareType.PX4:
            firmware_name = "PX4"
        elif parsed_data.firmware_type == FirmwareType.BETAFLIGHT:
            firmware_name = "BetaFlight"
        else:
            firmware_name = "未知固件"
            
        self.status_label.setText(f"分析完成: {os.path.basename(self.current_file)} - {firmware_name}")
        
        export_btn = self.findChild(QWidget, "exportBtn")
        if export_btn:
            export_btn.setEnabled(True)
            
    def _update_ui(self, result):
        parsed_data = result["parsed_data"]
        analysis = result["analysis"]
        
        # ???????????????
        if parsed_data.firmware_type == FirmwareType.ARDUPILOT:
            firmware_name_ov = "ArduPilot (APM)"
        elif parsed_data.firmware_type == FirmwareType.PX4:
            firmware_name_ov = "PX4"
        elif parsed_data.firmware_type == FirmwareType.BETAFLIGHT:
            firmware_name_ov = "BetaFlight"
        else:
            firmware_name_ov = "????"
        
        info_lines = []
        info_lines.append("=" * 50)
        info_lines.append("           ???????????")
        info_lines.append("=" * 50)
        info_lines.append("")
        info_lines.append("--- ???? ---")
        info_lines.append(f"??: {os.path.basename(self.current_file)}")
        info_lines.append(f"????: {firmware_name_ov}")
        info_lines.append(f"????: {parsed_data.duration:.2f} ?")
        info_lines.append(f"????: {len(parsed_data.messages)} ?")
        
        # ????
        flight_summary = analysis.get("????")
        if flight_summary and hasattr(flight_summary, "summary") and flight_summary.summary:
            info_lines.append("")
            info_lines.append("--- ???? ---")
            info_lines.append(flight_summary.summary)
        
        # ????
        telemetry = analysis.get("????")
        if telemetry and hasattr(telemetry, "summary") and telemetry.summary:
            info_lines.append("")
            info_lines.append("--- ???? ---")
            info_lines.append(telemetry.summary)
        
        # ????
        health = analysis.get("????")
        if health and hasattr(health, "summary") and health.summary:
            info_lines.append("")
            info_lines.append("--- ?????? ---")
            info_lines.append(health.summary)
        
        self.info_text.setText("\n".join(info_lines))
        
        # ??????
        self.battery_result_text.setText(analysis["??"].summary if analysis["??"] else "???")
        self.gps_result_text.setText(analysis["GPS"].summary if analysis["GPS"] else "???")
        self.attitude_result_text.setText(analysis["??"].summary if analysis["??"] else "???")
        self.pid_result_text.setText(analysis["PID"].summary if analysis["PID"] else "???")
        
        # ????
        noise_analysis = analysis.get("??")
        if noise_analysis:
            summary_text = noise_analysis.summary
            if hasattr(noise_analysis, "filter_recommendations") and noise_analysis.filter_recommendations:
                summary_text += chr(10) + chr(10).join(noise_analysis.filter_recommendations)
            self.noise_result_text.setText(summary_text)
        else:
            self.noise_result_text.setText("???")
        
        # ?????
        filter_result = analysis.get("???")
        if filter_result and hasattr(filter_result, "summary"):
            self.filter_result_text.setText(filter_result.summary)
        else:
            self.filter_result_text.setText("???")
        
        # ??PWM??
        motor_pwm = analysis.get("??PWM")
        if motor_pwm and hasattr(motor_pwm, "summary"):
            self.motor_pwm_result_text.setText(motor_pwm.summary)
        else:
            self.motor_pwm_result_text.setText("???")
        
        # ??????
        freq_result = analysis.get("????")
        if freq_result and hasattr(freq_result, "summary"):
            self.motor_freq_result_text.setText(freq_result.summary)
        else:
            self.motor_freq_result_text.setText("?????????")

    def _show_flight_map(self):
        """????????"""
        if not self.analysis_result:
            return
        
        try:
            flight_data = self.analysis_result.get("flight_data", {})
            gps_df = flight_data.get("GPS??")
            
            if gps_df is None or gps_df.empty:
                self.map_label.setText("???GPS?????????")
                return
            
            lat_cols = [c for c in gps_df.columns if "lat" in c.lower()]
            lon_cols = [c for c in gps_df.columns if "lon" in c.lower() or "lng" in c.lower()]
            alt_cols = [c for c in gps_df.columns if "alt" in c.lower()]
            
            if not lat_cols or not lon_cols:
                self.map_label.setText("???GPS?????")
                return
            
            lat_col = lat_cols[0]
            lon_col = lon_cols[0]
            
            mask = gps_df[lat_col].notna() & gps_df[lon_col].notna()
            latitudes = gps_df.loc[mask, lat_col].values
            longitudes = gps_df.loc[mask, lon_col].values
            
            if len(latitudes) < 2:
                self.map_label.setText("GPS????????????")
                return
            
            if max(abs(float(lt)) for lt in latitudes) > 100:
                latitudes = latitudes / 1e7
            if max(abs(float(ln)) for ln in longitudes) > 100:
                longitudes = longitudes / 1e7
            
            import folium
            from folium import plugins
            
            center_lat = float(np.mean(latitudes))
            center_lon = float(np.mean(longitudes))
            
            flight_map = folium.Map(location=[center_lat, center_lon], zoom_start=16, tiles="OpenStreetMap")
            
            if len(latitudes) > 1:
                folium.Marker(
                    location=[float(latitudes[0]), float(longitudes[0])],
                    popup="???",
                    icon=folium.Icon(color="green", icon="play", prefix="fa")
                ).add_to(flight_map)
                
                folium.Marker(
                    location=[float(latitudes[-1]), float(longitudes[-1])],
                    popup="???",
                    icon=folium.Icon(color="red", icon="stop", prefix="fa")
                ).add_to(flight_map)
                
                coords = list(zip(latitudes, longitudes))
                folium.PolyLine(
                    locations=coords,
                    color="blue",
                    weight=4,
                    opacity=0.8,
                    tooltip="????"
                ).add_to(flight_map)
                
                heat_data = [[float(la), float(lo)] for la, lo in zip(latitudes, longitudes)]
                plugins.HeatMap(heat_data, radius=10).add_to(flight_map)
            
            import tempfile
            html_path = tempfile.mktemp(suffix=".html")
            flight_map.save(html_path)
            
            self.map_label.setText(f"????????? ({len(latitudes)} ????)<br>??????????")
            self._map_html_path = html_path
            
        except Exception as e:
            self.map_label.setText(f"??????: {str(e)}")

    def _display_full_map(self):
        """???????????"""
        if hasattr(self, "_map_html_path"):
            import webbrowser
            webbrowser.open(self._map_html_path)

    def _export_report(self):
        if not self.analysis_result:
            return
            
        filepath, _ = QFileDialog.getSaveFileName(
            self, "保存报告", "", "文本文件 (*.txt)"
        )
        
        if not filepath:
            return
            
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write("=" * 60 + "\n")
                f.write("       无人机飞行日志分析报告\n")
                f.write("=" * 60 + "\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"日志文件: {self.current_file}\n")
                
                parsed_data = self.analysis_result["parsed_data"]
                f.write(f"固件类型: {parsed_data.firmware_type.value}\n")
                f.write(f"日志时长: {parsed_data.duration:.2f} 秒\n")
                f.write("\n")
                
                # 添加各章节
                sections = [
                    ("一、电池分析", "电池"),
                    ("二、GPS分析", "GPS"),
                    ("三、姿态分析", "姿态"),
                    ("四、PID分析", "PID"),
                    ("五、噪声分析", "噪声"),
                    ("六、滤波器调试建议", "滤波器"),
                    ("七、电机与PWM信号分析", "电机PWM"),
                    ("八、电机频率与转速分析", "电机频率")
                ]
                
                for title, key in sections:
                    f.write("-" * 60 + "\n")
                    f.write(title + "\n")
                    f.write("-" * 60 + "\n")
                    result = self.analysis_result["analysis"].get(key)
                    if result:
                        f.write(result.summary if hasattr(result, "summary") else str(result))
                    else:
                        # 添加滤波器建议
                        if hasattr(result, "filter_recommendations") and result.filter_recommendations:
                            f.write("\\n  === 滤波器调整建议 ===\\n")
                            for rec in result.filter_recommendations:
                                f.write(rec + "\\n")

                        f.write("未找到数据\n")
                    f.write("\n")
                    
                f.write("=" * 60 + "\n")
                f.write("报告生成完毕\n")
                
            QMessageBox.information(self, "成功", f"报告已保存到:\n{filepath}")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出失败:\n{str(e)}")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()        # ???????????????


if __name__ == "__main__":
    main()
