"""
可视化模块 - 使用 matplotlib/pyqtgraph 绘制各种图表
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class ChartGenerator:
    """图表生成器"""
    
    # 中文字体配置
    CHINESE_FONT = {'font.family': 'SimHei', 'axes.unicode_minus': False}
    
    # 颜色方案
    COLORS = {
        '横滚': '#FF6B6B',
        '俯仰': '#4ECDC4',
        '偏航': '#45B7D1',
        '电压': '#FFA500',
        '电流': '#2ECC71',
        '高度': '#9B59B6',
        '速度': '#E74C3C',
        'GPS': '#3498DB',
        '目标': '#F39C12',
        '输出': '#1ABC9C'
    }
    
    @staticmethod
    def get_color(channel: str) -> str:
        """获取通道颜色"""
        for key, color in ChartGenerator.COLORS.items():
            if key in channel:
                return color
        return ChartGenerator.COLORS['GPS']
    
    @staticmethod
    def generate_battery_chart(df: pd.DataFrame, analysis_result=None) -> dict:
        """
        生成电池电压/电流图表数据
        
        Returns:
            dict: 包含图表所需数据的字典
        """
        result = {
            'title': '电池电压/电流分析',
            'series': [],
            'annotations': [],
            'warnings': []
        }
        
        if df.empty:
            result['series'].append({'name': '无数据', 'x': [0], 'y': [0], 'color': '#999'})
            return result
        
        # 查找电压列
        volt_cols = [c for c in df.columns if 'volt' in c.lower() or 'voltage' in c.lower()]
        curr_cols = [c for c in df.columns if 'curr' in c.lower() or 'amp' in c.lower()]
        
        if not volt_cols:
            volt_cols = [c for c in df.columns if c.lower().startswith('v') and len(c) < 10]
        
        # 排序
        if 'timestamp' in df.columns:
            df_sorted = df.sort_values('timestamp').reset_index(drop=True)
            x_col = 'timestamp'
        else:
            df_sorted = df.copy()
            x_col = df_sorted.index
            
        # 电压曲线
        for vc in volt_cols:
            mask = df_sorted[vc].notna()
            if mask.any():
                result['series'].append({
                    'name': f"电压 - {vc}",
                    'x': df_sorted.loc[mask, x_col].tolist(),
                    'y': df_sorted.loc[mask, vc].tolist(),
                    'color': ChartGenerator.COLORS['电压']
                })
                result['annotations'].append({
                    'type': 'threshold',
                    'y': 3.3,
                    'label': '低电压阈值(3.3V)',
                    'color': '#FF0000',
                    'style': 'dashed'
                })
                result['annotations'].append({
                    'type': 'threshold',
                    'y': 4.2,
                    'label': '满电阈值(4.2V)',
                    'color': '#00FF00',
                    'style': 'dashed'
                })
        
        # 电流曲线
        for cc in curr_cols:
            mask = df_sorted[cc].notna()
            if mask.any():
                result['series'].append({
                    'name': f"电流 - {cc}",
                    'x': df_sorted.loc[mask, x_col].tolist(),
                    'y': df_sorted.loc[mask, cc].tolist(),
                    'color': ChartGenerator.COLORS['电流']
                })
        
        # 添加分析结果警告
        if analysis_result and hasattr(analysis_result, 'voltage_warnings'):
            for w in analysis_result.voltage_warnings:
                result['warnings'].append({
                    'timestamp': w.get('timestamp', 0),
                    'voltage': w.get('voltage', 0),
                    'level': w.get('level', '警告')
                })
        
        return result
    
    @staticmethod
    def generate_attitude_chart(df: pd.DataFrame) -> dict:
        """生成姿态角图表数据"""
        result = {
            'title': '姿态角(横滚/俯仰/偏航)分析',
            'series': [],
            'subplots': True
        }
        
        if df.empty:
            result['series'].append({'name': '无数据', 'x': [0], 'y': [0], 'color': '#999'})
            return result
        
        # 排序
        if 'timestamp' in df.columns:
            df_sorted = df.sort_values('timestamp').reset_index(drop=True)
            x_col = 'timestamp'
        else:
            df_sorted = df.copy()
            x_col = df_sorted.index
        
        # 横滚
        roll_cols = [c for c in df.columns if 'roll' in c.lower()]
        if not roll_cols:
            roll_cols = [c for c in df.columns if c.lower().startswith('att')]
        
        for rc in roll_cols:
            mask = df_sorted[rc].notna()
            if mask.any():
                result['series'].append({
                    'name': f"横滚 - {rc}",
                    'x': df_sorted.loc[mask, x_col].tolist(),
                    'y': df_sorted.loc[mask, rc].tolist(),
                    'color': ChartGenerator.COLORS['横滚'],
                    'subplot': 0
                })
        
        # 俯仰
        pitch_cols = [c for c in df.columns if 'pitch' in c.lower()]
        for pc in pitch_cols:
            mask = df_sorted[pc].notna()
            if mask.any():
                result['series'].append({
                    'name': f"俯仰 - {pc}",
                    'x': df_sorted.loc[mask, x_col].tolist(),
                    'y': df_sorted.loc[mask, pc].tolist(),
                    'color': ChartGenerator.COLORS['俯仰'],
                    'subplot': 1
                })
        
        # 偏航
        yaw_cols = [c for c in df.columns if 'yaw' in c.lower()]
        for yc in yaw_cols:
            mask = df_sorted[yc].notna()
            if mask.any():
                result['series'].append({
                    'name': f"偏航 - {yc}",
                    'x': df_sorted.loc[mask, x_col].tolist(),
                    'y': df_sorted.loc[mask, yc].tolist(),
                    'color': ChartGenerator.COLORS['偏航'],
                    'subplot': 2
                })
        
        return result
    
    @staticmethod
    def generate_pid_chart(df: pd.DataFrame) -> dict:
        """生成 PID 分析图表数据"""
        result = {
            'title': 'PID 参数分析',
            'series': [],
            'grouped': True,
            'groups': {}
        }
        
        if df.empty:
            return result
        
        # 按 PID 组分类
        pid_groups = {}
        
        for col in df.columns:
            if 'timestamp' in col.lower():
                continue
            parts = col.split('_')
            if len(parts) >= 2:
                group = '_'.join(parts[:-1]) if len(parts) > 2 else parts[0]
                param = parts[-1].upper()
                if group not in pid_groups:
                    pid_groups[group] = {}
                pid_groups[group][param] = col
        
        x_col = 'timestamp' if 'timestamp' in df.columns else df.index
        
        for group_name, params in pid_groups.items():
            group_series = []
            for param_name, col_name in params.items():
                mask = df[col_name].notna()
                if mask.any():
                    color = ChartGenerator.get_color(col_name)
                    group_series.append({
                        'name': f"{col_name}",
                        'x': df.loc[mask, x_col].tolist(),
                        'y': df.loc[mask, col_name].tolist(),
                        'color': color,
                        'param': param_name
                    })
            
            if group_series:
                result['groups'][group_name] = group_series
                result['series'].extend(group_series)
        
        return result
    
    @staticmethod
    def generate_position_chart(df: pd.DataFrame) -> dict:
        """生成位置/轨迹图表数据"""
        result = {
            'title': '飞行位置/轨迹',
            'series': [],
            'map_data': None
        }
        
        if df.empty:
            return result
        
        # 查找经纬度
        lat_cols = [c for c in df.columns if 'lat' in c.lower()]
        lon_cols = [c for c in df.columns if 'lon' in c.lower() or 'lng' in c.lower()]
        alt_cols = [c for c in df.columns if 'alt' in c.lower()]
        
        if lat_cols and lon_cols:
            lat_col = lat_cols[0]
            lon_col = lon_cols[0]
            
            mask_lat = df[lat_col].notna()
            mask_lon = df[lon_col].notna()
            mask = mask_lat & mask_lon
            
            if mask.any():
                lat_vals = df.loc[mask, lat_col].values
                lon_vals = df.loc[mask, lon_col].values
                
                # 如果是微度数(>1000)，转换为十进制度数
                if np.max(np.abs(lat_vals)) > 100:
                    lat_vals = lat_vals / 1e7
                    lon_vals = lon_vals / 1e7
                
                result['map_data'] = {
                    'latitude': lat_vals.tolist(),
                    'longitude': lon_vals.tolist(),
                    'altitude': []
                }
                
                if alt_cols:
                    alt_mask = df[alt_cols[0]].notna()
                    result['map_data']['altitude'] = df.loc[mask & alt_mask, alt_cols[0]].tolist()
                
                result['series'].append({
                    'name': '飞行轨迹',
                    'lat': result['map_data']['latitude'],
                    'lon': result['map_data']['longitude'],
                    'color': ChartGenerator.COLORS['GPS']
                })
        
        # 高度曲线
        if alt_cols:
            alt_col = alt_cols[0]
            mask = df[alt_col].notna()
            if mask.any():
                x_col = 'timestamp' if 'timestamp' in df.columns else df.index
                result['series'].append({
                    'name': f"高度 - {alt_col}",
                    'x': df.loc[mask, x_col].tolist(),
                    'y': df.loc[mask, alt_col].tolist(),
                    'color': ChartGenerator.COLORS['高度'],
                    'subplot': 'altitude'
                })
        
        return result