"""
地图可视化模块 - 使用 folium 生成飞行轨迹地图
"""

import folium
import numpy as np
from typing import List, Optional, Dict
from folium import plugins


class MapVisualizer:
    """飞行轨迹地图可视化器"""
    
    @staticmethod
    def generate_flight_map(
        latitudes: List[float],
        longitudes: List[float],
        altitudes: Optional[List[float]] = None,
        title: str = "无人机飞行轨迹地图"
    ) -> folium.Map:
        """
        生成飞行轨迹地图
        
        Args:
            latitudes: 纬度列表
            longitudes: 经度列表
            altitudes: 高度列表(可选)
            title: 地图标题
            
        Returns:
            folium.Map: 交互式地图对象
        """
        if not latitudes or not longitudes:
            return None
            
        if len(latitudes) != len(longitudes):
            min_len = min(len(latitudes), len(longitudes))
            latitudes = latitudes[:min_len]
            longitudes = longitudes[:min_len]
            if altitudes:
                altitudes = altitudes[:min_len]
        
        # 转换微度为十进制度
        if np.max(np.abs(latitudes)) > 100:
            latitudes = [lat / 1e7 for lat in latitudes]
            longitudes = [lon / 1e7 for lon in longitudes]
            if altitudes:
                altitudes = [alt / 100.0 for alt in altitudes]
        
        # 计算中心点
        center_lat = float(np.mean(latitudes))
        center_lon = float(np.mean(longitudes))
        
        # 创建地图
        flight_map = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=16,
            tiles='OpenStreetMap'
        )
        
        # 添加轨迹热力图
        if len(latitudes) > 1:
            heat_data = [[lat, lon] for lat, lon in zip(latitudes, longitudes)]
            plugins.HeatMap(heat_data, radius=10).add_to(flight_map)
        
        # 绘制轨迹线
        if len(latitudes) > 1:
            # 用高度着色轨迹
            if altitudes and len(altitudes) > 0:
                traj_data = []
                for i, (lat, lon) in enumerate(zip(latitudes, longitudes)):
                    alt = altitudes[i] if i < len(altitudes) else 0
                    traj_data.append([lat, lon, alt])
                
                # 分段绘制不同颜色的轨迹
                alt_min = min(a for a in altitudes if a is not None) if any(a is not None for a in altitudes) else 0
                alt_max = max(a for a in altitudes if a is not None) if any(a is not None for a in altitudes) else 1
                
                for i in range(len(traj_data) - 1):
                    point = traj_data[i]
                    next_point = traj_data[i + 1]
                    alt_curr = point[2] if point[2] is not None else 0
                    norm_alt = (alt_curr - alt_min) / (alt_max - alt_min) if alt_max > alt_min else 0.5
                    
                    # 颜色从绿(低)到红(高)
                    color = MapVisualizer._alt_to_color(norm_alt)
                    
                    folium.PolyLine(
                        locations=[[point[0], point[1]], [next_point[0], next_point[1]]],
                        color=color,
                        weight=3,
                        opacity=0.8,
                        tooltip=f"高度: {alt_curr:.1f}m"
                    ).add_to(flight_map)
            else:
                folium.PolyLine(
                    locations=list(zip(latitudes, longitudes)),
                    color='blue',
                    weight=3,
                    opacity=0.7,
                    tooltip='飞行轨迹'
                ).add_to(flight_map)
        
        # 添加起点标记
        if latitudes and longitudes:
            folium.Marker(
                location=[latitudes[0], longitudes[0]],
                popup='起飛點',
                icon=folium.Icon(color='green', icon='play', prefix='fa'),
            ).add_to(flight_map)
        
        # 添加终点标记
        if len(latitudes) > 1:
            folium.Marker(
                location=[latitudes[-1], longitudes[-1]],
                popup='降落點',
                icon=folium.Icon(color='red', icon='stop', prefix='fa'),
            ).add_to(flight_map)
        
        # 添加高度图例
        if altitudes:
            legend_html = '''
            <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
                        background: white; padding: 10px; border-radius: 5px;
                        border: 2px solid #ccc; font-size: 12px;">
                <b>高度圖例</b><br>
                <span style="color: green;">■</span> 低高度<br>
                <span style="color: orange;">■</span> 中高度<br>
                <span style="color: red;">■</span> 高高度<br>
                <hr>
                最低: {min_alt:.1f}m<br>
                最高: {max_alt:.1f}m
            </div>
            '''.format(min_alt=min(altitudes), max_alt=max(altitudes))
            flight_map.get_root().html.add_child(folium.Element(legend_html))
        
        return flight_map
    
    @staticmethod
    def _alt_to_color(normalized_alt: float) -> str:
        """将归一化高度转换为颜色"""
        if normalized_alt < 0.33:
            return '#2ecc71'  # 绿色 - 低
        elif normalized_alt < 0.66:
            return '#f39c12'  # 橙色 - 中
        else:
            return '#e74c3c'  # 红色 - 高
    
    @staticmethod
    def generate_altitude_profile(
        times: List[float],
        altitudes: List[float],
        title: str = "高度剖面图"
    ) -> dict:
        """生成高度剖面数据供图表渲染"""
        return {
            'title': title,
            'times': times,
            'altitudes': altitudes,
            'min_alt': min(altitudes) if altitudes else 0,
            'max_alt': max(altitudes) if altitudes else 0,
            'avg_alt': float(np.mean(altitudes)) if altitudes else 0
        }