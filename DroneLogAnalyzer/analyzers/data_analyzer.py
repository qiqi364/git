import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
@dataclass
class BatteryAnalysis:
    initial_voltage: float = 0.0
    final_voltage: float = 0.0
    max_voltage: float = 0.0
    min_voltage: float = 0.0
    avg_voltage: float = 0.0
    voltage_drop: float = 0.0
    max_current: float = 0.0
    avg_current: float = 0.0
    total_capacity_draw: float = 0.0
    voltage_warnings: List[dict] = field(default_factory=list)
    current_warnings: List[dict] = field(default_factory=list)
    summary: str = ""
@dataclass
class AttitudeAnalysis:
    max_roll: float = 0.0
    min_roll: float = 0.0
    avg_roll: float = 0.0
    max_pitch: float = 0.0
    min_pitch: float = 0.0
    avg_pitch: float = 0.0
    max_yaw: float = 0.0
    min_yaw: float = 0.0
    avg_yaw: float = 0.0
    roll_variance: float = 0.0
    pitch_variance: float = 0.0
    yaw_variance: float = 0.0
    attitude_warnings: List[dict] = field(default_factory=list)
    summary: str = ""
@dataclass
class PIDAnalysis:
    pid_names: List[str] = field(default_factory=list)
    pid_stats: Dict[str, dict] = field(default_factory=dict)
    oscillation_detected: bool = False
    oscillation_channels: List[str] = field(default_factory=list)
    response_quality: str = "Unknown"
    recommendations: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)
    summary: str = ""
@dataclass
class GPSAnalysis:
    total_points: int = 0
    max_speed: float = 0.0
    avg_speed: float = 0.0
    max_altitude: float = 0.0
    min_altitude: float = 0.0
    altitude_range: float = 0.0
    max_horizontal_accuracy: float = 0.0
    gps_lock_duration: float = 0.0
    signal_quality: str = "Unknown"
    warnings: List[dict] = field(default_factory=list)
    summary: str = ""
@dataclass
class NoiseAnalysis:
    gyro_noise_x: float = 0.0
    gyro_noise_y: float = 0.0
    gyro_noise_z: float = 0.0
    acc_noise_x: float = 0.0
    acc_noise_y: float = 0.0
    acc_noise_z: float = 0.0
    total_gyro_noise: float = 0.0
    total_acc_noise: float = 0.0
    gyro_noise_level: str = "Unknown"
    acc_noise_level: str = "Unknown"
    gyro_frequency_peaks: List[dict] = field(default_factory=list)
    acc_frequency_peaks: List[dict] = field(default_factory=list)
    motor_rpm_estimates: List[float] = field(default_factory=list)
    vibration_warning: bool = False
    recommendations: List[str] = field(default_factory=list)
    summary: str = ""
@dataclass
class FilterAnalysis:
    current_sample_rate: float = 0.0
    nyquist_freq: float = 0.0
    dominant_freq: float = 0.0
    recommended_gyro_lowpass: float = 0.0
    recommended_accel_lowpass: float = 0.0
    recommended_dterm_lowpass: float = 0.0
    recommended_dterm_hz: int = 0
    recommended_loop_rate: int = 0
    filter_quality: str = "Unknown"
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    summary: str = ""
@dataclass
class MotorPWMAnalysis:
    motor_channels: List[str] = field(default_factory=list)
    rc_channels: List[str] = field(default_factory=list)
    num_motors: int = 0
    motor_stats: Dict[str, dict] = field(default_factory=dict)
    rc_stats: Dict[str, dict] = field(default_factory=dict)
    motor_imbalance: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    summary: str = ""
@dataclass
class MotorFrequencyAnalysis:
    sample_rate: float = 0.0
    frequency_peaks: List[dict] = field(default_factory=list)
    estimated_rpm: List[float] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    summary: str = ""
class DataAnalyzer:
    BAT_LOW_VOLTAGE = 3.3
    BAT_CRITICAL_VOLTAGE = 3.0
    BAT_FULL_VOLTAGE = 4.2
    ATTITUDE_MAX_ROLL = 45.0
    ATTITUDE_MAX_PITCH = 45.0
    def analyze_battery(self, df):
        result = BatteryAnalysis()
        if df.empty:
            result.summary = "未找到电池数据"
            return result
        volt_cols = [c for c in df.columns if "volt" in c.lower() or "voltage" in c.lower()]
        curr_cols = [c for c in df.columns if "curr" in c.lower() or "amp" in c.lower()]
        if not volt_cols:
            volt_cols = [c for c in df.columns if c.startswith("v") and len(c) < 10]
        if not volt_cols:
            result.summary = "未找到电压数据列"
            return result
        volt_col = volt_cols[0]
        df_s = df.sort_values("timestamp").reset_index(drop=True) if "timestamp" in df.columns else df.copy()
        voltages = df_s[volt_col].dropna().values
        if len(voltages) == 0:
            result.summary = "电压数据为空"
            return result
        result.initial_voltage = float(voltages[0])
        result.final_voltage = float(voltages[-1])
        result.max_voltage = float(np.max(voltages))
        result.min_voltage = float(np.min(voltages))
        result.avg_voltage = float(np.mean(voltages))
        result.voltage_drop = result.initial_voltage - result.final_voltage
        if curr_cols:
            currents = df_s[curr_cols[0]].dropna().values
            if len(currents) > 0:
                result.max_current = float(np.max(np.abs(currents)))
                result.avg_current = float(np.mean(np.abs(currents)))
                if "timestamp" in df_s.columns:
                    dt = np.diff(df_s["timestamp"].values)
                    result.total_capacity_draw = float(np.sum(np.abs(currents[:-1]) * dt) / 3600.0)
        for i, v in enumerate(voltages):
            if v < self.BAT_CRITICAL_VOLTAGE:
                ts = float(df_s.iloc[i]["timestamp"]) if "timestamp" in df_s.columns else float(i)
                result.voltage_warnings.append(dict(index=int(i), voltage=float(v), timestamp=ts, level="严重"))
            elif v < self.BAT_LOW_VOLTAGE:
                ts = float(df_s.iloc[i]["timestamp"]) if "timestamp" in df_s.columns else float(i)
                result.voltage_warnings.append(dict(index=int(i), voltage=float(v), timestamp=ts, level="警告"))
        cells = max(1, round(result.max_voltage / 4.2))
        lines = []
        lines.append(f"电池分析 ({cells}S):")
        lines.append(f"  初始电压: {result.initial_voltage:.2f} V | 最终电压: {result.final_voltage:.2f} V")
        lines.append(f"  最大电压: {result.max_voltage:.2f} V | 最小电压: {result.min_voltage:.2f} V")
        lines.append(f"  电压下降: {result.voltage_drop:.2f} V")
        if curr_cols:
            lines.append(f"  最大电流: {result.max_current:.1f} A | 平均电流: {result.avg_current:.1f} A")
        if result.voltage_warnings:
            lines.append(f"  WARNING: 发现 {len(result.voltage_warnings)} 次电压告警")
        result.summary = chr(10).join(lines)
        return result
    def analyze_attitude(self, df):
        result = AttitudeAnalysis()
        if df.empty:
            result.summary = "未找到姿态数据"
            return result
        roll_cols = [c for c in df.columns if "roll" in c.lower() or "r_" in c.lower()]
        pitch_cols = [c for c in df.columns if "pitch" in c.lower() or "p_" in c.lower()]
        yaw_cols = [c for c in df.columns if "yaw" in c.lower() or "y_" in c.lower()]
        if not roll_cols:
            roll_cols = [c for c in df.columns if "att" in c.lower() or "angle" in c.lower()]
        df_s = df.sort_values("timestamp").reset_index(drop=True) if "timestamp" in df.columns else df.copy()
        DEG = 180.0 / 3.14159265358979
        if roll_cols:
            rd = np.degrees(df_s[roll_cols[0]].dropna().values / DEG)
            if len(rd) > 0:
                result.max_roll = float(np.max(rd))
                result.min_roll = float(np.min(rd))
                result.avg_roll = float(np.mean(rd))
                result.roll_variance = float(np.var(rd))
        if pitch_cols:
            pt = np.degrees(df_s[pitch_cols[0]].dropna().values / DEG)
            if len(pt) > 0:
                result.max_pitch = float(np.max(pt))
                result.min_pitch = float(np.min(pt))
                result.avg_pitch = float(np.mean(pt))
                result.pitch_variance = float(np.var(pt))
        if yaw_cols:
            ya = np.degrees(df_s[yaw_cols[0]].dropna().values / DEG)
            if len(ya) > 0:
                result.max_yaw = float(np.max(ya))
                result.min_yaw = float(np.min(ya))
                result.avg_yaw = float(np.mean(ya))
                result.yaw_variance = float(np.var(ya))
        if roll_cols:
            for r in df_s[roll_cols[0]].dropna().abs().values:
                if r > self.ATTITUDE_MAX_ROLL:
                    result.attitude_warnings.append(dict(type="横滚超限", value=float(r), threshold=self.ATTITUDE_MAX_ROLL))
        if pitch_cols:
            for p in df_s[pitch_cols[0]].dropna().abs().values:
                if p > self.ATTITUDE_MAX_PITCH:
                    result.attitude_warnings.append(dict(type="俯仰超限", value=float(p), threshold=self.ATTITUDE_MAX_PITCH))
        lines = []
        lines.append("姿态分析:")
        lines.append(f"  横滚: [{result.min_roll:.1f}, {result.max_roll:.1f}] 均值:{result.avg_roll:.1f} 波动:{result.roll_variance:.2f}")
        lines.append(f"  俯仰: [{result.min_pitch:.1f}, {result.max_pitch:.1f}] 均值:{result.avg_pitch:.1f} 波动:{result.pitch_variance:.2f}")
        lines.append(f"  偏航: [{result.min_yaw:.1f}, {result.max_yaw:.1f}] 均值:{result.avg_yaw:.1f} 波动:{result.yaw_variance:.2f}")
        if result.attitude_warnings:
            lines.append(f"  WARNING: 发现 {len(result.attitude_warnings)} 次姿态告警")
        result.summary = chr(10).join(lines)
        return result
    def analyze_pid(self, df):
        result = PIDAnalysis()
        if df.empty:
            result.summary = "未找到 PID 数据"
            return result
        pid_groups = {}
        for col in df.columns:
            if "timestamp" in col.lower():
                continue
            parts = col.split("_")
            if len(parts) >= 2:
                group = "_".join(parts[:-1]) if len(parts) > 2 else parts[0]
                param = parts[-1].upper()
                if group not in pid_groups:
                    pid_groups[group] = {}
                pid_groups[group][param] = col
        result.pid_names = list(pid_groups.keys())
        for gname, params in pid_groups.items():
            stats = {}
            for pname, cname in params.items():
                vals = df[cname].dropna().values
                if len(vals) > 0:
                    stats[pname] = dict(mean=float(np.mean(vals)), std=float(np.std(vals)), max=float(np.max(vals)), min=float(np.min(vals)), channel=cname)
            result.pid_stats[gname] = stats
            if "P" in params and "D" in params:
                pc = params.get("P", list(params.values())[0])
                pv = df[pc].dropna().diff().abs().values
                if len(pv) > 10:
                    med = float(np.median(pv))
                    if med > 0 and np.sum(pv > med * 3) / len(pv) > 0.1:
                        result.oscillation_detected = True
                        result.oscillation_channels.append(gname)
        if result.oscillation_detected:
            result.recommendations.append("检测到振荡，建议降低比例增益(P)")
        for g, st in result.pid_stats.items():
            if "P" in st and "I" in st and st["P"]["mean"] > 0 and st["I"]["mean"] > 0:
                ratio = st["I"]["mean"] / st["P"]["mean"]
                if ratio > 10:
                    result.recommendations.append(f"{g}: I 值过大，建议降低积分增益")
                elif ratio < 0.01:
                    result.recommendations.append(f"{g}: I 值过小，可能影响稳态精度")
        if not result.recommendations:
            result.recommendations.append("PID 参数基本合理，可根据飞行手感微调")
        result.response_quality = self._evaluate_pid_quality(result)
        lines = []
        lines.append(f"PID 分析 ({len(result.pid_names)} 个控制组):")
        for g, st in result.pid_stats.items():
            parts = []
            for kk, vv in st.items():
                mean_v = vv["mean"]; parts.append(f"{kk}={mean_v:.3f}")
            kv = "; ".join(parts)
            lines.append(f"  [{g}] {kv}")
        ch_str = ", ".join(result.oscillation_channels)
        lines.append(f"  响应质量: {result.response_quality}")
        if result.oscillation_detected:
            lines.append(f"  WARNING: 检测到振荡通道: {ch_str}")
        lines.append("  建议:")
        for r in result.recommendations:
            lines.append(f"    - {r}")
        result.summary = chr(10).join(lines)
        return result

    def analyze_pid_tuning(self, pid_df, attitude_df=None):
        """深度分析 PID 调参建议，包括超调量、上升时间、稳态误差、不稳定根因诊断"""
        result = PIDAnalysis()
        if pid_df.empty:
            result.summary = "未找到 PID 数据"
            return result
        
        pid_groups = {}
        for col in pid_df.columns:
            if "timestamp" in col.lower():
                continue
            parts = col.split("_")
            if len(parts) >= 2:
                group = "_".join(parts[:-1]) if len(parts) > 2 else parts[0]
                param = parts[-1].upper()
                if group not in pid_groups:
                    pid_groups[group] = {}
                pid_groups[group][param] = col
        result.pid_names = list(pid_groups.keys())
        
        recommendations = []
        issues = []
        tuning_details = []  # 详细调参信息
        
        for gname, params in pid_groups.items():
            stats = {}
            for pname, cname in params.items():
                vals = pid_df[cname].dropna().values
                if len(vals) > 0:
                    stats[pname] = dict(
                        mean=float(np.mean(vals)), 
                        std=float(np.std(vals)), 
                        max=float(np.max(vals)), 
                        min=float(np.min(vals)), 
                        median=float(np.median(vals)),
                        channel=cname
                    )
            result.pid_stats[gname] = stats
            
            group_recs = []
            group_issues = []
            group_details = []
            
            # ========== P增益分析 ==========
            if "P" in stats:
                p_mean = stats["P"]["mean"]
                p_std = stats["P"]["std"]
                p_max = stats["P"]["max"]
                p_min = stats["P"]["min"]
                p_range = p_max - p_min
                p_ratio = p_std / p_mean if abs(p_mean) > 0.001 else 0
                
                group_details.append(f"P增益: 均值={p_mean:.3f}, 波动={p_ratio:.1%}")
                
                if p_ratio > 0.5:
                    group_issues.append(f"{gname} P 值波动过大(相对标准差{p_ratio:.1%})，说明系统存在振荡或不稳定")
                    group_recs.append(f"  -> 降低 {gname} P 增益 10-20%，可减少超调和振荡")
                    group_recs.append(f"  -> 如果飞机出现高频抖动(嗡嗡声)，P值过高是主要原因")
                elif p_ratio > 0.3:
                    group_issues.append(f"{gname} P 值波动中等({p_ratio:.1%})")
                    group_recs.append(f"  -> 可适当降低 {gname} P 增益 5-10%")
                elif p_mean > 2.0 and p_ratio < 0.2:
                    group_recs.append(f"  -> {gname} P 值较高且稳定({p_mean:.2f})，响应快但需注意是否过冲")
                else:
                    group_recs.append(f"  -> {gname} P 值适中({p_mean:.2f})，响应性良好")
            
            # ========== I增益分析 ==========
            if "I" in stats and "P" in stats:
                i_mean = stats["I"]["mean"]
                i_std = stats["I"]["std"]
                p_mean = stats["P"]["mean"]
                i_ratio = i_mean / p_mean if abs(p_mean) > 0.001 else 0
                i_cv = i_std / i_mean if abs(i_mean) > 0.001 else 0
                
                group_details.append(f"I增益: 均值={i_mean:.3f}, I/P比={i_ratio:.2f}")
                
                if i_ratio > 5:
                    group_issues.append(f"{gname} I/P 比值过大({i_ratio:.1f})，会导致超调和缓慢振荡")
                    group_recs.append(f"  -> 大幅降低 {gname} I 增益(减少30-50%)，可显著减少超调")
                    group_recs.append(f"  -> I值过大会导致飞机在接近目标角度时'冲过头'，然后反向修正过度")
                elif i_ratio > 2:
                    group_issues.append(f"{gname} I 值偏高(I/P={i_ratio:.2f})")
                    group_recs.append(f"  -> 适度降低 {gname} I 增益(减少10-20%)")
                elif i_ratio < 0.05:
                    group_issues.append(f"{gname} I 值过小(I/P={i_ratio:.2f})，稳态误差可能无法消除")
                    group_recs.append(f"  -> 适当增加 {gname} I 增益，帮助飞机保持目标姿态")
                elif i_cv > 0.5:
                    group_issues.append(f"{gname} I 值波动大(CV={i_cv:.1%})，可能存在积分饱和")
                    group_recs.append(f"  -> 启用积分抗饱和(Anti-I-Windup)功能，降低I值")
                else:
                    group_recs.append(f"  -> {gname} I/P 比值合理({i_ratio:.2f})")
            
            # ========== D增益分析 ==========
            if "D" in stats:
                d_mean = stats["D"]["mean"]
                d_std = stats["D"]["std"]
                d_ratio = d_std / d_mean if abs(d_mean) > 0.001 else 0
                d_range = stats["D"]["max"] - stats["D"]["min"]
                
                group_details.append(f"D增益: 均值={d_mean:.3f}, 波动={d_ratio:.1%}")
                
                if d_ratio > 0.3:
                    group_issues.append(f"{gname} D 值波动大(CV={d_ratio:.1%})，对噪声敏感")
                    group_recs.append(f"  -> 降低 {gname} D 增益，同时增加陀螺仪低通滤波器频率")
                    group_recs.append(f"  -> D值波动大通常是因为噪声被微分放大")
                elif d_mean > 0 and d_range > 2.0:
                    group_recs.append(f"  -> {gname} D 值范围较大({d_range:.2f})，注意高频振动影响")
                else:
                    group_recs.append(f"  -> {gname} D 值稳定({d_mean:.3f})")
            
            # ========== 交叉轴耦合分析 ==========
            if "P" in stats and "D" in stats:
                p_mean = stats["P"]["mean"]
                d_mean = stats["D"]["mean"]
                if p_mean != 0 and d_mean != 0:
                    pd_ratio = d_mean / p_mean
                    if pd_ratio > 0.3:
                        group_recs.append(f"  -> D/P比偏高({pd_ratio:.2f})，可能存在过度阻尼，飞机反应迟钝")
                        group_recs.append(f"  -> 考虑降低D值以提高响应灵敏度")
                    elif pd_ratio < 0.05 and p_mean > 1.0:
                        group_recs.append(f"  -> D/P比偏低({pd_ratio:.2f})，阻尼不足可能导致过冲")
                        group_recs.append(f"  -> 考虑适当增加D值以抑制超调")
            
            if group_issues:
                issues.extend(group_issues)
            if group_recs:
                recommendations.extend(group_recs)
            if group_details:
                tuning_details.append(f"[{gname}] " + "; ".join(group_details))
        
        # ========== 姿态数据联合分析 ==========
        if attitude_df is not None and not attitude_df.empty:
            attitude_cols = [c for c in attitude_df.columns if "timestamp" not in c.lower() and any(kw in c.lower() for kw in ["roll", "pitch", "yaw", "att", "angle"])]
            
            for col in attitude_cols:
                vals = attitude_df[col].dropna().values.astype(float)
                if len(vals) < 10:
                    continue
                
                std_dev = float(np.std(vals))
                mean_val = float(np.mean(vals))
                max_val = float(np.max(vals))
                min_val = float(np.min(vals))
                range_val = max_val - min_val
                
                # 计算上升时间近似值(从10%到90%的变化)
                sorted_vals = np.sort(np.abs(vals))
                p10_idx = max(1, int(len(sorted_vals) * 0.1))
                p90_idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * 0.9))
                rise_approx = float(sorted_vals[p90_idx] - sorted_vals[p10_idx]) if p90_idx > p10_idx else 0
                
                # 计算稳态误差(均值偏离零的程度)
                steady_state_error = abs(mean_val)
                
                # 超调量估计(通过峰值-稳态值的比率)
                overshoot_pct = ((range_val - steady_state_error) / range_val * 100) if range_val > 0.001 else 0
                
                # 姿态波动分析
                if abs(mean_val) > 0.001:
                    cv = std_dev / abs(mean_val)
                else:
                    cv = std_dev if std_dev > 0 else 0
                
                if cv > 1.0:
                    issues.append(f"{col} 姿态极度不稳定(变异系数{cv:.1%})，飞机可能存在严重振荡")
                    recommendations.append(f"  -> {col} 严重不稳定，优先降低对应轴的P增益")
                    recommendations.append(f"  -> 检查该轴对应的电机/螺旋桨是否损坏或安装不平衡")
                elif cv > 0.5:
                    issues.append(f"{col} 姿态波动大(变异系数{cv:.1%})")
                    recommendations.append(f"  -> 降低 {col} 轴的P增益10-15%")
                    recommendations.append(f"  -> 增加该轴的D增益以提供更多阻尼")
                elif cv > 0.2:
                    issues.append(f"{col} 姿态有一定波动(CV={cv:.1%})")
                
                if steady_state_error > 5.0:
                    issues.append(f"{col} 稳态偏差较大({steady_state_error:.1f}度)，飞机无法保持水平")
                    recommendations.append(f"  -> 增加 {col} 轴的I增益以消除稳态误差")
                    recommendations.append(f"  -> 检查重心是否偏移，电机推力是否平衡")
                
                if overshoot_pct > 30:
                    issues.append(f"{col} 超调量估计{overshoot_pct:.0f}%，超过目标角度过多")
                    recommendations.append(f"  -> 超调过大：降低P增益或增加D增益")
                    recommendations.append(f"  -> 飞机'冲过头再拉回'的原因是P太强或D太弱")
                
                if rise_approx > 10:
                    issues.append(f"{col} 响应较慢(上升时间估计{rise_approx:.1f})")
                    recommendations.append(f"  -> 适当增加 {col} 轴的P增益可提高响应速度")
        
        # ========== 不稳定根因诊断 ==========
        root_cause = self._diagnose_pid_root_cause(pid_df, attitude_df, pid_groups, result.pid_stats)
        
        if root_cause:
            tuning_details.append("")
            tuning_details.append("=== 不稳定根因诊断 ===")
            for cause in root_cause:
                tuning_details.append(cause)
        
        # ========== 生成详细摘要 ==========
        lines = []
        lines.append("=" * 50)
        lines.append("         PID 深度调参分析")
        lines.append("=" * 50)
        lines.append(f"分析控制组: {', '.join(result.pid_names)}")
        lines.append("")
        
        if tuning_details:
            lines.append("详细参数分析:")
            for detail in tuning_details:
                lines.append(f"  {detail}")
            lines.append("")
        
        if issues:
            lines.append("发现问题:")
            for issue in issues:
                lines.append(f"  [!] {issue}")
            lines.append("")
        
        lines.append("调试建议:")
        for i, rec in enumerate(recommendations, 1):
            lines.append(f"  [{i}] {rec}")
        lines.append("")
        
        if not issues and not recommendations:
            lines.append("[OK] PID参数配置良好，无明显问题")
            lines.append("  如需进一步优化，可根据飞行手感微调:")
            lines.append("  - 飞机反应迟钝: 适当增加P增益")
            lines.append("  - 飞机高频抖动: 适当降低P增益，增加D增益")
            lines.append("  - 飞机缓慢摇摆: 降低I增益")
            lines.append("  - 无法保持姿态: 增加I增益")
        
        result.summary = chr(10).join(lines)
        result.recommendations = recommendations
        result.issues = issues if issues else []
        return result
    def _diagnose_pid_root_cause(self, pid_df, attitude_df, pid_groups, pid_stats):
        """诊断PID不稳定的根本原因"""
        causes = []
        
        has_oscillation = False
        has_overshoot = False
        has_slow_response = False
        has_steady_error = False
        
        # 检查振荡模式
        for gname, stats in pid_stats.items():
            if "P" in stats and "D" in stats:
                p_mean = stats["P"]["mean"]
                d_mean = stats["D"]["mean"]
                p_std = stats["P"]["std"]
                
                # 高频振荡: P过大 + D不足
                if p_std / p_mean > 0.5 and d_mean < p_mean * 0.1:
                    has_oscillation = True
                    causes.append("[RED] 高频振荡: P增益过高，D增益不足")
                    causes.append("   表现: 飞机高频抖动/嗡嗡声")
                    causes.append("   解决: 降低P 10-20%，增加D 10-20%")
        
        # 检查超调模式
        if attitude_df is not None and not attitude_df.empty:
            for col in attitude_df.columns:
                if "timestamp" in col.lower():
                    continue
                if any(kw in col.lower() for kw in ["roll", "pitch", "yaw"]):
                    vals = attitude_df[col].dropna().values.astype(float)
                    if len(vals) > 10:
                        diffs = np.diff(vals)
                        large_changes = np.sum(np.abs(diffs) > np.std(vals) * 3)
                        if large_changes > len(vals) * 0.05:
                            has_overshoot = True
                            causes.append("[ORANGE] 频繁超调: 姿态变化剧烈，超过稳定范围")
                            causes.append("   表现: 飞机'冲过头'后反复修正")
                            causes.append("   解决: 降低P增益，增加D增益以提供更多阻尼")
        
        # 检查响应迟缓
        for gname, stats in pid_stats.items():
            if "I" in stats and stats["I"]["mean"] < 0.01:
                has_slow_response = True
                causes.append("[GREEN] 响应迟缓: I增益过低，系统响应慢")
                causes.append("   表现: 飞机对操控反应迟钝，修正缓慢")
                causes.append("   解决: 增加I增益(每次增加0.01-0.02)")
        
        # 检查稳态误差
        if attitude_df is not None and not attitude_df.empty:
            for col in attitude_df.columns:
                if "timestamp" in col.lower():
                    continue
                if any(kw in col.lower() for kw in ["roll", "pitch"]):
                    vals = attitude_df[col].dropna().values.astype(float)
                    if len(vals) > 10:
                        mean_err = abs(np.mean(vals))
                        if mean_err > 3.0:
                            has_steady_error = True
                            causes.append(f"🟠 稳态误差: {col}平均偏差{mean_err:.1f}度")
                            causes.append("   表现: 飞机无法保持水平，持续倾斜")
                            causes.append("   解决: 增加I增益，检查重心和电机平衡")
        
        if not causes:
            causes.append("[OK] 未发现明显的不稳定根因")
            causes.append("   飞机PID配置基本合理")
        
        return causes
    def analyze_gps(self, df):
        result = GPSAnalysis()
        if df.empty:
            result.summary = "未找到 GPS 数据"
            return result
        lat_cols = [c for c in df.columns if "lat" in c.lower()]
        lon_cols = [c for c in df.columns if "lon" in c.lower() or "lng" in c.lower()]
        alt_cols = [c for c in df.columns if "alt" in c.lower()]
        spd_cols = [c for c in df.columns if "spd" in c.lower() or "speed" in c.lower()]
        result.total_points = len(df)
        if alt_cols:
            alts = df[alt_cols[0]].dropna().values
            if len(alts) > 0:
                result.max_altitude = float(np.max(alts))
                result.min_altitude = float(np.min(alts))
                result.altitude_range = result.max_altitude - result.min_altitude
        if spd_cols:
            spds = df[spd_cols[0]].dropna().values
            if len(spds) > 0:
                result.max_speed = float(np.max(spds))
                result.avg_speed = float(np.mean(spds))
        if result.total_points > 0:
            if result.altitude_range > 1000:
                result.signal_quality = "差(高度跳变大)"
            elif result.altitude_range > 100:
                result.signal_quality = "一般"
            else:
                result.signal_quality = "良好"
        lines = []
        lines.append("GPS 分析:")
        lines.append(f"  数据点数: {result.total_points}")
        lines.append(f"  最大速度: {result.max_speed:.2f} m/s | 平均速度: {result.avg_speed:.2f} m/s")
        lines.append(f"  高度范围: {result.min_altitude:.1f}m ~ {result.max_altitude:.1f}m (差值: {result.altitude_range:.1f}m)")
        lines.append(f"  信号质量: {result.signal_quality}")
        if lat_cols and lon_cols:
            la = df[lat_cols[0]].dropna()
            lo = df[lon_cols[0]].dropna()
            if len(la) > 0 and len(lo) > 0:
                lines.append(f"  纬度范围: {la.min():.6f} ~ {la.max():.6f}")
                lines.append(f"  经度范围: {lo.min():.6f} ~ {lo.max():.6f}")
        result.summary = chr(10).join(lines)
        return result
    def _evaluate_pid_quality(self, pa):
        if pa.oscillation_detected:
            return "存在振荡，需调整增益"
        tp = sum(len(s) for s in pa.pid_stats.values())
        if tp == 0:
            return "无足够 PID 数据"
        sc = 0
        for g, st in pa.pid_stats.items():
            for p, d in st.items():
                if d["mean"] != 0 and d["std"] / d["mean"] < 0.5:
                    sc += 1
                elif d["mean"] == 0:
                    sc += 1
        r = sc / tp if tp > 0 else 0
        if r > 0.9:
            return "稳定"
        elif r > 0.7:
            return "基本稳定"
        else:
            return "波动较大，建议调整"
    def analyze_noise(self, gyro_df, accel_df):
        result = NoiseAnalysis()
        if gyro_df.empty and accel_df.empty:
            result.summary = "未找到 IMU 数据"
            return result
        gx = [c for c in gyro_df.columns if "gyro_x" in c.lower() or "gyro.x" in c.lower()]
        gy = [c for c in gyro_df.columns if "gyro_y" in c.lower() or "gyro.y" in c.lower()]
        gz = [c for c in gyro_df.columns if "gyro_z" in c.lower() or "gyro.z" in c.lower()]
        ax = [c for c in accel_df.columns if "acc_x" in c.lower() or "acc.x" in c.lower() or "accel_x" in c.lower()]
        ay = [c for c in accel_df.columns if "acc_y" in c.lower() or "acc.y" in c.lower() or "accel_y" in c.lower()]
        az = [c for c in accel_df.columns if "acc_z" in c.lower() or "acc.z" in c.lower() or "accel_z" in c.lower()]
        if gx:
            result.gyro_noise_x = float(np.std(gyro_df[gx[0]].dropna().values.astype(float)))
        if gy:
            result.gyro_noise_y = float(np.std(gyro_df[gy[0]].dropna().values.astype(float)))
        if gz:
            result.gyro_noise_z = float(np.std(gyro_df[gz[0]].dropna().values.astype(float)))
        if ax:
            result.acc_noise_x = float(np.std(accel_df[ax[0]].dropna().values.astype(float)))
        if ay:
            result.acc_noise_y = float(np.std(accel_df[ay[0]].dropna().values.astype(float)))
        if az:
            result.acc_noise_z = float(np.std(accel_df[az[0]].dropna().values.astype(float)))
        result.total_gyro_noise = float(np.sqrt(result.gyro_noise_x**2 + result.gyro_noise_y**2 + result.gyro_noise_z**2))
        result.total_acc_noise = float(np.sqrt(result.acc_noise_x**2 + result.acc_noise_y**2 + result.acc_noise_z**2))
        avg_gn = (result.gyro_noise_x + result.gyro_noise_y + result.gyro_noise_z) / 3
        if avg_gn < 0.05:
            result.gyro_noise_level = "优秀"
        elif avg_gn < 0.2:
            result.gyro_noise_level = "良好"
        elif avg_gn < 0.5:
            result.gyro_noise_level = "可接受"
        elif avg_gn < 1.0:
            result.gyro_noise_level = "偏高"
            result.vibration_warning = True
        else:
            result.gyro_noise_level = "严重"
            result.vibration_warning = True
        avg_an = (result.acc_noise_x + result.acc_noise_y + result.acc_noise_z) / 3
        if avg_an < 0.01:
            result.acc_noise_level = "优秀"
        elif avg_an < 0.05:
            result.acc_noise_level = "良好"
        elif avg_an < 0.1:
            result.acc_noise_level = "可接受"
        elif avg_an < 0.3:
            result.acc_noise_level = "偏高"
            result.vibration_warning = True
        else:
            result.acc_noise_level = "严重"
            result.vibration_warning = True
        if gx and "timestamp" in gyro_df.columns:
            try:
                vals = gyro_df[gx[0]].dropna().values.astype(float)
                if len(vals) > 64:
                    fv = vals - np.mean(vals)
                    fft_mags = np.abs(np.fft.rfft(fv))
                    dt = float(gyro_df["timestamp"].diff().median())
                    if dt > 0:
                        freqs = np.fft.rfftfreq(len(vals), d=dt)
                        med_mag = float(np.median(fft_mags))
                        for j in range(10, len(fft_mags) - 10):
                            if fft_mags[j] > fft_mags[j-1] and fft_mags[j] > fft_mags[j+1] and fft_mags[j] > med_mag * 3 and freqs[j] > 1:
                                result.gyro_frequency_peaks.append(dict(frequency=float(freqs[j]), magnitude=float(fft_mags[j]/len(vals)), axis="X"))
                                rpm = freqs[j] * 60
                                if 5000 < rpm < 120000:
                                    result.motor_rpm_estimates.append(round(rpm, 0))
                        result.motor_rpm_estimates = list(set(result.motor_rpm_estimates))
            except Exception:
                pass
        if result.vibration_warning:
            result.recommendations.append("WARNING: 检测到较高噪声水平，建议检查以下事项：")
            result.recommendations.append("  1. 检查电机是否平衡，螺旋桨是否损坏")
            result.recommendations.append("  2. 检查减震球/减震板是否正常")
            result.recommendations.append("  3. 检查机架是否有松动部件")
            result.recommendations.append("  4. 检查飞控固定是否牢固")
            result.recommendations.append("  5. 适当增加 DTERM 低通滤波器截止频率")
        if not result.recommendations:
            result.recommendations.append("噪声水平正常，无需特殊处理")
        lines = []
        lines.append("噪声分析:")
        lines.append(f"  陀螺仪噪声: X={result.gyro_noise_x:.4f} Y={result.gyro_noise_y:.4f} Z={result.gyro_noise_z:.4f} deg/s")
        lines.append(f"  综合噪声等级: {result.gyro_noise_level}")
        lines.append(f"  加速度计噪声: X={result.acc_noise_x:.4f} Y={result.acc_noise_y:.4f} Z={result.acc_noise_z:.4f} m/s^2")
        lines.append(f"  综合噪声等级: {result.acc_noise_level}")
        if result.gyro_frequency_peaks:
            pk_items = []
            for pp in result.gyro_frequency_peaks[:3]:
                fv = pp["frequency"]
                pk_items.append(f"{fv:.1f}Hz")
            pk = ", ".join(pk_items)
            lines.append(f"  振动峰值频率: {pk}")
        if result.motor_rpm_estimates:
            lines.append(f"  疑似电机转速: {result.motor_rpm_estimates[:3]} RPM")
        if result.vibration_warning:
            lines.append("  WARNING: 振动告警！建议检查机械结构和滤波器设置")
        result.summary = chr(10).join(lines)
        
        # ========== 滤波器调整建议 ==========
        filter_recommendations = []
        
        if result.gyro_frequency_peaks:
            filter_recommendations.append("")
            filter_recommendations.append("  === 滤波器调整建议 ===")
            filter_recommendations.append("")
            
            for peak in result.gyro_frequency_peaks[:3]:
                freq = peak["frequency"]
                
                if freq < 20:
                    filter_recommendations.append(f"  [低频噪声 {freq:.0f}Hz]")
                    filter_recommendations.append(f"    原因: 可能是机架共振或电机安装问题")
                    filter_recommendations.append(f"    建议: 降低 GYRO_LP_HZ 到 {(freq * 1.5):.0f}Hz 或更低")
                    filter_recommendations.append(f"    同时检查减震球/减震板")
                elif freq < 100:
                    filter_recommendations.append(f"  [中频噪声 {freq:.0f}Hz]")
                    filter_recommendations.append(f"    原因: 可能是电机不平衡或螺旋桨问题")
                    filter_recommendations.append(f"    建议: 降低 GYRO_LP_HZ 到 {(freq * 1.2):.0f}Hz")
                    filter_recommendations.append(f"    检查电机和螺旋桨平衡")
                else:
                    filter_recommendations.append(f"  [高频噪声 {freq:.0f}Hz]")
                    filter_recommendations.append(f"    原因: 可能是电调开关噪声或信号干扰")
                    filter_recommendations.append(f"    建议: 降低 GYRO_DTERM_HZ 到 {(freq * 0.8):.0f}Hz")
                    filter_recommendations.append(f"    检查电调和飞控布线")
                
                filter_recommendations.append("")
            
            # D项滤波器建议
            if result.gyro_noise_level in ["偏高", "严重"]:
                filter_recommendations.append("  [D项滤波器建议]")
                filter_recommendations.append(f"    当前陀螺仪噪声等级: {result.gyro_noise_level}")
                filter_recommendations.append(f"    建议降低 D_GAIN 减少噪声敏感度")
                filter_recommendations.append(f"    设置 GYRO_DTERM_HZ = {(result.gyro_frequency_peaks[0]['frequency'] * 0.7):.0f}Hz (如果检测到峰值)")
                filter_recommendations.append(f"    设置 GYRO_D_NOTCH_HZ = {result.gyro_frequency_peaks[0]['frequency']:.0f}Hz (如果存在明显峰值)")
                filter_recommendations.append("")
            
            # 低通滤波器建议
            if result.gyro_frequency_peaks:
                dominant_freq = result.gyro_frequency_peaks[0]["frequency"]
                filter_recommendations.append("  [低通滤波器设置建议]")
                filter_recommendations.append(f"    根据主导噪声频率 {dominant_freq:.0f}Hz:")
                filter_recommendations.append(f"    推荐 GYRO_LP_HZ = {(dominant_freq * 2):.0f}Hz (2倍于噪声频率)")
                filter_recommendations.append(f"    推荐 GYRO_LP_PHASE = -45 (四阶巴特沃斯)")
                filter_recommendations.append("")
            
            # 陷波滤波器建议
            notch_freqs = [p["frequency"] for p in result.gyro_frequency_peaks if p["frequency"] > 50]
            if notch_freqs:
                filter_recommendations.append("  [陷波滤波器设置建议]")
                filter_recommendations.append(f"    检测到高频噪声峰值，建议启用陷波滤波器:")
                for nf in notch_freqs[:2]:
                    filter_recommendations.append(f"    GYRO_D_NOTCH_F1 = {nf:.0f}Hz, GYRO_D_NOTCH_H1 = 5")
                filter_recommendations.append("")
            
            # 综合调参步骤
            filter_recommendations.append("  === 调参步骤 ===")
            filter_recommendations.append("  1. 先解决机械问题 (减震/平衡/紧固)")
            filter_recommendations.append("  2. 降低 GYRO_LP_HZ 到推荐值")
            filter_recommendations.append("  3. 如果仍有高频噪声，降低 GYRO_DTERM_HZ")
            filter_recommendations.append("  4. 如果存在明显峰值，启用陷波滤波器")
            filter_recommendations.append("  5. 逐步降低 D_GAIN 直到振荡消失")
            filter_recommendations.append("  6. 试飞验证效果")

            # ??????
            filter_recommendations.append("")
            filter_recommendations.append("  === ???????? ===")
            filter_recommendations.append("")
            filter_recommendations.append("  BetaFlight:")
            filter_recommendations.append("    - GYRO_LP_HZ ??: 80-100Hz (??????)")
            filter_recommendations.append("    - GYRO_DTERM_HZ ??: 100-150Hz")
            filter_recommendations.append("    - ?? GYRO_D_NOTCH_HZ ???????????")
            filter_recommendations.append("    - ?? RC_LOOPRATE = 8000 (8kHz??)")
            filter_recommendations.append("")
            filter_recommendations.append("  ArduPilot:")
            filter_recommendations.append("    - ?? INS_KF_ENABLE = 1 (?????)")
            filter_recommendations.append("    - ?? INS_GYRO_FILT ????")
            filter_recommendations.append("    - ?? AHK_TENDENCY ?????")
            filter_recommendations.append("    - ?? BAT_CHECK ??????")
            filter_recommendations.append("")
            filter_recommendations.append("  PX4:")
            filter_recommendations.append("    - ?? IMU_GYRO_CUTOFF ????")
            filter_recommendations.append("    - ?? EKF2_AID suite ??????")
            filter_recommendations.append("    - ?? MC_ROLL_P ? MC_PITCH_P ????")
            filter_recommendations.append("    - ?? POS_EPH_CORR ??GPS??")
        
        result.filter_recommendations = filter_recommendations
        return result
    def analyze_filters(self, gyro_df, pid_df, parsed_data):
        result = FilterAnalysis()
        if gyro_df.empty:
            result.summary = "未找到足够的 IMU 数据进行分析"
            return result
        sr_list = []
        if "timestamp" in gyro_df.columns and len(gyro_df) > 1:
            diffs = gyro_df["timestamp"].diff().dropna()
            if len(diffs) > 0:
                md = float(diffs.median())
                if md > 0:
                    sr_list.append(1.0 / md)
        if sr_list:
            result.current_sample_rate = float(np.median(sr_list))
        result.nyquist_freq = result.current_sample_rate / 2.0 if result.current_sample_rate > 0 else 0.0
        dominant_freq = 0.0
        gx = [c for c in gyro_df.columns if "gyro_x" in c.lower() or "gyro.x" in c.lower()]
        if not gx:
            gx = [c for c in gyro_df.columns if "gyro" in c.lower()]
        if gx and "timestamp" in gyro_df.columns:
            try:
                vals = gyro_df[gx[0]].dropna().values.astype(float)
                if len(vals) > 64:
                    win = np.hanning(len(vals))
                    vw = vals * win
                    det = vw - np.convolve(vw, np.ones(10)/10, mode="same")
                    fmags = np.abs(np.fft.rfft(det))
                    dt = float(gyro_df["timestamp"].diff().median())
                    freqs = np.fft.rfftfreq(len(vals), d=dt)
                    hf = fmags[10:]
                    if len(hf) > 0:
                        pi = int(np.argmax(hf)) + 10
                        if freqs[pi] > 1:
                            dominant_freq = float(freqs[pi])
                            result.dominant_freq = dominant_freq
                            result.gyro_frequency_peaks.append(dict(frequency=dominant_freq, magnitude=float(fmags[pi]/len(vals))))
            except Exception:
                pass
        if dominant_freq > 0:
            lp = dominant_freq * 2.0
            lp = min(lp, result.nyquist_freq * 0.4)
            result.recommended_gyro_lowpass = round(lp, 0)
            result.recommended_accel_lowpass = round(lp * 0.8, 0)
            result.recommended_dterm_lowpass = round(lp * 1.5, 0)
            result.recommended_dterm_hz = int(min(result.recommended_dterm_lowpass, result.nyquist_freq * 0.4))
            if result.current_sample_rate < 200:
                result.recommended_loop_rate = 500
                result.issues.append(f"当前采样率 {result.current_sample_rate:.0f}Hz 较低，建议提升至 500Hz")
            elif result.current_sample_rate < 500:
                result.recommended_loop_rate = 1000
                result.issues.append(f"当前采样率 {result.current_sample_rate:.0f}Hz 偏低，建议提升至 1000Hz")
            else:
                result.recommended_loop_rate = int(result.current_sample_rate)
            result.recommendations = [
                f"陀螺仪低通滤波器: 建议设置为 {result.recommended_gyro_lowpass:.0f}Hz",
                f"加速度计低通滤波器: 建议设置为 {result.recommended_accel_lowpass:.0f}Hz",
                f"DTERM 低通滤波器: 建议设置为 {result.recommended_dterm_lowpass:.0f}Hz",
                f"DTERM 滤波器频率: 建议设置为 {result.recommended_dterm_hz}Hz",
                f"循环频率: 建议设置为 {result.recommended_loop_rate}Hz",
            ]
            if dominant_freq > result.current_sample_rate * 0.3:
                result.recommendations.append("WARNING: 振动频率接近奈奎斯特频率，可能存在混叠风险")
                result.recommendations.append("  建议提高采样率或增加硬件滤波器")
        else:
            result.recommendations = ["未检测到明显的振动频率峰值", "建议使用默认滤波器设置", "陀螺仪低通: 50Hz, DTERM 低通: 150Hz"]
            result.recommended_gyro_lowpass = 50.0
            result.recommended_dterm_lowpass = 150.0
            result.recommended_dterm_hz = 150
        if result.nyquist_freq > 0 and dominant_freq > 0:
            if dominant_freq > result.nyquist_freq * 0.4:
                result.filter_quality = "差(混叠风险)"
                result.issues.append("振动频率过高，滤波器可能无法有效滤除")
            elif dominant_freq > result.nyquist_freq * 0.2:
                result.filter_quality = "一般"
                result.issues.append("振动频率较高，建议加强机械减震")
            else:
                result.filter_quality = "良好"
        if not result.issues:
            result.issues.append("当前滤波器配置基本合理")
        lines = []
        lines.append("滤波器分析与调试建议:")
        lines.append(f"  当前采样率: {result.current_sample_rate:.0f}Hz | 奈奎斯特频率: {result.nyquist_freq:.0f}Hz")
        lines.append(f"  主导振动频率: {dominant_freq:.1f}Hz")
        lines.append(f"  滤波器质量: {result.filter_quality}")
        lines.append("  问题与建议:")
        for iss in result.issues:
            lines.append(f"    - {iss}")
        lines.append("")
        lines.append("  推荐设置:")
        for rec in result.recommendations:
            lines.append(f"    [OK] {rec}")
        result.summary = chr(10).join(lines)
        return result
    def analyze_motor_speed(self, motor_df, rc_df=None):
        """分析电机转速和PWM信号"""
        result = MotorPWMAnalysis()
        
        if motor_df.empty:
            result.summary = "未找到电机数据"
            return result
        
        # 识别电机通道
        motor_cols = []
        for col in motor_df.columns:
            if "timestamp" in col.lower():
                continue
            # 匹配 MOT_X, MIXED_X, MOTOR_X 等
            if any(kw in col.upper() for kw in ["MOT_", "MIXED_", "MOTOR"]):
                if "timestamp" not in col.lower():
                    motor_cols.append(col)
        
        result.motor_channels = motor_cols
        result.num_motors = len(motor_cols)
        
        # 分析每个电机
        for col in motor_cols:
            vals = motor_df[col].dropna().values.astype(float)
            if len(vals) > 0:
                motor_stat = dict(
                    channel=col,
                    mean=float(np.mean(vals)),
                    std=float(np.std(vals)),
                    max=float(np.max(vals)),
                    min=float(np.min(vals)),
                    median=float(np.median(vals))
                )
                result.motor_stats[col] = motor_stat
                
                # 检测电机不平衡
                if motor_stat["mean"] > 0:
                    cv = motor_stat["std"] / motor_stat["mean"]
                    if cv > 0.1:
                        result.motor_imbalance.append(col)
                        result.recommendations.append(f"[!] {col} 电机输出不稳定(变异系数{cv:.1%})，检查电机/电调/螺旋桨")
        
        # 如果有RC数据，分析PWM信号
        if rc_df is not None and not rc_df.empty:
            rc_cols = []
            for col in rc_df.columns:
                if "timestamp" in col.lower() or "mode" in col.lower():
                    continue
                # 匹配 RCH_X, RC_X, INPUT_X 等
                if any(kw in col.upper() for kw in ["RCH", "RC_", "INPUT"]):
                    rc_cols.append(col)
            
            result.rc_channels = rc_cols
            
            for col in rc_cols:
                vals = rc_df[col].dropna().values.astype(float)
                if len(vals) > 0:
                    # PWM信号通常在1000-2000us范围内
                    if np.all(vals > 500) and np.all(vals < 5000):
                        stat = dict(
                            channel=col,
                            mean=float(np.mean(vals)),
                            std=float(np.std(vals)),
                            max=float(np.max(vals)),
                            min=float(np.min(vals))
                        )
                        result.rc_stats[col] = stat
                        
                        # 检测PWM信号质量
                        if stat["std"] > 50:  # PWM波动大于50us
                            result.recommendations.append(f"[!] {col} PWM信号波动大(std={stat['std']:.0f}us)，检查信号线连接")
                        else:
                            result.recommendations.append(f"✓ {col} PWM信号稳定(均值{stat['mean']:.0f}us)")
        
        # 综合建议
        if not result.recommendations:
            result.recommendations.append("电机和PWM信号正常")
        
        # 生成摘要
        lines = []
        lines.append("电机与PWM信号分析:")
        lines.append(f"  电机数量: {result.num_motors}")
        lines.append(f"  电机通道: {', '.join(result.motor_channels[:4]) if result.motor_channels else '无'}")
        
        if result.motor_stats:
            lines.append("")
            lines.append("  电机状态:")
            for col, stat in result.motor_stats.items():
                lines.append(f"    {col}: 均值={stat['mean']:.1f}, 范围=[{stat['min']:.1f}, {stat['max']:.1f}], 波动={stat['std']:.1f}")
        
        if result.rc_stats:
            lines.append("")
            lines.append("  PWM信号状态:")
            for col, stat in result.rc_stats.items():
                lines.append(f"    {col}: 均值={stat['mean']:.0f}us, 波动={stat['std']:.0f}us")
        
        if result.motor_imbalance:
            lines.append("")
            lines.append("  [!] 电机不平衡警告:")
            for col in result.motor_imbalance:
                lines.append(f"    - {col}")
        
        if result.recommendations:
            lines.append("")
            lines.append("  建议:")
            for rec in result.recommendations:
                lines.append(f"    {rec}")
        
        result.summary = chr(10).join(lines)
        return result
    def analyze_motor_frequency(self, motor_df):
        """分析电机频率和振动特性"""
        result = MotorFrequencyAnalysis()
        
        if motor_df.empty:
            result.summary = "未找到电机数据"
            return result
        
        motor_cols = [c for c in motor_df.columns if "timestamp" not in c.lower() and any(kw in c.upper() for kw in ["MOT_", "MIXED_", "MOTOR"])]
        
        if not motor_cols:
            result.summary = "未找到电机通道"
            return result
        
        # 使用第一个电机通道分析频率
        col = motor_cols[0]
        vals = motor_df[col].dropna().values.astype(float)
        
        if len(vals) > 128 and "timestamp" in motor_df.columns:
            # 计算采样率
            dt = float(motor_df["timestamp"].diff().median())
            if dt > 0:
                sample_rate = 1.0 / dt
                result.sample_rate = sample_rate
                
                # FFT分析
                fv = vals - np.mean(vals)
                fft_vals = np.fft.rfft(fv)
                fft_mags = np.abs(fft_vals)
                freqs = np.fft.rfftfreq(len(vals), d=dt)
                
                # 找主要频率峰值
                for j in range(20, len(fft_mags) - 20):
                    if (fft_mags[j] > fft_mags[j-1] and 
                        fft_mags[j] > fft_mags[j+1] and 
                        fft_mags[j] > np.median(fft_mags) * 2 and
                        freqs[j] > 5):  # 忽略低频
                    
                        result.frequency_peaks.append({
                            'frequency': float(freqs[j]),
                            'magnitude': float(fft_mags[j] / len(vals)),
                            'channel': col
                        })
                        
                        # 估算电机RPM
                        rpm = freqs[j] * 60
                        if 3000 < rpm < 150000:
                            result.estimated_rpm.append(round(rpm, 0))
                
                # 排序并按幅度筛选
                result.frequency_peaks = sorted(result.frequency_peaks, key=lambda x: x['magnitude'], reverse=True)[:5]
                result.estimated_rpm = list(set(result.estimated_rpm))[:3]
        
        # 生成摘要
        lines = []
        lines.append("电机频率分析:")
        lines.append(f"  采样率: {result.sample_rate:.0f}Hz")
        
        if result.frequency_peaks:
            lines.append("")
            lines.append("  主要频率峰值:")
            for peak in result.frequency_peaks[:3]:
                lines.append(f"    {peak['frequency']:.1f}Hz (幅度:{peak['magnitude']:.3f})")
        
        if result.estimated_rpm:
            lines.append("")
            lines.append(f"  估算电机转速: {result.estimated_rpm} RPM")
        
        lines.append("")
        lines.append("  建议:")
        if len(result.frequency_peaks) > 2:
            lines.append("    检测到多个频率峰值，可能存在共振，建议:")
            lines.append("    1. 检查机架刚性")
            lines.append("    2. 调整电机安装位置")
            lines.append("    3. 增加减震措施")
        else:
            lines.append("    电机运行平稳，频率特征正常")
        
        result.summary = chr(10).join(lines)
        return result
