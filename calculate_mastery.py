import pandas as pd
import numpy as np

# Define base data
data = [
    {"难度": "1低", "掌握层次": "L1", "硬度": 0,   "基准目标值": 0.9, "基准掌握度": 0.98},
    {"难度": "1低", "掌握层次": "L2", "硬度": 0.3, "基准目标值": 0.9, "基准掌握度": 0.95},
    {"难度": "1低", "掌握层次": "L3", "硬度": 0.5, "基准目标值": 0.9, "基准掌握度": 0.92},
    {"难度": "2中", "掌握层次": "L1", "硬度": 0.3, "基准目标值": 0.9, "基准掌握度": 0.95},
    {"难度": "2中", "掌握层次": "L2", "硬度": 0.6, "基准目标值": 0.9, "基准掌握度": 0.92},
    {"难度": "2中", "掌握层次": "L3", "硬度": 0.8, "基准目标值": 0.9, "基准掌握度": 0.90},
    {"难度": "3高", "掌握层次": "L1", "硬度": 0.5, "基准目标值": 0.9, "基准掌握度": 0.92},
    {"难度": "3高", "掌握层次": "L2", "硬度": 0.8, "基准目标值": 0.9, "基准掌握度": 0.90},
    {"难度": "3高", "掌握层次": "L3", "硬度": 1,   "基准目标值": 0.9, "基准掌握度": 0.87},
]

df = pd.DataFrame(data)

def calculate_mastery(target_stu, row):
    target_base = row['基准目标值']
    mastery_base = row['基准掌握度']
    hardness = row['硬度']
    
    # --- 算法核心参数配置 (硬度 -> 敏感度指数) ---
    # 直接配置不同硬度对应的指数，精确控制下降速率。
    # Key: 硬度值
    # Value: 敏感度指数 (p)
    #   p < 1: 曲线凸起，下降慢 (低硬度)
    #   p > 1: 曲线下凹，下降快 (高硬度)
    HARDNESS_CONFIG = {
        0.0: 0.4,  # 极慢
        0.3: 0.8,  # 较慢
        0.5: 1.5,  # 适中
        0.6: 2.0,  # 稍快
        0.8: 3.0,  # 快
        1.0: 4.0   # 极快
    }
    
    # 获取指数：优先查表，查不到则使用线性插值兜底
    if hardness in HARDNESS_CONFIG:
        exponent = HARDNESS_CONFIG[hardness]
    else:
        # 兜底逻辑：线性插值
        MIN_EXPONENT = 0.4
        MAX_EXPONENT = 4.0
        exponent = MIN_EXPONENT + (MAX_EXPONENT - MIN_EXPONENT) * hardness
    
    if target_stu == target_base:
        return mastery_base
        
    elif target_stu > target_base:
        # 向上区间 (0.9, 1.0] -> (M_0, 1.0]
        # 使用剩余距离的比例
        input_remain = 1.0 - target_stu
        base_remain = 1.0 - target_base
        
        if base_remain == 0: return 1.0
        
        ratio = input_remain / base_remain
        # 掌握度剩余量 = 基准剩余量 * 比例^p
        # M = 1 - (1-M0) * ((1-T)/(1-T0))^p
        mastery_stu = 1.0 - (1.0 - mastery_base) * np.power(ratio, exponent)
        
        return min(1.0, mastery_stu)
        
    else: # target_stu < target_base
        # 向下区间 [0, 0.9) -> [0, M_0)
        # 直接使用比例
        # M = M0 * (T/T0)^p
        
        if target_base == 0: return 0.0
        
        ratio = target_stu / target_base
        mastery_stu = mastery_base * np.power(ratio, exponent)
        
        return max(0.0, mastery_stu)

# Student targets to calculate
targets = [0.92, 0.9, 0.8, 0.6, 0.4]

# Calculate for each target
results = df.copy()
for t in targets:
    col_name = f"目标_{t}"
    results[col_name] = results.apply(lambda row: calculate_mastery(t, row), axis=1)
    # Format to 4 decimal places
    results[col_name] = results[col_name].apply(lambda x: round(x, 4))

# Select columns to display
cols = ['难度', '掌握层次', '硬度', '基准目标值', '基准掌握度'] + [f"目标_{t}" for t in targets]
print(results[cols].to_string(index=False))
