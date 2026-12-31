#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
洪水日流量预测精度处理脚本
提取洪水起止时间范围内的所有日期流量数据，并计算预测精度
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from datetime import datetime, timedelta

def parse_args():
    parser = argparse.ArgumentParser(description="洪水日流量预测精度处理脚本")
    parser.add_argument("--log_dir", type=str, required=True,
                        help="训练日志目录路径(包含test.npz)")
    parser.add_argument("--output_name", type=str, required=True,
                        help="输出文件名称(不含路径,不含.xlsx后缀)")
    parser.add_argument("--mech_file", type=str,
                        default="/home/maoganquan/lvhaochen/chengjinjun/260806-峰值样本均衡/data/process_daily_kehu_test.npz",
                        help="机理模型预测数据文件路径")
    parser.add_argument("--flood_file", type=str,
                        default="/home/maoganquan/lvhaochen/chengjinjun/260806-峰值样本均衡/data/2025年洪水场次记录.xlsx",
                        help="洪水场次记录文件路径")
    parser.add_argument("--output_dir", type=str,
                        default="/home/maoganquan/lvhaochen/chengjinjun/260806-峰值样本均衡/data/精度对比",
                        help="输出目录路径")
    return parser.parse_args()

args_cli = parse_args()

# 文件路径
FLOOD_FILE = args_cli.flood_file
AI_FILE = os.path.join(args_cli.log_dir, "test.npz")
MECH_FILE = args_cli.mech_file
OUTPUT_FILE = os.path.join(args_cli.output_dir, f"洪水过程日流量预测精度-{args_cli.output_name}.xlsx")
print(f"AI预测文件：{AI_FILE}")
print(f"机理模型文件：{MECH_FILE}")
print(f"输出文件：{OUTPUT_FILE}")
print(f"使用洪水文件：{FLOOD_FILE}")

if not os.path.exists(AI_FILE):
    print(f"错误: AI预测文件不存在: {AI_FILE}")
    sys.exit(1)

# 站点顺序（对应 npz 中的 node 索引）
SITE_ORDER = ['索风营', '构皮滩', '格里桥', '大花水', '沙沱', '思林', '洪家渡', '东风', '乌江渡']
SITE_INDEX = {site: idx for idx, site in enumerate(SITE_ORDER)}

print("=== 1. 读取洪水场次记录 ===")
# 读取洪水场次 - 站点名称、洪水起始时间、洪水结束时间
wb = load_workbook(FLOOD_FILE)
ws = wb.active

flood_records = []  # [(站点，起始日期字符串，结束日期字符串), ...]
current_site = None

for i, row in enumerate(ws.iter_rows(values_only=True), 1):
    if i == 1:  # 跳过第一行（标题）
        continue
    if i == 2:  # 第二行是表头
        print(f"表头：站点={row[0]}, 起始时间={row[1]}, 结束时间={row[5]}")
        continue

    site = row[0]
    start_time = row[1]  # datetime 对象
    end_time = row[5]    # datetime 对象 - 第 6 列（索引 5），洪水结束时间

    if site is None or pd.isna(site):
        site = current_site
    else:
        current_site = site

    if site is not None and current_site is not None:
        # 提取日期字符串 (YYYY-MM-DD)
        start_str = start_time.strftime('%Y-%m-%d') if hasattr(start_time, 'strftime') else str(start_time)[:10]
        end_str = end_time.strftime('%Y-%m-%d') if hasattr(end_time, 'strftime') else str(end_time)[:10]
        flood_records.append((site, start_str, end_str))

print(f"洪水记录总数：{len(flood_records)}")
for site, start, end in flood_records[:10]:
    print(f"  {site}: {start} ~ {end}")

# 整理每个站点的洪水日期范围
site_flood_ranges = {}  # {站点：[(起始日期，结束日期), ...]}
for site, start_str, end_str in flood_records:
    if site not in site_flood_ranges:
        site_flood_ranges[site] = []
    site_flood_ranges[site].append((start_str, end_str))

print("\n=== 各站点洪水场次 ===")
for site in sorted(site_flood_ranges.keys()):
    ranges = site_flood_ranges[site]
    print(f"{site}: {len(ranges)} 场")
    for start, end in ranges:
        print(f"    {start} ~ {end}")

print("\n=== 2. 读取预测数据 ===")
# 读取 AI 预测数据
data_ai = np.load(AI_FILE, allow_pickle=True)
targets_ai = data_ai['targets']  # [B, pred_len, node, 1]
predicts_ai = data_ai['predicts']
time_ai = data_ai['time']

print(f"AI 数据 - targets: {targets_ai.shape}, predicts: {predicts_ai.shape}, time: {time_ai.shape}")

# 读取机理模型数据
data_mech = np.load(MECH_FILE, allow_pickle=True)
targets_mech = data_mech['targets']
predicts_mech = data_mech['predicts']
time_mech = data_mech['time']

print(f"机理数据 - targets: {targets_mech.shape}, predicts: {predicts_mech.shape}, time: {time_mech.shape}")

print("\n=== 3. 创建时间到索引的映射 ===")
# 创建时间字符串到索引的映射
ai_time_to_idx = {t: idx for idx, t in enumerate(time_ai)}
mech_time_to_idx = {t: idx for idx, t in enumerate(time_mech)}

print(f"AI 预测时间范围：{time_ai[0]} ~ {time_ai[-1]}")
print(f"机理预测时间范围：{time_mech[0]} ~ {time_mech[-1]}")

print("\n=== 4. 提取每个站点洪水期间的流量数据 ===")
# 结果存储
results = {}  # {站点名：[(日期，ai_pred, mechan_pred, actual), ...]}

for site in SITE_ORDER:
    if site not in site_flood_ranges:
        print(f"警告：{site} 没有洪水记录，跳过")
        continue

    site_idx = SITE_INDEX[site]
    site_results = []

    # 收集该站点所有日期（洪水起始~结束的完整时间范围）
    all_dates_in_range = set()
    for start_str, end_str in site_flood_ranges[site]:
        start_date = datetime.strptime(start_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_str, '%Y-%m-%d')
        current = start_date
        while current <= end_date:
            all_dates_in_range.add(current.strftime('%Y-%m-%d'))
            current += timedelta(days=1)

    date_list = sorted(all_dates_in_range)
    print(f"  {site}: {len(site_flood_ranges[site])} 场洪水，共覆盖 {len(date_list)} 天")

    for date_str in date_list:
        ai_pred = None
        mech_pred = None
        actual = None

        # 在 AI 数据中查找
        if date_str in ai_time_to_idx:
            idx = ai_time_to_idx[date_str]
            # pred_len 索引为 0
            ai_pred = predicts_ai[idx, 0, site_idx, 0].item()
            actual = targets_ai[idx, 0, site_idx, 0].item()

        # 在机理数据中查找
        if date_str in mech_time_to_idx:
            idx = mech_time_to_idx[date_str]
            mech_pred = predicts_mech[idx, 0, site_idx, 0].item()
            if actual is None:  # 如果 AI 数据中没有，使用机理数据的实际值
                actual = targets_mech[idx, 0, site_idx, 0].item()

        if actual is not None:
            site_results.append((date_str, ai_pred, mech_pred, actual))
        # if round(actual_ai, 2) == round(actual_mech, 2):
        #     site_results.append((date_str, ai_pred, mech_pred, actual))

    results[site] = site_results
    print(f"  最终提取 {len(site_results)} 天数据（有流量记录的天数）")

print("\n=== 5. 计算精度指标 ===")
# 计算 1-MAPE，即 (1 - MAPE) * 100%
# MAPE = mean(|actual - predict| / |actual|)
def calculate_1_mape(actual, predict):
    if predict is None or actual is None or actual == 0:
        return None
    mape = abs(actual - predict) / abs(actual)
    return (1 - mape) * 100  # 以百分比表示

# 为每个站点计算精度
all_results = {}
for site, site_results in results.items():
    processed = []
    for date_str, ai_pred, mech_pred, actual in site_results:
        ai_acc = calculate_1_mape(actual, ai_pred)
        mech_acc = calculate_1_mape(actual, mech_pred)
        # 相比提升 = AI 精度 - 机理精度
        improvement = (ai_acc - mech_acc) if (ai_acc is not None and mech_acc is not None) else None

        processed.append({
            '日期': date_str,
            'AI 大模型预测流量 (m3/s)': ai_pred,
            '机理模型预测流量 (m3/s)': mech_pred,
            '实测流量 (m3/s)': actual,
            'AI 大模型精度 (%)': ai_acc,
            '机理模型精度 (%)': mech_acc,
            '相比提升 (%)': improvement
        })
    all_results[site] = processed

print("\n=== 6. 保存结果 ===")
# 保存到 Excel，每个站点一个 sheet
with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
    for site in SITE_ORDER:
        if site in all_results:
            df = pd.DataFrame(all_results[site])
            # 限制小数位数
            for col in ['AI 大模型预测流量 (m3/s)', '机理模型预测流量 (m3/s)', '实测流量 (m3/s)']:
                df[col] = df[col].round(2)
            for col in ['AI 大模型精度 (%)', '机理模型精度 (%)', '相比提升 (%)']:
                df[col] = df[col].round(2)
            df.to_excel(writer, sheet_name=site, index=False)
            print(f"已保存 {site}")

print(f"\n=== 完成！结果保存在 {OUTPUT_FILE} ===")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     

# 打印示例结果
print("\n=== 示例结果（构皮滩） ===")
if '构皮滩' in all_results and len(all_results['构皮滩']) > 0:
    df_sample = pd.DataFrame(all_results['构皮滩'])
    print(f"总行数：{len(df_sample)}")
    print(df_sample.to_string(index=False))
