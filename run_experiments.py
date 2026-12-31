#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
洪水峰值实验编排脚本
串行运行16个实验，每个实验完成后调用 process_flood_final.py 生成精度对比表格，
最后调用 compare_flood.py 汇总对比。
"""

import subprocess
import sys
import os
import time
import glob
from pathlib import Path

# ============================================================
# 路径配置
# ============================================================
STABLE_DIR = Path(__file__).parent.resolve()
LOG_ROOT = STABLE_DIR.parent / "logs"
FLOOD_DATE_FILE = STABLE_DIR.parent / "洪水日期.txt"
PROCESS_SCRIPT = STABLE_DIR / "process_flood_final.py"
COMPARE_SCRIPT = STABLE_DIR / "compare_flood.py"

# ============================================================
# 公共参数（所有实验共享）
# ============================================================
COMMON_ARGS = [
    "python", "main.py",
    "--data_path",
    "/home/maoganquan/lvhaochen/1.06yunxi_runoff_forecast_ttttttt-ec-moe/EC_new/流量-日级.npz",
    "/home/maoganquan/leixifan/processed_data_daily/水电站插值数据.npz",
    "/home/maoganquan/leixifan/processed_data_daily/水文站水位流量插值数据.npz",
    "/home/maoganquan/leixifan/processed_data_daily/水位站水位插值数据.npz",
    "/home/maoganquan/leixifan/wujiang_project/data/wujiang_CLDAS_daily/流域平均_split/CLDAS_grid_total.npy",
    "/home/maoganquan/lvhaochen/1.06yunxi_runoff_forecast_ttttttt-ec-moe/EC_new/网格_split_new/total_无东六索.npy",
    "/home/maoganquan/leixifan/processed_data_daily/EC_0.1_流域平均/ec_0.1_physical.npz",
    "/home/maoganquan/leixifan/wujiang_ERA5_EC_data_9-8点/修正后客户雨量.npz",
    "--adj_filename",
    "/home/maoganquan/leixifan/processed_data_daily/水电站点流向关系.csv",
    "/home/maoganquan/leixifan/processed_data_daily/水文-水电对应关系.csv",
    "/home/maoganquan/leixifan/processed_data_daily/水位-水电对应关系.csv",
    "--EC_index", "2", "10", "23", "24", "27", "28",
    "--ERA5_index", "1", "2", "3", "9", "12", "13", "14",
    "--dataset", "Hydropower",
    "--data_type", "daily",
    "--smooth", "0",
    "--sample_len", "7",
    "--predict_len", "1",
    "--train_ratio", "0.88",
    "--val_ratio", "0.02",
    "--epoch", "50",
    "--val_epoch", "1",
    "--test_epoch", "1",
    "--batch_size", "16",
    "--lr", "0.0001",
    "--causal", "0",
    "--model", "gpt2",
    "--pretrain_folder_path",
    "/home/maoganquan/yz/1.06yunxi_runoff_forecast_ttttttt-ec-moe/pretrained_models/gpt2",
    "--patience", "50",
    "--ln_grad",
    "--lora",
    "--t_dim", "64",
    "--node_emb_dim", "64",
    "--node_embedding",
    "--llm_layers", "3",
    "--time_token",
    "--dropout", "0.05",
    "--trunc_k", "64",
    "--weight_decay", "0",
    "--task", "prediction",
    "--sag_dim", "128",
    "--sag_tokens", "128",
    "--input_dim", "1",
    "--output_dim", "1",
    "--hydropower", "0",
    "--hydropology", "0",
    "--level", "0",
    "--physical", "0",
    "--EC_runoff", "1",
    "--ERA5_runoff", "1",
    "--node_normalize", "0",
    "--token_rearrange", "1",
    "--save_result",
    "--rainfall", "0",
]

# ============================================================
# 16组实验配置
# ============================================================
# 每个实验: (desc, loss, peak_loss, peak_threshold, peak_weight, flood_oversample)
EXPERIMENTS = [
    # --- A: 3个基线(对照组) ---
    ("exp01_tweedie_base",        "tweedie",  "none",        175, 3.0, 0.0),
    ("exp02_wmae_base",           "wmae",     "none",        175, 3.0, 0.0),
    ("exp03_wmape_base",          "wmape",    "none",        175, 3.0, 0.0),

    # --- B: 基础损失 + 过采样(5x) ---
    ("exp04_tweedie_os5",         "tweedie",  "none",        175, 3.0, 5.0),
    ("exp05_wmae_os5",            "wmae",     "none",        175, 3.0, 5.0),
    ("exp06_wmape_os5",           "wmape",    "none",        175, 3.0, 5.0),
    ("exp07_hydro_os5",           "hydro",    "none",        175, 3.0, 5.0),

    # --- C: 基础损失 + flood_aware + 过采样 ---
    ("exp08_tweedie_fa_pw3_os5",  "tweedie",  "flood_aware", 175, 3.0, 5.0),
    ("exp09_wmae_fa_pw3_os5",     "wmae",     "flood_aware", 175, 3.0, 5.0),
    ("exp10_wmape_fa_pw3_os5",    "wmape",    "flood_aware", 175, 3.0, 5.0),
    ("exp11_hydro_fa_pw3_os5",    "hydro",    "flood_aware", 175, 3.0, 5.0),

    # --- D: Tweedie + 不同peak_loss + 过采样 ---
    ("exp12_tweedie_focal_os5",   "tweedie",  "focal",       175, 3.0, 5.0),
    ("exp13_tweedie_mape_os5",    "tweedie",  "mape",        175, 3.0, 5.0),
    ("exp14_tweedie_smoothl1_os5","tweedie",  "smoothl1",    175, 3.0, 5.0),

    # --- E: 调参(threshold/peak_weight/oversample变化) ---
    ("exp15_tweedie_fa_pw5_os5",  "tweedie",  "flood_aware", 175, 5.0, 5.0),
    ("exp16_tweedie_fa_pw3_th150","tweedie",  "flood_aware", 150, 3.0, 5.0),
]

# ============================================================
# 工具函数
# ============================================================

def find_log_dir(desc, known_dirs):
    """在 LOG_ROOT 中查找最新的匹配 desc 的日志目录"""
    pattern = str(LOG_ROOT / f"*_{desc}_runpf_forecast")
    matches = glob.glob(pattern)
    new_dirs = [d for d in matches if d not in known_dirs]
    if new_dirs:
        # 返回最新的
        return max(new_dirs, key=os.path.getmtime)
    if matches:
        return max(matches, key=os.path.getmtime)
    return None


def run_experiment(idx, desc, loss, peak_loss, peak_threshold, peak_weight, flood_oversample):
    """运行单个实验"""
    print(f"\n{'='*70}")
    print(f"实验 {idx+1}/16: {desc}")
    print(f"  loss={loss}, peak_loss={peak_loss}, peak_threshold={peak_threshold}, "
          f"peak_weight={peak_weight}, flood_oversample={flood_oversample}")
    print(f"{'='*70}")

    # 构建命令
    cmd = list(COMMON_ARGS)
    cmd += ["--desc", desc]
    cmd += ["--loss", loss]
    cmd += ["--peak_loss", peak_loss]
    cmd += ["--peak_threshold", str(peak_threshold)]
    cmd += ["--peak_weight", str(peak_weight)]
    if flood_oversample > 0:
        cmd += ["--flood_oversample", str(flood_oversample)]
        cmd += ["--flood_date_file", str(FLOOD_DATE_FILE)]

    # 记录已有日志目录
    known_dirs = set(glob.glob(str(LOG_ROOT / f"*_{desc}_runpf_forecast")))

    start_time = time.time()
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # 运行训练
    result = subprocess.run(cmd, cwd=str(STABLE_DIR))

    elapsed = time.time() - start_time
    print(f"训练耗时: {elapsed/60:.1f} 分钟 (返回码: {result.returncode})")

    if result.returncode != 0:
        print(f"警告: 实验 {desc} 训练失败，跳过精度处理")
        return False

    # 查找日志目录
    log_dir = find_log_dir(desc, known_dirs)
    if log_dir is None:
        print(f"错误: 找不到日志目录 for {desc}")
        return False

    print(f"日志目录: {log_dir}")

    # 运行 process_flood_final.py
    process_cmd = [
        "python", str(PROCESS_SCRIPT),
        "--log_dir", log_dir,
        "--output_name", desc,
    ]
    print(f"运行精度处理: {' '.join(process_cmd)}")
    proc_result = subprocess.run(process_cmd, cwd=str(STABLE_DIR))

    if proc_result.returncode != 0:
        print(f"警告: 精度处理失败 for {desc}")
        return False

    print(f"实验 {desc} 完成!")
    return True


def main():
    print("=" * 70)
    print("洪水峰值实验编排 - 共16个实验")
    print(f"稳定目录: {STABLE_DIR}")
    print(f"日志目录: {LOG_ROOT}")
    print(f"洪水日期: {FLOOD_DATE_FILE}")
    print("=" * 70)

    total_start = time.time()
    results = []

    for idx, (desc, loss, peak_loss, pt, pw, fo) in enumerate(EXPERIMENTS):
        success = run_experiment(idx, desc, loss, peak_loss, pt, pw, fo)
        results.append((desc, success))

    total_elapsed = time.time() - total_start
    print(f"\n{'='*70}")
    print(f"全部实验完成! 总耗时: {total_elapsed/3600:.1f} 小时")
    print(f"{'='*70}")

    # 打印结果摘要
    print("\n实验结果摘要:")
    for desc, success in results:
        status = "成功" if success else "失败"
        print(f"  {desc}: {status}")

    # 运行 compare_flood.py
    print(f"\n{'='*70}")
    print("运行 compare_flood.py 汇总对比...")
    print(f"{'='*70}")
    compare_result = subprocess.run(
        ["python", str(COMPARE_SCRIPT)],
        cwd=str(STABLE_DIR)
    )

    if compare_result.returncode != 0:
        print("警告: compare_flood.py 执行失败")
    else:
        print("compare_flood.py 执行完成!")


if __name__ == "__main__":
    main()
