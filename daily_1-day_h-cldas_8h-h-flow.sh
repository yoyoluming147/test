export CUDA_VISIBLE_DEVICES=6
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

python -u main.py \
    --data_path /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/daily_flow.npz \
    /home/maoganquan/leixifan/processed_data_daily/水电站插值数据.npz \
    /home/maoganquan/leixifan/processed_data_daily/水文站水位流量插值数据.npz \
    /home/maoganquan/leixifan/processed_data_daily/水位站水位插值数据.npz \
    /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/CLDAS_流域平均_split/CLDAS_grid_total.npy \
    /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/EC_网格_split/EC_grid_total.npy \
    /home/maoganquan/leixifan/processed_data_daily/EC_0.1_流域平均/ec_0.1_physical.npz \
    /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/rainfall_daily.npz \
    --adj_filename /home/maoganquan/leixifan/processed_data_daily/水电站点流向关系.csv \
    /home/maoganquan/leixifan/processed_data_daily/水文-水电对应关系.csv \
    /home/maoganquan/leixifan/processed_data_daily/水位-水电对应关系.csv \
    --EC_index 2 10 23 24 27 28 \
    --ERA5_index 1 2 3 9 12 13 14 \
    --dataset Hydropower \
    --data_type daily \
    --smooth 0 \
    --desc daily_d-EC_d-CLDAS_h-cldas_8h-flow-mixed-npz-full_1day_phase2 \
    --from_pretrained_model "/home/maoganquan/leixifan/wujiang_project/2026/20261029/logs_daily/2026-11-02 16:13:45_daily_d-EC_d-CLDAS_h-cldas_8h-flow-mixed-npz-full_1day_phase1_runpf_forecast/2026-11-02 16:13:45_daily_d-EC_d-CLDAS_h-cldas_8h-flow-mixed-npz-full_1day_phase1.pth" \
    --sample_len 7 \
    --predict_len 1 \
    --train_ratio 0.838 \
    --val_ratio 0.02 \
    --epoch 30 \
    --val_epoch 1 \
    --test_epoch 1 \
    --batch_size 16 \
    --lr 0.00001 \
    --causal 0 \
    --model gpt2 \
    --pretrain_folder_path /home/maoganquan/dongyujuan/modelscope/modelscope/hub/models/AI-ModelScope/gpt2 \
    --patience 50 \
    --ln_grad \
    --lora \
    --t_dim 64 \
    --node_emb_dim 64 \
    --node_embedding \
    --llm_layers 3 \
    --time_token \
    --dropout 0.05 \
    --trunc_k 64 \
    --weight_decay 0 \
    --task prediction \
    --sag_dim 128 \
    --sag_tokens 128 \
    --input_dim 1 \
    --output_dim 1 \
    --hydropower 0 \
    --hydropology 0 \
    --level 0 \
    --physical 0 \
    --EC_runoff 1 \
    --ERA5_runoff 1 \
    --node_normalize 0 \
    --token_rearrange 1 \
    --save_result \
    --rainfall 0 \
    --loss wmae \
    --peak_loss none \
    --flood_date_file /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/洪水日期.txt \
    --flood_oversample 1.0 \
    --use_hourly_cldas 1 \
    --hourly_cldas_start 0 \
    --hourly_cldas_end 8 \
    --hourly_cldas_path /home/maoganquan/wujiang_data/hourly_data/2016-2026_CLDAS_total_area_weighted.npz \
    --hourly_flow 1 \
    --hourly_flow_path /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/mixed_npz_full_hourly_flow_8h_2016_2026.npz \
    --hourly_sample_len 8
