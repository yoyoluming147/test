export CUDA_VISIBLE_DEVICES=7
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

python main.py \
    --data_path /home/maoganquan/leixifan/wujiang_project/data/2016-2025_data/流量-小时级.npz \
    /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/hydropower_daily.npz \
    /home/maoganquan/leixifan/processed_data_daily/水文站水位流量插值数据.npz \
    /home/maoganquan/leixifan/processed_data_daily/水位站水位插值数据.npz \
    /home/maoganquan/leixifan/wujiang_project/data/2016-2025_data/CLDAS_流域平均_split/CLDAS_grid_total.npy \
    /home/maoganquan/leixifan/wujiang_project/data/2016-2025_data/pangu_网格_split_tp/EC-pangu-mixed_grid_total.npy \
    /home/maoganquan/leixifan/processed_data_daily/EC_0.1_流域平均/ec_0.1_physical.npz \
    /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/rainfall_daily.npz \
    --adj_filename /home/maoganquan/leixifan/processed_data_daily/水电站点流向关系.csv \
    /home/maoganquan/leixifan/processed_data_daily/水文-水电对应关系.csv \
    /home/maoganquan/leixifan/processed_data_daily/水位-水电对应关系.csv \
    --EC_index 2 10 23 24 27 28 \
    --ERA5_index 1 2 3 9 12 13 14 \
    --dataset Hydropower \
    --data_type hourly \
    --smooth 1 \
    --desc hourly_flow_48-24 \
    --from_pretrained_model "" \
    --sample_len 48 \
    --predict_len 24 \
    --train_ratio 0.88 \
    --val_ratio 0.02 \
    --epoch 50 \
    --val_epoch 1 \
    --test_epoch 1 \
    --batch_size 64 \
    --lr 0.0001 \
    --causal 0 \
    --model gpt2 \
    --pretrain_folder_path /home/maoganquan/lvhaochen/modelscope/modelscope/hub/models/AI-ModelScope/gpt2 \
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
    --EC_runoff 0 \
    --ERA5_runoff 0 \
    --node_normalize 0 \
    --token_rearrange 1 \
    --save_result \
    --rainfall 0 \
    --loss mape_origin
    --peak_loss none \
    --flood_date_file /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/洪水日期.txt \
    --flood_oversample 0.0 \
    --use_hourly_cldas 0 \
    --hourly_cldas_start 0 \
    --hourly_cldas_end 8 \
    --hourly_cldas_path /home/maoganquan/wujiang_data/hourly_data/2016-2026_CLDAS_total_area_weighted.npz \
    --hourly_flow 0 \
    --hourly_flow_path /home/maoganquan/leixifan/wujiang_project/data/2016-2026_data/hourly_flow.npz \
    --hourly_sample_len 8



