import numpy as np
import pandas as pd
import torch
import torch.utils.data
from data.data_tools import get_freq, generatetimestamp, generate_sample_by_sliding_window, calculate_mean_std
from data.filter import smooth_process_summary
from data.scaler import StandardScaler, Station_StandardScaler, MinMaxScaler
from data.flood_sampler import parse_flood_dates, build_flood_date_set, compute_flood_weights, create_flood_sampler
from utils.utils import get_randmask, get_block_mask
from utils.time_tools import find_common_time_range_simple, get_mask_data


class HydropowerDataset(torch.utils.data.Dataset):

    history: torch.Tensor  # (B,sample_len,node_num,features)
    target: torch.Tensor  # (B,(sample_len)+predict_len,node_num,features)
    hydropower_X: torch.Tensor  # 水电站数据
    hydrology_x: torch.Tensor  # 水文站数据
    level_x: torch.Tensor  # 水位站数据
    rainfall_x: torch.Tensor  # 雨量站数据
    rainfall_y: torch.Tensor  # 雨量站数据
    climate_x: torch.Tensor  # 气候数据
    timestamp: torch.Tensor  # (B,sample_len*2, 4 ) 12(months) + 31(day) + 7(week) + 24(day)
    cond_mask: torch.Tensor  # (B,sample_len,node_num)
    ob_mask: torch.Tensor  # (B,sample_len,node_num)

    def __init__(self, history, target, physical_x, physical_y, hydropower_x, hydrology_x, level_x, rainfall_x, rainfall_y, grid_data_x_list, grid_data_x_list_ec, timestamp, cond_mask, ob_mask, training=False, data_type='daily', hourly_cldas_x=None, hourly_x=None, hourly_te=None) -> None:
        
        self.history = history
        self.target = target
        self.physical_x = physical_x
        self.physical_y = physical_y
        self.hydropower_x = hydropower_x
        self.hydrology_x = hydrology_x
        self.level_x = level_x
        self.rainfall_x = rainfall_x
        self.rainfall_y = rainfall_y
        self.grid_data_x_list = grid_data_x_list
        self.grid_data_x_list_ec = grid_data_x_list_ec
        self.timestamp = timestamp
        self.cond_mask = cond_mask
        self.ob_mask = ob_mask
        self.training = training
        self.data_type = data_type
        self.hourly_cldas_x = hourly_cldas_x
        self.hourly_x = hourly_x
        self.hourly_te = hourly_te

    def __len__(self):

        return self.history.shape[0]
    
    def __getitem__(self, index): 
        if self.data_type == 'hourly':
            index_ec = index // 24
            day_len = self.physical_x.shape[0]
            if self.grid_data_x_list_ec:
                day_len = min(day_len, self.grid_data_x_list_ec[0].shape[0])
            if index_ec == day_len:
                index_ec = index_ec - 1
        elif self.data_type == 'daily':
               index_ec = index
        else:
            raise Exception('data_type error!')

        self.grid_data_x_list_index = [arr[index] for arr in self.grid_data_x_list]
        self.grid_data_x_list_index_ec = [arr[index_ec] for arr in self.grid_data_x_list_ec]
        self.physical_x_index = self.physical_x[index_ec]
        self.physical_y_index = self.physical_y[index_ec]
        
        # if self.hourly_x is not None:
        #     hourly_x_item = self.hourly_x[index]
        #     hourly_te_item = self.hourly_te[index]
        # else:
        #     hourly_x_item = None
        #     hourly_te_item = None

        return (self.history[index], self.target[index], self.physical_x_index, self.physical_y_index, \
                self.hydropower_x[index], self.hydrology_x[index], self.level_x[index], self.rainfall_x[index], self.rainfall_y[index], self.grid_data_x_list_index, \
                self.grid_data_x_list_index_ec, self.timestamp[index], self.cond_mask[index], self.ob_mask[index],
                self.hourly_cldas_x[index] if self.hourly_cldas_x is not None else torch.zeros(0),
                self.hourly_x[index], self.hourly_te[index])


class HydropowerProvider():
    node_num : int
    features : int
    data  : torch.Tensor #(T, node_num,features)
    timestamp: torch.Tensor #(T,sample_len+predict_len, 5 ) 12(months) + 31(day) + 7(week) + 24(hours) +60(minutes)
    mask:torch.Tensor #(T, node_num,features) 
    mask_eval:torch.Tensor #(T, node_num,features) position for evaluate, mask_eval&mask=mask

    def __init__(self, args) -> None:
        super().__init__()
        self.args = args
        self.dataset = args.dataset
        data_path = args.data_path
        adj_path = args.adj_filename
        node_shuffle_seed = args.node_shuffle_seed
        self.ec_sample_len = 10
        self.flood_sampler = None

        [self.interval_flow_data, self.hydropower_data, self.hydrology_data, self.level_data, self.rainfall_data, self.grid_data_list, self.grid_data_list_ec, self.physical_data], \
        [self.hydrology_hydropower, self.level_hydropower], \
        self.grid_node_list, self.grid_node_list_ec, self.node_num, self.features, self.adj_mx, self.distance_mx, \
        self.timestamp, self.mask, self.mask_eval, self.time = self.read_data(data_path, adj_path)
        
        # 检查所有数据的时间维度是否一致
        T_interval_flow = self.interval_flow_data.shape[0]
        T_hydropower = self.hydropower_data.shape[0]
        T_hydrology = self.hydrology_data.shape[0]
        T_level = self.level_data.shape[0]
        T_physical_data = self.physical_data.shape[0]
        T_grid_data = T_interval_flow
        if self.grid_data_list:
           T_grid_data = self.grid_data_list[0].shape[0]
        T_grid_data_ec = T_interval_flow
        if self.grid_data_list_ec:
           T_grid_data_ec =  self.grid_data_list_ec[0].shape[0]
        if not (T_interval_flow == T_hydropower == T_hydrology == T_level == T_grid_data):
            raise ValueError("时间维度不一致: 区间流量数据长度={}, 水电站数据长度={}, 水文站数据长度={}, 水位站数据长度={},\
                            ERA5数据长度={}".format(
                T_interval_flow, T_hydropower, T_hydrology, T_level, T_physical_data, T_grid_data))
                
        if not (T_grid_data_ec== T_interval_flow or T_grid_data_ec== T_interval_flow//24):
            raise ValueError("时间维度不一致: 区间流量数据长度={}, EC数据长度={}".format(
                T_interval_flow, T_grid_data_ec))

        self.N_hydropower = self.hydropower_data.shape[1]

        if node_shuffle_seed is not None:
            rdm = np.random.RandomState(node_shuffle_seed)
            idx = np.arange(self.node_num)
            rdm.shuffle(idx)
            idx = torch.from_numpy(idx)
            self.data = self.data[:,idx,:]
            self.adj_mx = self.adj_mx[idx,:][:,idx]
            
            
    def read_data(self, data_path,  adj_path = None ) -> None:
        # 分别读取区间流量、水电站、水文站、水位站、ERA5、EC、机理数据  (T,N,F)
        common_time = self.read_common_time(data_path)
        print(common_time[0], common_time[1])
        interval_flow_data = np.load(data_path[0])['data'][:]
        time_data = np.load(data_path[0], allow_pickle=True)[self.interval_time_name][:]

        interval_flow_data = get_mask_data(interval_flow_data, time_data, common_time[0], common_time[1])
        time_data = get_mask_data(time_data, time_data, common_time[0], common_time[1])

        if self.args.data_type == 'hourly' and self.args.smooth:
            interval_flow_data = smooth_process_summary(interval_flow_data)
        interval_flow_data = torch.from_numpy(interval_flow_data)
        T_interval_flow =  interval_flow_data.shape[0]

        if self.args.hydropower:
            hydropower_data = np.load(data_path[1])['data']
            hydropower_data = get_mask_data(hydropower_data, self.hydropower_time, common_time[0], common_time[1])
            hydropower_data = torch.from_numpy(hydropower_data)
        else:
            hydropower_data = torch.zeros(T_interval_flow,1,1)

        if self.args.hydropology:
            hydrology_data = np.load(data_path[2])['data']
            hydrology_data = get_mask_data(hydrology_data, self.hydrology_time, common_time[0], common_time[1])
            hydrology_data = torch.from_numpy(hydrology_data)
        else:
            hydrology_data = torch.zeros(T_interval_flow,1,1)

        if self.args.level:
            level_data = np.load(data_path[3])['data']
            level_data = get_mask_data(level_data, self.level_time, common_time[0], common_time[1])
            level_data = torch.from_numpy(level_data)
        else:
            level_data = torch.zeros(T_interval_flow,1,1)
    
        if self.args.ERA5_runoff:
            grid_data = np.load((data_path[4]), allow_pickle=True)
            grid_data_list = []
            for data in grid_data:
                sub_grid_data = np.load(data)['data']
                sub_grid_data = get_mask_data(sub_grid_data, self.grid_data_time, common_time[0], common_time[1])
                sub_grid_data = torch.from_numpy(sub_grid_data)
                grid_data_list.append(sub_grid_data)
            grid_node_list = []
            for idx in range(len(grid_data_list)):
                node_num = grid_data_list[idx].shape[1]
                grid_node_list.append(node_num)
                
        else:
            grid_data_list = []
            grid_node_list = []

        if self.args.EC_runoff:
            grid_data_ec = np.load((data_path[5]), allow_pickle=True)
            grid_data_list_ec = []
            for data in grid_data_ec:
                sub_grid_data_ec = np.nan_to_num(np.load(data)['data'][:], nan=0.0)
                sub_grid_data_ec = get_mask_data(sub_grid_data_ec, self.grid_data_ec_time, common_time[0], common_time[1])
                sub_grid_data_ec = torch.from_numpy(sub_grid_data_ec)
                grid_data_list_ec.append(sub_grid_data_ec)
            self.ec_sample_len = sub_grid_data_ec.shape[2]
            grid_node_list_ec = []
            for idx in range(len(grid_data_list_ec)):
                node_num = grid_data_list_ec[idx].shape[1]
                grid_node_list_ec.append(node_num)
        else:
            grid_data_list_ec = []
            grid_node_list_ec = []

        if self.args.physical:
            physical_data = np.load(data_path[6])['data']
            physical_data = get_mask_data(physical_data, self.physical_time, common_time[0], common_time[1])
            physical_data = torch.from_numpy(physical_data)
        else:
            physical_data= torch.zeros(T_interval_flow,1,1,1)

        self.hydropower_hydropower_mapping = list(range(hydropower_data.shape[1]))

        self.hydroplogy_hydropower_mapping = []
        if self.args.hydropology:
            hydroplogy_hydropower = pd.read_csv(adj_path[1], encoding='gbk')
            hydroplogy_hydropower = hydroplogy_hydropower.sort_values(by=hydroplogy_hydropower.columns[1])
            self.hydroplogy_hydropower_mapping = hydroplogy_hydropower[hydroplogy_hydropower.columns[3]].tolist()
        
        self.level_hydropower_mapping = []
        if self.args.level:
            level_hydropower = pd.read_csv(adj_path[2], encoding='gbk')
            level_hydropower = level_hydropower.sort_values(by=level_hydropower.columns[1])
            self.level_hydropower_mapping = level_hydropower[level_hydropower.columns[3]].tolist()
        
        T, node_num, features = interval_flow_data.shape
        
        adj_mx = np.eye(node_num)  # 互不相连的邻接矩阵
        distance_mx = np.eye(node_num)

        start_time, freq = get_freq(time_data)
        if freq !="1d":
            freq="1h"
        timestamp = generatetimestamp(start=start_time, periods=T, freq=freq)

        if self.args.rainfall:
            rainfall_data = np.load(data_path[7])['data']
            rainfall_data = get_mask_data(rainfall_data, self.rainfall_time, common_time[0], common_time[1])
            rainfall_data = torch.from_numpy(rainfall_data)
        else:
            rainfall_data = torch.zeros(T_interval_flow,1,1)

        # ---- 加载小时级CLDAS(预测当天0-7点实时气象) ----
        self.hourly_cldas_per_basin = []
        self.hourly_cldas_time = None
        self.hourly_cldas_date_map = {}
        self.hourly_cldas_n_features = 0
        if getattr(self.args, 'use_hourly_cldas', False):
            self.hourly_cldas_per_basin, self.hourly_cldas_time, self.hourly_cldas_date_map, self.hourly_cldas_n_features = \
                self._read_hourly_cldas(common_time)

        # ---- 加载小时级区间流量(昨日最后N小时, 预测前一日) ----
        if self.args.hourly_flow:
            hourly_npz = np.load(self.args.hourly_flow_path, allow_pickle=True)
            hourly_raw = hourly_npz['data'][:]
            hourly_times = hourly_npz['times'][:]
            hourly_len = self.args.hourly_sample_len

            hourly_first8 = get_mask_data(hourly_raw, hourly_times, common_time[0], common_time[1])
            hourly_first8 = torch.from_numpy(hourly_first8)

            hourly_te_list = torch.zeros(T, 1, 5)
            for d in range(T):
                date_str = str(time_data[d])[:10]
                dt = pd.to_datetime(date_str)
                hourly_te_list[d, 0] = torch.tensor(
                    [dt.month, dt.day, dt.weekday(), hourly_len - 1, 0]
                )

            self.hourly_first8 = hourly_first8.cuda()
            self.hourly_te = hourly_te_list.cuda()
        else:
            self.hourly_first8 = torch.zeros(T, self.args.hourly_sample_len, node_num, features).cuda()
            self.hourly_te = torch.zeros(T, 1, 5).cuda()


        return [interval_flow_data, hydropower_data, hydrology_data, level_data, rainfall_data, grid_data_list, grid_data_list_ec, physical_data], \
                [self.hydroplogy_hydropower_mapping, self.level_hydropower_mapping], \
                    grid_node_list, grid_node_list_ec, node_num, features, adj_mx, distance_mx, \
                     timestamp, torch.ones_like(interval_flow_data), torch.ones_like(interval_flow_data), time_data
    

    def read_common_time(self, data_path):
        interval_flow_tmp = np.load(data_path[0], allow_pickle=True)
        if "times" in interval_flow_tmp.files:
            time_name = "times"
        else:
            time_name = "time"
        self.interval_time_name = time_name
        self.interval_flow_time = interval_flow_tmp[time_name].astype(object)

        all_time = [self.interval_flow_time]

        if self.args.hydropower:
            hydropower_tmp = np.load(data_path[1], allow_pickle=True)
            if "times" in hydropower_tmp.files:
                time_name = "times"
            else:
                time_name = "time"
            self.hydropower_time = hydropower_tmp[time_name]
            all_time.append(self.hydropower_time)
        else:
            self.hydropower_time = None

        if self.args.hydropology:
            hydrology_tmp = np.load(data_path[2], allow_pickle=True)
            if "times" in hydrology_tmp.files:
                time_name = "times"
            else:
                time_name = "time"
            self.hydrology_time = hydrology_tmp[time_name]
            all_time.append(self.hydrology_time)
        else:
            self.hydrology_time = None
        
        if self.args.level:
            level_tmp = np.load(data_path[3], allow_pickle=True)
            if "times" in level_tmp.files:
                time_name = "times"
            else:
                time_name = "time"
            self.level_time = level_tmp[time_name]
            all_time.append(self.level_time)
        else:
            self.level_time = None
    
        if self.args.ERA5_runoff:
            grid_data = np.load((data_path[4]), allow_pickle=True)
            data = grid_data[0]
            self.grid_data_time = np.load(data, allow_pickle=True)['time']
            all_time.append(self.grid_data_time)
                
        else:
            self.grid_data_time = None

        if self.args.EC_runoff:
            grid_data_ec = np.load((data_path[5]), allow_pickle=True)
            data = grid_data_ec[0]
            self.grid_data_ec_time = np.load(data, allow_pickle=True)['time'].astype(object)
            all_time.append(self.grid_data_ec_time)
        else:
            self.grid_data_ec_time = None

        if self.args.physical:
            self.physical_time = np.load(data_path[6], allow_pickle=True)['time'].astype(object)
            all_time.append(self.physical_time)
        else:
            self.physical_time= None

        if self.args.rainfall:
            self.rainfall_time = np.load(data_path[7], allow_pickle=True)['time'].astype(object)
            all_time.append(self.rainfall_time)
        else:
            self.rainfall_time= None

        common_time = find_common_time_range_simple(all_time)
        return common_time

    def _read_hourly_cldas(self, common_time):
        """
        加载小时级CLDAS数据(预测当天0-7点实时气象)。
        返回: per_basin_features (list of 9 tensors, each (T_hours, n_features))
        以及 hourly_time (T_hours,) 日期时间字符串数组
        """
        # 变量索引: 7个特征 + 1降水 = 8个
        cldas_feat_indices = list(self.args.ERA5_index)  # [1,2,3,9,12,13,14]
        cldas_tp_idx = -1  # NRT_precip1h
        all_indices = cldas_feat_indices + [cldas_tp_idx]  # 8个变量
        n_features = len(all_indices)

        # 加载预处理好的小时CLDAS流域平均数据，注意将tp放在最后一个特征
        data = np.load(self.args.hourly_cldas_path, allow_pickle=True)
        hourly_data = data['data'][:, :, all_indices]  # (T_total, 9, 8)
        hourly_time = data['time']   # (T_total,)
        n_station = hourly_data.shape[1]

        # 按common_time过滤
        start_date = common_time[0]
        end_date = common_time[1]
        mask = (hourly_time >= start_date) & (hourly_time < end_date)
        # 找到第一个满足条件的索引, 向前保留一些余量(用于窗口提取)
        first_valid = np.where(mask)[0][0] if mask.any() else 0
        last_valid = np.where(mask)[0][-1] if mask.any() else len(hourly_time)-1
        # 扩展范围以确保能提取预测当天的CLDAS窗口
        margin = abs(min(0, self.args.hourly_cldas_start)) + abs(max(0, self.args.hourly_cldas_end)) + 24
        extract_start = max(0, first_valid - margin)
        extract_end = min(len(hourly_time), last_valid + margin + 1)
        hourly_data = hourly_data[extract_start:extract_end]
        hourly_time = hourly_time[extract_start:extract_end]

        print(f"[HourlyCLDAS] 过滤后: data={hourly_data.shape}, time={hourly_time[0]}~{hourly_time[-1]}")

        # 构建日期→小时索引映射(每天0:00的索引)
        date_to_hour0 = {}
        for h_idx, h_time in enumerate(hourly_time):
            date_str = str(h_time)[:10]
            if date_str not in date_to_hour0:
                date_to_hour0[date_str] = h_idx

        # 按站点拆分
        per_basin_data = []
        for b_idx in range(n_station):
            per_basin_data.append(torch.from_numpy(hourly_data[:, b_idx, :].astype(np.float32)))

        return per_basin_data, hourly_time, date_to_hour0, n_features


    def _create_hourly_cldas_samples(self, per_basin_data, date_to_hour0, time_data,
                                     train_range, val_range, test_range, scaler=None):
        """
        为每个日级样本提取预测当天的CLDAS窗口。
        返回: (train_x, val_x, test_x) 每个形状 (n_samples, 9_basins, n_hours*n_features)
        以及 scaler
        """
        n_hours = self.args.hourly_cldas_end - self.args.hourly_cldas_start
        n_features = per_basin_data[0].shape[1]
        sample_len = self.args.sample_len
        n_basins = len(per_basin_data)

        def extract_samples(range_start, range_end):
            samples = []
            for i in range(range_start, range_end - sample_len):
                # 预测天在日级数据中的索引
                pred_day_idx = i + sample_len
                if pred_day_idx >= len(time_data):
                    break
                pred_date = str(time_data[pred_day_idx])[:10]
                if pred_date not in date_to_hour0:
                    # 没有对应的小时CLDAS数据, 用0填充
                    samples.append(torch.zeros(n_basins, n_hours * n_features))
                    continue
                hour0_idx = date_to_hour0[pred_date]
                start_idx = hour0_idx + self.args.hourly_cldas_start
                end_idx = hour0_idx + self.args.hourly_cldas_end
                # 检查边界
                if start_idx < 0 or end_idx > per_basin_data[0].shape[0]:
                    samples.append(torch.zeros(n_basins, n_hours * n_features))
                    continue
                # 提取 (n_hours, n_features) per basin → (n_basins, n_hours*n_features)
                basin_vecs = []
                for b_idx in range(n_basins):
                    vec = per_basin_data[b_idx][start_idx:end_idx, :]  # (n_hours, n_features)
                    vec = vec.reshape(-1)  # (n_hours * n_features,)
                    basin_vecs.append(vec)
                samples.append(torch.stack(basin_vecs))  # (n_basins, n_hours*n_features)
            if not samples:
                return torch.zeros(0, n_basins, n_hours * n_features)
            return torch.stack(samples)  # (n_samples, n_basins, n_hours*n_features)

        train_x = extract_samples(train_range[0], train_range[1])
        val_x = extract_samples(val_range[0], val_range[1])
        test_x = extract_samples(test_range[0], test_range[1])

        # 标准化(用训练集统计量)
        if scaler is None and train_x.shape[0] > 0:
            dim = train_x.shape[-1]
            mean = [train_x[..., d].mean() for d in range(dim)]
            std = [train_x[..., d].std() for d in range(dim)]
            std = [s if s > 1e-6 else 1.0 for s in std]  # 防止除0
            scaler = StandardScaler(mean, std)

        if scaler is not None:
            train_x = scaler.transform(train_x)
            val_x = scaler.transform(val_x)
            test_x = scaler.transform(test_x)

        return train_x, val_x, test_x, scaler


    def getdataset(self, sclaer=None):
        sample_len= self.args.sample_len
        output_len = self.args.predict_len
        window_size = self.args.sample_len + self.args.predict_len
        input_dim = self.args.input_dim
        output_dim = self.args.output_dim
        train_ratio = self.args.train_ratio
        val_ratio = self.args.val_ratio
        target_strategy = self.args.target_strategy
        few_shot = self.args.few_shot
        node_normalize = self.args.node_normalize

        if self.args.data_type == 'hourly':
            sample_len_ec = sample_len // 24
            output_len_ec = output_len // 24
            window_size_ec = window_size // 24
        elif self.args.data_type == 'daily':
            sample_len_ec = sample_len
            output_len_ec = output_len
            window_size_ec = window_size
        else:
            raise Exception('data_type error!')

        # 处理水电站数据
        hydropower_train_x, _, \
        hydropower_val_x, _, \
        hydropower_test_x, _ = self.sliding_window(
            self.hydropower_data.cuda(),
            sample_len, output_len, window_size,
            4, 4,
            train_ratio, val_ratio
        )

        # 处理水文站数据
        hydrology_train_x, _, \
        hydrology_val_x, _, \
        hydrology_test_x, _ = self.sliding_window(
            self.hydrology_data.cuda(), 
            sample_len, output_len, window_size,
            2, 2,
            train_ratio, val_ratio
        )

        # 处理水位站数据 
        level_train_x, _, \
        level_val_x, _, \
        level_test_x, _ = self.sliding_window(
            self.level_data.cuda(),
            sample_len, output_len, window_size,
            1, 1,
            train_ratio, val_ratio
        )

        # 处理雨量站数据
        rainfall_train_x, rainfall_train_y, \
        rainfall_val_x, rainfall_val_y, \
        rainfall_test_x, rainfall_test_y = self.sliding_window(
            self.rainfall_data.cuda(),
            sample_len, output_len, window_size,
            1, 1,
            train_ratio, val_ratio
        )

        # 处理物理数据
        physical_train_x, physical_train_y, \
        physical_val_x, physical_val_y, \
        physical_test_x, physical_test_y = self.sliding_window_physical(
            self.physical_data,
            sample_len_ec, output_len_ec, window_size_ec,
            4, 4,
            train_ratio, val_ratio
        )

        # 处理ERA5数据
        grid_train_x_list = []
        grid_val_x_list = []
        grid_test_x_list = []
        for idx in range(len(self.grid_data_list)):
            if idx % 2 == 0:
                grid_train_x, _, \
                grid_val_x, _, \
                grid_test_x, _ = self.sliding_window(
                    self.grid_data_list[idx][..., self.args.ERA5_index], 
                    sample_len, output_len, window_size,
                    self.args.grid_feature_dim_kv, self.args.grid_feature_dim_kv,
                    train_ratio, val_ratio
                )
                grid_train_x_list.append(grid_train_x)
                grid_val_x_list.append(grid_val_x)
                grid_test_x_list.append(grid_test_x)
            else:
                grid_train_x, _, \
                grid_val_x, _, \
                grid_test_x, _ = self.sliding_window(
                    self.grid_data_list[idx],
                    sample_len, output_len, window_size,
                    1, 1,
                    train_ratio, val_ratio
                )
                grid_train_x_list.append(grid_train_x)
                grid_val_x_list.append(grid_val_x)
                grid_test_x_list.append(grid_test_x)

        # 处理EC预报数据
        grid_train_x_list_ec = []
        grid_val_x_list_ec = []
        grid_test_x_list_ec = []
        for idx in range(len(self.grid_data_list_ec)):
            if idx % 2 == 0:
                grid_train_x_ec, _, \
                grid_val_x_ec, _, \
                grid_test_x_ec, _ = self.sliding_window(
                    self.grid_data_list_ec[idx][..., self.args.EC_index],
                    sample_len_ec, output_len_ec, window_size_ec,
                    self.args.grid_feature_dim_kv_ec, self.args.grid_feature_dim_kv_ec,
                    train_ratio, val_ratio, if_ec=False
                )
                grid_train_x_list_ec.append(grid_train_x_ec)
                grid_val_x_list_ec.append(grid_val_x_ec)
                grid_test_x_list_ec.append(grid_test_x_ec)
            else:
                grid_train_x_ec, _, \
                grid_val_x_ec, _, \
                grid_test_x_ec, _ = self.sliding_window(
                    self.grid_data_list_ec[idx],
                    sample_len_ec, output_len_ec, window_size_ec,
                    1, 1,
                    train_ratio, val_ratio, if_ec=False
                )
                grid_train_x_list_ec.append(grid_train_x_ec)
                grid_val_x_list_ec.append(grid_val_x_ec)
                grid_test_x_list_ec.append(grid_test_x_ec)
        # 处理区间流量数据，将水电站数据、水文站、水位站、雨量站、气候数据合并
        self.data = self.interval_flow_data.float().cuda()

        self.timestamp = self.timestamp.cuda()
        self.mask = self.mask.float().cuda()
        self.mask_eval = self.mask_eval.float().cuda()

        all_len = self.data.shape[0]
        train_len = int(all_len * train_ratio)
        val_len = int(all_len * val_ratio)

        train_range = [0,int(train_len * few_shot)]
        val_range = [train_len, train_len+val_len]
        test_range = [train_len+val_len, all_len]

        scaler_mask = self.mask[train_range[0]:train_range[1]]!=0
        scaler_data = self.data[train_range[0]:train_range[1]]

        # ---- 创建小时级CLDAS样本 ----
        hourly_cldas_train_x = None
        hourly_cldas_val_x = None
        hourly_cldas_test_x = None
        if getattr(self.args, 'use_hourly_cldas', False):
            hourly_cldas_train_x, hourly_cldas_val_x, hourly_cldas_test_x, _ = \
                self._create_hourly_cldas_samples(
                    self.hourly_cldas_per_basin, self.hourly_cldas_date_map, self.time,
                    train_range, val_range, test_range)

        if node_normalize:
            mean, std = calculate_mean_std(scaler_data, scaler_mask)
            self.scaler = self.getscalerclass_station()(mean, std)
        else:
            dim = scaler_data.shape[-1]
            mean = [scaler_data[...,i:i+1][scaler_mask[...,i:i+1]].mean() for i in range(dim)]
            std = [scaler_data[...,i:i+1][scaler_mask[...,i:i+1]].std() for i in range(dim)]
            self.scaler = self.getscalerclass()(mean, std)
        if sclaer:
            self.scaler = sclaer

        # ---- 小时级流量 scaler ----
        train_hourly_raw = self.hourly_first8[train_range[0]+sample_len : train_range[1]-output_len+1]
        dim_h = train_hourly_raw.shape[-1]
        mean_h = [train_hourly_raw[..., i:i+1].mean() for i in range(dim_h)]
        std_h = [train_hourly_raw[..., i:i+1].std() for i in range(dim_h)]
        self.hourly_scaler = self.getscalerclass()(mean_h, std_h)

        train_data = self.data[train_range[0]:train_range[1]]
        train_te = self.timestamp[train_range[0]:train_range[1]]
        train_mask, train_mask_eval = self.mask[train_range[0]:train_range[1]], self.mask_eval[train_range[0]:train_range[1]]
        train_sample = generate_sample_by_sliding_window(train_data, sample_len=window_size)
        train_x, train_y = train_sample[:,:sample_len,...][...,:input_dim],  train_sample[:,-output_len:,...][...,-output_dim:]
        train_x = self.scaler.transform(train_x)
        train_te = generate_sample_by_sliding_window(train_te, sample_len=window_size)
        train_ob_mask = generate_sample_by_sliding_window(train_mask, sample_len=window_size)[...,:input_dim]
        if target_strategy=='random':
            train_cond_mask = get_randmask(train_ob_mask[:,:sample_len],0,1).cuda()[...,:input_dim]
        else :
            train_len = train_ob_mask.shape[0]
            train_cond_mask = torch.concat([get_block_mask(train_ob_mask[i,:sample_len].cpu(), target_strategy='hybrid',min_seq=3, max_seq=12).cuda().unsqueeze(0) for i in range(train_len)])[...,:input_dim]
        
        train_hourly = self.hourly_scaler.transform(
            self.hourly_first8[train_range[0]+sample_len : train_range[1]-output_len+1]
        )
        train_hourly_te = self.hourly_te[train_range[0]+sample_len : train_range[1]-output_len+1]

        assert train_hourly.shape[0] == train_x.shape[0], \
            f"hourly train samples {train_hourly.shape[0]} != daily {train_x.shape[0]}"

        train_dataset = HydropowerDataset(
            history=train_x,
            target=train_y,
            physical_x = physical_train_x,
            physical_y = physical_train_y,
            hydropower_x=hydropower_train_x,
            hydrology_x=hydrology_train_x,
            level_x=level_train_x,
            rainfall_x=rainfall_train_x,
            rainfall_y=rainfall_train_y,
            grid_data_x_list = grid_train_x_list,
            grid_data_x_list_ec = grid_train_x_list_ec,
            timestamp=train_te,
            cond_mask=train_cond_mask,
            ob_mask=train_ob_mask,
            training=True,
            data_type=self.args.data_type,
            hourly_cldas_x=hourly_cldas_train_x,
            hourly_x=train_hourly,
            hourly_te=train_hourly_te
        )

        # 洪水期过采样
        flood_date_file = getattr(self.args, 'flood_date_file', None)
        flood_oversample = getattr(self.args, 'flood_oversample', 0.0)
        if flood_date_file and flood_oversample > 0:
            flood_periods = parse_flood_dates(flood_date_file)
            flood_date_set = build_flood_date_set(flood_periods, expand_days=2)
            train_start = train_range[0]
            train_end = train_range[1]
            weights, flood_mask = compute_flood_weights(
                self.time, train_start, train_end,
                sample_len, window_size, flood_date_set,
                flood_weight=flood_oversample
            )
            if weights is not None:
                self.flood_sampler = create_flood_sampler(weights)
                self.flood_mask = flood_mask
        val_data = self.data[val_range[0]:val_range[1]]
        val_te = self.timestamp[val_range[0]:val_range[1]]
        val_mask, val_mask_eval = self.mask[val_range[0]:val_range[1]], self.mask_eval[val_range[0]:val_range[1]]
        val_sample = generate_sample_by_sliding_window(val_data, sample_len=window_size)
        val_x, val_y = val_sample[:,:sample_len,...][...,:input_dim],  val_sample[:,-output_len:,...][...,-output_dim:]
        val_x = self.scaler.transform(val_x)
        val_te = generate_sample_by_sliding_window(val_te, sample_len=window_size)

        val_ob_mask = generate_sample_by_sliding_window(val_mask_eval, sample_len=window_size)[...,:input_dim]
        val_cond_mask = generate_sample_by_sliding_window(val_mask, sample_len=window_size)[:,:sample_len][...,:input_dim]
       
        val_hourly = self.hourly_scaler.transform(
            self.hourly_first8[val_range[0]+sample_len : val_range[1]-output_len+1]
        )
        val_hourly_te = self.hourly_te[val_range[0]+sample_len : val_range[1]-output_len+1]
        assert val_hourly.shape[0] == val_x.shape[0], \
            f"hourly val samples {val_hourly.shape[0]} != daily {val_x.shape[0]}"


        val_dataset = HydropowerDataset(
            history=val_x,
            target=val_y,
            physical_x = physical_val_x,
            physical_y = physical_val_y,
            hydropower_x=hydropower_val_x,
            hydrology_x=hydrology_val_x,
            level_x=level_val_x,
            rainfall_x=rainfall_val_x,
            rainfall_y=rainfall_val_y,
            grid_data_x_list = grid_val_x_list,
            grid_data_x_list_ec = grid_val_x_list_ec,
            timestamp=val_te,
            cond_mask=val_cond_mask,
            ob_mask=val_ob_mask,
            data_type=self.args.data_type,
            hourly_cldas_x=hourly_cldas_val_x,
            hourly_x=val_hourly,
            hourly_te=val_hourly_te
        )

        test_data = self.data[test_range[0]:test_range[1]]
        test_te = self.timestamp[test_range[0]:test_range[1]]
        test_time = self.time[test_range[0]+sample_len:test_range[1]-output_len+1]
        test_mask, test_mask_eval = self.mask[test_range[0]:test_range[1]], self.mask_eval[test_range[0]:test_range[1]]
        test_sample = generate_sample_by_sliding_window(test_data, sample_len=window_size)
        test_x, test_y = test_sample[:,:sample_len,...][...,:input_dim],  test_sample[:,-output_len:,...][...,-output_dim:]
        test_x = self.scaler.transform(test_x)
        test_te = generate_sample_by_sliding_window(test_te, sample_len=window_size)

        # print(test_time)
        # print(test_time.shape)

        test_ob_mask = generate_sample_by_sliding_window(test_mask_eval, sample_len=window_size)[...,:input_dim]
        test_cond_mask = generate_sample_by_sliding_window(test_mask, sample_len=window_size)[:,:sample_len][...,:input_dim]
       
        test_hourly = self.hourly_scaler.transform(
            self.hourly_first8[test_range[0]+sample_len : test_range[1]-output_len+1]
        )
        test_hourly_te = self.hourly_te[test_range[0]+sample_len : test_range[1]-output_len+1]
        assert test_hourly.shape[0] == test_x.shape[0], \
            f"hourly test samples {test_hourly.shape[0]} != daily {test_x.shape[0]}"

        test_dataset = HydropowerDataset(
            history=test_x,
            target=test_y,
            physical_x = physical_test_x,
            physical_y = physical_test_y,
            hydropower_x=hydropower_test_x,
            hydrology_x=hydrology_test_x,
            level_x=level_test_x,
            rainfall_x=rainfall_test_x,
            rainfall_y=rainfall_test_y,
            grid_data_x_list = grid_test_x_list,
            grid_data_x_list_ec = grid_test_x_list_ec,
            timestamp=test_te,
            cond_mask=test_cond_mask,
            ob_mask=test_ob_mask,
            data_type=self.args.data_type,
            hourly_cldas_x=hourly_cldas_test_x,
            hourly_x=test_hourly,
            hourly_te=test_hourly_te
        )

        return train_dataset, val_dataset, test_dataset, test_time


    def get_inference_dataset(self, sclaer=None, inference=True):
        sample_len= self.args.sample_len
        output_len = self.args.predict_len
        window_size = self.args.sample_len + self.args.predict_len
        input_dim = self.args.input_dim
        output_dim = self.args.output_dim
        train_ratio = self.args.train_ratio
        val_ratio = self.args.val_ratio
        target_strategy = self.args.target_strategy
        few_shot = self.args.few_shot
        node_normalize = self.args.node_normalize

        if self.args.data_type == 'hourly':
            sample_len_ec = sample_len // 24
            output_len_ec = output_len // 24
            window_size_ec = window_size // 24
        elif self.args.data_type == 'daily':
            sample_len_ec = sample_len
            output_len_ec = output_len
            window_size_ec = window_size
        else:
            raise Exception('data_type error!')

        # 处理水电站数据
        hydropower_train_x, _, \
        hydropower_val_x, _, \
        hydropower_test_x, _ = self.sliding_window(
            self.hydropower_data.cuda(),
            sample_len, output_len, window_size,
            4, 4,
            train_ratio, val_ratio, inference
        )

        # 处理水文站数据
        hydrology_train_x, _, \
        hydrology_val_x, _, \
        hydrology_test_x, _ = self.sliding_window(
            self.hydrology_data.cuda(), 
            sample_len, output_len, window_size,
            2, 2,
            train_ratio, val_ratio, inference
        )

        # 处理水位站数据 
        level_train_x, _, \
        level_val_x, _, \
        level_test_x, _ = self.sliding_window(
            self.level_data.cuda(),
            sample_len, output_len, window_size,
            1, 1,
            train_ratio, val_ratio, inference
        )

        # 处理物理数据
        physical_train_x, physical_train_y, \
        physical_val_x, physical_val_y, \
        physical_test_x, physical_test_y = self.sliding_window_physical(
            self.physical_data,
            sample_len_ec, output_len_ec, window_size_ec,
            4, 4,
            train_ratio, val_ratio, inference
        )

        # 处理ERA5数据
        grid_train_x_list = []
        grid_val_x_list = []
        grid_test_x_list = []
        for idx in range(len(self.grid_data_list)):
            if idx % 2 == 0:
                grid_train_x, _, \
                grid_val_x, _, \
                grid_test_x, _ = self.sliding_window(
                    self.grid_data_list[idx][..., self.args.ERA5_index], 
                    sample_len, output_len, window_size,
                    self.args.grid_feature_dim_kv, self.args.grid_feature_dim_kv,
                    train_ratio, val_ratio, inference
                )
                grid_train_x_list.append(grid_train_x)
                grid_val_x_list.append(grid_val_x)
                grid_test_x_list.append(grid_test_x)
            else:
                grid_train_x, _, \
                grid_val_x, _, \
                grid_test_x, _ = self.sliding_window(
                    self.grid_data_list[idx],
                    sample_len, output_len, window_size,
                    1, 1,
                    train_ratio, val_ratio, inference
                )
                grid_train_x_list.append(grid_train_x)
                grid_val_x_list.append(grid_val_x)
                grid_test_x_list.append(grid_test_x)

        # 处理EC预报数据
        grid_train_x_list_ec = []
        grid_val_x_list_ec = []
        grid_test_x_list_ec = []
        for idx in range(len(self.grid_data_list_ec)):
            if idx % 2 == 0:
                grid_train_x_ec, _, \
                grid_val_x_ec, _, \
                grid_test_x_ec, _ = self.sliding_window(
                    self.grid_data_list_ec[idx][..., self.args.EC_index],
                    sample_len_ec, output_len_ec, window_size_ec,
                    self.args.grid_feature_dim_kv_ec, self.args.grid_feature_dim_kv_ec,
                    train_ratio, val_ratio, inference, if_ec=False
                )
                grid_train_x_list_ec.append(grid_train_x_ec)
                grid_val_x_list_ec.append(grid_val_x_ec)
                grid_test_x_list_ec.append(grid_test_x_ec)
            else:
                grid_train_x_ec, _, \
                grid_val_x_ec, _, \
                grid_test_x_ec, _ = self.sliding_window(
                    self.grid_data_list_ec[idx],
                    sample_len_ec, output_len_ec, window_size_ec,
                    1, 1,
                    train_ratio, val_ratio, inference, if_ec=False
                )
                grid_train_x_list_ec.append(grid_train_x_ec)
                grid_val_x_list_ec.append(grid_val_x_ec)
                grid_test_x_list_ec.append(grid_test_x_ec)
        # 处理区间流量数据，将水电站数据、水文站、水位站、雨量站、气候数据合并
        self.data = self.interval_flow_data.float().cuda()

        self.timestamp = self.timestamp.cuda()
        self.mask = self.mask.float().cuda()
        self.mask_eval = self.mask_eval.float().cuda()

        all_len = self.data.shape[0]
        train_len = int(all_len * train_ratio)

        train_range = [0,int(train_len * few_shot)]

        scaler_mask = self.mask[train_range[0]:train_range[1]]!=0
        scaler_data = self.data[train_range[0]:train_range[1]]

        if node_normalize:
            mean, std = calculate_mean_std(scaler_data, scaler_mask)
            self.scaler = self.getscalerclass_station()(mean, std)
        else:
            dim = scaler_data.shape[-1]
            mean = [scaler_data[...,i:i+1][scaler_mask[...,i:i+1]].mean() for i in range(dim)]
            std = [scaler_data[...,i:i+1][scaler_mask[...,i:i+1]].std() for i in range(dim)]
            self.scaler = self.getscalerclass()(mean, std)
        if sclaer:
            self.scaler = sclaer
        train_data = self.data[train_range[0]:train_range[1]]
        train_te = self.timestamp[train_range[0]:train_range[1]]
        train_mask, train_mask_eval = self.mask[train_range[0]:train_range[1]], self.mask_eval[train_range[0]:train_range[1]]
        train_sample = generate_sample_by_sliding_window(train_data, sample_len=window_size)
        train_x, train_y = train_sample[:,:sample_len,...][...,:input_dim],  train_sample[:,-output_len:,...][...,-output_dim:]
        train_x = self.scaler.transform(train_x)
        train_te = generate_sample_by_sliding_window(train_te, sample_len=window_size)
        train_ob_mask = generate_sample_by_sliding_window(train_mask, sample_len=window_size)[...,:input_dim]
        if target_strategy=='random':
            train_cond_mask = get_randmask(train_ob_mask[:,:sample_len],0,1).cuda()[...,:input_dim]
        else :
            train_len = train_ob_mask.shape[0]
            train_cond_mask = torch.concat([get_block_mask(train_ob_mask[i,:sample_len].cpu(), target_strategy='hybrid',min_seq=3, max_seq=12).cuda().unsqueeze(0) for i in range(train_len)])[...,:input_dim]
        
        train_dataset = HydropowerDataset(
            history=train_x,
            target=train_y,
            physical_x = physical_train_x,
            physical_y = physical_train_y,
            hydropower_x=hydropower_train_x,
            hydrology_x=hydrology_train_x,
            level_x=level_train_x,
            grid_data_x_list = grid_train_x_list,
            grid_data_x_list_ec = grid_train_x_list_ec,
            timestamp=train_te,
            cond_mask=train_cond_mask,
            ob_mask=train_ob_mask,
            training=True,
            data_type=self.args.data_type,
            hourly_cldas_x=None
        )
        return train_dataset
                
    def sliding_window(self, data,sample_len,output_len, window_size, \
                    input_dim , output_dim , \
                   train_ratio, val_ratio, if_ec=False, inference=False):

        data = data.float()

        all_len = data.shape[0]
        train_len = int(all_len * train_ratio)
        val_len = int(all_len * val_ratio)

        train_range = [0, train_len]
        val_range = [train_len, train_len+val_len]
        test_range = [train_len+val_len, all_len]

        scaler_data = data[train_range[0]:train_range[1]]
        dim = scaler_data.shape[-1]
        mean = [scaler_data[...,i:i+1].mean() for i in range(dim)]
        std = [scaler_data[...,i:i+1].std() for i in range(dim)]
        scaler = self.getscalerclass()(mean,std)

        train_data = data[train_range[0]:train_range[1]]
        train_sample = generate_sample_by_sliding_window(train_data, sample_len=window_size)
        if if_ec:
            train_x, train_y = train_sample[:,:sample_len+1,...][...,:input_dim],  train_sample[:,-output_len:,...][...,:output_dim]
        else:
            train_x, train_y = train_sample[:,:sample_len,...][...,:input_dim],  train_sample[:,-output_len:,...][...,:output_dim]
        train_x = scaler.transform(train_x)
        if inference:
            val_x, val_y, test_x, test_y = [], [], [], []            
            return train_x, train_y, val_x, val_y, test_x, test_y
        val_data = data[val_range[0]:val_range[1]]
        val_sample = generate_sample_by_sliding_window(val_data, sample_len=window_size)
        if if_ec:
            val_x, val_y = val_sample[:,:sample_len+1,...][...,:input_dim],  val_sample[:,-output_len:,...][...,:output_dim]
        else:
            val_x, val_y = val_sample[:,:sample_len,...][...,:input_dim],  val_sample[:,-output_len:,...][...,:output_dim]
        val_x = scaler.transform(val_x)

        test_data = data[test_range[0]:test_range[1]]
        test_sample = generate_sample_by_sliding_window(test_data, sample_len=window_size)
        if if_ec:
            test_x, test_y = test_sample[:,:sample_len+1,...][...,:input_dim],  test_sample[:,-output_len:,...][...,:output_dim]
        else:
            test_x, test_y = test_sample[:,:sample_len,...][...,:input_dim],  test_sample[:,-output_len:,...][...,:output_dim]
        test_x = scaler.transform(test_x)

        return train_x, train_y, val_x, val_y, test_x, test_y


    def sliding_window_physical(self, data,sample_len,output_len, window_size, \
                    input_dim , output_dim , \
                   train_ratio, val_ratio, inference=False):

        data = data.float().cuda()

        all_len = data.shape[0]
        train_len = int(all_len * train_ratio)
        val_len = int(all_len * val_ratio)

        train_range = [0, train_len]
        val_range = [train_len, train_len+val_len]
        test_range = [train_len+val_len, all_len]

        train_data = data[train_range[0]:train_range[1]]
        train_sample = generate_sample_by_sliding_window(train_data, sample_len=window_size)
        train_x, train_y = train_sample[:,sample_len-1,...][...,:-1],  train_sample[:,sample_len-1,...][...,-1:]
        if inference:
            val_x, val_y, test_x, test_y = [], [], [], []            
            return train_x, train_y, val_x, val_y, test_x, test_y
        val_data = data[val_range[0]:val_range[1]]
        val_sample = generate_sample_by_sliding_window(val_data, sample_len=window_size)
        val_x, val_y = val_sample[:,sample_len-1,...][...,:-1],  val_sample[:,sample_len-1,...][...,-1:]

        test_data = data[test_range[0]:test_range[1]]
        test_sample = generate_sample_by_sliding_window(test_data, sample_len=window_size)
        test_x, test_y = test_sample[:,sample_len-1,...][...,:-1],  test_sample[:,sample_len-1,...][...,-1:]

        return train_x, train_y, val_x, val_y, test_x, test_y
    

    def getadj(self):

        return self.adj_mx, self.distance_mx
    
    
    def getscalerclass(self):

        return StandardScaler
        
    def getscalerclass_station(self):
        
        return Station_StandardScaler

    def clear_data(self):
        self.interval_flow_data = []
        self.hydropower_data = []
        self.hydrology_data = []
        self.level_data = []
        self.grid_data_list = []
        self.grid_data_list_ec = []
        self.physical_data = []
