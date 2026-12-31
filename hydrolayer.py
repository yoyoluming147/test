import torch  
import torch.nn as nn  
import torch.nn.functional as F  


class DayPRNNLayer(nn.Module):  
    """标准 P-RNN 层的实现
    超参数
    ----------
    模式：如果为“正常”，则输出为生成的流量；
    如果为“分析”，则输出为包含所有状态变量和过程变量的张量
    ==========
    参数
    ----------
    f：集水区流量下降率 | 范围：(0, 0.1)
    smax：集水区最大库容 | 范围：(100, 1500)
    qmax：库容满时最大地下流量 | 范围：(10, 50)
    ddf：热度日因子 | 范围：(0, 5.0)
    tmax：高于雪开始融化的温度 | 范围：(0, 3.0)
    tmin：低于降水即为雪的温度 | 范围：(-3.0, 0)
    """  

    def __init__(self, mode='normal'):  
        super(DayPRNNLayer, self).__init__()  
        self.mode = mode   
        self.f = nn.Parameter(torch.tensor([0.5]))  
        self.smax = nn.Parameter(torch.tensor([0.5]))  
        self.qmax = nn.Parameter(torch.tensor([0.5]))  
        self.ddf = nn.Parameter(torch.tensor([0.5]))  
        self.tmin = nn.Parameter(torch.tensor([0.5]))  
        self.tmax = nn.Parameter(torch.tensor([0.5])) 

    def heaviside(self, x):  
        return (torch.tanh(5 * x) + 1) / 2  

    def rainsnowpartition(self, p, t, tmin):   
        tmin = tmin * -3  # (-3.0, 0)  
        psnow = self.heaviside(tmin - t) * p  
        prain = self.heaviside(t - tmin) * p  

        return [psnow, prain]  

    def snowbucket(self, s0, t, ddf, tmax):  
        ddf = ddf * 5  # (0, 5.0)  
        tmax = tmax * 3  # (0, 3.0)  

        melt = self.heaviside(t - tmax) * self.heaviside(s0) * torch.min(s0, ddf * (t - tmax))  

        return melt  

    def soilbucket(self, s1, pet, f, smax, qmax):  
        f = f / 10.0   
        smax = 1500 * smax   
        qmax = 50 * qmax  
        tmp = 1
        et = tmp * self.heaviside(s1) * self.heaviside(s1 - smax) * pet + \
            self.heaviside(s1) * self.heaviside(smax - s1) * pet * (s1 / smax)  
        qsub = tmp * self.heaviside(s1) * self.heaviside(s1 - smax) * qmax + \
            self.heaviside(s1) * self.heaviside(smax - s1) * qmax * torch.exp(-1 * f * (smax - s1))  
        qsurf = self.heaviside(s1) * self.heaviside(s1 - smax) * (s1 - smax)  

        return [et, qsub, qsurf]  

    def step_do(self, step_in, states):  
        """Define step function for the RNN"""  
        s0 = states[:, :, 0:1]  # Snow bucket  
        s1 = states[:, :, 1:2]  # Soil bucket  

        # Load the current input column  
        p = step_in[:, :, 0:1]  
        t = step_in[:, :, 1:2]  
        pet = step_in[:, :, 2:3]  

        s0 = s0.to(self.tmin.device)
        s1 = s1.to(self.tmin.device)
        p = p.to(self.tmin.device)
        t = t.to(self.tmin.device)
        pet = pet.to(self.tmin.device)

        # Partition precipitation into rain and snow  
        _ps, _pr = self.rainsnowpartition(p, t, self.tmin)  
        # Snow bucket  
        _m = self.snowbucket(s0, t, self.ddf, self.tmax)  
        # Soil bucket  
        _et, _qsub, _qsurf = self.soilbucket(s1, pet, self.f, self.smax, self.qmax)  

        # Water balance equations  
        _ds0 = _ps - _m  
        _ds1 = _pr + _m - _et - _qsub - _qsurf  

        # Record all the state variables which rely on the previous step  
        next_s0 = s0 + torch.clamp(_ds0, -1e5, 1e5)  
        next_s1 = s1 + torch.clamp(_ds1, -1e5, 1e5)  

        step_out = torch.cat([next_s0, next_s1], dim=2)  

        return step_out  

    def forward(self, inputs,targets):  
        # Load the input vector  
        prcp = inputs[:,:, :, 0:1]  
        tmean = inputs[:,:, :, 1:2]  
        dayl = inputs[:,:, :, 2:3]  

        # Calculate PET using Hamon's formulation  
        pet = 29.8 * (dayl * 24) * 0.611 * torch.exp(17.3 * tmean / (tmean + 237.3)) / (tmean + 273.2)  

        # Concatenate prcp, tmean, and pet into a new input  
        new_inputs = torch.cat((prcp, tmean, pet), dim=-1)  

        # Define 2 initial state variables at the beginning  
        batch_size = new_inputs.shape[0] 
        num_nodes = new_inputs.shape[2]
        init_states = torch.zeros((batch_size, num_nodes, 2), device=inputs.device) 

        # Recursively calculate state variables  
        outputs = []  
        states = init_states  
        
        for t in range(new_inputs.size(1)):  
        # for t in range(targets.size(1)):  
            states = states.to(new_inputs.device)
            states = self.step_do(new_inputs[:, t, :, :], states)  
            outputs.append(states)  
            
        outputs = torch.stack(outputs, dim=1)  
        
        s0 = outputs[:, :, :, 0:1]  
        s1 = outputs[:, :, :, 1:2]  

        # Calculate final process variables  
        m = self.snowbucket(s0, tmean, self.ddf, self.tmax)  
        et, qsub, qsurf = self.soilbucket(s1, pet, self.f, self.smax, self.qmax)  

        if self.mode == "normal":  
            return qsub + qsurf  
        elif self.mode == "analysis":  
            return torch.cat([s0, s1, m, et, qsub, qsurf], dim=-1) 
        else:
            raise ValueError("mode异常") 

    def constrain_parameters(self):  
        """Apply constraints to parameters - call this after each optimizer step"""  
        with torch.no_grad():  
            self.f.data = torch.clamp(self.f.data, 0.0, 1.0)  
            self.smax.data = torch.clamp(self.smax.data, 1/150, 2.0)  
            self.qmax.data = torch.clamp(self.qmax.data, 0.1, 1.0)  
            self.ddf.data = torch.clamp(self.ddf.data, 0.0, 1.0)  
            self.tmin.data = torch.clamp(self.tmin.data, 0.0, 1.0)  
            self.tmax.data = torch.clamp(self.tmax.data, 0.0, 1.0)  

    def grad_state_dict(self):
        params_to_save = filter(lambda p: p[1].requires_grad, self.named_parameters())
        save_list = [p[0] for p in params_to_save]
        return  {name: param.detach() for name, param in self.state_dict().items() if name in save_list}

class HourPRNNLayer(nn.Module):  
    """标准 P-RNN 层的实现
    超参数
    ----------
    模式：如果为“正常”，则输出为生成的流量；
    如果为“分析”，则输出为包含所有状态变量和过程变量的张量
    ==========
    参数
    ----------
    f：集水区流量下降率 | 范围：(0, 0.1)
    smax：集水区最大库容 | 范围：(100, 1500)
    qmax：库容满时最大地下流量 | 范围：(10, 50)
    ddf：热度日因子 | 范围：(0, 5.0)
    tmax：高于雪开始融化的温度 | 范围：(0, 3.0)
    tmin：低于降水即为雪的温度 | 范围：(-3.0, 0)
    """  

    def __init__(self, mode='normal'):  
        super(HourPRNNLayer, self).__init__()  
        self.mode = mode  
        
        # Initialize parameters with constraints  
        self.f = nn.Parameter(torch.tensor([0.5]))  
        self.smax = nn.Parameter(torch.tensor([0.5]))  
        self.qmax = nn.Parameter(torch.tensor([0.5]))  
        self.ddf = nn.Parameter(torch.tensor([0.5]))  
        self.tmin = nn.Parameter(torch.tensor([0.5]))  
        self.tmax = nn.Parameter(torch.tensor([0.5])) 

    def heaviside(self, x):  
        return (torch.tanh(5 * x) + 1) / 2  

    def rainsnowpartition(self, p, t, tmin):  
        tmin = tmin * -3  # (-3.0, 0)  
        psnow = self.heaviside(tmin - t) * p  
        prain = self.heaviside(t - tmin) * p  

        return [psnow, prain]  

    def snowbucket(self, s0, t, ddf, tmax):   
        ddf = ddf * 5 / 24  # (0, 5.0)  
        tmax = tmax * 3  # (0, 3.0)  

        melt = self.heaviside(t - tmax) * self.heaviside(s0) * torch.min(s0, ddf * (t - tmax))  

        return melt  

    def soilbucket(self, s1, pet, f, smax, qmax):   
        f = f / 240  # (0, 0.1/24)  
        #需讨论要不要改
        smax = smax * 1500  # (100, 1500)  
        qmax = qmax * 50 / 24 # (10, 50)  

        et = self.heaviside(s1) * self.heaviside(s1 - smax) * pet + \
            self.heaviside(s1) * self.heaviside(smax - s1) * pet * (s1 / smax)  
        qsub = self.heaviside(s1) * self.heaviside(s1 - smax) * qmax + \
            self.heaviside(s1) * self.heaviside(smax - s1) * qmax * torch.exp(-1 * f * (smax - s1))  
        qsurf = self.heaviside(s1) * self.heaviside(s1 - smax) * (s1 - smax)  

        return [et, qsub, qsurf]  

    def step_do(self, step_in, states):  
        """Define step function for the RNN"""
        s0 = states[:, :, 0:1]  # Snow bucket  
        s1 = states[:, :, 1:2]  # Soil bucket  

        # Load the current input column  
        p = step_in[:, :, 0:1]  
        t = step_in[:, :, 1:2]  
        pet = step_in[:, :, 2:3]  

        s0 = s0.to(self.tmin.device)
        s1 = s1.to(self.tmin.device)
        p = p.to(self.tmin.device)
        t = t.to(self.tmin.device)
        pet = pet.to(self.tmin.device)

        # Partition precipitation into rain and snow  
        _ps, _pr = self.rainsnowpartition(p, t, self.tmin)  
        # Snow bucket  
        _m = self.snowbucket(s0, t, self.ddf, self.tmax)  
        # Soil bucket  
        _et, _qsub, _qsurf = self.soilbucket(s1, pet, self.f, self.smax, self.qmax)  

        # Water balance equations  
        _ds0 = _ps - _m  
        _ds1 = _pr + _m - _et - _qsub - _qsurf  

        # Record all the state variables which rely on the previous step  
        next_s0 = s0 + torch.clamp(_ds0, -1e5, 1e5)  
        next_s1 = s1 + torch.clamp(_ds1, -1e5, 1e5)  
        step_out = torch.cat([next_s0, next_s1], dim=2)  

        return step_out  

    def forward(self, inputs,targets):  
        # Load the input vector  
        prcp = inputs[:,:, :, 0:1]  
        tmean = inputs[:,:, :, 1:2]  
        dayl = inputs[:,:, :, 2:3]  

        # Calculate PET using Hamon's formulation   
        pet = 29.8 * dayl  * 0.611 * torch.exp(17.3 * tmean / (tmean + 237.3)) / (tmean + 273.2)  


        # Concatenate prcp, tmean, and pet into a new input   
        new_inputs = torch.cat((prcp, tmean, pet), dim=-1)  

        # Define 2 initial state variables at the beginning  
        batch_size = new_inputs.shape[0] 
        num_nodes = new_inputs.shape[2]
        init_states = torch.zeros((batch_size, num_nodes, 2), device=inputs.device) 

        # Recursively calculate state variables  
        outputs = []  
        states = init_states  
        
        for t in range(new_inputs.size(1)):  
        # for t in range(targets.size(1)):  
            states = states.to(new_inputs.device)
            states = self.step_do(new_inputs[:, t, :, :], states)  
            outputs.append(states)  
            
        outputs = torch.stack(outputs, dim=1)  
        
        s0 = outputs[:, :, :, 0:1]  
        s1 = outputs[:, :, :, 1:2]  

        # Calculate final process variables  
        m = self.snowbucket(s0, tmean, self.ddf, self.tmax)  
        et, qsub, qsurf = self.soilbucket(s1, pet, self.f, self.smax, self.qmax)  

        if self.mode == "normal":  
            return qsub + qsurf  
        elif self.mode == "analysis":  
            return torch.cat([s0, s1, m, et, qsub, qsurf], dim=-1)  
        else:
            raise ValueError("mode异常") 

    def constrain_parameters(self):  
        """Apply constraints to parameters - call this after each optimizer step"""  
        with torch.no_grad():  
            self.f.data = torch.clamp(self.f.data, 0.0, 1.0)  
            self.smax.data = torch.clamp(self.smax.data, 1/150, 2.0)  
            self.qmax.data = torch.clamp(self.qmax.data, 0.1, 1.0)  
            self.ddf.data = torch.clamp(self.ddf.data, 0.0, 1.0)  
            self.tmin.data = torch.clamp(self.tmin.data, 0.0, 1.0)  
            self.tmax.data = torch.clamp(self.tmax.data, 0.0, 1.0)
            
    def grad_state_dict(self):
        params_to_save = filter(lambda p: p[1].requires_grad, self.named_parameters())
        save_list = [p[0] for p in params_to_save]
        return  {name: param.detach() for name, param in self.state_dict().items() if name in save_list}
   
class ConvLayer(nn.Module):  


    def __init__(self, filters, kernel_size, padding, seed=200):  
        super(ConvLayer, self).__init__()  
        self.filters = filters  
        self.kernel_size = kernel_size  
        self.padding_type = padding  
        
        # Set padding based on type  
        if padding == 'valid':  
            self.padding = 0  
        elif padding == 'same':  
            self.padding = kernel_size // 2  
        elif padding == 'causal':  
            self.padding = kernel_size - 1  
        
        # Initialize with random seed  
        torch.manual_seed(seed)  
        
        # We'll create the actual conv layer in the forward pass  
        # when we know the input shape  
        self.conv = None  
        
    def forward(self, inputs):  
        # Create the convolutional layer if it doesn't exist  
        if self.conv is None:  
            in_channels = inputs.shape[-1]  
            self.conv = nn.Conv1d(  
                in_channels=in_channels,   
                out_channels=self.filters,   
                kernel_size=self.kernel_size,   
                padding=self.padding  
            ).to(inputs.device)  
        
        # Transpose for PyTorch Conv1d which expects [batch, channels, length]  
        x = inputs.transpose(1, 2)  
        
        # Apply convolution  
        x = self.conv(x)  
        
        # Apply ELU activation  
        x = F.elu(x)  
        
        # If causal padding, we need to shift the output  
        if self.padding_type == 'causal':  
            x = x[:, :, :-self.padding] if self.padding > 0 else x  
        
        # Transpose back to [batch, length, channels]  
        x = x.transpose(1, 2)  
        
        return x  


class ScaleLayer(nn.Module):  
    """  
    Scale the inputs with the mean activation close to 0 and the standard deviation close to 1  
    """  

    def __init__(self):  
        super(ScaleLayer, self).__init__()  

    def forward(self, inputs):  
        met = inputs[:, :, :-1]  
        flow = inputs[:, :, -1:]  

        # Calculate mean and std along the time dimension (dim=1)  
        met_center = torch.mean(met, dim=1, keepdim=True)  
        met_scale = torch.std(met, dim=1, keepdim=True)  
        met_scaled = (met - met_center) / met_scale  

        return torch.cat([met_scaled, flow], dim=-1)  
