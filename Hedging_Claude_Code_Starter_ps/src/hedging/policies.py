"""Hedging policies: classical baselines and learned networks.

B4 scope: BS-HV, the no-transaction band, and learned models A (direct),
B (BS-residual) and C (BS-initialized, same architecture as A).  Models D/E
and the explicit-HV ablation are added in B5.

The six network inputs, in order, are
    [ log(S/K),  tau/T,  h_{t-1},  HV,  fee_bps,  BS_delta ],
with columns 0/3/5 standardised, columns 1/4 in natural units, and column 2
(the previous holding) in raw [0,1] share units.  `raw_delta` is the BS delta
in unscaled share units, used only by the residual connection of B (and later
D/E); A and C ignore it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

PREV_HOLDING_IDX = 2   # index of h_{t-1} in the six-input vector


# ---------------------------------------------------------------------------
# Classical baselines (no trainable parameters)
# ---------------------------------------------------------------------------

#block1 这俩策略函数每次只在"一个决策日 t"上被调用一次，处理的是"一批路径在同一天"的数据。

#	完全跟随 BS Delta，用这个函数之前就算好的 BS Delta，单位是股。函数直接把它作为今天的目标持仓返回
def bs_hv_holding(raw_delta):
    """Classical BS-HV: hold the BS delta computed from historical volatility."""
    return raw_delta

#这个策略允许持仓在 BS Delta 附近浮动，减少小幅调仓。b 是允许偏离的幅度，是每天的精确调仓
def no_transaction_band_holding(raw_delta, previous_holding, b):
    """No-transaction band around the BS-HV delta.

    Keep the previous holding while it is inside [delta - b, delta + b];
    otherwise trade to the nearest boundary.  Boundaries are clipped to [0, 1].
    """
    raw_delta = np.asarray(raw_delta, dtype=np.float64)
    previous_holding = np.asarray(previous_holding, dtype=np.float64)
    #定义边界
    lo = np.clip(raw_delta - b, 0.0, 1.0)
    hi = np.clip(raw_delta + b, 0.0, 1.0)
    return np.where(previous_holding < lo, lo,
                    np.where(previous_holding > hi, hi, previous_holding))


def count_parameters(model):
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters())

r'''
model.parameters() 取出模型的权重和偏置，p.numel() 数出其中一个张量有多少个数，再全部加起来。

例如默认网络 6 → 64 → 64 → 1 的参数量是：
\[
(6\times64+64)+(64\times64+64)+(64\times1+1)=4673.
\]
每个括号都是一层的「权重数 + 偏置数」。代码会统计全部参数，包括被设置为冻结的参数
'''

# ---------------------------------------------------------------------------
# Learned policies
# ---------------------------------------------------------------------------
class DirectMLP(nn.Module):
    """Model A (and C): directly predicts the target holding.

    Architecture 6 -> 64 -> 64 -> 1 with ReLU hidden layers and a linear
    output.  The output layer is initialised (zero weights, bias 0.5) so that
    the initial holding is approximately 0.5 shares.
    """
    #self 就是正在创建的这个 model。in_dim=6 表示每条路径在当天输入 6 个数，hidden=64 表示每个隐藏层输出 64 个数
    #nn.ReLU() 把这 64 个数里的负数变成 0，正数保留。例如其中三个数是 [-2, 0.3, 1.5]，
    # 经过 ReLU 就是 [0, 0.3, 1.5]
    def __init__(self, in_dim=6, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(
            
            nn.Linear(in_dim, hidden), nn.ReLU(), 
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        #接下来缩进的两行是在手动设定参数的初始值。
        # no_grad() 让 PyTorch 在执行这两行时关闭梯度记录。以后训练时，这些参数仍然可以更新
        #no_grad() 的意思是「这两次手动赋值不用记录到反向传播的计算图里」。离开这个 with 块，就恢复进入前的梯度记录状态。 
        # 最后一层的 weight 和 bias 仍然是可训练参数。
        with torch.no_grad():
            self.layers[-1].weight.zero_()
            self.layers[-1].bias.fill_(0.5)
        r'''
        无论上一层给出什么数, 最后一层算的都是
        \[
        0\times h_1 + 0\times h_2 + \cdots + 0\times h_{64} + 0.5 = 0.5.
        \]
        '''
        
        
    # 把x交给那layers， layer 会根据w和b 算出结果
    def forward(self, x):
        return self.layers(x).squeeze(-1)

    #把每个预测值限制在 0 到 1 之间
    def act(self, x6, raw_delta=None, return_window=None):
        """Target holding in [0, 1]; raw_delta and return_window are unused."""
        return torch.clamp(self.forward(x6), 0.0, 1.0)


class ResidualMLP(nn.Module):
    """Model B: predicts a signed adjustment added to the BS-HV delta.

    Same 6 -> 64 -> 64 -> 1 architecture as A, but the output is interpreted
    as an adjustment.  The target holding is clip(raw_delta + adjustment, 0, 1).
    The output layer is initialised (zero weights, bias 0) so that the initial
    adjustment is zero and a zero adjustment recovers BS-HV.
    """
    def __init__(self, in_dim=6, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        
        r'''
        让这个模型在训练开始前，给 BS Delta 的调整量恰好是 0。
        最后一层直接决定这个调整量，所以改这一层就够了。[-1] 只是选中要修改的层。
        以后算持仓时，输入仍然从第一层开始，按顺序往后算
        对于你这个残差模型，作者把最后一层的所有 \(w\) 和 \(b\) 都初始化为 0。 沿用你的例子，假设前面传来 3 和 7，那么第一次计算时：
        \[
        \text{调整量}=0\times 3+0\times 7+0=0.
        \]
        如果今天的 BS Delta 是 0.67，初始目标持仓就是 0.67 + 0 = 0.67 股
        '''
        
        with torch.no_grad():
            self.layers[-1].weight.zero_()
            self.layers[-1].bias.fill_(0.0)
            

    def forward(self, x):
        return self.layers(x).squeeze(-1)

    def act(self, x6, raw_delta=None, return_window=None):
        adjustment = self.forward(x6)
        return torch.clamp(raw_delta + adjustment, 0.0, 1.0)

#class ReturnWindowMLP 里面加上了return_window	[3, 20]	这条路径截至今天能看到的最近 20 个日收益，按时间排列
class ReturnWindowMLP(nn.Module):
    """Model D: six base inputs + 20 chronologically ordered returns -> adjustment.

    The 20 returns are concatenated to the six base inputs (26 -> 55 -> 55 -> 1)
    and the network outputs a signed BS adjustment.  Initial adjustment is zero.
    """
    def __init__(self, feature_dim=6, return_dim=20, hidden=55):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(feature_dim + return_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        with torch.no_grad():
            self.layers[-1].weight.zero_()
            self.layers[-1].bias.fill_(0.0)

    def forward(self, x6, return_window):
        x = torch.cat([x6, return_window], dim=-1)   # [N, 26]
        return self.layers(x).squeeze(-1)

    def act(self, x6, raw_delta=None, return_window=None):
        adjustment = self.forward(x6, return_window)
        return torch.clamp(raw_delta + adjustment, 0.0, 1.0)

#E 收到和 D 相同的 20 个收益。区别在于，D 把它们当作一行里的 20 列；
# E 按时间逐个读收益，每读一天就更新一次由 32 个数组成的“隐藏状态”。可以把这个状态理解成网络读到当天时，对前面这段收益历史的记录
class GRUResidual(nn.Module):
    """Model E: GRU residual.

    20 returns -> single-layer unidirectional GRU (hidden 32, zero initial state
    per window) -> final hidden state concatenated with the six base inputs ->
    38 -> 32 -> 1 adjustment.  Initial adjustment is zero.
    """
    #MLP 就是 self.head。 head 是作者给它起的变量名。构造函数里的 self.head = nn.Sequential(...) 创建 MLP，
    # forward 里的 self.head(combined) 运行 MLP。整个 GRUResidual 
    # 包含两个网络：前面的 self.gru 读历史收益，后面的 self.head 结合历史和当日特征来算持仓调整量。
    
    def __init__(self, feature_dim=6, hidden=32, return_dim=20):
        '''
        表达设计上使用 20 天收益。注意，这个变量在后续代码里没有被引用。GRU 实际读几天，取决于传入的 return_window 有几天。
        GRU 输入 seq 的形状是 [3, 20, 1]，三个位置依次表示 [哪条路径，第几天，当天的哪个特征]。例如 seq[0, 1, 0] 取的是路径 1、第 2 天的特征 （收益率）
        每天都会根据新的天数的收益率来更新自己的32（hidden）的个状态数值
        '''
        
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True) #后面调参的话num_layers may consider increase a little bit more like 2 or 3 for learning more characters maybe
        self.head = nn.Sequential(
            nn.Linear(hidden + feature_dim, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.head[-1].weight.zero_()
            self.head[-1].bias.fill_(0.0)

    def forward(self, x6, return_window):
        seq = return_window.unsqueeze(-1)               # [N, 20, 1]
        h0 = torch.zeros(1, seq.shape[0], self.gru.hidden_size, device=seq.device)
        _, hn = self.gru(seq, h0)                       # hn: [1, N, 32]
        final_state = hn.squeeze(0)                     # [N, 32]
        combined = torch.cat([x6, final_state], dim=-1) # [N, 38]
        return self.head(combined).squeeze(-1)

    def act(self, x6, raw_delta=None, return_window=None):
        adjustment = self.forward(x6, return_window)
        return torch.clamp(raw_delta + adjustment, 0.0, 1.0)


HV_IDX = 3   # index of the explicit historical-volatility column in the six-input


def drop_hv(x6):
    """Drop the explicit HV column (index 3), keeping the BS delta."""
    return torch.cat([x6[..., :HV_IDX], x6[..., HV_IDX + 1:]], dim=-1)


def make_model(model_type, **kwargs):
    """Factory for learned policies.

    'A'/'C' -> DirectMLP; 'B' -> ResidualMLP; 'D' -> ReturnWindowMLP;
    'E' -> GRUResidual; 'B_noHV' -> ResidualMLP with 5 inputs (HV dropped).
    """
    m = None
    if model_type in ("A", "C"):
        m = DirectMLP(**kwargs)
    elif model_type in ("B", "B_scale"):
        m = ResidualMLP(**kwargs)
    elif model_type == "D":
        m = ReturnWindowMLP(**kwargs)
    elif model_type == "E":
        m = GRUResidual(**kwargs)
    elif model_type in ("B_noHV", "B_ablation"):
        kwargs["in_dim"] = 5
        m = ResidualMLP(**kwargs)
    else:
        raise ValueError(f"unknown model type: {model_type}")
    m.model_type = model_type
    return m

'''
make_model("A")	DirectMLP	直接预测目标持仓
make_model("B")	ResidualMLP	预测相对 BS Delta 的调整量
make_model("C")	DirectMLP	直接预测目标持仓
'''


''''
ps 解释下model E里面的confused point
第 1 行：把收益率摆成 GRU 要读的格式
seq = return_window.unsqueeze(-1)


只看路径 1，这行做的事是：
原来：[ 0.01,   -0.02,   …,   0.003 ]
现在：[[0.01], [-0.02],  …,  [0.003]]

为什么给每个数单独加一层括号？因为 GRU 要知道每一天有几个输入。第 1 天的 [0.01] 表示「这一天有 1 个输入，值是 0.01」。3 条路径都这样整理，形状就从 [3, 20] 变成 [3, 20, 1]。这行只整理格式，收益率的数值没变。
第 2 行：给每条路径准备一个起点
h0 = torch.zeros(1, seq.shape[0], self.gru.hidden_size, device=seq.device)


代入你的数字，seq.shape[0] 是 3 条路径，self.gru.hidden_size 是 32。所以 h0 里面是：
	读第 1 天之前的状态
路径 1	[0, 0, …, 0]，共 32 个零
路径 2	[0, 0, …, 0]，共 32 个零
路径 3	[0, 0, …, 0]，共 32 个零


为什么要有 h0？因为 GRU 每次计算都要用到两样东西：当天的收益率和上一步留下的状态。读第 1 天时还没有上一步，所以代码给它 32 个零当作起点。这些零存进了变量 h0。GRU 自己的权重仍然保存在 self.gru 里。

最前面的 1 表示一层 GRU。device=seq.device 让 h0 和收益率数据放在同一台计算设备上。
第 3 行：从这个起点出发，读完 20 天
_, hn = self.gru(seq, h0)


现在才真正运行 GRU。看看路径 1 在这行代码里面经历了什么：
读到哪天	今天读入什么	配上哪组状态	得到什么
第 1 天	0.01	h0 里的 32 个零	第 1 天算出的 32 个数
第 2 天	-0.02	第 1 天刚算出的 32 个数	第 2 天更新后的 32 个数
…	…	…	…
第 20 天	0.003	第 19 天算出的 32 个数	路径 1 最终的 32 个数


所以 h0 只在起步时用一次。从第 2 天起，每天都接着自己这条路径前一天的状态往下算。

GRU 会返回两项。_ 接住每一天的状态记录，这段代码后面用不到它。hn 留下最终状态：路径 1、2、3 各有自己读完 20 天后的 32 个数。后面的代码才会把它们和各自当天的 6 个特征 x6 拼起来。

'''