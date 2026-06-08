import torch
import torch.nn as nn


class InductorDNN(nn.Module):

    
    def __init__(self, input_dim=3, output_dim=6, hidden_dims=[128, 256, 256, 128, 64], dropout=0.2):

        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        # 输出层用ReLU确保几何参数为正
        self.network = nn.Sequential(*layers)
        self.output_activation = nn.ReLU()
    
    def forward(self, x):
        
        out = self.network(x)
        # 几何参数必须为正
        return self.output_activation(out)


class ForwardDNN(nn.Module):

    
    def __init__(self, input_dim=6, output_dim=3, hidden_dims=[64, 128, 256, 128], dropout=0.2):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


def count_parameters(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 测试逆向模型
    model = InductorDNN(input_dim=3, output_dim=6)
    print(f"InductorDNN 参数量: {count_parameters(model):,}")
    
    # 测试正向模型
    fwd_model = ForwardDNN(input_dim=6, output_dim=3)
    print(f"ForwardDNN 参数量: {count_parameters(fwd_model):,}")
    
    # 测试前向传播
    x = torch.randn(4, 3)  # 4个样本，3个目标值
    y = model(x)
    print(f"输入形状: {x.shape} → 输出形状: {y.shape}")
