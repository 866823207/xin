import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import os

from data_generator import InductorDataGenerator
from inductor_model import InductorDNN, count_parameters


def prepare_data(X_geom, y_perf, test_size=0.3, random_state=42):
    """
    准备训练数据
    X_geom: 几何参数 [N, 6]
    y_perf: 性能参数 [N, 3]
    返回: 训练/测试 DataLoader, scaler
    """
    # 归一化
    x_scaler = MinMaxScaler()  # 几何参数归一化
    y_scaler = MinMaxScaler()  # 性能参数归一化
    
    X_norm = x_scaler.fit_transform(X_geom)
    y_norm = y_scaler.fit_transform(y_perf)
    
    # 划分
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=test_size, random_state=random_state
    )
    
    # 转为Tensor
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.FloatTensor(y_test)
    
    train_loader = DataLoader(
        TensorDataset(y_train_t, X_train_t),  # 输入是y(性能), 输出是X(几何)
        batch_size=32, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(y_test_t, X_test_t),
        batch_size=32, shuffle=False
    )
    
    return train_loader, test_loader, x_scaler, y_scaler


def train_model(model, train_loader, test_loader, 
                epochs=500, lr=1e-3, patience=30, device='cpu'):
    """训练模型"""
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5
    )
    
    best_loss = float('inf')
    best_state = None
    no_improve = 0
    history = {'train': [], 'val': []}
    
    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0
        for y_batch, X_batch in train_loader:
            y_batch = y_batch.to(device)
            X_batch = X_batch.to(device)
            
            optimizer.zero_grad()
            pred = model(y_batch)
            loss = criterion(pred, X_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for y_batch, X_batch in test_loader:
                y_batch = y_batch.to(device)
                X_batch = X_batch.to(device)
                pred = model(y_batch)
                loss = criterion(pred, X_batch)
                val_loss += loss.item()
        
        val_loss /= len(test_loader)
        scheduler.step(val_loss)
        
        history['train'].append(train_loss)
        history['val'].append(val_loss)
        
        # 早停
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
    
    model.load_state_dict(best_state)
    return model, history


def evaluate_model(model, test_loader, x_scaler, y_scaler, device='cpu'):
    """评估模型（反归一化后计算误差）"""
    model.eval()
    
    preds = []
    targets = []
    with torch.no_grad():
        for y_batch, X_batch in test_loader:
            y_batch = y_batch.to(device)
            pred = model(y_batch)
            preds.append(pred.cpu().numpy())
            targets.append(X_batch.numpy())
    
    preds = np.vstack(preds)
    targets = np.vstack(targets)
    
    # 反归一化
    preds_real = x_scaler.inverse_transform(preds)
    targets_real = x_scaler.inverse_transform(targets)
    
    # 计算相对误差
    rel_error = np.abs(preds_real - targets_real) / (targets_real + 1e-10) * 100
    
    feature_names = ['D', 'W', 'T', 'd', 'N', 'H']
    print("\n=== 逆向设计精度 ===")
    for i, name in enumerate(feature_names):
        print(f"{name}: 平均相对误差 {rel_error[:, i].mean():.2f}%")
    
    return preds_real, targets_real


def save_model(model, x_scaler, y_scaler, path):
    """保存模型及归一化器"""
    torch.save({
        'model_state': model.state_dict(),
        'x_scaler': x_scaler,
        'y_scaler': y_scaler,
        'feature_names': ['D', 'W', 'T', 'd', 'N', 'H'],
        'target_names': ['L', 'Q', 'f0']
    }, path)
    print(f"模型已保存: {path}")


def load_model(path, model_class=InductorDNN, device='cpu'):
    """加载模型"""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = model_class(input_dim=3, output_dim=6)
    model.load_state_dict(checkpoint['model_state'])
    model = model.to(device)
    return model, checkpoint['x_scaler'], checkpoint['y_scaler']


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='电感逆向设计DNN训练')
    parser.add_argument('--n_samples', type=int, default=2000, help='训练样本数')
    parser.add_argument('--epochs', type=int, default=300, help='训练轮数')
    parser.add_argument('--noise', type=float, default=0.03, help='噪声水平')
    parser.add_argument('--output', type=str, default='inductor_inverse_model.pth', help='模型输出路径')
    args = parser.parse_args()
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 1. 生成数据集
    print(f"\n=== 生成数据集 ({args.n_samples}样本) ===")
    gen = InductorDataGenerator(seed=42)
    X_geom, y_perf = gen.generate(n_samples=args.n_samples, noise_level=args.noise)
    print(f"几何参数范围: D=[{X_geom[:,0].min():.1f}, {X_geom[:,0].max():.1f}]μm")
    print(f"电感范围: L=[{y_perf[:,0].min()*1e9:.2f}, {y_perf[:,0].max()*1e9:.2f}]nH")
    print(f"Q范围: Q=[{y_perf[:,1].min():.1f}, {y_perf[:,1].max():.1f}]")
    print(f"频率范围: f0=[{y_perf[:,2].min()*1e-9:.2f}, {y_perf[:,2].max()*1e-9:.2f}]GHz")
    
    # 保存数据集
    os.makedirs('data', exist_ok=True)
    InductorDataGenerator.save_csv(
        X_geom, y_perf, 
        ['D', 'W', 'T', 'd', 'N', 'H'],
        ['L', 'Q', 'f0'],
        'data/inductor_dataset.csv'
    )
    
    # 2. 准备数据
    print("\n=== 准备训练数据 ===")
    train_loader, test_loader, x_scaler, y_scaler = prepare_data(X_geom, y_perf)
    print(f"训练集: {len(train_loader.dataset)} 样本")
    print(f"测试集: {len(test_loader.dataset)} 样本")
    
    # 3. 创建模型
    print("\n=== 创建模型 ===")
    model = InductorDNN(input_dim=3, output_dim=6)
    print(f"参数量: {count_parameters(model):,}")
    
    # 4. 训练
    print("\n=== 开始训练 ===")
    model, history = train_model(
        model, train_loader, test_loader,
        epochs=args.epochs, lr=1e-3, patience=30,
        device=device
    )
    
    # 5. 评估
    print("\n=== 评估模型 ===")
    evaluate_model(model, test_loader, x_scaler, y_scaler, device)
    
    # 6. 保存
    save_model(model, x_scaler, y_scaler, args.output)
    
    print("\n训练完成!")
