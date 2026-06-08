"""
电感逆向设计预测脚本
输入: 目标性能 [L, Q, f0]
输出: 推荐的几何参数 [D, W, T, d, N, H]
"""

import torch
import numpy as np

from inductor_model import InductorDNN


def load_model(path, device='cpu'):
    """加载训练好的模型"""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = InductorDNN(input_dim=3, output_dim=6)
    model.load_state_dict(checkpoint['model_state'])
    model = model.to(device)
    model.eval()
    return model, checkpoint['x_scaler'], checkpoint['y_scaler']


def predict(model, x_scaler, y_scaler, L=None, Q=None, f0=None, target=None, device='cpu'):
    """
    逆向预测几何参数
    
    Args:
        model: 训练好的模型
        x_scaler: 几何参数归一化器
        y_scaler: 性能参数归一化器
        L: 目标电感值 (H)
        Q: 目标品质因数
        f0: 目标自谐振频率 (Hz)
        target: 直接传入 [L, Q, f0] 数组，与上面三参数二选一
        device: 计算设备
    
    Returns:
        geometry: 预测的几何参数 [D, W, T, d, N, H] (实际单位)
    """
    model.eval()
    
    # 处理输入
    if target is not None:
        y_target = np.array(target).reshape(1, -1)
    else:
        y_target = np.array([[L, Q, f0]])
    
    # 归一化
    y_norm = y_scaler.transform(y_target)
    y_t = torch.FloatTensor(y_norm).to(device)
    
    # 预测
    with torch.no_grad():
        X_pred_norm = model(y_t).cpu().numpy()
    
    # 反归一化
    X_pred = x_scaler.inverse_transform(X_pred_norm)
    
    return X_pred[0]


def batch_predict(model, x_scaler, y_scaler, targets, device='cpu'):
    """
    批量预测
    
    Args:
        targets: N x 3 数组，每行 [L, Q, f0]
    
    Returns:
        geometries: N x 6 数组，每行 [D, W, T, d, N, H]
    """
    model.eval()
    
    y_norm = y_scaler.transform(targets)
    y_t = torch.FloatTensor(y_norm).to(device)
    
    with torch.no_grad():
        X_pred_norm = model(y_t).cpu().numpy()
    
    X_pred = x_scaler.inverse_transform(X_pred_norm)
    return X_pred


def format_geometry(geometry):
    """格式化输出几何参数"""
    D, W, T, d, N, H = geometry
    return (
        f"  D (外径): {D:.1f} μm\n"
        f"  W (线宽): {W:.2f} μm\n"
        f"  T (线厚): {T:.2f} μm\n"
        f"  d (内径): {d:.1f} μm\n"
        f"  N (匝数): {int(N)}\n"
        f"  H (衬底): {H:.1f} μm"
    )


if __name__ == "__main__":
    import argparse
    import os
    
    parser = argparse.ArgumentParser(description='电感逆向设计预测')
    parser.add_argument('--model', type=str, default='inductor_inverse_model.pth', help='模型路径')
    parser.add_argument('--L', type=float, default=None, help='目标电感值 (nH)')
    parser.add_argument('--Q', type=float, default=None, help='目标品质因数')
    parser.add_argument('--f0', type=float, default=None, help='目标自谐振频率 (GHz)')
    parser.add_argument('--batch', type=str, default=None, help='批量预测CSV路径')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = args.model
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在 '{model_path}'")
        print("请先运行 python inductor_train.py 训练模型")
        exit(1)
    
    print(f"加载模型: {model_path}")
    model, x_scaler, y_scaler = load_model(model_path, device)
    
    # 单样本预测
    if args.L is not None or args.Q is not None or args.f0 is not None:
        # 单位转换
        L = args.L * 1e-9 if args.L is not None else None  # nH -> H
        Q = args.Q if args.Q is not None else None
        f0 = args.f0 * 1e9 if args.f0 is not None else None  # GHz -> Hz
        
        print(f"\n=== 目标性能 ===")
        if args.L: print(f"  L = {args.L} nH")
        if args.Q: print(f"  Q = {args.Q}")
        if args.f0: print(f"  f0 = {args.f0} GHz")
        
        geometry = predict(model, x_scaler, y_scaler, L=L, Q=Q, f0=f0, device=device)
        
        print(f"\n=== 推荐几何参数 ===")
        print(format_geometry(geometry))
    
    # 批量预测
    elif args.batch is not None:
        if not os.path.exists(args.batch):
            print(f"错误: CSV文件不存在 '{args.batch}'")
            exit(1)
        
        import pandas as pd
        df = pd.read_csv(args.batch)
        
        if 'L' not in df.columns or 'Q' not in df.columns or 'f0' not in df.columns:
            print("错误: CSV必须包含 L, Q, f0 三列")
            exit(1)
        
        targets = df[['L', 'Q', 'f0']].values
        # 单位转换: L用nH, f0用GHz
        targets[:, 0] *= 1e-9
        targets[:, 2] *= 1e9
        
        geometries = batch_predict(model, x_scaler, y_scaler, targets, device)
        
        # 保存结果
        result_df = pd.DataFrame(geometries, columns=['D', 'W', 'T', 'd', 'N', 'H'])
        result_df['L_target_nH'] = df['L'].values
        result_df['Q_target'] = df['Q'].values
        result_df['f0_target_GHz'] = df['f0'].values
        
        output_path = args.batch.replace('.csv', '_result.csv')
        result_df.to_csv(output_path, index=False)
        print(f"批量预测结果已保存: {output_path}")
    
    # 交互模式
    else:
        print("\n=== 电感逆向设计 ===")
        print("输入目标性能 (L in nH, Q, f0 in GHz)，输出推荐几何参数")
        print("输入 'q' 退出\n")
        
        while True:
            try:
                user_input = input("目标性能 (L Q f0, 空格分隔): ").strip()
                if user_input.lower() == 'q':
                    break
                
                parts = user_input.split()
                if len(parts) != 3:
                    print("格式错误，请输入: L Q f0 (例如: 10 30 20)")
                    continue
                
                L, Q, f0 = [float(x) for x in parts]
                
                geometry = predict(
                    model, x_scaler, y_scaler,
                    L=L*1e-9, Q=Q, f0=f0*1e9,
                    device=device
                )
                
                print(f"\n推荐几何参数:")
                print(format_geometry(geometry))
                print()
                
            except ValueError:
                print("格式错误，请输入数字")
            except Exception as e:
                print(f"错误: {e}")
