"""
电感数据集生成器 - 工具类
基于更真实的电磁学模型生成数据
"""

import numpy as np
import pandas as pd


class InductorDataGenerator:
    """片上电感数据集生成器 - 改进版"""
    
    def __init__(self, seed=42):
        self.seed = seed
        np.random.seed(seed)
        
        # 物理常数
        self.epsilon0 = 8.85e-12
        self.epsilonr_SiO2 = 4.2
        self.mu0 = 4e-7 * np.pi
        self.rho_Cu = 1.68e-8
    
    def generate(self, n_samples=1000, noise_level=0.05, valid_range=None):
        """
        生成电感数据集
        
        Args:
            n_samples: 样本数量
            noise_level: 基础噪声水平
            valid_range: 有效范围约束
        """
        X, y = self._generate_correlated(n_samples)
        X, y = self._add_realistic_noise(X, y, noise_level)
        
        if valid_range:
            mask = self._filter_valid(X, y, valid_range)
            X, y = X[mask], y[mask]
        
        return X, y
    
    def _generate_correlated(self, n_samples):
        """
        生成具有相关性的真实数据分布
        真实电感设计中，几何参数不是独立的
        """
        # 使用准随机序列获得更均匀的分布
        from scipy.stats import qmc
        
        sampler = qmc.LatinHypercube(d=6)
        u = sampler.random(n=n_samples)
        
        # 几何参数范围 (更真实的工艺参数)
        D_min, D_max = 50, 500       # μm
        W_min, W_max = 2, 20         # μm
        T_min, T_max = 0.5, 15        # μm
        N_min, N_max = 1, 20          # 匝
        H_min, H_max = 100, 700      # μm
        
        # 映射到物理范围
        D = u[:, 0] * (D_max - D_min) + D_min
        W = u[:, 1] * (W_max - W_min) + W_min
        T = u[:, 2] * (T_max - T_min) + T_min
        N = np.round(u[:, 3] * (N_max - N_min) + N_min).astype(int)
        H = u[:, 4] * (H_max - H_min) + H_min
        
        # 内径d与外径D相关 (典型平面电感比例)
        d = D * (0.2 + u[:, 5] * 0.5)  # d/D 在 0.2-0.7 之间
        
        # 确保 d < D
        d = np.minimum(d, D * 0.85)
        
        X = np.column_stack([D, W, T, d, N, H])
        
        # 计算电磁性能
        y = self._compute_electromagnetic(X)
        
        return X, y
    
    def _compute_electromagnetic(self, X):
        """基于更真实的模型计算电磁性能"""
        D, W, T, d, N, H = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5]
        n = len(D)
        
        # 平均半径和线圈宽度
        r = (D + d) / 2
        w = (D - d) / 2
        
        # ===== 电感计算 =====
        # 平面电感更准确的公式 (Monreal公式)
        # L = L_s + L_m, 考虑自感和互感
        L_s = 2e-7 * N**2 * r * (np.log(2.46 / (w / r + 0.5)) + 0.2 * (w / r + 0.5)**2 - 0.43)
        L_s = np.maximum(L_s, 1e-10)  # 避免负值
        L_s *= 1e-9  # nH
        
        # ===== 寄生电容 =====
        # 匝间电容 (更真实的模型)
        C_interturn = self.epsilon0 * self.epsilonr_SiO2 * N * W * T / (T + 1e-6) * 1e-12
        # 线圈对衬底电容
        C_substrate = self.epsilon0 * self.epsilonr_SiO2 * np.pi * r * W / (H * 1e-6 + 1)
        C = C_interturn + 0.3 * C_substrate
        
        # ===== 自谐振频率 =====
        f0 = 1 / (2 * np.pi * np.sqrt(L_s * 1e-9 * C))
        f0 = np.clip(f0, 0.5e9, 60e9)
        
        # ===== 品质因数Q =====
        # 直流电阻
        length = 2 * np.pi * r * N * 1e-6
        R_dc = self.rho_Cu * length / (W * T * 1e-12)
        
        # 趋肤效应
        skin_depth = np.sqrt(self.rho_Cu / (np.pi * f0 * self.mu0))
        k_skin = np.minimum(W / (2 * skin_depth + 1e-9), 8)
        R_skin = R_dc * k_skin
        
        # 边缘效应 (proximity effect)
        k_prox = 1 + 0.5 * (N / 10) * (f0 / 10e9)
        R_ac = R_skin * k_prox
        
        # 衬底损耗 (涡流)
        R_sub = 0.1 * R_dc * (f0 / 10e9)
        R_total = R_ac + R_sub
        
        # Q值 = 储能 / 耗能
        omega = 2 * np.pi * f0
        Q_inductive = omega * L_s * 1e-9 / (R_total + 1e-9)
        
        # 考虑电容效应的Q
        Q = Q_inductive / (1 + (f0 / f0)**2 * 0.1)
        Q = np.clip(Q, 3, 100)
        
        y = np.column_stack([L_s, Q, f0])
        return y
    
    def _add_realistic_noise(self, X, y, noise_level):
        """
        添加更真实的噪声
        真实HFSS仿真误差来源：
        - L: ~2-5% 误差
        - Q: ~5-15% 误差 (低Q更不准)
        - f0: ~3-8% 误差
        """
        n = y.shape[0]
        
        # 噪声与参数本身相关 (大值误差更大)
        L_noise = noise_level * (1 + 0.3 * np.random.randn(n)) * (1 + 0.1 * np.log(y[:, 0] * 1e9 + 1))
        Q_noise = noise_level * 1.5 * (1 + 0.5 * np.random.randn(n)) / np.sqrt(y[:, 1])
        f0_noise = noise_level * 0.8 * (1 + 0.2 * np.random.randn(n))
        
        # 添加系统偏差
        y[:, 0] *= (1 + L_noise * np.random.randn(n))
        y[:, 1] *= (1 + Q_noise * np.random.randn(n))
        y[:, 2] *= (1 + f0_noise * np.random.randn(n))
        
        # 确保物理约束
        y[:, 0] = np.maximum(y[:, 0], 1e-12)
        y[:, 1] = np.maximum(y[:, 1], 1)
        y[:, 2] = np.clip(y[:, 2], 0.1e9, 100e9)
        
        return X, y
    
    def _filter_valid(self, X, y, valid_range):
        """过滤无效样本"""
        mask = np.ones(y.shape[0], dtype=bool)
        if 'L' in valid_range:
            mask &= (y[:, 0] >= valid_range['L'][0]) & (y[:, 0] <= valid_range['L'][1])
        if 'Q' in valid_range:
            mask &= (y[:, 1] >= valid_range['Q'][0]) & (y[:, 1] <= valid_range['Q'][1])
        if 'f0' in valid_range:
            mask &= (y[:, 2] >= valid_range['f0'][0]) & (y[:, 2] <= valid_range['f0'][1])
        return mask
    
    @staticmethod
    def save_csv(X, y, feature_names, target_names, path):
        """保存为CSV"""
        df = pd.DataFrame(X, columns=feature_names)
        for i, name in enumerate(target_names):
            df[name] = y[:, i]
        df.to_csv(path, index=False)
        print(f"数据集已保存: {path} ({len(df)}样本)")
        return df
    
    @staticmethod
    def load_csv(path):
        """加载CSV"""
        df = pd.read_csv(path)
        feature_cols = ['D', 'W', 'T', 'd', 'N', 'H']
        target_cols = ['L', 'Q', 'f0']
        X = df[feature_cols].values
        y = df[target_cols].values
        return X, y, feature_cols, target_cols


if __name__ == "__main__":
    from scipy.stats import qmc
    
    gen = InductorDataGenerator(seed=42)
    X, y = gen.generate(n_samples=1000, noise_level=0.05)
    
    print("=== 改进的数据集统计 ===")
    print(f"样本数: {len(y)}")
    print(f"D (外径): [{X[:,0].min():.1f}, {X[:,0].max():.1f}] μm")
    print(f"W (线宽): [{X[:,1].min():.1f}, {X[:,1].max():.1f}] μm")
    print(f"T (线厚): [{X[:,2].min():.1f}, {X[:,2].max():.1f}] μm")
    print(f"d (内径): [{X[:,3].min():.1f}, {X[:,3].max():.1f}] μm")
    print(f"N (匝数): [{X[:,4].min():.0f}, {X[:,4].max():.0f}]")
    print(f"H (衬底): [{X[:,5].min():.1f}, {X[:,5].max():.1f}] μm")
    print(f"\nL (电感): [{y[:,0].min()*1e9:.2f}, {y[:,0].max()*1e9:.2f}] nH")
    print(f"Q (品质因数): [{y[:,1].min():.1f}, {y[:,1].max():.1f}]")
    print(f"f0 (谐振频率): [{y[:,2].min()*1e-9:.2f}, {y[:,2].max()*1e-9:.2f}] GHz")
    
    # 检查数据相关性
    print("\n=== 数据相关性 ===")
    print(f"L vs N 相关系数: {np.corrcoef(y[:,0], X[:,4])[0,1]:.3f}")
    print(f"L vs D 相关系数: {np.corrcoef(y[:,0], X[:,0])[0,1]:.3f}")
    print(f"Q vs f0 相关系数: {np.corrcoef(y[:,1], y[:,2])[0,1]:.3f}")
