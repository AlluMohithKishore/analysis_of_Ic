import numpy as np
import pandas as pd

def generate_wafer_burnin_data(n_rows=10, n_cols=10, seed=42):
    np.random.seed(seed)
    total_dies = n_rows * n_cols
    
    die_ids = [f"DIE_{r}_{c}" for r in range(n_rows) for c in range(n_cols)]
    row_coords = [r for r in range(n_rows) for _ in range(n_cols)]
    col_coords = [c for _ in range(n_rows) for c in range(n_cols)]
    
    # Baseline nominal standby leakage current (Iddq in uA) ~ Normal(10, 1.2)
    val_0h = np.random.normal(10.0, 1.2, total_dies)
    
    # 5% Static/DPAT Outliers at 0h
    outlier_idx = np.random.choice(total_dies, size=max(1, int(0.05 * total_dies)), replace=False)
    val_0h[outlier_idx] += np.random.uniform(18.0, 25.0, len(outlier_idx))
    
    # Sub-linear power-law wear-out kinetics: V(t) = V0 + A * (t^0.5)
    kinetic_rate = np.random.uniform(0.15, 0.35, total_dies)
    
    # 8% Latent Drift Anomalies
    latent_idx = np.random.choice(
        [i for i in range(total_dies) if i not in outlier_idx],
        size=max(1, int(0.08 * total_dies)),
        replace=False
    )
    kinetic_rate[latent_idx] += np.random.uniform(1.8, 3.2, len(latent_idx))
    
    val_24h = val_0h + kinetic_rate * (24 ** 0.5) + np.random.normal(0, 0.1, total_dies)
    val_96h = val_0h + kinetic_rate * (96 ** 0.5) + np.random.normal(0, 0.2, total_dies)
    val_168h = val_0h + kinetic_rate * (168 ** 0.5) + np.random.normal(0, 0.3, total_dies)
    
    df = pd.DataFrame({
        'die_id': die_ids,
        'grid_x': col_coords,
        'grid_y': row_coords,
        'val_0h': np.round(val_0h, 3),
        'val_24h': np.round(val_24h, 3),
        'val_96h': np.round(val_96h, 3),
        'val_168h_actual': np.round(val_168h, 3),
        'datasheet_max': 50.0
    })
    return df