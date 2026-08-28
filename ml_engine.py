import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest

class ParametricScreeningEngine:
    def __init__(self, dpat_k=3.0, slope_tolerance=2.5):
        self.dpat_k = dpat_k
        self.slope_tolerance = slope_tolerance
        self.regressor = HistGradientBoostingRegressor(loss='squared_error', max_iter=150, random_state=42)
        self.iso_forest = IsolationForest(contamination=0.03, random_state=42)
        self.dpat_lower = 0.0
        self.dpat_upper = 0.0

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        X['val_0h'] = df['val_0h']
        X['val_24h'] = df['val_24h']
        X['delta_24_0'] = df['val_24h'] - df['val_0h']
        X['early_slope'] = X['delta_24_0'] / 24.0
        X['relative_drift'] = X['delta_24_0'] / (np.abs(df['val_0h']) + 1e-5)
        return X

    def train_and_calibrate(self, df_train: pd.DataFrame):
        # Module A: DPAT calculation using Median & IQR
        median = df_train['val_0h'].median()
        iqr = df_train['val_0h'].quantile(0.75) - df_train['val_0h'].quantile(0.25)
        self.dpat_lower = median - (self.dpat_k * iqr)
        self.dpat_upper = median + (self.dpat_k * iqr)
        
        # Module B: Fit Drift Predictor
        X_train = self._extract_features(df_train)
        y_train = df_train['val_168h_actual']
        self.regressor.fit(X_train, y_train)
        self.iso_forest.fit(X_train[['val_0h', 'delta_24_0', 'early_slope']])

    def infer(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._extract_features(df)
        
        # 1. Module A Screening
        dpat_outlier = (df['val_0h'] < self.dpat_lower) | (df['val_0h'] > self.dpat_upper)
        iso_outlier = self.iso_forest.predict(X[['val_0h', 'delta_24_0', 'early_slope']]) == -1
        mod_a_flag = dpat_outlier | iso_outlier

        # 2. Module B Drift Forecast
        pred_168h = self.regressor.predict(X)
        pred_slope_24_168 = (pred_168h - df['val_24h']) / (168.0 - 24.0)
        
        # Dynamic Safety Slope Threshold
        typical_slope = np.median(X['early_slope'])
        slope_iqr = np.percentile(X['early_slope'], 75) - np.percentile(X['early_slope'], 25) + 1e-6
        max_slope_limit = typical_slope + (self.slope_tolerance * slope_iqr)
        
        mod_b_flag = (pred_slope_24_168 > max_slope_limit) | (pred_168h > df['datasheet_max'])
        
        # Composite Verdict
        verdict = np.where(mod_a_flag | mod_b_flag, "REJECT", "PASS")
        
        # Semantic QA Audit Explanations
        reasons = []
        for i in range(len(df)):
            part_reasons = []
            if dpat_outlier.iloc[i]:
                part_reasons.append(f"DPAT breach: 0h value ({df['val_0h'].iloc[i]:.2f}uA) outside [{self.dpat_lower:.2f}, {self.dpat_upper:.2f}]")
            if iso_outlier[i]:
                part_reasons.append("Multivariate anomaly in 0-24h trajectory")
            if mod_b_flag.iloc[i]:
                part_reasons.append(f"Projected 168h value ({pred_168h[i]:.2f}uA) breaches safe slope envelope")
            if not part_reasons:
                part_reasons.append("Nominal parametric stability verified.")
            reasons.append(" | ".join(part_reasons))

        res = df.copy()
        res['pred_168h'] = np.round(pred_168h, 3)
        res['predicted_slope'] = np.round(pred_slope_24_168, 4)
        res['status'] = verdict
        res['qa_reason'] = reasons
        return res