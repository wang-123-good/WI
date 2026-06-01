import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from joblib import dump


class SlidingWindowDataLoaderSimple:
    def __init__(
        self,
        file_path,
        target_col='nat_demand',
        window_size=168,
        horizon=1,
        save_dir='npy_data',
        drop_holiday_id=True
    ):
        self.file_path = file_path
        self.target_col = target_col
        self.window_size = window_size
        self.horizon = horizon
        self.save_dir = save_dir
        self.drop_holiday_id = drop_holiday_id

        os.makedirs(save_dir, exist_ok=True)

        # 加载数据
        self.data = pd.read_csv(file_path)

        assert 'datetime' in self.data.columns, "缺少 datetime 列"
        assert target_col in self.data.columns, f"缺少目标列: {target_col}"

        self.data['datetime'] = pd.to_datetime(self.data['datetime'])
        self.data = self.data.sort_values(by='datetime').reset_index(drop=True)

        # 检查时间是否连续
        time_diff = self.data['datetime'].diff().dropna()
        abnormal_diff = time_diff[time_diff != pd.Timedelta(hours=1)]

        if len(abnormal_diff) > 0:
            print("⚠️ 警告：时间序列存在非 1 小时间隔，请检查数据连续性！")
            print(abnormal_diff.head())
        else:
            print("✅ 时间序列连续，间隔均为 1 小时")

        # 删除 Holiday_ID，避免把类别编号当成连续变量
        if self.drop_holiday_id and 'Holiday_ID' in self.data.columns:
            self.data = self.data.drop(columns=['Holiday_ID'])
            print("✅ 已删除 Holiday_ID，避免类别编号造成伪连续关系")

        # 特征列，包含目标列 nat_demand
        self.feature_cols = [
            col for col in self.data.columns
            if col != 'datetime'
        ]

        # 检查缺失值
        missing_count = self.data[self.feature_cols].isna().sum().sum()
        if missing_count > 0:
            print(f"⚠️ 警告：数据中存在 {missing_count} 个缺失值，将使用前向填充和后向填充处理")
            self.data[self.feature_cols] = self.data[self.feature_cols].ffill().bfill()
        else:
            print("✅ 数据无缺失值")

        # 按时间顺序划分
        total_len = len(self.data)
        train_size = int(total_len * 0.7)
        val_size = int(total_len * 0.15)

        self.train_df = self.data.iloc[:train_size].reset_index(drop=True)
        self.val_df = self.data.iloc[train_size:train_size + val_size].reset_index(drop=True)
        self.test_df = self.data.iloc[train_size + val_size:].reset_index(drop=True)

        print("========== 数据时间范围 ==========")
        print(f"Train: {self.train_df['datetime'].iloc[0]} 到 {self.train_df['datetime'].iloc[-1]}")
        print(f"Val:   {self.val_df['datetime'].iloc[0]} 到 {self.val_df['datetime'].iloc[-1]}")
        print(f"Test:  {self.test_df['datetime'].iloc[0]} 到 {self.test_df['datetime'].iloc[-1]}")

        # 标准化器
        self.scaler_X = MinMaxScaler()
        self.scaler_y = StandardScaler()

    def _create_sliding_window(self, X, y):
        X_seq, y_seq = [], []

        max_i = len(X) - self.window_size - self.horizon + 1

        for i in range(max_i):
            X_seq.append(X[i:i + self.window_size])
            y_seq.append(y[i + self.window_size + self.horizon - 1])

        return np.array(X_seq), np.array(y_seq)

    def process_and_save(self):
        # 只用训练集 fit，避免数据泄漏
        X_train_raw = self.scaler_X.fit_transform(self.train_df[self.feature_cols])
        y_train_raw = self.scaler_y.fit_transform(self.train_df[[self.target_col]]).flatten()

        X_val_raw = self.scaler_X.transform(self.val_df[self.feature_cols])
        y_val_raw = self.scaler_y.transform(self.val_df[[self.target_col]]).flatten()

        X_test_raw = self.scaler_X.transform(self.test_df[self.feature_cols])
        y_test_raw = self.scaler_y.transform(self.test_df[[self.target_col]]).flatten()

        # 滑窗构造
        X_train, y_train = self._create_sliding_window(X_train_raw, y_train_raw)
        X_val, y_val = self._create_sliding_window(X_val_raw, y_val_raw)
        X_test, y_test = self._create_sliding_window(X_test_raw, y_test_raw)

        # 保存 npy
        np.save(f"{self.save_dir}/X_train.npy", X_train)
        np.save(f"{self.save_dir}/y_train.npy", y_train)
        np.save(f"{self.save_dir}/X_val.npy", X_val)
        np.save(f"{self.save_dir}/y_val.npy", y_val)
        np.save(f"{self.save_dir}/X_test.npy", X_test)
        np.save(f"{self.save_dir}/y_test.npy", y_test)

        # 保存特征名
        np.save(
            f"{self.save_dir}/feature_names.npy",
            np.array(self.feature_cols, dtype=object)
        )

        np.save(
            f"{self.save_dir}/feature_cols.npy",
            np.array(self.feature_cols, dtype=object)
        )

        pd.DataFrame({"feature": self.feature_cols}).to_csv(
            f"{self.save_dir}/feature_names.csv",
            index=False,
            encoding="utf-8-sig"
        )

        pd.DataFrame({"feature": self.feature_cols}).to_csv(
            f"{self.save_dir}/feature_cols.csv",
            index=False,
            encoding="utf-8-sig"
        )

        # 保存标准化器
        dump(self.scaler_X, f"{self.save_dir}/scaler_X.pkl")
        dump(self.scaler_y, f"{self.save_dir}/scaler_y.pkl")

        print("\n========== 滑窗构造完成 ==========")
        print(f"window_size = {self.window_size}")
        print(f"horizon     = {self.horizon}")
        print(f"feature_dim = {len(self.feature_cols)}")
        print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
        print(f"X_val   shape: {X_val.shape}, y_val   shape: {y_val.shape}")
        print(f"X_test  shape: {X_test.shape}, y_test  shape: {y_test.shape}")

        print(f"\n✅ 特征列名已保存至 {self.save_dir}/feature_names.npy 和 feature_names.csv")
        print(f"✅ scaler_X.pkl 和 scaler_y.pkl 已保存至 {self.save_dir}/")
        print(f"✅ 所有 npy 数据已保存至 {self.save_dir}/")


if __name__ == "__main__":
    loader = SlidingWindowDataLoaderSimple(
        file_path="2016.csv",
        target_col="nat_demand",
        window_size=72,
        horizon=1,
        save_dir="npy_data",
        drop_holiday_id=True
    )

    loader.process_and_save()