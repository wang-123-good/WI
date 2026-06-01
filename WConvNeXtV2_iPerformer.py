import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from joblib import load



SEED = 42

BATCH_SIZE = 64
EPOCHS = 80
PATIENCE = 15
LR = 0.001
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0

# 学习率调度器参数
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 5
MIN_LR = 1e-6


STAGE_DIMS = (64, 128)
STAGE_DEPTHS = (2, 2)

CONV_KERNEL_SIZE = 3
CONV_MLP_RATIO = 4
DROP_PATH_RATE = 0.05


USE_FEATURE_POS_EMBED = True


D_MODEL = 64
NUM_LAYERS = 3
N_HEADS = 4
NB_FEATURES = 64
DIM_FEEDFORWARD = 128
DROPOUT = 0.1

OUT_DIR = "train_results/WConvNeXtV2_iPerformer"
FIG_DIR = f"{OUT_DIR}/figures"
RES_DIR = f"{OUT_DIR}/results"



def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# =========================================================
# 2. 加载数据
# =========================================================

X_train = np.load("npy_data/X_train.npy")
y_train = np.load("npy_data/y_train.npy")

X_val = np.load("npy_data/X_val.npy")
y_val = np.load("npy_data/y_val.npy")

X_test = np.load("npy_data/X_test.npy")
y_test = np.load("npy_data/y_test.npy")

scaler_y = load("npy_data/scaler_y.pkl")

print("========== 数据形状 ==========")
print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_val:   {X_val.shape}, y_val:   {y_val.shape}")
print(f"X_test:  {X_test.shape}, y_test:  {y_test.shape}")

SEQ_LEN = X_train.shape[1]
INPUT_DIM = X_train.shape[2]

torch_X_train = torch.tensor(X_train, dtype=torch.float32)
torch_y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)

torch_X_val = torch.tensor(X_val, dtype=torch.float32)
torch_y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)

torch_X_test = torch.tensor(X_test, dtype=torch.float32)
torch_y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)


feature_names = None
possible_feature_files = [
    "npy_data/feature_names.npy",
    "npy_data/feature_cols.npy",
    "npy_data/feature_names.csv",
    "npy_data/feature_cols.csv"
]

for f in possible_feature_files:
    if os.path.exists(f):
        try:
            if f.endswith(".npy"):
                feature_names = list(np.load(f, allow_pickle=True))
            elif f.endswith(".csv"):
                tmp = pd.read_csv(f)
                if tmp.shape[1] == 1:
                    feature_names = tmp.iloc[:, 0].astype(str).tolist()
                else:
                    feature_names = tmp.columns.astype(str).tolist()

            print(f"已读取特征名文件: {f}")
            break

        except Exception as e:
            print(f"特征名文件读取失败: {f}, 原因: {e}")

if feature_names is None or len(feature_names) != INPUT_DIM:
    feature_names = [f"Feature_{i}" for i in range(INPUT_DIM)]
    print("未找到有效特征名文件，已自动使用 Feature_0, Feature_1... 命名")


# =========================================================
# 3. 模型结构
# =========================================================


class DropPath(nn.Module):

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x

        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)

        random_tensor = keep_prob + torch.rand(
            shape,
            dtype=x.dtype,
            device=x.device
        )
        random_tensor.floor_()

        return x.div(keep_prob) * random_tensor



class GRN1D(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))
        self.eps = eps

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=1, keepdim=True)  # [B,1,C]
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)  # [B,1,C]

        return self.gamma * (x * nx) + self.beta + x



class ConvNeXtV2Block1D(nn.Module):
    """
    1D ConvNeXtV2 Block
    """

    def __init__(
            self,
            dim,
            kernel_size=3,
            mlp_ratio=4,
            drop_path=0.0
    ):
        super().__init__()

        padding = kernel_size // 2

        self.dwconv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            padding=padding,
            groups=dim
        )

        self.norm = nn.LayerNorm(dim, eps=1e-6)

        hidden_dim = int(dim * mlp_ratio)

        self.pwconv1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.grn = GRN1D(hidden_dim)
        self.pwconv2 = nn.Linear(hidden_dim, dim)

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        shortcut = x

        x = self.dwconv(x)  # [B,C,T]

        x = x.transpose(1, 2)  # [B,T,C]
        x = self.norm(x)

        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)

        x = x.transpose(1, 2)  # [B,C,T]

        x = shortcut + self.drop_path(x)

        return x




class WaveletDownsampleLayer1D(nn.Module):


    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.in_dim = in_dim

        # 1. 明确低通和高通小波基
        filter_approx = torch.tensor([1.0, 1.0]) / math.sqrt(2.0)
        filter_detail = torch.tensor([1.0, -1.0]) / math.sqrt(2.0)

        # 2. 构建 PyTorch 期望的 Depthwise 卷积核形状：[out_channels, in_channels/groups, kernel_size]
        # 即：[in_dim * 2, 1, 2]
        kernel_weight = torch.zeros(in_dim * 2, 1, 2)
        for i in range(in_dim):
            kernel_weight[i * 2, 0, :] = filter_approx
            kernel_weight[i * 2 + 1, 0, :] = filter_detail

        self.register_buffer('wavelet_kernel', kernel_weight)


        self.projector = nn.Conv1d(
            in_channels=in_dim * 2,
            out_channels=out_dim,
            kernel_size=1,
            stride=1,
            padding=0
        )

    def forward(self, x):

        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x.transpose(1, 2)


        T = x.size(-1)
        if T % 2 != 0:
            x = nn.functional.pad(x, (0, 1), mode='constant', value=0.0)


        dwt_out = nn.functional.conv1d(
            x,
            weight=self.wavelet_kernel,
            stride=2,
            padding=0,
            groups=self.in_dim
        )


        B, _, T_half = dwt_out.shape
        dwt_out = dwt_out.view(B, self.in_dim, 2, T_half)
        approx = dwt_out[:, :, 0, :]
        detail = dwt_out[:, :, 1, :]


        x_split = torch.cat([approx, detail], dim=1)


        x_out = self.projector(x_split)
        return x_out


def compute_encoded_seq_len(seq_len, num_downsamples):

    length = int(seq_len)
    for _ in range(num_downsamples):
        length = (length + 1) // 2
    return max(length, 1)




class StageWiseConvNeXtV2Encoder1D(nn.Module):


    def __init__(
            self,
            input_dim,
            seq_len,
            stage_dims=(64, 128),
            stage_depths=(1, 1),
            kernel_size=3,
            mlp_ratio=4,
            drop_path_rate=0.05
    ):
        super().__init__()

        assert len(stage_dims) == len(stage_depths)
        assert len(stage_dims) >= 1

        self.input_dim = input_dim
        self.seq_len = seq_len
        self.stage_dims = stage_dims
        self.stage_depths = stage_depths
        self.num_stages = len(stage_dims)

        self.num_downsamples = self.num_stages - 1
        self.encoded_seq_len = compute_encoded_seq_len(seq_len, self.num_downsamples)
        self.output_dim = stage_dims[-1]

        self.stem = nn.Conv1d(
            in_channels=input_dim,
            out_channels=stage_dims[0],
            kernel_size=1,
            stride=1,
            padding=0
        )

        total_blocks = sum(stage_depths)
        if total_blocks > 1:
            dp_rates = torch.linspace(0, drop_path_rate, total_blocks).tolist()
        else:
            dp_rates = [drop_path_rate]

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        block_idx = 0

        for stage_idx in range(self.num_stages):
            dim = stage_dims[stage_idx]
            depth = stage_depths[stage_idx]

            blocks = []
            for _ in range(depth):
                blocks.append(
                    ConvNeXtV2Block1D(
                        dim=dim,
                        kernel_size=kernel_size,
                        mlp_ratio=mlp_ratio,
                        drop_path=dp_rates[block_idx]
                    )
                )
                block_idx += 1

            self.stages.append(nn.Sequential(*blocks))

            if stage_idx < self.num_stages - 1:
                # 接入小波下采样层替换原有步长卷积
                self.downsamples.append(
                    WaveletDownsampleLayer1D(
                        in_dim=stage_dims[stage_idx],
                        out_dim=stage_dims[stage_idx + 1]
                    )
                )

        self.out_norm = nn.LayerNorm(self.output_dim, eps=1e-6)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.stem(x)

        for stage_idx in range(self.num_stages):
            x = self.stages[stage_idx](x)

            if stage_idx < self.num_stages - 1:
                x = self.downsamples[stage_idx](x)

        x = x.transpose(1, 2)
        x = self.out_norm(x)

        return x



def create_projection_matrix(num_features, dim, num_heads):
    projection = torch.randn(num_heads, num_features, dim)
    projection = projection / torch.norm(
        projection,
        dim=-1,
        keepdim=True
    ).clamp(min=1e-6)

    return projection


def softmax_kernel(data, projection_matrix, eps=1e-6):
    B, H, N, Dh = data.shape

    data_normalizer = Dh ** -0.25
    data = data * data_normalizer

    projected = torch.einsum(
        "bhnd,hmd->bhnm",
        data,
        projection_matrix.to(data.device)
    )

    diag_term = (data ** 2).sum(dim=-1, keepdim=True) / 2.0
    projected = projected - diag_term

    max_val = projected.reshape(B, H, -1).max(dim=-1, keepdim=True)[0].reshape(B, H, 1, 1)
    projected = projected - max_val.detach()

    return torch.exp(projected) + eps


class PerformerAttention(nn.Module):
    def __init__(
            self,
            d_model=64,
            n_heads=4,
            nb_features=64,
            dropout=0.1
    ):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.nb_features = nb_features

        self.to_q = nn.Linear(d_model, d_model)
        self.to_k = nn.Linear(d_model, d_model)
        self.to_v = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        projection = create_projection_matrix(
            nb_features,
            self.head_dim,
            n_heads
        )

        self.register_buffer("projection_matrix", projection)

    def forward(self, x):
        B, N, C = x.shape

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        q_prime = softmax_kernel(q, self.projection_matrix)
        k_prime = softmax_kernel(k, self.projection_matrix)

        kv = torch.einsum("bhnm,bhnd->bhmd", k_prime, v)
        k_sum = k_prime.sum(dim=2)

        z = 1.0 / (torch.einsum("bhnm,bhm->bhn", q_prime, k_sum) + 1e-6)

        out = torch.einsum("bhnm,bhmd,bhn->bhnd", q_prime, kv, z)

        out = out.transpose(1, 2).contiguous().view(B, N, C)
        out = self.out_proj(out)
        out = self.dropout(out)

        return out


class iPerformerEncoderLayer(nn.Module):
    def __init__(
            self,
            d_model=64,
            n_heads=4,
            nb_features=64,
            dim_feedforward=128,
            dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)

        self.attn = PerformerAttention(
            d_model=d_model,
            n_heads=n_heads,
            nb_features=nb_features,
            dropout=dropout
        )

        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x



class StageWiseConvNeXtV2_iPerformerModel(nn.Module):


    def __init__(
            self,
            input_dim,
            seq_len,

            stage_dims=(64, 128),
            stage_depths=(1, 1),
            conv_kernel_size=3,
            conv_mlp_ratio=4,
            drop_path_rate=0.05,

            use_feature_pos_embed=True,

            d_model=64,
            num_layers=3,
            n_heads=4,
            nb_features=64,
            dim_feedforward=128,
            dropout=0.1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.seq_len = seq_len
        self.stage_dims = stage_dims
        self.stage_depths = stage_depths
        self.use_feature_pos_embed = use_feature_pos_embed

        self.convnextv2 = StageWiseConvNeXtV2Encoder1D(
            input_dim=input_dim,
            seq_len=seq_len,
            stage_dims=stage_dims,
            stage_depths=stage_depths,
            kernel_size=conv_kernel_size,
            mlp_ratio=conv_mlp_ratio,
            drop_path_rate=drop_path_rate
        )

        self.encoded_seq_len = self.convnextv2.encoded_seq_len
        self.conv_out_dim = self.convnextv2.output_dim

        self.value_embedding = nn.Linear(self.encoded_seq_len, d_model)

        if self.use_feature_pos_embed:
            self.feature_pos_embed = nn.Parameter(
                torch.zeros(1, self.conv_out_dim, d_model)
            )
        else:
            self.feature_pos_embed = None

        self.layers = nn.ModuleList([
            iPerformerEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                nb_features=nb_features,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, return_features=False):
        x = self.convnextv2(x)

        x = x.transpose(1, 2)
        x = self.value_embedding(x)

        if self.feature_pos_embed is not None:
            x = x + self.feature_pos_embed[:, :x.size(1), :]

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        pooled = x.mean(dim=1)
        out = self.head(pooled)

        if return_features:
            return out, x, pooled

        return out



model = StageWiseConvNeXtV2_iPerformerModel(
    input_dim=INPUT_DIM,
    seq_len=SEQ_LEN,

    stage_dims=STAGE_DIMS,
    stage_depths=STAGE_DEPTHS,
    conv_kernel_size=CONV_KERNEL_SIZE,
    conv_mlp_ratio=CONV_MLP_RATIO,
    drop_path_rate=DROP_PATH_RATE,

    use_feature_pos_embed=USE_FEATURE_POS_EMBED,

    d_model=D_MODEL,
    num_layers=NUM_LAYERS,
    n_heads=N_HEADS,
    nb_features=NB_FEATURES,
    dim_feedforward=DIM_FEEDFORWARD,
    dropout=DROPOUT
).to(device)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


total_params, trainable_params = count_parameters(model)

print("\n========== 模型结构检查 ==========")
print(f"Original SEQ_LEN: {SEQ_LEN}")
print(f"Encoded SEQ_LEN after Wavelet downsampling: {model.encoded_seq_len}")
print(f"Conv output dim: {model.conv_out_dim}")
print(f"Stage dims: {STAGE_DIMS}")
print(f"Stage depths: {STAGE_DEPTHS}")

print("\n========== 参数量 ==========")
print(f"Total params: {total_params}")
print(f"Trainable params: {trainable_params}")

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=SCHEDULER_FACTOR,
    patience=SCHEDULER_PATIENCE,
    min_lr=MIN_LR,
    verbose=True
)

criterion = nn.SmoothL1Loss()

train_loader = DataLoader(
    TensorDataset(torch_X_train, torch_y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(torch_X_val, torch_y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    TensorDataset(torch_X_test, torch_y_test),
    batch_size=BATCH_SIZE,
    shuffle=False
)

config = {
    "model": "WConvNeXtV2-iPerformer",
    "structure": "Stage-wise 1D ConvNeXtV2 Encoder with Haar DWT downsampling + Inverted Performer",
    "input_dim": INPUT_DIM,
    "original_seq_len": SEQ_LEN,
    "encoded_seq_len": model.encoded_seq_len,
    "stage_dims": str(STAGE_DIMS),
    "stage_depths": str(STAGE_DEPTHS),
    "conv_kernel_size": CONV_KERNEL_SIZE,
    "conv_mlp_ratio": CONV_MLP_RATIO,
    "drop_path_rate": DROP_PATH_RATE,
    "use_feature_pos_embed": USE_FEATURE_POS_EMBED,
    "d_model": D_MODEL,
    "num_layers": NUM_LAYERS,
    "n_heads": N_HEADS,
    "nb_features": NB_FEATURES,
    "dim_feedforward": DIM_FEEDFORWARD,
    "dropout": DROPOUT,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "optimizer": "AdamW",
    "scheduler": "ReduceLROnPlateau",
    "scheduler_factor": SCHEDULER_FACTOR,
    "scheduler_patience": SCHEDULER_PATIENCE,
    "min_lr": MIN_LR,
    "loss": "SmoothL1Loss",
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "patience": PATIENCE,
    "device": str(device),
    "total_params": total_params,
    "trainable_params": trainable_params,
    "train_samples": len(X_train),
    "val_samples": len(X_val),
    "test_samples": len(X_test)
}

pd.DataFrame([config]).to_csv(
    f"{RES_DIR}/experiment_config.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== 实验配置 ==========")
for k, v in config.items():
    print(f"{k}: {v}")


train_losses = []
val_losses = []
learning_rates = []

best_val_loss = float("inf")
best_epoch = 0
patience_counter = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss_total = 0.0

    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRAD_CLIP
        )
        optimizer.step()
        train_loss_total += loss.item() * xb.size(0)

    train_loss = train_loss_total / len(train_loader.dataset)

    model.eval()
    val_loss_total = 0.0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            out = model(xb)
            loss = criterion(out, yb)
            val_loss_total += loss.item() * xb.size(0)

    val_loss = val_loss_total / len(val_loader.dataset)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]["lr"]
    learning_rates.append(current_lr)

    print(
        f"Epoch {epoch + 1:03d}/{EPOCHS} | "
        f"Train Loss={train_loss:.6f} | "
        f"Val Loss={val_loss:.6f} | "
        f"LR={current_lr:.8f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        patience_counter = 0
        torch.save(model.state_dict(), f"{RES_DIR}/best_model.pth")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping triggered at epoch {epoch + 1}. Best epoch = {best_epoch}")
            break

loss_df = pd.DataFrame({
    "epoch": np.arange(1, len(train_losses) + 1),
    "train_loss": train_losses,
    "val_loss": val_losses,
    "learning_rate": learning_rates
})

loss_df.to_csv(
    f"{RES_DIR}/training_log.csv",
    index=False,
    encoding="utf-8-sig"
)

model.load_state_dict(
    torch.load(
        f"{RES_DIR}/best_model.pth",
        map_location=device
    )
)
model.to(device)
model.eval()

print(f"\n已加载验证集最优模型：Epoch {best_epoch}, Best Val Loss={best_val_loss:.6f}")



def predict_point(model, X_tensor, batch_size=256):
    model.eval()
    loader = DataLoader(
        TensorDataset(X_tensor),
        batch_size=batch_size,
        shuffle=False
    )
    preds = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            out = model(xb)
            pred = out.squeeze(-1)
            preds.append(pred.cpu().numpy())
    pred_mean = np.concatenate(preds, axis=0)
    return pred_mean, pred_mean.copy()


def inverse_mean(arr):
    return scaler_y.inverse_transform(arr.reshape(-1, 1))


train_pred, train_direct_mean = predict_point(model, torch_X_train)
val_pred, val_direct_mean = predict_point(model, torch_X_val)
test_pred, test_direct_mean = predict_point(model, torch_X_test)

train_pred_inv = inverse_mean(train_pred)
val_pred_inv = inverse_mean(val_pred)
test_pred_inv = inverse_mean(test_pred)

y_train_inv = scaler_y.inverse_transform(y_train.reshape(-1, 1))
y_val_inv = scaler_y.inverse_transform(y_val.reshape(-1, 1))
y_test_inv = scaler_y.inverse_transform(y_test.reshape(-1, 1))

val_residual_for_std = (val_pred_inv - y_val_inv).flatten()
residual_std = float(np.std(val_residual_for_std, ddof=1) + 1e-8)

train_std_inv = np.full_like(train_pred_inv, residual_std)
val_std_inv = np.full_like(val_pred_inv, residual_std)
test_std_inv = np.full_like(test_pred_inv, residual_std)

train_lower = train_pred_inv - 1.96 * train_std_inv
train_upper = train_pred_inv + 1.96 * train_std_inv

val_lower = val_pred_inv - 1.96 * val_std_inv
val_upper = val_pred_inv + 1.96 * val_std_inv

test_lower = test_pred_inv - 1.96 * test_std_inv
test_upper = test_pred_inv + 1.96 * test_std_inv



def rmse_score(y_true, y_pred):
    try:
        return mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        return np.sqrt(mean_squared_error(y_true, y_pred))


def evaluate_dataset(name, y_true, y_pred):
    return {
        "Dataset": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse_score(y_true, y_pred),
        "MAPE(%)": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "R²(%)": r2_score(y_true, y_pred) * 100
    }


metrics = pd.DataFrame([
    evaluate_dataset("Train", y_train_inv, train_pred_inv),
    evaluate_dataset("Val", y_val_inv, val_pred_inv),
    evaluate_dataset("Test", y_test_inv, test_pred_inv)
])
metrics = metrics[["Dataset", "MAE", "RMSE", "MAPE(%)", "R²(%)"]]
metrics.to_csv(f"{RES_DIR}/evaluation.csv", index=False, encoding="utf-8-sig")

print("\n========== Evaluation Metrics ==========")
print(metrics)


np.save(f"{RES_DIR}/y_train_true.npy", y_train_inv)
np.save(f"{RES_DIR}/y_val_true.npy", y_val_inv)
np.save(f"{RES_DIR}/y_test_true.npy", y_test_inv)

np.save(f"{RES_DIR}/y_train_pred.npy", train_pred_inv)
np.save(f"{RES_DIR}/y_val_pred.npy", val_pred_inv)
np.save(f"{RES_DIR}/y_test_pred.npy", test_pred_inv)

np.save(f"{RES_DIR}/y_train_std.npy", train_std_inv)
np.save(f"{RES_DIR}/y_val_std.npy", val_std_inv)
np.save(f"{RES_DIR}/y_test_std.npy", test_std_inv)


def save_pred_csv(name, y_true, y_pred, std, lower, upper):
    df = pd.DataFrame({
        "y_true": y_true.flatten(),
        "y_pred": y_pred.flatten(),
        "pred_std": std.flatten(),
        "lower_95": lower.flatten(),
        "upper_95": upper.flatten(),
        "residual": (y_pred - y_true).flatten(),
        "abs_error": np.abs(y_pred - y_true).flatten(),
        "ape": np.abs((y_pred - y_true) / (y_true + 1e-8)).flatten()
    })
    df.to_csv(
        f"{RES_DIR}/{name}_pred_vs_true_with_uncertainty.csv",
        index=False,
        encoding="utf-8-sig"
    )
    return df


train_pred_df = save_pred_csv("train", y_train_inv, train_pred_inv, train_std_inv, train_lower, train_upper)
val_pred_df = save_pred_csv("val", y_val_inv, val_pred_inv, val_std_inv, val_lower, val_upper)
test_pred_df = save_pred_csv("test", y_test_inv, test_pred_inv, test_std_inv, test_lower, test_upper)

test_pred_df[["y_true", "y_pred"]].rename(
    columns={"y_true": "y_test_true", "y_pred": "y_test_pred"}
).to_csv(f"{RES_DIR}/test_pred_vs_true.csv", index=False, encoding="utf-8-sig")



def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=600, bbox_inches="tight")
    plt.close()



plt.figure(figsize=(10, 4))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.axvline(best_epoch - 1, linestyle="--", label=f"Best Epoch={best_epoch}")
plt.title("WConvNeXtV2-iPerformer Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
savefig(f"{FIG_DIR}/loss_curve.png")


plt.figure(figsize=(10, 4))
plt.plot(learning_rates, label="Learning Rate")
plt.title("Learning Rate Schedule")
plt.xlabel("Epoch")
plt.ylabel("Learning Rate")
plt.legend()
savefig(f"{FIG_DIR}/learning_rate_curve.png")


metric_names = ["MAE", "RMSE", "MAPE(%)", "R²(%)"]
x = np.arange(len(metrics["Dataset"]))
width = 0.18
plt.figure(figsize=(11, 5))
for i, m in enumerate(metric_names):
    values = metrics[m].values.astype(float)
    denom = max(np.nanmax(np.abs(values)), 1e-8)
    values_norm = values / denom
    plt.bar(x + (i - 1.5) * width, values_norm, width, label=f"{m} (normalized)")
plt.xticks(x, metrics["Dataset"])
plt.title("Normalized Evaluation Metrics")
plt.ylabel("Normalized Value")
plt.legend()
savefig(f"{FIG_DIR}/metrics_bar.png")


plt.figure(figsize=(12, 4))
plt.plot(y_test_inv.flatten(), label="True")
plt.plot(test_pred_inv.flatten(), label="Predicted")
plt.title("Test Set: True vs Predicted")
plt.xlabel("Sample Index")
plt.ylabel("Target Value")
plt.legend()
savefig(f"{FIG_DIR}/test_true_vs_pred_full.png")


zoom_n = min(300, len(y_test_inv))
plt.figure(figsize=(12, 4))
plt.plot(y_test_inv.flatten()[:zoom_n], label="True")
plt.plot(test_pred_inv.flatten()[:zoom_n], label="Predicted")
plt.title(f"Test Set: True vs Predicted Zoom First {zoom_n} Samples")
plt.xlabel("Sample Index")
plt.ylabel("Target Value")
plt.legend()
savefig(f"{FIG_DIR}/test_true_vs_pred_zoom.png")


plt.figure(figsize=(12, 5))
idx = np.arange(zoom_n)
plt.plot(idx, y_test_inv.flatten()[:zoom_n], label="True")
plt.plot(idx, test_pred_inv.flatten()[:zoom_n], label="Predicted")
plt.fill_between(idx, test_lower.flatten()[:zoom_n], test_upper.flatten()[:zoom_n], alpha=0.25,
                 label="95% Prediction Interval")
plt.title(f"Test Set Prediction Interval First {zoom_n} Samples")
plt.xlabel("Sample Index")
plt.ylabel("Target Value")
plt.legend()
savefig(f"{FIG_DIR}/test_prediction_interval.png")


test_residual = (test_pred_inv - y_test_inv).flatten()
plt.figure(figsize=(12, 4))
plt.plot(test_residual, label="Residual")
plt.axhline(0, linestyle="--")
plt.title("Test Residual Curve")
plt.xlabel("Sample Index")
plt.ylabel("Residual")
plt.legend()
savefig(f"{FIG_DIR}/test_residual_curve.png")


plt.figure(figsize=(8, 5))
plt.hist(test_residual, bins=40, alpha=0.8)
plt.axvline(0, linestyle="--")
plt.title("Test Residual Distribution")
plt.xlabel("Residual")
plt.ylabel("Frequency")
savefig(f"{FIG_DIR}/test_residual_distribution.png")


plt.figure(figsize=(6, 6))
plt.scatter(y_test_inv.flatten(), test_pred_inv.flatten(), s=10, alpha=0.5)
min_v = min(y_test_inv.min(), test_pred_inv.min())
max_v = max(y_test_inv.max(), test_pred_inv.max())
plt.plot([min_v, max_v], [min_v, max_v], linestyle="--")
plt.title("Test True-Predicted Scatter")
plt.xlabel("True")
plt.ylabel("Predicted")
savefig(f"{FIG_DIR}/test_true_pred_scatter.png")


plt.figure(figsize=(8, 5))
plt.scatter(test_pred_inv.flatten(), test_residual, s=10, alpha=0.5)
plt.axhline(0, linestyle="--")
plt.title("Residual vs Predicted")
plt.xlabel("Predicted")
plt.ylabel("Residual")
savefig(f"{FIG_DIR}/test_residual_vs_predicted.png")


plt.figure(figsize=(12, 4))
plt.plot(np.abs(test_residual), label="Absolute Error")
plt.title("Test Absolute Error Curve")
plt.xlabel("Sample Index")
plt.ylabel("Absolute Error")
plt.legend()
savefig(f"{FIG_DIR}/test_absolute_error_curve.png")



def predict_mean_only(model, X_tensor, batch_size=256):
    model.eval()
    loader = DataLoader(TensorDataset(X_tensor), batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            out = model(xb)
            pred = out.squeeze(-1)
            preds.append(pred.cpu().numpy())
    preds = np.concatenate(preds, axis=0)
    return scaler_y.inverse_transform(preds.reshape(-1, 1))


def permutation_importance_time_series(model, X_np, y_true_inv, feature_names, n_repeats=3):
    baseline_pred = predict_mean_only(model, torch.tensor(X_np, dtype=torch.float32))
    baseline_rmse = rmse_score(y_true_inv, baseline_pred)
    baseline_mae = mean_absolute_error(y_true_inv, baseline_pred)

    results = []
    rng = np.random.default_rng(SEED)

    for j, fname in enumerate(feature_names):
        rmse_list = []
        mae_list = []

        for _ in range(n_repeats):
            X_perm = X_np.copy()
            perm_idx = rng.permutation(X_perm.shape[0])
            X_perm[:, :, j] = X_perm[perm_idx, :, j]

            pred_perm = predict_mean_only(model, torch.tensor(X_perm, dtype=torch.float32))
            rmse_perm = rmse_score(y_true_inv, pred_perm)
            mae_perm = mean_absolute_error(y_true_inv, pred_perm)

            rmse_list.append(rmse_perm)
            mae_list.append(mae_perm)

        results.append({
            "Feature": fname,
            "Baseline_RMSE": baseline_rmse,
            "Permuted_RMSE": np.mean(rmse_list),
            "RMSE_Increase": np.mean(rmse_list) - baseline_rmse,
            "Baseline_MAE": baseline_mae,
            "Permuted_MAE": np.mean(mae_list),
            "MAE_Increase": np.mean(mae_list) - baseline_mae
        })
        print(f"Permutation Importance | {fname}: RMSE Increase = {results[-1]['RMSE_Increase']:.6f}")

    imp_df = pd.DataFrame(results).sort_values("RMSE_Increase", ascending=False)
    return imp_df


perm_df = permutation_importance_time_series(
    model=model, X_np=X_test, y_true_inv=y_test_inv, feature_names=feature_names, n_repeats=3
)
perm_df.to_csv(f"{RES_DIR}/permutation_importance.csv", index=False, encoding="utf-8-sig")

top_k = min(20, len(perm_df))
plt.figure(figsize=(10, max(5, top_k * 0.35)))
plt.barh(perm_df["Feature"].head(top_k)[::-1], perm_df["RMSE_Increase"].head(top_k)[::-1])
plt.title("Permutation Importance Based on RMSE Increase")
plt.xlabel("RMSE Increase")
plt.ylabel("Feature")
savefig(f"{FIG_DIR}/permutation_importance_top_features.png")



def gradient_saliency(model, X_tensor, max_samples=512):
    model.eval()
    n = min(max_samples, X_tensor.shape[0])
    x = X_tensor[:n].clone().detach().to(device)
    x.requires_grad = True

    out = model(x)
    mean_pred = out.squeeze(-1)
    score = mean_pred.mean()

    model.zero_grad()
    score.backward()

    saliency = x.grad.detach().abs().cpu().numpy()
    saliency_mean = saliency.mean(axis=0)
    return saliency_mean


saliency_map = gradient_saliency(model, torch_X_test, max_samples=512)
saliency_df = pd.DataFrame(saliency_map, columns=feature_names)
saliency_df.insert(0, "Time_Step", np.arange(saliency_map.shape[0]))
saliency_df.to_csv(f"{RES_DIR}/gradient_saliency_time_feature.csv", index=False, encoding="utf-8-sig")

plt.figure(figsize=(max(10, INPUT_DIM * 0.45), 6))
plt.imshow(saliency_map, aspect="auto")
plt.colorbar(label="Mean Absolute Gradient")
plt.xticks(np.arange(INPUT_DIM), feature_names, rotation=90)
plt.yticks(np.arange(SEQ_LEN), [f"t-{SEQ_LEN - i}" for i in range(SEQ_LEN)])
plt.title("Gradient Saliency Heatmap")
plt.xlabel("Feature")
plt.ylabel("Time Step")
savefig(f"{FIG_DIR}/gradient_saliency_heatmap.png")


feature_saliency = saliency_map.mean(axis=0)
feature_saliency_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Gradient_Saliency": feature_saliency
}).sort_values("Mean_Gradient_Saliency", ascending=False)
feature_saliency_df.to_csv(f"{RES_DIR}/feature_gradient_saliency.csv", index=False, encoding="utf-8-sig")

top_k = min(20, len(feature_saliency_df))
plt.figure(figsize=(10, max(5, top_k * 0.35)))
plt.barh(feature_saliency_df["Feature"].head(top_k)[::-1],
         feature_saliency_df["Mean_Gradient_Saliency"].head(top_k)[::-1])
plt.title("Top Feature Gradient Saliency")
plt.xlabel("Mean Absolute Gradient")
plt.ylabel("Feature")
savefig(f"{FIG_DIR}/feature_gradient_saliency_top.png")


time_saliency = saliency_map.mean(axis=1)
time_labels = [f"t-{SEQ_LEN - i}" for i in range(SEQ_LEN)]
time_saliency_df = pd.DataFrame({
    "Time_Index": np.arange(SEQ_LEN),
    "Time_Label": time_labels,
    "Mean_Gradient_Saliency": time_saliency
})
time_saliency_df.to_csv(f"{RES_DIR}/time_gradient_saliency.csv", index=False, encoding="utf-8-sig")

plt.figure(figsize=(10, 4))
plt.plot(time_labels, time_saliency, marker="o")
plt.title("Time Step Gradient Saliency")
plt.xlabel("Time Step")
plt.ylabel("Mean Absolute Gradient")
plt.xticks(rotation=45)
savefig(f"{FIG_DIR}/time_gradient_saliency.png")


flat_train = X_train.reshape(-1, INPUT_DIM)
corr = np.corrcoef(flat_train.T)
corr_df = pd.DataFrame(corr, index=feature_names, columns=feature_names)
corr_df.to_csv(f"{RES_DIR}/input_feature_correlation.csv", encoding="utf-8-sig")

plt.figure(figsize=(max(8, INPUT_DIM * 0.5), max(6, INPUT_DIM * 0.45)))
plt.imshow(corr, aspect="auto", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(np.arange(INPUT_DIM), feature_names, rotation=90)
plt.yticks(np.arange(INPUT_DIM), feature_names)
plt.title("Input Feature Correlation Heatmap")
savefig(f"{FIG_DIR}/input_feature_correlation_heatmap.png")



def error_bins_analysis(y_true, y_pred, std, n_bins=5):
    abs_error = np.abs(y_pred - y_true).flatten()
    pred_std = std.flatten()
    df = pd.DataFrame({"abs_error": abs_error, "pred_std": pred_std})

    if np.nanstd(pred_std) < 1e-12:
        df["uncertainty_bin"] = "constant_std"
    else:
        df["uncertainty_bin"] = pd.qcut(df["pred_std"], q=n_bins, duplicates="drop")

    bin_stats = df.groupby("uncertainty_bin", observed=False).agg(
        mean_abs_error=("abs_error", "mean"),
        median_abs_error=("abs_error", "median"),
        mean_pred_std=("pred_std", "mean"),
        count=("abs_error", "count")
    ).reset_index()
    return bin_stats


uncertainty_bin_stats = error_bins_analysis(y_test_inv, test_pred_inv, test_std_inv, n_bins=5)
uncertainty_bin_stats.to_csv(f"{RES_DIR}/uncertainty_error_bin_stats.csv", index=False, encoding="utf-8-sig")

plt.figure(figsize=(8, 5))
plt.plot(np.arange(len(uncertainty_bin_stats)), uncertainty_bin_stats["mean_abs_error"], marker="o",
         label="Mean Absolute Error")
plt.plot(np.arange(len(uncertainty_bin_stats)), uncertainty_bin_stats["mean_pred_std"], marker="o",
         label="Mean Predicted Std")
plt.title("Error vs Uncertainty Bins")
plt.xlabel("Uncertainty Bin")
plt.ylabel("Value")
plt.legend()
savefig(f"{FIG_DIR}/error_vs_uncertainty_bins.png")


summary_lines = [
    "WConvNeXtV2-iPerformer experiment completed.",
    f"Best epoch: {best_epoch}",
    f"Best validation loss: {best_val_loss:.6f}",
    f"Input shape: X=[N,{SEQ_LEN},{INPUT_DIM}]",
    f"Encoded sequence length: {model.encoded_seq_len}",
    f"Stage dims: {STAGE_DIMS}",
    f"Stage depths: {STAGE_DEPTHS}",
    f"Use feature/channel positional embedding: {USE_FEATURE_POS_EMBED}",
    f"Total params: {total_params}",
    f"Trainable params: {trainable_params}",
    "",
    "Model structure:",
    "1. Stage-wise 1D ConvNeXtV2 temporal encoder.",
    "2. 1D Haar Discrete Wavelet Transform (DWT) Downsampling Layer between stages.",
    "3. Original GRN.",
    "4. Inverted Performer encoder for channel-wise global dependency modeling.",
    "5. Automatic encoded_seq_len calculation for value embedding.",
    "",
    "Generated result files:",
    "1. evaluation.csv",
    "2. training_log.csv",
    "3. experiment_config.csv",
    "4. test_pred_vs_true.csv",
    "5. train/val/test_pred_vs_true_with_uncertainty.csv",
    "6. permutation_importance.csv",
    "7. gradient_saliency_time_feature.csv",
    "8. input_feature_correlation.csv",
    "9. uncertainty_error_bin_stats.csv",
    "",
    "Generated figures:",
    "1. loss_curve.png",
    "2. learning_rate_curve.png",
    "3. metrics_bar.png",
    "4. test_true_vs_pred_full.png",
    "5. test_true_vs_pred_zoom.png",
    "6. test_prediction_interval.png",
    "7. test_residual_curve.png",
    "8. test_residual_distribution.png",
    "9. test_true_pred_scatter.png",
    "10. test_residual_vs_predicted.png",
    "11. test_absolute_error_curve.png",
    "12. permutation_importance_top_features.png",
    "13. gradient_saliency_heatmap.png",
    "14. feature_gradient_saliency_top.png",
    "15. time_gradient_saliency.png",
    "16. input_feature_correlation_heatmap.png",
    "17. error_vs_uncertainty_bins.png",
    "",
    "All figures are saved with 600 DPI."
]

with open(f"{RES_DIR}/experiment_summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

print("\nWConvNeXtV2-iPerformer 完整训练、预测、评估、可解释性分析与图像保存完成！")
print(f"结果保存路径: {RES_DIR}")
print(f"图片保存路径: {FIG_DIR}")