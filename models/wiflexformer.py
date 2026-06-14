import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
import torch

########################################################################
####################### Kiến trúc WiFlexFormer #########################
########## Paper: https://doi.org/10.48550/arXiv.2411.04224 ###########
########################################################################

class WiFlexFormer(nn.Module):
    def __init__(self, 
                 input_dim: int=52,      # số lượng subcarrier
                 num_channels:int=1,     # 1 kênh đối với đặc trưng Amplitude
                 feature_dim: int=32,    # số chiều đặc trưng sau Stem
                 num_heads: int=16,      # số head của Multi-Head Attention
                 num_layers: int=4,      # số tầng Transformer Encoder
                 dim_feedforward: int=64,# số chiều của Feed Forward Network
                 window_size: int=351,   # số gói WiFi trong một cửa sổ dữ liệu
                 K=10,                   # số Gaussian kernel cho Positional Encoding
                 num_classes: int=3,     # số lớp phân loại
                 ):
        super(WiFlexFormer, self).__init__()

        # Stem 1D dành cho dữ liệu một kênh (Amplitude)
        self.stem1D = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1), 
            nn.Conv1d(in_channels=feature_dim, out_channels=feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1))
        
        # Stem 2D dành cho dữ liệu nhiều kênh (ví dụ DFS)
        self.stem2D = nn.Sequential(
            nn.Conv2d(in_channels=num_channels, out_channels=num_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Conv2d(in_channels=num_channels, out_channels=1, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU())
        
        # Vector CLS Token học được trong quá trình huấn luyện
        self.class_token_embeddings = nn.Parameter(torch.randn(1, 1, feature_dim))

        # Khối Positional Encoding và Transformer Encoder
        self.pos_encoding = Gaussian_Position(feature_dim, window_size, K=K)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=0.3,
            batch_first=False
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        # Lớp Fully Connected cuối cùng để phân loại
        self.class_token_output = nn.Linear(feature_dim, num_classes)

    def forward(self, x):

        # Nhánh xử lý Amplitude
        if x.shape[1] == 1:

            # [B,1,F,T] -> [B,F,T]
            x = rearrange(x, 'b 1 f t -> b f t')

            # Trích xuất đặc trưng bằng Stem1D
            x = self.stem1D(x)

            # [B,F,T] -> [B,T,F]
            x = rearrange(x, 'b f t -> b t f')

        # Nhánh xử lý DFS
        else:

            # Nén nhiều channel DFS về 1 channel
            x = self.stem2D(x)

            # [B,1,F,T] -> [B,F,T]
            x = rearrange(x, 'b 1 f t -> b f t')

            # Trích xuất đặc trưng bằng Stem1D
            x = self.stem1D(x)

            # [B,F,T] -> [B,T,F]
            x = rearrange(x, 'b f t -> b t f')
  
        # Cộng Gaussian Positional Encoding
        x = self.pos_encoding(x)

        # Chuyển về định dạng Transformer yêu cầu:
        # [B,T,F] -> [T,B,F]
        x = rearrange(x, 'b t f -> t b f')

        # Tạo CLS Token cho toàn bộ batch
        class_tokens = self.class_token_embeddings.expand(-1, x.size(1), -1)

        # Ghép CLS Token vào đầu chuỗi
        x = torch.cat((class_tokens, x), dim=0)

        # Đưa qua Transformer Encoder
        x = self.transformer_encoder(x)

        # Chỉ lấy output tại vị trí CLS Token
        return self.class_token_output(x[0, :, :])


########################################################################
################ Gaussian Positional Encoding ##########################
########################################################################

# Mã nguồn tham khảo:
# https://github.com/windofshadow/THAT/blob/main/TransCNN.py

class Gaussian_Position(nn.Module):

    def __init__(self, d_model, total_size, K=10):
        super(Gaussian_Position, self).__init__()

        # Ma trận embedding của K Gaussian kernel
        self.embedding = nn.Parameter(
            torch.zeros([K, d_model], dtype=torch.float),
            requires_grad=True
        )

        nn.init.xavier_uniform_(self.embedding, gain=1)

        # Độ dài chuỗi đầu vào
        self.total_size = total_size

        # Tạo vị trí từ 0 -> total_size-1
        positions = torch.arange(total_size).unsqueeze(1).repeat(1, K)

        # Lưu positions như buffer (không train)
        self.register_buffer('positions', positions)

        # Khởi tạo trung tâm của K Gaussian
        s = 0.0
        interval = total_size / K

        mu = []

        for _ in range(K):
            mu.append(s)
            s += interval

        # Tham số trung tâm Gaussian (trainable)
        self.mu = nn.Parameter(
            torch.tensor(mu, dtype=torch.float).unsqueeze(0),
            requires_grad=True
        )

        # Độ rộng Gaussian (trainable)
        self.sigma = nn.Parameter(
            torch.ones([1, K], dtype=torch.float) * 50.0,
            requires_grad=True
        )

    def forward(self, x):

        # x có dạng [batch_size, seq_length, d_model]
        batch_size, seq_length, d_model = x.shape

        # Đảm bảo chiều thời gian đúng như thiết kế
        assert self.total_size == seq_length, \
            "total_size must match seq_length of input x"

        # Tính trọng số Gaussian cho từng vị trí thời gian
        M = normal_pdf(
            self.positions,
            self.mu,
            self.sigma
        )

        # Sinh Positional Encoding
        pos_enc = torch.matmul(M, self.embedding)

        # [seq_length,d_model]
        # -> [batch_size,seq_length,d_model]
        pos_enc = pos_enc.unsqueeze(0).expand(
            batch_size,
            -1,
            -1
        )

        # Cộng Positional Encoding vào dữ liệu đầu vào
        return x + pos_enc


def normal_pdf(pos, mu, sigma):

    # Khoảng cách từ vị trí hiện tại tới tâm Gaussian
    a = pos - mu

    # Tính log Gaussian
    log_p = -1 * torch.mul(a, a) / (2 * sigma) - torch.log(sigma) / 2

    # Chuẩn hóa thành xác suất bằng Softmax
    return F.softmax(log_p, dim=1)
