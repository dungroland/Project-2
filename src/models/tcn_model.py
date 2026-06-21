"""Các khối xây dựng TCN nhân quả và mô hình HopeGaitTCN.

Mọi thành phần đều nhân quả nghiêm ngặt (đầu ra tại bước ``t`` không bao giờ phụ thuộc
``t+1``) và thân thiện với batch kích thước 1, nhờ đó đồ thị huấn luyện ngoại tuyến khớp
với suy luận theo luồng trực tiếp trên MCU.
"""

import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub


class TimeWiseLayerNorm(nn.Module):
    """LayerNorm chỉ trên chiều kênh, áp theo từng bước thời gian.

    Với đầu vào ``(B, C, T)`` mỗi bước thời gian được chuẩn hóa bằng chính ``C`` kênh của
    nó, nên không có thống kê nào rò rỉ qua thời gian và đầu ra dense vẫn nhân quả (khác
    BatchNorm/GroupNorm/InstanceNorm vốn gộp trên ``T``). Cũng thân thiện với batch kích
    thước 1 cho suy luận trên MCU.
    """

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


def _gn(channels):  # giữ tên này để ổn định nơi gọi sau khi tái cấu trúc GroupNorm -> LayerNorm
    return TimeWiseLayerNorm(channels)


class Chomp1d(nn.Module):
    # Cắt bỏ phần đệm bên phải để phép tích chập nhân quả nghiêm ngặt (không rò rỉ tương lai).
    def __init__(self, chomp_size):
        super().__init__()
        # x[:, :, :-0] trả về trục thời gian rỗng chứ không phải toàn bộ tensor — phòng
        # trường hợp cấu hình kernel/dilation sai khiến hình dạng vỡ một cách âm thầm.
        if chomp_size <= 0:
            raise ValueError(
                f"Chomp1d cần chomp_size > 0, nhận được {chomp_size}. "
                "Kiểm tra rằng (kernel_size - 1) * dilation > 0."
            )
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class CausalSqueezeExcite1d(nn.Module):
    """Squeeze-and-excitation dùng trung bình tích lũy nhân quả.

    SE chuẩn gộp toàn cục theo thời gian (``x.mean(dim=2)``), làm rò rỉ tương lai khi huấn
    luyện đầu ra dense. Một trung bình động giữ cho cổng (gating) tại mỗi bước thời gian chỉ
    phụ thuộc vào quá khứ; tại bước cuối cùng nó bằng đúng SE chuẩn (trung bình tích lũy trên
    toàn cửa sổ chính là trung bình toàn cục).

    Args:
        channels: Số kênh đầu vào/đầu ra.
        reduction: Tỷ lệ giảm kênh ở nút thắt cổ chai.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Conv1d(channels, hidden, 1)
        self.fc2 = nn.Conv1d(hidden, channels, 1)

    def forward(self, x):
        # x: (B, C, T). cumsum dọc theo T, chia cho 1..T để được trung bình động.
        T = x.size(2)
        denom = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, 1, T)
        s = torch.cumsum(x, dim=2) / denom
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s


class TemporalBlock(nn.Module):
    """Khối residual: hai conv giãn nở nhân quả, norm, SE, và một kết nối tắt (skip)."""

    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding,
                 dropout=0.2, drop_path=0.0, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride,
                               padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.norm1 = _gn(n_outputs)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride,
                               padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.norm2 = _gn(n_outputs)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.se = CausalSqueezeExcite1d(n_outputs) if use_se else nn.Identity()

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.norm1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.norm2, self.relu2, self.dropout2,
            self.se,
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.drop_path = drop_path

    def _drop_path(self, x):
        # Độ sâu ngẫu nhiên (stochastic depth): triệt tiêu nhánh residual cho cả batch khi huấn luyện.
        if not self.training or self.drop_path <= 0.0:
            return x
        keep = 1.0 - self.drop_path
        mask = x.new_empty(x.size(0), 1, 1).bernoulli_(keep) / keep
        return x * mask

    def forward(self, x):
        out = self.net(x)
        out = self._drop_path(out)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class HopeGaitTCN(nn.Module):
    """TCN nhân quả với một đầu ra last-step và một đầu ra dense theo từng bước thời gian.

    ``forward(x)`` trả về logits last-step (thứ mà MCU chạy); ``forward_dense`` trả về cả
    hai đầu ra (đầu ra dense cung cấp tín hiệu giám sát huấn luyện dày đặc hơn). Với 4 khối,
    dilation theo cấp số nhân ``(1, 2, 4, 8)`` và ``kernel_size=3`` thì trường tiếp nhận là
    ``1 + 2*(k-1)*sum(dilations) = 61`` mẫu (~0.95 s tại 64 Hz).

    Args:
        num_inputs: Số kênh đầu vào mỗi bước thời gian (9 cho pipeline này).
        num_channels: Số kênh đầu ra mỗi khối thời gian.
        kernel_size: Kích thước kernel tích chập.
        num_classes: Số lớp đầu ra (2: đi bộ vs đóng băng).
        dropout: Tỷ lệ dropout bên trong mỗi khối.
        drop_path: Tỷ lệ stochastic-depth tối đa, tăng tuyến tính qua các khối.
        use_se: Bật squeeze-and-excitation nhân quả.
    """

    def __init__(self, num_inputs=9, num_channels=(32, 64, 96, 128), kernel_size=3,
                 num_classes=2, dropout=0.3, drop_path=0.1, use_se=True):
        super().__init__()
        # Stub Quant/DeQuant là no-op trong FP32; được kích hoạt bởi QAT ở pha edge.
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

        layers = []
        n_blocks = len(num_channels)
        for i, ch in enumerate(num_channels):
            # Dilation theo cấp số nhân cho trường tiếp nhận tăng theo cấp số nhân.
            dilation = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            # Tăng stochastic depth tuyến tính qua các khối (càng sâu => càng dễ bị bỏ).
            dp = drop_path * i / max(n_blocks - 1, 1)
            layers.append(TemporalBlock(
                in_channels, ch, kernel_size, stride=1,
                dilation=dilation, padding=(kernel_size - 1) * dilation,
                dropout=dropout, drop_path=dp, use_se=use_se,
            ))
        self.network = nn.Sequential(*layers)
        # Một conv 1x1 duy nhất dùng chung cho cả hai đầu ra — giữ tính nhân quả, tiết kiệm tham số.
        self.head = nn.Conv1d(num_channels[-1], num_classes, 1)

    def _features(self, x):
        x = self.quant(x)
        # (B, T, C) -> (B, C, T) cho Conv1d
        x = x.transpose(1, 2)
        return self.network(x)

    def forward(self, x):
        feats = self._features(x)
        logits = self.head(feats)
        # Logits last-step cho suy luận thời gian thực.
        return self.dequant(logits[:, :, -1])

    def forward_dense(self, x):
        """Trả về (last_logits: (B, C), dense_logits: (B, C, T))."""
        feats = self._features(x)
        logits = self.head(feats)
        last = self.dequant(logits[:, :, -1])
        dense = self.dequant(logits)
        return last, dense
