"""Trung bình động hàm mũ (Polyak averaging) của trọng số mô hình.

Bộ trọng số shadow được dùng để kiểm định (validation) và lưu ra đĩa; mô hình "sống"
là mô hình được tối ưu bằng SGD. Đóng vai trò một bộ điều chuẩn rẻ tiền và làm mượt
đường cong kiểm định.
"""

import copy
import torch


class ModelEMA:
    """Duy trì một bản EMA của trọng số mô hình.

    Args:
        model: Mô hình cần theo dõi trọng số.
        decay: Hệ số suy giảm EMA; càng lớn thì càng bám chậm theo trọng số "sống".
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        """Trộn trọng số của mô hình "sống" vào bản shadow ngay tại chỗ."""
        d = self.decay
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            mv = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(mv.detach(), alpha=1.0 - d)
            else:
                v.copy_(mv)  # buffer kiểu nguyên (vd bộ đếm): sao chép nguyên trạng

    def state_dict(self):
        return self.shadow.state_dict()
