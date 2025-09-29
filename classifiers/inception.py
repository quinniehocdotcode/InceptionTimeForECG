# inception_time_torch.py
import torch
import torch.nn as nn
import torch.nn.functional as F


def _same_padding(kernel_size: int) -> int:
    # đảm bảo "same" padding cho stride=1
    return kernel_size // 2


class InceptionModule(nn.Module):
    """
    Một mô-đun Inception cho 1D time series.
    Input  shape: (B, C_in, T)
    Output shape: (B, C_out, T) với C_out = nb_filters * 4
    """
    def __init__(
        self,
        in_channels: int,
        nb_filters: int = 32,
        kernel_size: int = 40,          # Keras dùng 41 rồi trừ 1 -> 40
        bottleneck: bool = True,
        bottleneck_channels: int = 32,
    ):
        super().__init__()

        self.use_bottleneck = bottleneck and in_channels > 1
        inter_channels = bottleneck_channels if self.use_bottleneck else in_channels

        # Bottleneck 1x1 để giảm kênh trước khi dùng kernel dài
        self.bottleneck = (
            nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False)
            if self.use_bottleneck else nn.Identity()
        )

        # Ba nhánh conv song song với độ dài K, K/2, K/4
        k1 = int(kernel_size)
        k2 = max(3, k1 // 2)
        k3 = max(3, k1 // 4)
        self.conv1 = nn.Conv1d(inter_channels, nb_filters, kernel_size=k1,
                               padding='same', bias=False)
        self.conv2 = nn.Conv1d(inter_channels, nb_filters, kernel_size=k2,
                               padding='same', bias=False)
        self.conv3 = nn.Conv1d(inter_channels, nb_filters, kernel_size=k3,
                               padding='same', bias=False)

        # Nhánh MaxPool (trên input gốc) + 1x1 conv để đưa về nb_filters
        self.pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_pool = nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)

        # BN + ReLU sau khi concat
        self.bn = nn.BatchNorm1d(nb_filters * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: (B, C_in, T)
        z = self.bottleneck(x)  # (B, inter_channels, T)

        y1 = self.conv1(z)
        y2 = self.conv2(z)
        y3 = self.conv3(z)
        y4 = self.conv_pool(self.pool(x))  # pool x gốc theo đúng paper
        y = torch.cat([y1, y2, y3, y4], dim=1)  # concat theo trục kênh
        y = self.bn(y)
        y = self.relu(y)
        return y


class ShortcutBlock(nn.Module):
    """
    Áp residual sau mỗi 3 mô-đun: 1x1 conv + BN để match kênh rồi cộng.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inp, out):
        s = self.proj(inp)
        s = self.bn(s)
        y = self.relu(s + out)
        return y


class InceptionTime(nn.Module):
    """
    Bản PyTorch của Classifier_INCEPTION trong repo InceptionTime (Keras).
    - depth: số mô-đun Inception xếp chồng
    - residual mỗi 3 mô-đun (giống d % 3 == 2)
    - cuối cùng: Global Average Pooling -> Dense softmax
    """
    def __init__(
        self,
        in_channels: int,
        n_classes: int,
        depth: int = 6,
        nb_filters: int = 32,
        kernel_size: int = 40,          # tương ứng Keras 41 - 1
        use_bottleneck: bool = True,
        bottleneck_channels: int = 32,
        use_residual: bool = True,
    ):
        super().__init__()

        self.depth = depth
        self.use_residual = use_residual

        modules = []
        channels = in_channels
        self.residual_projs = nn.ModuleList()
        group_in_channels = in_channels   # kênh tại đầu cụm 3 modules

        for d in range(depth):
            mod = InceptionModule(
                in_channels=channels,
                nb_filters=nb_filters,
                kernel_size=kernel_size,
                bottleneck=use_bottleneck,
                bottleneck_channels=bottleneck_channels,
            )
            modules.append(mod)
            out_channels = nb_filters * 4

            if use_residual and d % 3 == 2:
                # TẠO PROJ với in_channels = kênh đầu cụm, out_channels = kênh sau 3 module
                self.residual_projs.append(ShortcutBlock(group_in_channels, out_channels))
                group_in_channels = out_channels  # đầu cụm tiếp theo
            channels = out_channels

        self.inception_stack = nn.ModuleList(modules)

        # GAP + classifier
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels, n_classes)

        # Khởi tạo kiểu Xavier/Glorot (giống Keras GlorotUniform)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm1d,)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        x: (B, C_in, T)
        returns: logits (B, n_classes)
        """
        res_input = x
        res_ptr = 0

        for d, mod in enumerate(self.inception_stack):
            x = mod(x)
            if self.use_residual and d % 3 == 2:
                # dùng ShortcutBlock tương ứng để cộng residual
                x = self.residual_projs[res_ptr](res_input, x)
                res_ptr += 1
                res_input = x  # cập nhật input cho cụm residual tiếp theo

        x = self.gap(x).squeeze(-1)  # (B, C, 1) -> (B, C)
        logits = self.fc(x)          # (B, n_classes)
        return logits

    def predict_proba(self, x):
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)


# ---------- Ví dụ dùng nhanh ----------
if __name__ == "__main__":
    B, C_in, T = 8, 3, 256       # batch, số kênh (biến), độ dài chuỗi
    n_classes = 5

    model = InceptionTime(
        in_channels=C_in,
        n_classes=n_classes,
        depth=6,
        nb_filters=32,
        kernel_size=40,           # -> ba nhánh: 40, 20, 10
        use_bottleneck=True,
        bottleneck_channels=32,
        use_residual=True,
    )

    x = torch.randn(B, C_in, T)
    logits = model(x)            # (B, n_classes)
    print("logits:", logits.shape)

