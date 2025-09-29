import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridLoss(nn.Module):
    """
    Weighted CE + Focal term + beta * MSE(age)
    - class_medians: median tuổi cho từng lớp
    - class_weights: mảng numpy/tensor shape [C] hoặc None
    - gamma: độ mạnh focal
    - beta: hệ số MSE-age
    """
    def __init__(self, class_medians=(24, 35, 44, 55),
                 class_weights=None, gamma=2.0, beta=0.1):
        super().__init__()
        self.gamma = float(gamma)
        self.beta  = float(beta)

        # buffers (không tạo thuộc tính cùng tên trước khi register)
        self.register_buffer("medians", torch.tensor(class_medians, dtype=torch.float32))
        if class_weights is not None:
            cw = torch.tensor(class_weights, dtype=torch.float32)
        else:
            cw = None
        self.register_buffer("class_weights", cw)

        # CE sẽ dùng buffer weight (có thể None)
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights)

    def forward(self, logits, labels):
        med = self.medians.to(logits.device)  # [C]

        # --- CE (weighted) ---
        ce_loss = self.ce(logits, labels)

        # --- Focal trên CE ---
        log_probs     = F.log_softmax(logits, dim=1)
        ce_per_sample = F.nll_loss(log_probs, labels, reduction='none')
        pt            = torch.exp(-ce_per_sample).clamp_min(1e-8)
        focal_loss    = ((1 - pt) ** self.gamma * ce_per_sample).mean()

        # --- MSE tuổi (kỳ vọng từ probs @ medians) ---
        probs    = F.softmax(logits, dim=1)
        pred_age = (probs * med).sum(dim=1)
        true_age = med[labels]
        mse_loss = F.mse_loss(pred_age, true_age)

        return ce_loss + focal_loss + self.beta * mse_loss

# class HybriLoss(nn.Module):
#     def __init__(self, class_medians=[24, 35, 44, 55], alpha=1.0, beta=1.0):
#         super().__init__()
#         # register medians as a buffer
#         medians = torch.tensor(class_medians, dtype=torch.float32)
#         self.register_buffer('medians', medians)
#         self.alpha = alpha
#         self.beta = beta
#         self.ce = nn.CrossEntropyLoss()

#     def forward(self, logits, labels):
#         # ensure medians and one-hot labels are on the same device as logits
#         device = logits.device
#         medians = self.medians.to(device)

#         # Cross-entropy loss
#         ce_loss = self.ce(logits, labels)

#         # Cosine similarity loss between logits and one-hot labels
#         y_onehot = F.one_hot(labels, num_classes=logits.size(1)).float().to(device)
#         cos_loss = 1 - F.cosine_similarity(logits, y_onehot, dim=-1).mean()

#         # MSE between predicted age and true median age
#         probs = F.softmax(logits, dim=1)
#         pred_age = (probs * medians).sum(dim=1)
#         true_age = medians[labels]
#         mse_loss = F.mse_loss(pred_age, true_age)

#         return ce_loss + self.alpha * cos_loss + self.beta * mse_loss
