"""
MSCA-MobileNetV4 student, copied from the training notebook (section 6. Models).

GeM, CoordAtt and MSCAStudent below are verbatim copies. Only the imports and the
config values they reference (CFG.STUDENT, CFG.FUSE_DIM, CFG.EMB_DIM, CFG.DROPOUT,
NUM_CLASSES) were added, with the same values as in the notebook's CFG.

Notes for loading the released checkpoints:
- S2_MSCA_KD_f*.pt also contain the KD projector (proj.*), so build the model with
  teacher_dim=768 (ConvNeXt-T embedding size) to load them strictly. proj is not used
  for prediction.
- pretrained=True downloads ImageNet weights from the HF Hub when the model is built;
  they are overwritten by load_state_dict.
"""

import torch
import torch.nn as nn
import timm


class CFG:
    # values copied from the notebook's CFG
    STUDENT = "mobilenetv4_conv_small"
    FUSE_DIM = 128            # channels per scale after the 1x1 projection
    EMB_DIM  = 256            # student embedding size
    DROPOUT  = 0.3
    IMG_SIZE = 256            # network input


CLASSES = ["Extraction", "Caries", "Crowned", "Normal", "RootCanal"]   # list(CFG.CLASS_DIRS.keys())
NUM_CLASSES = len(CLASSES)
TEACHER_DIM = 768             # ConvNeXt-T embedding size (needed only to load proj.* from S2 checkpoints)


class GeM(nn.Module):
    """Generalised-mean pooling with a learnable exponent."""
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p, self.eps = nn.Parameter(torch.tensor(p)), eps
    def forward(self, x):
        x = x.float().clamp(min=self.eps)
        return x.pow(self.p).mean((2, 3)).pow(1.0 / self.p)


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021)."""
    def __init__(self, c, reduction=16):
        super().__init__()
        m = max(8, c // reduction)
        self.squeeze = nn.Sequential(nn.Conv2d(c, m, 1, bias=False), nn.BatchNorm2d(m), nn.Hardswish())
        self.conv_h, self.conv_w = nn.Conv2d(m, c, 1), nn.Conv2d(m, c, 1)
    def forward(self, x):
        h, w = x.shape[2:]
        xh = x.mean(3, keepdim=True)                         # B,C,H,1
        xw = x.mean(2, keepdim=True).permute(0, 1, 3, 2)     # B,C,W,1
        y = self.squeeze(torch.cat([xh, xw], 2))
        yh, yw = torch.split(y, [h, w], 2)
        a_h = torch.sigmoid(self.conv_h(yh))                         # B,C,H,1
        a_w = torch.sigmoid(self.conv_w(yw.permute(0, 1, 3, 2)))     # B,C,1,W
        return x * a_h * a_w


class MSCAStudent(nn.Module):
    """
    MSCA-MobileNetV4: Multi-Scale Coordinate-Attention student.
      backbone stages (stride 8 / 16 / 32)
        -> 1x1 conv to FUSE_DIM -> CoordAtt -> GeM            (per scale)
        -> concat -> BN -> dropout -> FC -> embedding
        -> fine head (5 classes) + coarse head (Extraction / Non-Extraction)
    `proj` maps the embedding into the teacher's space and is only used during distillation.
    """
    def __init__(self, name=CFG.STUDENT, teacher_dim=None):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=True, features_only=True, out_indices=(2, 3, 4))  # stride 8/16/32
        chans = self.backbone.feature_info.channels()
        D = CFG.FUSE_DIM
        self.reduce = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, D, 1, bias=False), nn.BatchNorm2d(D), nn.Hardswish()) for c in chans)
        self.att = nn.ModuleList(CoordAtt(D) for _ in chans)
        self.pool = nn.ModuleList(GeM() for _ in chans)
        self.neck = nn.Sequential(nn.BatchNorm1d(D * len(chans)), nn.Dropout(CFG.DROPOUT),
                                  nn.Linear(D * len(chans), CFG.EMB_DIM), nn.BatchNorm1d(CFG.EMB_DIM), nn.Hardswish())
        self.drop = nn.Dropout(CFG.DROPOUT)
        self.fc = nn.Linear(CFG.EMB_DIM, NUM_CLASSES)
        self.fc_coarse = nn.Linear(CFG.EMB_DIM, 2)
        self.proj = nn.Linear(CFG.EMB_DIM, teacher_dim) if teacher_dim else None
    def forward(self, x):
        feats = self.backbone(x)
        vecs = [p(a(r(f))) for f, r, a, p in zip(feats, self.reduce, self.att, self.pool)]
        emb = self.neck(torch.cat(vecs, 1))
        z = self.drop(emb)
        return dict(logits=self.fc(z), coarse=self.fc_coarse(z), emb=emb,
                    proj=self.proj(emb) if self.proj is not None else None)
