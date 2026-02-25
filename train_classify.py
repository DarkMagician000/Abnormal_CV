"""
train_classify.py — Unified classification training script.

Model types:
    r2plus1d : full-clip forward, uses generate_fused_vector3 for fusion
    resnet   : full-clip forward, takes [0] of output tuple
    amfcfb   : frame-by-frame temporal forward, average-pool + temporal mean

Training modes:
    train    : train from scratch (or from pretrained backbone)
               uses CrossEntropyLoss / FocalLoss, uniform LR for all params
    finetune : load from a classification checkpoint, apply regularization
               uses LabelSmoothingCrossEntropyLoss, backbone LR = head LR x0.1,
               optional backbone freeze in warm-up epochs

Usage — train from scratch (r2plus1d):
    python train_classify.py --mode train --model_type r2plus1d

Usage — train from pretrained backbone (amfcfb/resnet):
    python train_classify.py --mode train --model_type amfcfb \\
        --resume_thermal_path ./save_checkpoints/.../thermal.pth \\
        --resume_visible_path ./save_checkpoints/.../visible.pth

Usage — finetune overfit model (amfcfb/resnet):
    python train_classify.py --mode finetune --model_type amfcfb \\
        --resume_thermal_path ./save_checkpoints/.../classify_thermal.pth \\
        --resume_visible_path ./save_checkpoints/.../classify_visible.pth \\
        --resume_head_path    ./save_checkpoints/.../classify_head.pth \\
        --epochs 60 --learning_rate 0.0005
"""

import os
import ast
import math
import argparse
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from data import spatial_transforms
from data.dataset_multi import HAD_Classification
from core.model_multi import generate_model, generate_fused_vector3
from models_multi import resnet, mfcf_backbone, amfcfb_backbone
from data.temporal_transforms import TemporalSequentialCrop
from evaluation.test import classify_val_data
from utils.utils_function import adjust_learning_rate, Logger

# ---------------------------------------------------------------------------
# GPU setup
# ---------------------------------------------------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["DISPLAY"] = ":10.0"

_NUM_GPUS   = torch.cuda.device_count() if torch.cuda.is_available() else 0
_GPU0       = 0
_GPU1       = 1 if _NUM_GPUS >= 2 else 0   # fallback to GPU 0 if only one available
_SINGLE_GPU = (_NUM_GPUS <= 1)

# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Multi-class Focal Loss."""

    def __init__(self, gamma=3, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, input, target):
        logpt = F.log_softmax(input, dim=1)
        pt    = torch.exp(logpt)
        logpt = (1 - pt) ** self.gamma * logpt
        return F.nll_loss(logpt, target, self.weight)


class LabelSmoothingCrossEntropyLoss(nn.Module):
    """Cross-entropy with label smoothing to prevent overconfident predictions."""

    def __init__(self, smoothing=0.1, num_classes=6):
        super().__init__()
        self.smoothing   = smoothing
        self.num_classes = num_classes

    def forward(self, pred, target):
        log_prob = F.log_softmax(pred, dim=1)
        with torch.no_grad():
            smooth_target = torch.full_like(log_prob, self.smoothing / (self.num_classes - 1))
            smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return -(smooth_target * log_prob).sum(dim=1).mean()


# ---------------------------------------------------------------------------
# Improved classification head (used in finetune mode)
# ---------------------------------------------------------------------------

class ClassificationHeadStrong(nn.Module):
    """
    Stronger head with extra BN + Dropout layers.
    in_dim → 256 → BN → ReLU → Drop(0.5) → 128 → BN → ReLU → Drop(0.3) → num_classes
    """

    def __init__(self, in_dim=1536, hidden_dim=256, num_classes=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(-1)
        return self.net(x)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def remove_module_prefix(state_dict):
    """
    Strip 'module.backbone.', 'backbone.', or 'module.' prefixes from
    checkpoint keys so they match the bare model parameter names.
    """
    new_sd = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith('module.backbone.'):
            k = k[len('module.backbone.'):]
        elif k.startswith('backbone.'):
            k = k[len('backbone.'):]
        elif k.startswith('module.'):
            k = k[len('module.'):]
        new_sd[k] = v
    return new_sd


# ---------------------------------------------------------------------------
# Model-type specific forward passes
# ---------------------------------------------------------------------------

def _amfcfb_forward(thermal_model, visible_model, thermal_data, visible_data):
    """
    Frame-by-frame forward for AMFCFB backbone.
    Input shape: [B, C, T, H, W]
    Returns: (thermal_vec, visible_vec) both [B, C', 1, 1, 1]
    """
    td = thermal_data.permute(0, 2, 1, 3, 4)  # [B, T, C, H, W]
    vd = visible_data.permute(0, 2, 1, 3, 4)
    B, T = td.shape[:2]
    if T < 2:
        return None

    th_feats, vi_feats = [], []
    for t in range(T - 1):
        th = thermal_model(td[:, t + 1], td[:, t])
        vi = visible_model(vd[:, t + 1], vd[:, t])
        th_feats.append(F.adaptive_avg_pool2d(th, (1, 1)))
        vi_feats.append(F.adaptive_avg_pool2d(vi, (1, 1)))

    th_vec = torch.stack(th_feats, dim=2).mean(dim=2, keepdim=True)  # [B, 1536, 1, 1, 1]
    vi_vec = torch.stack(vi_feats, dim=2).mean(dim=2, keepdim=True).to(th_vec.device)
    return th_vec, vi_vec


def fuse_features(th_vec, vi_vec, training=True, dropout_p=0.15):
    """Average fusion + optional feature dropout, returns flat vector."""
    fused = (th_vec + vi_vec) / 2.0
    if training and dropout_p > 0:
        fused = F.dropout(fused, p=dropout_p, training=True)
    fused = F.adaptive_avg_pool3d(fused, (1, 1, 1))
    return fused.view(fused.size(0), -1)


def forward_features(thermal_model, visible_model, thermal_data, visible_data, args, training=True):
    """
    Unified feature-extraction dispatcher for all model types.

    Returns:
        (fused_vec,) for r2plus1d / resnet
        (th_vec, vi_vec) for amfcfb  (caller does fuse_features)
        None on skip condition
    """
    if args.model_type == 'r2plus1d':
        th = thermal_model(thermal_data)
        vi = visible_model(visible_data)
        vi = vi.to(th.device)
        fused, _ = generate_fused_vector3(args, th, vi)
        return (fused,)

    elif args.model_type == 'resnet':
        th = thermal_model(thermal_data)[0]
        vi = visible_model(visible_data)[0].to(th.device)
        fused = (th + vi) / 2.0
        return (fused,)

    elif args.model_type == 'amfcfb':
        result = _amfcfb_forward(thermal_model, visible_model, thermal_data, visible_data)
        return result   # (th_vec, vi_vec) or None

    else:
        th = thermal_model(thermal_data)
        vi = visible_model(visible_data).to(th.device)
        return (th + vi) / 2.0,


def get_logits(result, head, args, training=True):
    """Turn forward_features output into classification logits."""
    if args.model_type == 'amfcfb':
        th_vec, vi_vec = result
        fused = fuse_features(th_vec, vi_vec, training=training, dropout_p=0.15 if training else 0)
    else:
        fused = result[0]
    return head(fused)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(thermal_model, visible_model, head,
                    loader, criterion, optimizer, epoch, args,
                    classes_map, batch_logger, epoch_logger,
                    freeze_backbone=False):

    if freeze_backbone:
        thermal_model.eval()
        visible_model.eval()
        for p in list(thermal_model.parameters()) + list(visible_model.parameters()):
            p.requires_grad_(False)
        if epoch == 1:
            print('[INFO] Backbone FROZEN — training head only.')
    else:
        thermal_model.train()
        visible_model.train()
        for p in list(thermal_model.parameters()) + list(visible_model.parameters()):
            p.requires_grad_(True)

    head.train()

    total_loss = 0.0
    correct = 0
    total   = 0
    n_batches = len(loader)

    for batch, (td, vd, labels) in enumerate(loader):
        if td.size(0) != args.train_batch_size:
            continue

        y  = torch.tensor([classes_map[l] for l in labels]).cuda(_GPU0)
        td = td.cuda(_GPU0)
        vd = vd.cuda(_GPU1)

        result = forward_features(thermal_model, visible_model, td, vd, args, training=True)
        if result is None:
            continue

        logits = get_logits(result, head, args, training=True)
        loss   = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        all_params = (list(thermal_model.parameters()) +
                      list(visible_model.parameters()) +
                      list(head.parameters()))
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer.step()

        pred      = np.argmax(logits.detach().cpu().numpy(), axis=1)
        y_cpu     = y.cpu().numpy()
        batch_acc = (pred == y_cpu).mean()

        total_loss += loss.item()
        correct    += (pred == y_cpu).sum()
        total      += len(y)

        print(f'  Epoch {epoch}/{args.epochs} | Batch {batch + 1}/{n_batches} | '
              f'Loss: {loss.item():.4f} | Acc: {batch_acc:.4f}')

        batch_logger.log({
            'epoch': epoch, 'batch': batch,
            'loss': loss.item(), 'accuracy': batch_acc,
            'lr': optimizer.param_groups[0]['lr'],
        })

    epoch_acc  = correct / total if total > 0 else 0.0
    epoch_loss = total_loss / max(n_batches, 1)
    print(f'  === Epoch {epoch} | Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} ===')
    epoch_logger.log({
        'epoch': epoch, 'loss': epoch_loss,
        'accuracy': epoch_acc, 'lr': optimizer.param_groups[0]['lr'],
    })
    return epoch_acc, epoch_loss


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(thermal_model, visible_model, head, loader, classes_map, args,
             epoch=0, detailed=False):
    """
    Run validation using classify_val_data().
    When detailed=True (finetune mode), also prints F1 and confusion matrix.
    """
    acc = classify_val_data(thermal_model, visible_model, head,
                            loader, classes_map, args)

    if detailed:
        thermal_model.eval()
        visible_model.eval()
        head.eval()
        all_pred, all_true = [], []

        with torch.no_grad():
            for td, vd, labels in loader:
                td = td.cuda(_GPU0)
                vd = vd.cuda(_GPU1)
                y  = torch.tensor([classes_map[l] for l in labels]).cuda(_GPU0)
                result = forward_features(thermal_model, visible_model, td, vd, args, training=False)
                if result is None:
                    continue
                logits = get_logits(result, head, args, training=False)
                pred   = np.argmax(logits.cpu().numpy(), axis=1)
                all_pred.extend(pred)
                all_true.extend(y.cpu().numpy())

        all_pred = np.array(all_pred)
        all_true = np.array(all_true)
        class_names = [k for k, v in sorted(classes_map.items(), key=lambda x: x[1])]

        print(f'\n{"=" * 70}')
        print(f'VALIDATION — Epoch {epoch}')
        print(classification_report(all_true, all_pred, target_names=class_names, digits=4))

        cm = confusion_matrix(all_true, all_pred)
        print("Confusion Matrix:")
        print("Actual\\Pred".ljust(22) + "  ".join(n[:8].ljust(10) for n in class_names))
        for i, cn in enumerate(class_names):
            print(cn[:20].ljust(22) + "  ".join(str(cm[i][j]).ljust(10) for j in range(len(class_names))))

        _, _, f1_w, _ = precision_recall_fscore_support(all_true, all_pred, average='weighted')
        _, _, f1_m, _ = precision_recall_fscore_support(all_true, all_pred, average='macro')
        print(f'\nAcc={acc:.4f} | F1-weighted={f1_w:.4f} | F1-macro={f1_m:.4f}')
        print(f'{"=" * 70}\n')
        return acc, f1_w, f1_m

    return acc, 0.0, 0.0


# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Classification training / finetuning')

    # Core
    p.add_argument('--mode',        default='train', type=str,
                   help='train | finetune')
    p.add_argument('--model_type',  default='amfcfb', type=str,
                   help='r2plus1d | resnet | amfcfb')
    p.add_argument('--model_depth', default=18, type=int)
    p.add_argument('--shortcut_type', default='A', type=str)
    p.add_argument('--tracking',    default=True, type=ast.literal_eval)
    p.add_argument('--use_cuda',    default=True, type=ast.literal_eval)
    p.add_argument('--pre_train_model', default=False, type=ast.literal_eval)
    p.add_argument('--feature_dim', default=128, type=int)
    p.add_argument('--num_classes', default=6, type=int)

    # Data
    p.add_argument('--root_path',       default='./data/Abnormal_classification')
    p.add_argument('--sample_duration', default=16, type=int)
    p.add_argument('--sample_size',     default=112, type=int)
    p.add_argument('--norm_value',      default=255, type=int)
    p.add_argument('--downsample',      default=1, type=int)
    p.add_argument('--n_threads',       default=4, type=int)
    p.add_argument('--split_ratio',     default=1.0, type=float)

    # Crop / augmentation
    p.add_argument('--train_crop',       default='random', type=str,
                   help='random | corner | center')
    p.add_argument('--initial_scales',   default=1.0, type=float)
    p.add_argument('--scale_step',       default=0.9, type=float)
    p.add_argument('--n_scales',         default=5, type=int)

    # Training hyperparams
    p.add_argument('--epochs',           default=250, type=int)
    p.add_argument('--train_batch_size', default=13, type=int)
    p.add_argument('--val_batch_size',   default=1, type=int)
    p.add_argument('--learning_rate',    default=0.01, type=float)
    p.add_argument('--momentum',         default=0.9, type=float)
    p.add_argument('--dampening',        default=0.0, type=float)
    p.add_argument('--weight_decay',     default=1e-4, type=float)
    p.add_argument('--nesterov',         action='store_true')
    p.set_defaults(nesterov=False)
    p.add_argument('--lr_decay',         default=20, type=int,
                   help='Reduce LR by 10x every N epochs')

    # Finetune-specific hyperparams
    p.add_argument('--label_smoothing',       default=0.1, type=float)
    p.add_argument('--freeze_backbone_epochs',default=10, type=int,
                   help='Freeze backbone for first N epochs; 0 = no freeze')
    p.add_argument('--replace_head',          default=True, type=ast.literal_eval,
                   help='Use ClassificationHeadStrong instead of original head')
    p.add_argument('--lr_decay_step',         default=20, type=int)
    p.add_argument('--lr_decay_factor',       default=0.1, type=float)

    # Checkpoints — input
    p.add_argument('--resume_thermal_path', default='', type=str)
    p.add_argument('--resume_visible_path', default='', type=str)
    p.add_argument('--resume_head_path',    default='', type=str)

    # Checkpoints — output
    p.add_argument('--checkpoint_folder',
                   default='./save_checkpoints/amfcfb_classification_new', type=str)
    p.add_argument('--log_folder',
                   default='./save_logs/amfcfb_classification_new', type=str)
    p.add_argument('--log_resume', default=False, type=ast.literal_eval)

    # Misc
    p.add_argument('--view',           default='fused', type=str)
    p.add_argument('--val_step',       default=1, type=int)
    p.add_argument('--save_step',      default=50, type=int)
    p.add_argument('--manual_seed',    default=1, type=int)
    p.add_argument('--normvec_folder', default='./normvec/', type=str)
    p.add_argument('--score_folder',   default='./score/', type=str)
    p.add_argument('--window_size',    default=6, type=int)
    p.add_argument('--memory_bank_size', default=100, type=int)
    p.add_argument('--tau',            default=0.1, type=float)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _build_head(args):
    """Instantiate classification head based on model_type and mode."""
    if args.model_type == 'r2plus1d':
        return mfcf_backbone.ClassificationHead(args.num_classes, args.model_depth)
    elif args.model_type == 'resnet':
        return resnet.ClassificationHead(args.num_classes, args.model_depth)
    elif args.model_type == 'amfcfb':
        if args.mode == 'finetune' and args.replace_head:
            return ClassificationHeadStrong(in_dim=1536, hidden_dim=256,
                                            num_classes=args.num_classes)
        return amfcfb_backbone.ClassificationHead(
            in_dim=1536, hidden_dim=256, num_classes=args.num_classes)
    raise ValueError(f"Unknown model_type: {args.model_type}")


def _load_backbone_checkpoint(model, path, device, label):
    ckpt = torch.load(path, map_location=f'cuda:{device}')
    sd   = remove_module_prefix(ckpt.get('state_dict', ckpt))
    msg  = model.load_state_dict(sd, strict=False)
    print(f'  {label}: missing={len(msg.missing_keys)}, '
          f'unexpected={len(msg.unexpected_keys)}')


def _make_criterion(args):
    if args.mode == 'finetune':
        return LabelSmoothingCrossEntropyLoss(args.label_smoothing, args.num_classes)
    return nn.CrossEntropyLoss()


def _make_optimizer(thermal_model, visible_model, head, args, dampening):
    if args.mode == 'finetune':
        # Backbone uses 0.1x LR for gentle finetuning
        return torch.optim.SGD(
            [
                {'params': thermal_model.parameters(), 'lr': args.learning_rate * 0.1},
                {'params': visible_model.parameters(), 'lr': args.learning_rate * 0.1},
                {'params': head.parameters(),          'lr': args.learning_rate},
            ],
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=True,
        )
    return torch.optim.SGD(
        list(thermal_model.parameters()) +
        list(visible_model.parameters()) +
        list(head.parameters()),
        lr=args.learning_rate,
        momentum=args.momentum,
        dampening=dampening,
        weight_decay=args.weight_decay,
        nesterov=args.nesterov,
    )


def _save_models(folder, prefix, thermal_model, visible_model, head, extra=None):
    for name, model in [('thermal', thermal_model), ('visible', visible_model), ('head', head)]:
        torch.save({'state_dict': model.state_dict()},
                   os.path.join(folder, f'{prefix}_{name}.pth'))
    if extra:
        torch.save(extra, os.path.join(folder, f'{prefix}_params.pth'))


if __name__ == '__main__':
    args = parse_args()

    for folder in [args.checkpoint_folder, args.log_folder,
                   args.normvec_folder, args.score_folder]:
        os.makedirs(folder, exist_ok=True)

    torch.manual_seed(args.manual_seed)
    torch.cuda.manual_seed(args.manual_seed)
    cudnn.benchmark = True

    dampening = 0 if args.nesterov else args.dampening

    # Scale list for multi-scale cropping
    args.scales = [args.initial_scales]
    for i in range(1, args.n_scales):
        args.scales.append(args.scales[-1] * args.scale_step)

    before_crop_duration = int(args.sample_duration * args.downsample)
    temporal_transform   = TemporalSequentialCrop(before_crop_duration, args.downsample)

    # ── Spatial transforms ────────────────────────────────────────────────
    assert args.train_crop in ('random', 'corner', 'center')
    if args.train_crop == 'random':
        crop_method = spatial_transforms.MultiScaleRandomCrop(args.scales, args.sample_size)
    elif args.train_crop == 'corner':
        crop_method = spatial_transforms.MultiScaleCornerCrop(args.scales, args.sample_size)
    else:
        crop_method = spatial_transforms.MultiScaleCornerCrop(
            args.scales, args.sample_size, crop_positions=['c'])

    train_spatial = spatial_transforms.Compose([
        spatial_transforms.Scale(args.sample_size),
        spatial_transforms.Resize(args.sample_size),
        spatial_transforms.RandomHorizontalFlip(),
        spatial_transforms.ToTensor(args.norm_value),
        spatial_transforms.Normalize([0], [1]),
    ])
    val_spatial = spatial_transforms.Compose([
        spatial_transforms.Scale(args.sample_size),
        spatial_transforms.Resize(args.sample_size),
        spatial_transforms.ToTensor(args.norm_value),
        spatial_transforms.Normalize([0], [1]),
    ])

    # ── Datasets ─────────────────────────────────────────────────────────
    print('Loading training data...')
    training_data = HAD_Classification(
        root_path=args.root_path, subset='train',
        views=['thermal', 'visible'], sample_duration=before_crop_duration,
        type=None, spatial_transform=train_spatial, temporal_transform=temporal_transform,
    )
    training_size = int(len(training_data) * args.split_ratio)
    training_data = torch.utils.data.Subset(training_data, np.arange(training_size))
    train_loader  = torch.utils.data.DataLoader(
        training_data, batch_size=args.train_batch_size,
        shuffle=True, num_workers=args.n_threads, pin_memory=True,
    )

    print('Loading validation data...')
    val_data = HAD_Classification(
        root_path=args.root_path, subset='validation',
        views=['thermal', 'visible'], sample_duration=before_crop_duration,
        type=None, spatial_transform=val_spatial, temporal_transform=temporal_transform,
    )
    val_loader = torch.utils.data.DataLoader(
        val_data, batch_size=args.val_batch_size,
        shuffle=False, num_workers=args.n_threads, pin_memory=True,
    )
    print(f'  train: {len(training_data)} samples | val: {len(val_data)} samples')

    # ── Class map ─────────────────────────────────────────────────────────
    class_list  = ['Normal', 'fighting', 'running', 'bag_left_unattended', 'biker', 'carrier']
    classes_map = {c: i for i, c in enumerate(class_list)}

    # ── Models ───────────────────────────────────────────────────────────
    print('\nBuilding models...')
    if args.model_type == 'r2plus1d':
        thermal_model = generate_model(args, target_device=_GPU0)
        visible_model = generate_model(args, target_device=_GPU1)
    else:
        thermal_model = generate_model(args, in_channels=1, target_device=_GPU0)
        visible_model = generate_model(args, in_channels=3, target_device=_GPU1)

    for m in (thermal_model, visible_model):
        if isinstance(m, nn.DataParallel):
            m = m.module

    head = _build_head(args).cuda(_GPU0)

    # ── Checkpoints ───────────────────────────────────────────────────────
    if args.mode == 'finetune':
        print('\nLoading finetune checkpoints...')
        _load_backbone_checkpoint(thermal_model, args.resume_thermal_path, _GPU0, 'Thermal')
        _load_backbone_checkpoint(visible_model, args.resume_visible_path, _GPU1, 'Visible')

        if args.resume_head_path and not args.replace_head:
            _load_backbone_checkpoint(head, args.resume_head_path, _GPU0, 'Head')
        elif args.replace_head:
            print('  [INFO] New ClassificationHeadStrong — head weights reset.')

    elif args.resume_thermal_path and args.resume_visible_path:
        print('\nLoading pretrained backbone checkpoints...')
        _load_backbone_checkpoint(thermal_model, args.resume_thermal_path, _GPU0, 'Thermal')
        _load_backbone_checkpoint(visible_model, args.resume_visible_path, _GPU1, 'Visible')

        if args.resume_head_path and os.path.isfile(args.resume_head_path):
            _load_backbone_checkpoint(head, args.resume_head_path, _GPU0, 'Head')

        torch.cuda.empty_cache()
        adjust_learning_rate(optimizer, args.learning_rate)

    # ── Optimizer & criterion ─────────────────────────────────────────────
    criterion = _make_criterion(args)
    optimizer = _make_optimizer(thermal_model, visible_model, head, args, dampening)

    # ── Loggers ───────────────────────────────────────────────────────────
    prefix       = f'{args.mode}_{args.model_type}'
    batch_logger = Logger(os.path.join(args.log_folder, f'{prefix}_batch.log'),
                          ['epoch', 'batch', 'loss', 'accuracy', 'lr'], args.log_resume)
    epoch_logger = Logger(os.path.join(args.log_folder, f'{prefix}_epoch.log'),
                          ['epoch', 'loss', 'accuracy', 'lr'], args.log_resume)
    val_logger   = Logger(os.path.join(args.log_folder, f'{prefix}_val.log'),
                          ['epoch', 'accuracy', 'f1_weighted', 'f1_macro'], args.log_resume)

    # ── Config summary ────────────────────────────────────────────────────
    print(f'\n{"=" * 60}')
    print(f'MODE:  {args.mode.upper()}  |  model_type: {args.model_type}')
    print(f'  epochs        : {args.epochs}')
    print(f'  learning_rate : {args.learning_rate}')
    print(f'  weight_decay  : {args.weight_decay}')
    if args.mode == 'finetune':
        print(f'  label_smoothing     : {args.label_smoothing}')
        print(f'  freeze_backbone_eps : {args.freeze_backbone_epochs}')
        print(f'  replace_head        : {args.replace_head}')
    print(f'  GPU0 (thermal): cuda:{_GPU0}  |  GPU1 (visible): cuda:{_GPU1}')
    print(f'{"=" * 60}\n')

    # ── Training loop ─────────────────────────────────────────────────────
    best_acc   = 0.0
    best_f1_w  = 0.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):

        # Backbone freeze schedule (finetune mode only)
        freeze_bb = (args.mode == 'finetune' and
                     args.freeze_backbone_epochs > 0 and
                     epoch <= args.freeze_backbone_epochs)
        if (args.mode == 'finetune' and
                args.freeze_backbone_epochs > 0 and
                epoch == args.freeze_backbone_epochs + 1):
            print(f'\n[Epoch {epoch}] Backbone UNFROZEN — full finetune begins.\n')

        train_one_epoch(
            thermal_model, visible_model, head,
            train_loader, criterion, optimizer, epoch, args,
            classes_map, batch_logger, epoch_logger,
            freeze_backbone=freeze_bb,
        )

        if epoch % args.val_step == 0:
            detailed = (args.mode == 'finetune')
            acc, f1_w, f1_m = validate(
                thermal_model, visible_model, head,
                val_loader, classes_map, args, epoch, detailed=detailed,
            )
            val_logger.log({'epoch': epoch, 'accuracy': acc,
                            'f1_weighted': f1_w, 'f1_macro': f1_m})

            # Save best model
            metric    = f1_w if args.mode == 'finetune' else acc
            best_ref  = best_f1_w if args.mode == 'finetune' else best_acc
            if metric > best_ref:
                best_f1_w  = f1_w
                best_acc   = acc
                best_epoch = epoch
                print(f'  *** New best! Acc={acc:.4f} | F1-w={f1_w:.4f} (epoch {epoch})')
                _save_models(
                    args.checkpoint_folder,
                    f'best_{args.model_type}_{args.view}_classify',
                    thermal_model, visible_model, head,
                    extra={'epoch': epoch, 'acc': acc, 'f1_weighted': f1_w, 'f1_macro': f1_m,
                           'optimizer': optimizer.state_dict()},
                )

        if epoch % args.save_step == 0:
            _save_models(
                args.checkpoint_folder,
                f'checkpoint_{args.model_type}_{args.view}_epoch{epoch:03d}',
                thermal_model, visible_model, head,
                extra={'epoch': epoch, 'acc': best_acc, 'optimizer': optimizer.state_dict()},
            )

        # LR decay
        if args.mode == 'finetune':
            if epoch % args.lr_decay_step == 0:
                for pg in optimizer.param_groups:
                    pg['lr'] *= args.lr_decay_factor
                print(f'  LR decayed → backbone: {optimizer.param_groups[0]["lr"]:.2e} | '
                      f'head: {optimizer.param_groups[-1]["lr"]:.2e}')
        else:
            if epoch % args.lr_decay == 0:
                new_lr = args.learning_rate * (0.1 ** (epoch // args.lr_decay))
                adjust_learning_rate(optimizer, new_lr)
                print(f'  LR updated → {new_lr:.2e}')

    print(f'\n{"=" * 60}')
    print(f'TRAINING COMPLETE  ({args.mode} / {args.model_type})')
    print(f'  Best epoch : {best_epoch}')
    print(f'  Best Acc   : {best_acc:.4f}')
    print(f'  Best F1-w  : {best_f1_w:.4f}')
    print(f'  Saved to   : {args.checkpoint_folder}')
    print(f'{"=" * 60}')
