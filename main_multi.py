from data.dataset_multi import HAD
from core.model_multi import generate_model, AttentionFusion, generate_fused_vector
from evaluation.test import split_acc_diff_threshold_multi
from utils.utils_function import adjust_learning_rate, AverageMeter, Logger, l2_normalize
from core.NCEAverage from core import NCEAverage
from core.NCECriterion from core import NCECriterion
from data.temporal_transforms import TemporalSequentialCrop
from models import resnet, r2plus1d, amfcfb


import torch
import torch.nn as nn
import torch.nn.functional as F
from data import spatial_transforms
import argparse
import torch.backends.cudnn as cudnn
import ast
import numpy as np
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"
os.environ['DISPLAY'] = ':10.0'


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='DAD multi-view backbone training')
    p.add_argument('--root_path',           default='./data/data_main_multi', type=str)
    p.add_argument('--mode',                default='train', type=str, help='train | test')
    p.add_argument('--view',                default='fused', type=str)
    p.add_argument('--feature_dim',         default=128, type=int)
    p.add_argument('--sample_duration',     default=5, type=int)
    p.add_argument('--sample_size',         default=112, type=int)
    p.add_argument('--model_type',          default='amfcfb', type=str, help='resnet | r2plus1d | amfcfb')
    p.add_argument('--model_depth',         default=18, type=int)
    p.add_argument('--shortcut_type',       default='B', type=str)
    p.add_argument('--pre_train_model',     default=False, type=ast.literal_eval)
    p.add_argument('--use_cuda',            default=True, type=ast.literal_eval)
    p.add_argument('--n_train_batch_size',  default=20, type=int)
    p.add_argument('--a_train_batch_size',  default=20, type=int)
    p.add_argument('--val_batch_size',      default=1, type=int)
    p.add_argument('--learning_rate',       default=0.01, type=float)
    p.add_argument('--momentum',            default=0.9, type=float)
    p.add_argument('--dampening',           default=0.0, type=float)
    p.add_argument('--weight_decay',        default=1e-4, type=float)
    p.add_argument('--epochs',              default=250, type=int)
    p.add_argument('--n_threads',           default=4, type=int)
    p.add_argument('--tracking',            default=True, type=ast.literal_eval)
    p.add_argument('--norm_value',          default=255, type=int)
    p.add_argument('--cal_vec_batch_size',  default=100, type=int)
    p.add_argument('--tau',                 default=0.1, type=float)
    p.add_argument('--manual_seed',         default=1, type=int)
    p.add_argument('--memory_bank_size',    default=250, type=int)
    p.add_argument('--nesterov',            action='store_true')
    p.set_defaults(nesterov=False)
    p.add_argument('--lr_decay',            default=100, type=int)
    p.add_argument('--resume_thermal_path', default='', type=str)
    p.add_argument('--resume_visible_path', default='', type=str)
    p.add_argument('--resume_head_path',    default='', type=str)
    p.add_argument('--resume_fusion_module_path', default='', type=str)
    p.add_argument('--resume_params_path',  default='', type=str)
    p.add_argument('--initial_scales',      default=1.0, type=float)
    p.add_argument('--scale_step',          default=0.9, type=float)
    p.add_argument('--n_scales',            default=5, type=int)
    p.add_argument('--train_crop',          default='random', type=str)
    p.add_argument('--checkpoint_folder',   default='./save_checkpoints/amfcfb_backbone_new', type=str)
    p.add_argument('--log_folder',          default='./save_logs/amfcfb_backbone_new', type=str)
    p.add_argument('--log_resume',          default=False, type=ast.literal_eval)
    p.add_argument('--normvec_folder',      default='./normvec/', type=str)
    p.add_argument('--score_folder',        default='./score/', type=str)
    p.add_argument('--Z_momentum',          default=0.9)
    p.add_argument('--groups',              default=3, type=int)
    p.add_argument('--width_mult',          default=2.0, type=float)
    p.add_argument('--val_step',            default=1, type=int)
    p.add_argument('--downsample',          default=2, type=int)
    p.add_argument('--save_step',           default=50, type=int)
    p.add_argument('--n_split_ratio',       default=1.0, type=float)
    p.add_argument('--a_split_ratio',       default=1.0, type=float)
    p.add_argument('--window_size',         default=6, type=int)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model forward helpers
# ---------------------------------------------------------------------------

def _forward_amfcfb(thermal_model, visible_model, thermal_data, visible_data):
    """
    Frame-by-frame forward for AMFCFB backbone.
    Input:  thermal_data / visible_data — shape [B, T, C, H, W]
    Output: (th_vec, vi_vec) — shape [B, 1536, 1, 1, 1]
    """
    B, T = thermal_data.shape[:2]
    th_feats, vi_feats = [], []
    for t in range(T - 1):
        th = thermal_model(thermal_data[:, t + 1], thermal_data[:, t])
        vi = visible_model(visible_data[:, t + 1], visible_data[:, t])
        th_feats.append(F.adaptive_avg_pool2d(th, (1, 1)))
        vi_feats.append(F.adaptive_avg_pool2d(vi, (1, 1)))
    th_vec = torch.stack(th_feats, dim=1).mean(dim=1).unsqueeze(2)  # [B, 1536, 1, 1, 1]
    vi_vec = torch.stack(vi_feats, dim=1).mean(dim=1).unsqueeze(2)
    return th_vec, vi_vec


def _forward_models(thermal_model, visible_model, thermal_data, visible_data, args):
    """Dispatcher: returns (th_vec, vi_vec) for any model type."""
    if args.model_type == 'amfcfb':
        td = thermal_data.permute(0, 2, 1, 3, 4)
        vd = visible_data.permute(0, 2, 1, 3, 4)
        return _forward_amfcfb(thermal_model, visible_model, td, vd)
    elif args.model_type == 'r2plus1d':
        return thermal_model(thermal_data), visible_model(visible_data)
    else:  # resnet
        return thermal_model(thermal_data)[0], visible_model(visible_data)[0]


# ---------------------------------------------------------------------------
# Checkpoint saving
# ---------------------------------------------------------------------------

def _save_checkpoint(folder, prefix, thermal_model, visible_model,
                     fusion_thermal, fusion_visible, model_head,
                     epoch, optimizer, accuracy, best_threshold,
                     nce_average, memory_bank):
    torch.save({'state_dict': thermal_model.state_dict()},
               os.path.join(folder, f'{prefix}_thermal.pth'))
    torch.save({'state_dict': visible_model.state_dict()},
               os.path.join(folder, f'{prefix}_visible.pth'))
    torch.save({'state_dict_thermal': fusion_thermal.state_dict(),
                'state_dict_visible': fusion_visible.state_dict()},
               os.path.join(folder, f'{prefix}_fusion.pth'))
    torch.save({'state_dict': model_head.state_dict()},
               os.path.join(folder, f'{prefix}_head.pth'))
    torch.save({'epoch': epoch, 'optimizer': optimizer.state_dict(),
                'acc': accuracy, 'threshold': best_threshold,
                'nce_average': nce_average, 'memory_bank': memory_bank},
               os.path.join(folder, f'{prefix}_params.pth'))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(train_normal_loader, train_abnormal_loader,
          thermal_model, visible_model, fusion_thermal, fusion_visible, model_head,
          nce_average, criterion, optimizer, epoch, args,
          batch_logger, epoch_logger, memory_bank):

    thermal_model.train()
    visible_model.train()
    fusion_thermal.train()
    fusion_visible.train()
    model_head.train()

    losses     = AverageMeter()
    prob_meter = AverageMeter()

    for batch, ((n_td, n_vd, idx_n), (a_td, a_vd, idx_a)) in enumerate(
            zip(train_normal_loader, train_abnormal_loader)):

        thermal_data = torch.cat((n_td, a_td), dim=0)
        visible_data = torch.cat((n_vd, a_vd), dim=0)

        if args.use_cuda:
            thermal_data = thermal_data.cuda()
            visible_data = visible_data.cuda()
            idx_n        = idx_n.cuda()
            idx_a        = idx_a.cuda()
            n_td         = n_td.cuda()
            n_vd         = n_vd.cuda()

        # Forward
        th_vec, vi_vec = _forward_models(thermal_model, visible_model,
                                         thermal_data, visible_data, args)
        att_th = fusion_thermal(th_vec)
        att_vi = fusion_visible(vi_vec)
        fused_latent, normed_fused_latent = generate_fused_vector(
            args, att_th, att_vi, th_vec, vi_vec)
        vec   = model_head(fused_latent)
        n_vec = vec[:args.n_train_batch_size]
        a_vec = vec[args.n_train_batch_size:]

        outs, probs = nce_average(n_vec, a_vec, idx_n, idx_a,
                                  normed_fused_latent[:args.n_train_batch_size])
        loss = criterion(outs)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(thermal_model.parameters()) + list(visible_model.parameters()) +
            list(fusion_thermal.parameters()) + list(fusion_visible.parameters()) +
            list(model_head.parameters()),
            max_norm=1.0,
        )
        optimizer.step()

        # Update memory bank with normal batch features (no grad)
        thermal_model.eval()
        visible_model.eval()
        fusion_thermal.eval()
        fusion_visible.eval()
        with torch.no_grad():
            v_t, v_v = _forward_models(thermal_model, visible_model, n_td, n_vd, args)
            a_t = fusion_thermal(v_t)
            a_v = fusion_visible(v_v)
            _, n_f_l = generate_fused_vector(args, a_t, a_v, v_t, v_v)
            average = torch.mean(n_f_l, dim=0, keepdim=True).detach()
        thermal_model.train()
        visible_model.train()
        fusion_thermal.train()
        fusion_visible.train()

        if len(memory_bank) < args.memory_bank_size:
            memory_bank.append(average)
        else:
            memory_bank.pop(0)
            memory_bank.append(average)

        losses.update(loss.item(), outs.size(0))
        prob_meter.update(probs.item(), outs.size(0))

        print(f'Epoch: {epoch}/{args.epochs} | Batch: {batch} | '
              f'Loss: {losses.val:.4f} ({losses.avg:.4f}) | Probs: {prob_meter.val:.4f}')
        batch_logger.log({'epoch': epoch, 'batch': batch,
                          'loss': losses.val, 'probs': prob_meter.val,
                          'lr': optimizer.param_groups[0]['lr']})

    epoch_logger.log({'epoch': epoch, 'loss': losses.avg,
                      'probs': prob_meter.avg, 'lr': optimizer.param_groups[0]['lr']})
    return memory_bank, losses.avg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args = parse_args()

    for folder in [args.checkpoint_folder, args.log_folder,
                   args.normvec_folder, args.score_folder]:
        os.makedirs(folder, exist_ok=True)

    torch.manual_seed(args.manual_seed)
    if args.use_cuda:
        torch.cuda.manual_seed(args.manual_seed)

    dampening = 0 if args.nesterov else args.dampening

    args.scales = [args.initial_scales]
    for i in range(1, args.n_scales):
        args.scales.append(args.scales[-1] * args.scale_step)

    before_crop_duration = int(args.sample_duration * args.downsample)

    if args.mode != 'train':
        raise SystemExit('Only train mode is currently supported.')

    temporal_transform = TemporalSequentialCrop(before_crop_duration, args.downsample)
    spatial_transform  = spatial_transforms.Compose([
        spatial_transforms.Scale(args.sample_size),
        spatial_transforms.Resize(args.sample_size),
        spatial_transforms.ToTensor(args.norm_value),
        spatial_transforms.Normalize([0], [1]),
    ])

    def _make_loader(subset, type_, batch_size, shuffle):
        ds = HAD(root_path=args.root_path, subset=subset,
                 views=['thermal', 'visible'],
                 sample_duration=before_crop_duration if type_ else args.sample_duration,
                 type=type_, spatial_transform=spatial_transform,
                 temporal_transform=temporal_transform if type_ else None)
        return ds, torch.utils.data.DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=args.n_threads, pin_memory=True)

    print('Loading training data...')
    abnormal_ds, train_abnormal_loader = _make_loader('train', 'anormal', args.a_train_batch_size, True)
    normal_ds,   train_normal_loader   = _make_loader('train', 'normal',  args.n_train_batch_size, True)
    abnormal_ds = torch.utils.data.Subset(abnormal_ds, np.arange(int(len(abnormal_ds) * args.a_split_ratio)))
    normal_ds   = torch.utils.data.Subset(normal_ds,   np.arange(int(len(normal_ds)   * args.n_split_ratio)))

    print('Loading validation data...')
    val_ds, validation_loader = _make_loader('validation', None, args.val_batch_size, False)

    len_neg     = len(abnormal_ds)
    len_pos     = len(normal_ds)
    print(f'  normal: {len_pos} | abnormal: {len_neg} | val: {len(val_ds)}')

    # Build model components
    _FUSION_DIM = 1536 if args.model_type == 'amfcfb' else 512
    if args.model_type == 'amfcfb':
        model_head = amfcfb.ProjectionHead(_FUSION_DIM)
    elif args.model_type == 'r2plus1d':
        model_head = r2plus1d.ProjectionHead(args.feature_dim, model_depth=args.model_depth)
    else:
        model_head = resnet.ProjectionHead(args.feature_dim, args.model_depth)

    fusion_thermal = AttentionFusion(input_channel=_FUSION_DIM, sigmoid=False)
    fusion_visible = AttentionFusion(input_channel=_FUSION_DIM, sigmoid=False)

    if args.use_cuda:
        model_head.cuda()
        fusion_thermal.cuda()
        fusion_visible.cuda()

    if not args.resume_thermal_path:
        thermal_model = generate_model(args, in_channels=1)
        visible_model = generate_model(args, in_channels=3)
        optimizer = torch.optim.SGD(
            list(thermal_model.parameters()) + list(visible_model.parameters()) +
            list(fusion_thermal.parameters()) + list(fusion_visible.parameters()) +
            list(model_head.parameters()),
            lr=args.learning_rate, momentum=args.momentum,
            dampening=dampening, weight_decay=args.weight_decay, nesterov=args.nesterov,
        )
        nce_average  = NCEAverage(args.feature_dim, len_neg, len_pos, args.tau, args.Z_momentum)
        criterion    = NCECriterion(len_neg)
        begin_epoch  = 1
        best_acc     = 0
        memory_bank  = []

    else:
        args.pre_train_model = False
        thermal_model = generate_model(args, in_channels=1)
        visible_model = generate_model(args, in_channels=3)

        def _load(path):
            return torch.load(os.path.join(args.checkpoint_folder, path))

        thermal_model.load_state_dict(_load(args.resume_thermal_path)['state_dict'])
        visible_model.load_state_dict(_load(args.resume_visible_path)['state_dict'])
        fusion_ckpt = _load(args.resume_fusion_module_path)
        fusion_thermal.load_state_dict(fusion_ckpt['state_dict_thermal'])
        fusion_visible.load_state_dict(fusion_ckpt['state_dict_visible'])
        model_head.load_state_dict(_load(args.resume_head_path)['state_dict'])
        params = _load(args.resume_params_path)

        optimizer = torch.optim.SGD(
            list(thermal_model.parameters()) + list(visible_model.parameters()) +
            list(fusion_thermal.parameters()) + list(fusion_visible.parameters()) +
            list(model_head.parameters()),
            lr=args.learning_rate, momentum=args.momentum,
            dampening=dampening, weight_decay=args.weight_decay, nesterov=args.nesterov,
        )
        optimizer.load_state_dict(params['optimizer'])
        nce_average = params['nce_average']
        criterion   = NCECriterion(len_neg)
        begin_epoch = params['epoch'] + 1
        best_acc    = params['acc']
        memory_bank = params['memory_bank']
        del params
        torch.cuda.empty_cache()
        adjust_learning_rate(optimizer, args.learning_rate)

    cudnn.benchmark = True

    batch_logger = Logger(os.path.join(args.log_folder, 'batch.log'),
                          ['epoch', 'batch', 'loss', 'probs', 'lr'], args.log_resume)
    epoch_logger = Logger(os.path.join(args.log_folder, 'epoch.log'),
                          ['epoch', 'loss', 'probs', 'lr'], args.log_resume)
    val_logger   = Logger(os.path.join(args.log_folder, 'val.log'),
                          ['epoch', 'accuracy', 'normal_acc', 'anormal_acc',
                           'threshold', 'acc_list', 'normal_acc_list', 'anormal_acc_list'],
                          args.log_resume)

    print('Start training...')
    best_threshold = 0.0
    accuracy       = 0.0

    for epoch in range(begin_epoch, begin_epoch + args.epochs + 1):
        memory_bank, _ = train(
            train_normal_loader, train_abnormal_loader,
            thermal_model, visible_model, fusion_thermal, fusion_visible, model_head,
            nce_average, criterion, optimizer, epoch, args,
            batch_logger, epoch_logger, memory_bank,
        )

        if epoch % args.val_step == 0:
            normal_vec = l2_normalize(
                torch.mean(torch.cat(memory_bank, dim=0), dim=0, keepdim=True))
            thermal_model.eval()
            visible_model.eval()
            fusion_thermal.eval()
            fusion_visible.eval()

            accuracy, best_threshold, acc_n, acc_a, acc_list, acc_n_list, acc_a_list = \
                split_acc_diff_threshold_multi(
                    thermal_model, visible_model, fusion_thermal, fusion_visible,
                    normal_vec, validation_loader, args)

            print(f'Epoch {epoch} | Acc: {accuracy:.4f} | '
                  f'Normal: {acc_n:.4f} | Abnormal: {acc_a:.4f} | Thresh: {best_threshold:.4f}')
            val_logger.log({'epoch': epoch,
                            'accuracy': accuracy * 100, 'normal_acc': acc_n * 100,
                            'anormal_acc': acc_a * 100, 'threshold': best_threshold,
                            'acc_list': acc_list, 'normal_acc_list': acc_n_list,
                            'anormal_acc_list': acc_a_list})

            if accuracy > best_acc:
                best_acc = accuracy
                print(f'  *** New best! Saving...')
                _save_checkpoint(
                    args.checkpoint_folder,
                    f'best_model_{args.model_type}_{args.view}',
                    thermal_model, visible_model, fusion_thermal, fusion_visible, model_head,
                    epoch, optimizer, accuracy, best_threshold, nce_average, memory_bank,
                )

        if epoch % args.save_step == 0:
            _save_checkpoint(
                args.checkpoint_folder,
                f'best_model_{args.model_type}_{args.view}_{epoch}',
                thermal_model, visible_model, fusion_thermal, fusion_visible, model_head,
                epoch, optimizer, accuracy, best_threshold, nce_average, memory_bank,
            )

        if epoch % args.lr_decay == 0:
            lr = args.learning_rate * (0.1 ** (epoch // args.lr_decay))
            adjust_learning_rate(optimizer, lr)
            print(f'  LR updated → {lr:.2e}')

    print('Training Complete!')
