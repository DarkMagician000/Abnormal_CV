import os
import torch
import torch.nn as nn
from data.dataset_single import HAD
from data import spatial_transforms
from core.model import generate_model
import argparse
from utils.utils_function import adjust_learning_rate, AverageMeter, Logger
import torch.backends.cudnn as cudnn
from data.temporal_transforms import TemporalSequentialCrop
from models.new_mfcf import build_mfcf_model  
from torch.optim.lr_scheduler import CosineAnnealingLR

import ast
import numpy as np
import sys


os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ['DISPLAY'] = ':10.0'


class FocalLoss(nn.Module):
    '''Multi-class Focal loss implementation'''
    def __init__(self, gamma=3, weight=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, input, target):
        import torch.nn.functional as F
        logpt = F.log_softmax(input, dim=1)
        pt = torch.exp(logpt)
        logpt = (1-pt)**self.gamma * logpt
        loss = F.nll_loss(logpt, target, self.weight)
        return loss


def parse_args():
    parser = argparse.ArgumentParser(description='Unified DAD Binary Classification on Videos')
    parser.add_argument('--root_path', default='./data/data_main_multi', type=str, help='root path of the dataset')
    parser.add_argument('--mode', default='train', type=str, help='train | test(validation)')
    parser.add_argument('--view', default='visible', type=str, help='thermal | visible | fused ')
    parser.add_argument('--feature_dim', default=512, type=int, help='To which dimension will video clip be embedded')
    parser.add_argument('--sample_duration', default=32, type=int, help='Temporal duration of each video clip')
    parser.add_argument('--sample_size', default=112, type=int, help='Height and width of inputs')
    parser.add_argument('--model_type', default='mfcf', type=str, help='resnet | amfcfb | mfcf')
    parser.add_argument('--model_depth', default=34, type=int, help='Depth of resnet (18 | 50 | 101)')
    parser.add_argument('--shortcut_type', default='A', type=str, help='Shortcut type of resnet (A | B)')
    parser.add_argument('--pre_train_model', default=False, type=ast.literal_eval, help='Whether use pre-trained model')
    parser.add_argument('--use_cuda', default=True, type=ast.literal_eval, help='If true, cuda is used.')
    parser.add_argument('--n_train_batch_size', default=1, type=int, help='Batch Size for normal training data')
    parser.add_argument('--a_train_batch_size', default=1, type=int, help='Batch Size for anormal training data')
    parser.add_argument('--val_batch_size', default=1, type=int, help='Batch Size for validation data')
    parser.add_argument('--learning_rate', default=0.001, type=float,
                        help='Initial learning rate (divided by 10 while training by lr scheduler)')
    parser.add_argument('--momentum', default=0.9, type=float, help='Momentum')
    parser.add_argument('--dampening', default=0.0, type=float, help='dampening of SGD')
    parser.add_argument('--scheduler', default='cosine', type=str, help='cosine | step')
    parser.add_argument('--lr_min', default=1e-6, type=float, help='Min LR for cosine annealing')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='Weight Decay')
    parser.add_argument('--epochs', default=180, type=int, help='Number of total epochs to run')
    parser.add_argument('--n_threads', default=4, type=int, help='num of workers loading dataset')
    parser.add_argument('--tracking', default=True, type=ast.literal_eval,
                        help='If true, BN uses tracking running stats')
    parser.add_argument('--norm_value', default=255, type=int,
                        help='If 1, range of inputs is [0-255]. If 255, range of inputs is [0-1].')
    parser.add_argument('--manual_seed', default=1, type=int, help='Manually set random seed')
    parser.add_argument('--nesterov', action='store_true', help='Nesterov momentum')
    parser.set_defaults(nesterov=False)
    parser.add_argument('--lr_decay', default=100, type=int,
                        help='Number of epochs after which learning rate will be reduced to 1/10 of original value')
    parser.add_argument('--resume_path', default='', type=str, help='path of previously trained model')
    parser.add_argument('--resume_head_path', default='', type=str, help='path of previously trained model head')
    parser.add_argument('--initial_scales', default=1.0, type=float, help='Initial scale for multiscale cropping')
    parser.add_argument('--scale_step', default=0.9, type=float, help='Scale step for multiscale cropping')
    parser.add_argument('--n_scales', default=5, type=int, help='Number of scales for multiscale cropping')
    parser.add_argument('--train_crop', default='random', type=str,
                        help='Spatial cropping method in training. random is uniform. corner is selection from 4 corners and 1 center.  (random | corner | center)')
    
    parser.add_argument('--stack_channel', default=False, type=ast.literal_eval, help='If true, stack channel input image is used.')
    parser.add_argument('--checkpoint_folder', default='./save_checkpoints/single_unified', type=str, help='folder to store checkpoints')
    parser.add_argument('--log_folder', default='./save_logs/single_unified', type=str, help='folder to store log files')
    
    parser.add_argument('--log_resume', default=False, type=ast.literal_eval, help='True|False: a flag controlling whether to create a new log file')
    parser.add_argument('--val_step', default=1, type=int, help='validate per val_step epochs')
    parser.add_argument('--downsample', default=1, type=int, help='Downsampling. Select 1 frame out of N')
    parser.add_argument('--save_step', default=50, type=int, help='checkpoint will be saved every save_step epochs')
    parser.add_argument('--n_split_ratio', default=1.0, type=float,
                        help='the ratio of normal driving samples will be used during training')
    parser.add_argument('--a_split_ratio', default=1.0, type=float,
                        help='the ratio of anormal driving samples will be used during training')

    args = parser.parse_args()
    return args


def accuracy(output, target, topk=(1,)):
    """Compute top-k accuracy"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        
        return res


def extract_features(model, model_head, data, args):
    """
    Forward pass switcher based on model_type.
    """
    import torch.nn.functional as F

    if args.model_type == "amfcfb":
        # Data shape needs to be [B, T, C, H, W] for motion extraction logic
        if len(data.shape) == 5 and data.shape[1] != args.sample_duration:
            data = data.permute(0, 2, 1, 3, 4)
            
        B, T, C, H, W = data.shape
        if T < 2:
            return None
        
        feats_list = []
        for idx_prev in range(T - 1):
            idx_curr = idx_prev + 1
            prev_f = data[:, idx_prev]
            curr_f = data[:, idx_curr]
            features = model(curr_f, prev_f)  # [B, C, H_f, W_f] Backbone feature
            vec = F.adaptive_avg_pool2d(features, (1, 1))
            feats_list.append(vec)
            
        temporal = torch.stack(feats_list, dim=2)  # [B, C, T-1, 1, 1]
        unnormed_vec = temporal.mean(dim=2)        # [B, C, 1, 1]
        unnormed_vec = unnormed_vec.view(B, -1)
        
        logits = model_head(unnormed_vec)
        return logits
        
    elif args.model_type == "resnet":
        unnormed_vec = model(data)[0]
        if len(unnormed_vec.shape) > 2:
            unnormed_vec = unnormed_vec.view(unnormed_vec.size(0), -1)
        logits = model_head(unnormed_vec)
        return logits

    elif args.model_type == "mfcf" or args.model_type == "r2plus1d":
        # Data shape: [B, C, T, H, W] for 3D CNNs
        if len(data.shape) == 5 and data.shape[1] == args.sample_duration:
            data = data.permute(0, 2, 1, 3, 4)  
        if data.shape[1] == 1:
            data = data.repeat(1, 3, 1, 1, 1)  # Expand Grayscale to RGB

        logits = model(data)  # MFCF model includes classification head inside
        return logits
        
    raise ValueError(f"Unknown model_type: {args.model_type}")


def train(train_normal_loader, train_anormal_loader, model, model_head, criterion, optimizer, epoch, args, batch_logger, epoch_logger):
    """Training for one epoch - Binary Classification (Normal=1, Abnormal=0)"""
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    model.train()
    if model_head is not None:
        model_head.train()
    
    for batch, ((normal_data, _), (anormal_data, _)) in enumerate(zip(train_normal_loader, train_anormal_loader)):
        if normal_data.size(0) != args.n_train_batch_size or anormal_data.size(0) != args.a_train_batch_size:
            continue
        
        # Concatenate normal + abnormal
        data = torch.cat([normal_data, anormal_data], dim=0)  
        targets = torch.cat([
            torch.ones(normal_data.size(0), dtype=torch.long),     # Normal = 1
            torch.zeros(anormal_data.size(0), dtype=torch.long)    # Abnormal = 0
        ], dim=0)
        
        if args.use_cuda:
            data = data.cuda()
            targets = targets.cuda()
        
        # ================== Forward ====================
        outputs = extract_features(model, model_head, data, args)
        if outputs is None: continue
        
        loss = criterion(outputs, targets)
        
        # ================== Backward ====================
        optimizer.zero_grad()
        loss.backward()
        
        param_list = list(model.parameters())
        if model_head is not None:
            param_list += list(model_head.parameters())
        torch.nn.utils.clip_grad_norm_(param_list, max_norm=1.0)
        
        optimizer.step()
        
        # ================== Measure accuracy ====================
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 2))  # Top-2 limits since it's binary
        
        # ================== Update meters ====================
        losses.update(loss.item(), data.size(0))
        top1.update(acc1.item(), data.size(0))
        top5.update(acc5.item(), data.size(0))
        
        # ================== Logging ====================
        batch_logger.log({
            'epoch': epoch,
            'batch': batch,
            'loss': losses.val,
            'acc1': top1.val,
            'acc5': top5.val,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        print(f'Epoch {epoch}/{args.epochs} | Batch {batch} | '
              f'Loss: {losses.val:.4f} ({losses.avg:.4f}) | '
              f'Acc@1: {top1.val:.2f}% ({top1.avg:.2f}%)')
    
    epoch_logger.log({
        'epoch': epoch,
        'loss': losses.avg,
        'acc1': top1.avg,
        'acc5': top5.avg,
        'lr': optimizer.param_groups[0]['lr']
    })
    
    print(f'\n==> Epoch {epoch} Training Summary: Loss: {losses.avg:.4f} | Acc@1: {top1.avg:.2f}%\n')
    return losses.avg


def validate(val_loader, model, model_head, criterion, epoch, args):
    """Validation - val_loader has both normal + abnormal (binary target)"""
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    
    model.eval()
    if model_head is not None:
        model_head.eval()
    
    with torch.no_grad():
        for batch, (data, targets) in enumerate(val_loader):
            if args.use_cuda:
                data = data.cuda()
                targets = targets.cuda()
            
            outputs = extract_features(model, model_head, data, args)
            if outputs is None: continue
            
            loss = criterion(outputs, targets)
            acc1, acc5 = accuracy(outputs, targets, topk=(1, 2))  
            
            losses.update(loss.item(), data.size(0))
            top1.update(acc1.item(), data.size(0))
            top5.update(acc5.item(), data.size(0))
    
    print(f'==> Validation: Loss: {losses.avg:.4f} | Acc@1: {top1.avg:.2f}% \n')
    return losses.avg, top1.avg


def load_model_and_head(args):
    """Setup model and classification head based on model_type."""
    model_head = None

    if args.model_type == 'amfcfb':
        from models.amfcfb import AMFCFBBackbone, ClassificationHead
        model = AMFCFBBackbone(channels=3, features=64, use_motion=True)
        model_head = ClassificationHead(output_dim=2)  # Binary
        
    elif args.model_type == 'resnet':
        model = generate_model(args)
        from models.resnet import ClassificationHead
        model_head = ClassificationHead(output_dim=2)  # Binary
        
    elif args.model_type == 'mfcf' or args.model_type == 'r2plus1d':
        model = build_mfcf_model(num_classes=2, pretrained_backbone=args.pre_train_model)
        # MFCF already has head internally
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    if args.use_cuda:
        model = model.cuda()
        if model_head is not None:
            model_head = model_head.cuda()
            
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs")
            model = nn.DataParallel(model)
            if model_head is not None:
                model_head = nn.DataParallel(model_head)
                
    return model, model_head


if __name__ == '__main__':
    args = parse_args()
    
    if not os.path.exists(args.checkpoint_folder):
        os.makedirs(args.checkpoint_folder)
    if not os.path.exists(args.log_folder):
        os.makedirs(args.log_folder)
    
    torch.manual_seed(args.manual_seed)
    if args.use_cuda:
        torch.cuda.manual_seed(args.manual_seed)
    
    if args.nesterov:
        dampening = 0
    else:
        dampening = args.dampening
    
    args.scales = [args.initial_scales]
    for i in range(1, args.n_scales):
        args.scales.append(args.scales[-1] * args.scale_step)
    
    assert args.train_crop in ['random', 'corner', 'center']
    if args.train_crop == 'random':
        crop_method = spatial_transforms.MultiScaleRandomCrop(args.scales, args.sample_size)
    elif args.train_crop == 'corner':
        crop_method = spatial_transforms.MultiScaleCornerCrop(args.scales, args.sample_size)
    elif args.train_crop == 'center':
        crop_method = spatial_transforms.MultiScaleCornerCrop(args.scales, args.sample_size, crop_positions=['c'])
    
    before_crop_duration = int(args.sample_duration * args.downsample)

    if args.mode == 'train':
        temporal_transform = TemporalSequentialCrop(before_crop_duration, args.downsample)
        spatial_transform = spatial_transforms.Compose([
            crop_method,
            spatial_transforms.Scale(args.sample_size),
            spatial_transforms.Resize(args.sample_size),
            spatial_transforms.ToTensor(args.norm_value),
            spatial_transforms.Normalize([0], [1])
        ])

        print("=================================Loading Abnormal Training Data!=================================")
        training_anormal_data = HAD(root_path=args.root_path,
                                    subset='train',
                                    view=args.view,
                                    sample_duration=before_crop_duration,
                                    type='anormal',
                                    spatial_transform=spatial_transform,
                                    temporal_transform=temporal_transform,
                                    model_type=args.model_type)

        training_anormal_size = int(len(training_anormal_data) * args.a_split_ratio)
        training_anormal_data = torch.utils.data.Subset(training_anormal_data, np.arange(training_anormal_size))
        train_anormal_loader = torch.utils.data.DataLoader(
            training_anormal_data, batch_size=args.a_train_batch_size, shuffle=True,
            num_workers=args.n_threads, pin_memory=True, drop_last=True
        )

        print("=================================Loading Normal Training Data!=================================")
        training_normal_data = HAD(root_path=args.root_path,
                                   subset='train',
                                   view=args.view,
                                   sample_duration=before_crop_duration,
                                   type='normal',
                                   spatial_transform=spatial_transform,
                                   temporal_transform=temporal_transform,
                                   model_type=args.model_type)

        training_normal_size = int(len(training_normal_data) * args.n_split_ratio)
        training_normal_data = torch.utils.data.Subset(training_normal_data, np.arange(training_normal_size))
        train_normal_loader = torch.utils.data.DataLoader(
            training_normal_data, batch_size=args.n_train_batch_size, shuffle=True,
            num_workers=args.n_threads, pin_memory=True, drop_last=True
        )

        print("========================================Loading Validation Data========================================")
        val_spatial_transform = spatial_transforms.Compose([
            spatial_transforms.Scale(args.sample_size),
            spatial_transforms.Resize(args.sample_size),
            spatial_transforms.ToTensor(args.norm_value),
            spatial_transforms.Normalize([0], [1])
        ])
        validation_data = HAD(root_path=args.root_path,
                              subset='validation',
                              view=args.view,
                              sample_duration=args.sample_duration,
                              type=None,
                              spatial_transform=val_spatial_transform,
                              model_type=args.model_type)

        validation_loader = torch.utils.data.DataLoader(
            validation_data, batch_size=args.val_batch_size, shuffle=False,
            num_workers=args.n_threads, pin_memory=True
        )

        print("============================================Generating Unified Single Model============================================")
        
        model, model_head = load_model_and_head(args)
        
        params_to_update = list(model.parameters())
        if model_head is not None:
            params_to_update += list(model_head.parameters())
            
        optimizer = torch.optim.SGD(
            params_to_update,
            lr=args.learning_rate,
            momentum=args.momentum,
            dampening=dampening,
            weight_decay=args.weight_decay,
            nesterov=args.nesterov
        )

        criterion = nn.CrossEntropyLoss()
        
        if args.scheduler == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)
        else:
            scheduler = None

        begin_epoch = 1
        best_acc = 0.0

        if args.resume_path != '':
            print(f"Loading checkpoint from {args.resume_path}...")
            resume_path = os.path.join(args.checkpoint_folder, args.resume_path)
            resume_checkpoint = torch.load(resume_path)
            
            # Load Model
            if isinstance(model, nn.DataParallel):
                model.module.load_state_dict(resume_checkpoint['state_dict'])
            else:
                model.load_state_dict(resume_checkpoint['state_dict'])
                
            # Load Head
            if model_head is not None and args.resume_head_path != '':
                head_checkpoint = torch.load(os.path.join(args.checkpoint_folder, args.resume_head_path))
                if isinstance(model_head, nn.DataParallel):
                    model_head.module.load_state_dict(head_checkpoint['state_dict'])
                else:
                    model_head.load_state_dict(head_checkpoint['state_dict'])
            
            optimizer.load_state_dict(resume_checkpoint['optimizer'])
            
            if scheduler is not None and 'scheduler' in resume_checkpoint:
                scheduler.load_state_dict(resume_checkpoint['scheduler'])
                
            begin_epoch = resume_checkpoint['epoch'] + 1
            best_acc = resume_checkpoint.get('best_acc', 0.0)
            
            del resume_checkpoint
            torch.cuda.empty_cache()

        print("==========================================!!!START TRAINING!!!==========================================")
        cudnn.benchmark = True
        
        batch_logger = Logger(
            os.path.join(args.log_folder, 'batch.log'),
            ['epoch', 'batch', 'loss', 'acc1', 'acc5', 'lr'],
            args.log_resume
        )

        epoch_logger = Logger(
            os.path.join(args.log_folder, 'epoch.log'),
            ['epoch', 'loss', 'acc1', 'acc5', 'lr'],
            args.log_resume
        )

        val_logger = Logger(
            os.path.join(args.log_folder, 'val.log'),
            ['epoch', 'loss', 'acc1', 'acc5'],
            args.log_resume
        )
        
        for epoch in range(begin_epoch, begin_epoch + args.epochs + 1):
            
            loss = train(train_normal_loader, train_anormal_loader, model, model_head, criterion, optimizer, epoch, args, batch_logger, epoch_logger)

            if epoch % args.val_step == 0:
                print("==========================================!!!Evaluating!!!==========================================")
                val_loss, val_acc = validate(validation_loader, model, model_head, criterion, epoch, args)
                
                val_logger.log({
                    'epoch': epoch,
                    'loss': val_loss,
                    'acc1': val_acc,
                    'acc5': 0.0
                })
                
                if val_acc > best_acc:
                    best_acc = val_acc
                    print("==========================================!!!Saving (Best)!!!==========================================")
                    
                    # Save Model
                    model_path = os.path.join(args.checkpoint_folder, f'best_model_{args.model_type}_{args.view}.pth')
                    states = {
                        'epoch': epoch,
                        'state_dict': model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'best_acc': best_acc,
                        'val_loss': val_loss,
                    }
                    if scheduler is not None:
                        states['scheduler'] = scheduler.state_dict()
                    torch.save(states, model_path)
                    
                    # Save Head
                    if model_head is not None:
                        head_path = os.path.join(args.checkpoint_folder, f'best_model_head_{args.model_type}_{args.view}.pth')
                        states_head = {
                            'state_dict': model_head.module.state_dict() if isinstance(model_head, nn.DataParallel) else model_head.state_dict(),
                        }
                        torch.save(states_head, head_path)
                        
                    print(f"Best model saved with accuracy: {best_acc:.2f}%\n")

            if epoch % args.save_step == 0:
                print("==========================================!!!Saving (Periodic)!!!==========================================")
                
                model_path = os.path.join(args.checkpoint_folder, f'{args.model_type}_{args.view}_epoch_{epoch}.pth')
                states = {
                    'epoch': epoch,
                    'state_dict': model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_acc': best_acc,
                    'loss': loss,
                }
                if scheduler is not None:
                    states['scheduler'] = scheduler.state_dict()
                torch.save(states, model_path)
                
                if model_head is not None:
                    head_path = os.path.join(args.checkpoint_folder, f'{args.model_type}_{args.view}_head_epoch_{epoch}.pth')
                    states_head = {
                        'state_dict': model_head.module.state_dict() if isinstance(model_head, nn.DataParallel) else model_head.state_dict(),
                    }
                    torch.save(states_head, head_path)

            if scheduler is not None:
                scheduler.step()
                print(f'Learning rate: {optimizer.param_groups[0]["lr"]:.6f}\n')
            elif args.scheduler == 'step' and epoch % args.lr_decay == 0:
                lr = args.learning_rate * (0.1 ** (epoch // args.lr_decay))
                adjust_learning_rate(optimizer, lr)
                print(f'New learning rate: {lr:.6f}\n')
        
        print("="*80)
        print(f"!!!TRAINING COMPLETED!!! Best Accuracy: {best_acc:.2f}%")
        print("="*80)
