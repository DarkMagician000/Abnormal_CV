import torch
import math
import torch.nn.functional as F

from torch import nn
from models_multi import resnet, mfcf_backbone, amfcfb_backbone
from utils.utils_function import _construct_depth_model

import torch
import torch.nn as nn
from models import resnet, r2plus1d, amfcfb

def generate_model(args, in_channels=1, target_device=None):
    """
    Generate model with optional GPU assignment
    
    Args:
        args: arguments
        in_channels: number of input channels (1 for thermal, 3 for visible)
        target_device: specific GPU to place model (0 or 1), None for DataParallel
    """
    
    if args.model_type == "r2plus1d":
        model_depth = getattr(args, 'model_depth', 34)
        sample_size = getattr(args, 'sample_size', 112)
        sample_duration = getattr(args, 'sample_duration', 16)
        n_classes = getattr(args, 'n_classes', 2)
        shortcut_type = getattr(args, 'shortcut_type', 'B')
        tracking = getattr(args, 'tracking', True)

        print(f"Using R2Plus1D-{model_depth} backbone")
        print(f"Input: {in_channels} channels, {sample_duration} frames, {sample_size}x{sample_size}")

        backbone = mfcf_backbone.r2plus1d_34(
            in_channels=in_channels,
            sample_size=sample_size,
            sample_duration=sample_duration,
            output_dim=n_classes,
            shortcut_type=shortcut_type,
            tracking=tracking
        )

        model = backbone
        
        # GPU assignment logic
        if args.use_cuda and torch.cuda.is_available():
            if target_device is not None:
                # Single GPU assignment
                device = torch.device(f'cuda:{target_device}')
                model = model.to(device)
                print(f"✓ Model placed on GPU {target_device}")
            else:
                # DataParallel (multi-GPU for single model)
                n_gpus = torch.cuda.device_count()
                print(f"Using DataParallel with {n_gpus} GPU(s)")
                model = nn.DataParallel(model, device_ids=None)
                model = model.cuda()
        else:
            print("WARNING: CUDA not available, using CPU instead")
            args.use_cuda = False

        return model
        
    elif args.model_type == 'amfcfb':
        # Get parameters from args
        use_motion = getattr(args, 'use_motion', True)
        use_memory = getattr(args, 'use_memory', False)
        mem_items = getattr(args, 'mem_items', 100)
        tracking = getattr(args, 'tracking', True)
        sample_size = getattr(args, 'sample_size', 256)
        
        print('=' * 60)
        print(f'Using AMFCFB-Base backbone')
        print(f'Input: {in_channels} channels, {sample_size}x{sample_size}')
        print(f'Motion stream: {use_motion}')
        print(f'Memory module: {use_memory} (items: {mem_items})')
        print('=' * 60)
        
        # Create model using factory function
        model = amfcfb_backbone.amfcfb_base(
            in_channels=in_channels,
            use_motion=use_motion,
            use_memory=use_memory,
            mem_items=mem_items,
            tracking=tracking
        )
        
        # ✅ IMPROVED CUDA setup with single GPU assignment
        if args.use_cuda and torch.cuda.is_available():
            if target_device is not None:
                # Single GPU assignment - RECOMMENDED for dual-model setup
                device = torch.device(f'cuda:{target_device}')
                model = model.to(device)
                print(f"✓ Model placed on GPU {target_device}")
            else:
                # DataParallel - only use if training single model
                n_gpus = torch.cuda.device_count()
                print(f"Using DataParallel with {n_gpus} GPU(s)")
                model = nn.DataParallel(model, device_ids=None)
                model = model.cuda()
        else:
            print("WARNING: CUDA not available, using CPU instead")
            args.use_cuda = False
        
        return model
            
    # =====================================================================
    # RESNET BACKBONE (keep original logic)
    # =====================================================================
    if args.pre_train_model == False or args.mode == 'test':
        print('Without Pre-trained model')

        if args.model_type == 'resnet':
            assert args.model_depth in [18, 50, 101], \
                f"model_depth must be 18, 50, or 101, got {args.model_depth}"

            if args.model_depth == 18:
                model = resnet.resnet18(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type=args.shortcut_type,
                    tracking=args.tracking,
                    pre_train=args.pre_train_model,
                    in_channels=in_channels
                )

            elif args.model_depth == 50:
                model = resnet.resnet50(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type=args.shortcut_type,
                    tracking=args.tracking,
                    pre_train=args.pre_train_model,
                    in_channels=in_channels
                )

            elif args.model_depth == 101:
                model = resnet.resnet101(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type=args.shortcut_type,
                    tracking=args.tracking,
                    pre_train=args.pre_train_model,
                    in_channels=in_channels
                )

        # GPU assignment
        if args.use_cuda and torch.cuda.is_available():
            if target_device is not None:
                device = torch.device(f'cuda:{target_device}')
                model = model.to(device)
                print(f"✓ Model placed on GPU {target_device}")
            else:
                model = nn.DataParallel(model, device_ids=None)
                model = model.cuda()

    else:
        print('Use Pre-trained model')

        if args.model_type == 'resnet':
            pre_model_path = './premodels/kinetics_resnet_' + str(args.model_depth) + '_RGB_16_best.pth'

            if args.model_depth == 18:
                model = resnet.resnet18(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type='A',
                    tracking=args.tracking,
                    pre_train=args.pre_train_model,
                    in_channels=in_channels
                )

            elif args.model_depth == 50:
                model = resnet.resnet50(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type='B',
                    tracking=args.tracking,
                    pre_train=args.pre_train_model,
                    in_channels=in_channels
                )

            elif args.model_depth == 101:
                model = resnet.resnet101(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type='B',
                    tracking=args.tracking,
                    pre_train=args.pre_train_model,
                    in_channels=in_channels
                )

        # Load pretrained weights
        model_dict = model.state_dict()
        pretrained_dict = torch.load(pre_model_path)['state_dict']
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        model = _construct_depth_model(model)
        
        # GPU assignment after loading weights
        if args.use_cuda and torch.cuda.is_available():
            if target_device is not None:
                device = torch.device(f'cuda:{target_device}')
                model = model.to(device)
                print(f"✓ Model placed on GPU {target_device}")
            else:
                model = nn.DataParallel(model, device_ids=None)
                model = model.cuda()

    return model
# import torch
# import math
# import torch.nn.functional as F

# from torch import nn
# from models_multi import resnet, mfcf_backbone, amfcfb_backbone
# from utils.utils_function import _construct_depth_model

# import torch
# import torch.nn as nn
# from models import resnet, r2plus1d, amfcfb

# def generate_model(args, in_channels=1, target_device=None):
#     if args.model_type == "r2plus1d":
#         model_depth = getattr(args, 'model_depth', 34)
#         sample_size = getattr(args, 'sample_size', 112)
#         sample_duration = getattr(args, 'sample_duration', 16)
#         n_classes = getattr(args, 'n_classes', 2)
#         shortcut_type = getattr(args, 'shortcut_type', 'B')
#         tracking = getattr(args, 'tracking', True)

#         print(f"Using R2Plus1D-{model_depth} backbone")
#         print(f"Input: {in_channels} channels, {sample_duration} frames, {sample_size}x{sample_size}")

#         backbone = mfcf_backbone.r2plus1d_34(
#             in_channels=in_channels,
#             sample_size=sample_size,
#             sample_duration=sample_duration,
#             output_dim=n_classes,
#             shortcut_type=shortcut_type,
#             tracking=tracking
#         )

#         model = backbone
#         if args.use_cuda:
#             if torch.cuda.is_available():
#                 n_gpus = torch.cuda.device_count()
#                 print(f"Using {n_gpus} GPU(s)")
#                 model = nn.DataParallel(model, device_ids=None)
#                 model = model.cuda()
#             else:
#                 print("WARNING: CUDA not available, using CPU instead")
#                 args.use_cuda = False

#         return model
        
#     elif args.model_type == 'amfcfb':
#         # Get parameters from args
#         use_motion = getattr(args, 'use_motion', True)
#         use_memory = getattr(args, 'use_memory', False)
#         mem_items = getattr(args, 'mem_items', 100)
#         tracking = getattr(args, 'tracking', True)
#         sample_size = getattr(args, 'sample_size', 256)
        
#         print('=' * 60)
#         print(f'Using AMFCFB-Base backbone')
#         print(f'Input: {in_channels} channels, {sample_size}x{sample_size}')
#         print(f'Motion stream: {use_motion}')
#         print(f'Memory module: {use_memory} (items: {mem_items})')
#         print('=' * 60)
        
#         # Create model using factory function
#         model = amfcfb_backbone.amfcfb_base(
#             in_channels=in_channels,
#             use_motion=use_motion,
#             use_memory=use_memory,
#             mem_items=mem_items,
#             tracking=tracking
#         )
        
#         # CUDA setup
#         if args.use_cuda:
#             if torch.cuda.is_available():
#                 n_gpus = torch.cuda.device_count()
#                 print(f"Using {n_gpus} GPU(s)")
                
#                 # DataParallel wrapper
#                 model = nn.DataParallel(model, device_ids=None)
#                 model = model.cuda()
#             else:
#                 print("WARNING: CUDA not available, using CPU instead")
#                 args.use_cuda = False
        
#         return model
            
#     # =====================================================================
#     # 3) TRƯỜNG HỢP BACKBONE LÀ RESNET (GIỮ NGUYÊN LOGIC CŨ)
#     # =====================================================================
#     if args.pre_train_model == False or args.mode == 'test':
#         print('Without Pre-trained model')

#         if args.model_type == 'resnet':
#             assert args.model_depth in [18, 50, 101], \
#                 f"model_depth must be 18, 50, or 101, got {args.model_depth}"

#             if args.model_depth == 18:
#                 model = resnet.resnet18(
#                     output_dim=args.feature_dim,
#                     sample_size=args.sample_size,
#                     sample_duration=args.sample_duration,
#                     shortcut_type=args.shortcut_type,
#                     tracking=args.tracking,
#                     pre_train=args.pre_train_model,
#                     in_channels=in_channels
#                 )

#             elif args.model_depth == 50:
#                 model = resnet.resnet50(
#                     output_dim=args.feature_dim,
#                     sample_size=args.sample_size,
#                     sample_duration=args.sample_duration,
#                     shortcut_type=args.shortcut_type,
#                     tracking=args.tracking,
#                     pre_train=args.pre_train_model,
#                     in_channels=in_channels
#                 )

#             elif args.model_depth == 101:
#                 model = resnet.resnet101(
#                     output_dim=args.feature_dim,
#                     sample_size=args.sample_size,
#                     sample_duration=args.sample_duration,
#                     shortcut_type=args.shortcut_type,
#                     tracking=args.tracking,
#                     pre_train=args.pre_train_model,
#                     in_channels=in_channels
#                 )

#         # ✅ Parallel GPU
#         model = nn.DataParallel(model, device_ids=None)

#     else:
#         print('Use Pre-trained model')

#         if args.model_type == 'resnet':
#             pre_model_path = './premodels/kinetics_resnet_' + str(args.model_depth) + '_RGB_16_best.pth'

#             if args.model_depth == 18:
#                 model = resnet.resnet18(
#                     output_dim=args.feature_dim,
#                     sample_size=args.sample_size,
#                     sample_duration=args.sample_duration,
#                     shortcut_type='A',
#                     tracking=args.tracking,
#                     pre_train=args.pre_train_model,
#                     in_channels=in_channels
#                 )

#             elif args.model_depth == 50:
#                 model = resnet.resnet50(
#                     output_dim=args.feature_dim,
#                     sample_size=args.sample_size,
#                     sample_duration=args.sample_duration,
#                     shortcut_type='B',
#                     tracking=args.tracking,
#                     pre_train=args.pre_train_model,
#                     in_channels=in_channels
#                 )

#             elif args.model_depth == 101:
#                 model = resnet.resnet101(
#                     output_dim=args.feature_dim,
#                     sample_size=args.sample_size,
#                     sample_duration=args.sample_duration,
#                     shortcut_type='B',
#                     tracking=args.tracking,
#                     pre_train=args.pre_train_model,
#                     in_channels=in_channels
#                 )

#         # ✅ Để load pretrain thì phải gói model bằng DataParallel
#         #model = nn.DataParallel(model, device_ids=None)

#         # ✅ Load pretrained weights
#         model_dict = model.state_dict()
#         pretrained_dict = torch.load(pre_model_path)['state_dict']
#         pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
#         model_dict.update(pretrained_dict)
#         model.load_state_dict(model_dict)
#         model = _construct_depth_model(model)

#     return model


class AttentionFusion(nn.Module):
    def __init__(self, dropout_drop_prob=0.5, input_channel=3, sigmoid=True):
        super(AttentionFusion, self).__init__()
        # input = (bz, 512, 1, 4, 4), out = (bz, 1, 1, 4, 4)

        self.att_map = nn.Sequential(
            nn.BatchNorm3d(input_channel, eps=1e-3, momentum=0.001, affine=True),
            nn.Dropout3d(dropout_drop_prob),
            nn.Conv3d(input_channel, 1, kernel_size=(3, 3, 3), stride=1, bias=True, padding=1, padding_mode='replicate'),  # (bz, 1, 1, 4, 4)
        )
        self.sigmoid = nn.Sigmoid()
        self.use_sigmoid = sigmoid

    def forward(self, x):
        att_map = self.att_map(x) # (batch_size, 1, 1, 4, 4)
        if self.use_sigmoid:
            att_map = self.sigmoid(att_map)
        return att_map
    
    
def generate_fused_vector(args, att_thermal, att_visible, unnormed_thermal_vec, unnormed_visible_vec):
    softmax_fn = nn.Softmax(dim=-1)
    
    if args.model_type == 'resnet':
        att_map = torch.stack([att_thermal, att_visible], dim=-1)
        att_softmax = softmax_fn(att_map)
        latent_map = torch.stack([unnormed_thermal_vec, unnormed_visible_vec], dim=-1)
        
        fused_latent = att_softmax * latent_map
        fused_latent = torch.sum(fused_latent, -1)

        fused_latent = fused_latent.view(fused_latent.size(0), -1)
        normed_fused_latent = F.normalize(fused_latent, p=2, dim=1)

    elif args.model_type == 'amfcfb':
        T = min(att_thermal.shape[2], att_visible.shape[2])
        att_thermal = att_thermal[:, :, :T, :, :]
        att_visible = att_visible[:, :, :T, :, :]
        att_map = torch.stack([att_thermal, att_visible], dim=-1)
        att_softmax = softmax_fn(att_map)
        T = min(unnormed_thermal_vec.shape[2], unnormed_visible_vec.shape[2])
        latent_map = torch.stack([unnormed_thermal_vec[:, :, :T, :, :], unnormed_visible_vec[:, :, :T, :, :]], dim=-1)
        fused_latent = (att_softmax * latent_map).sum(-1)           # [B, C, T, H, W]
    
        # Pooled vector để đưa vào head
        fused_latent_pooled = fused_latent.mean(dim=[2, 3, 4])      # [B, C]
    
        # Đưa fused_latent_pooled (not fused_latent) ra return đầu tiên!
        normed_fused_latent = F.normalize(fused_latent_pooled, p=2, dim=1)
        return fused_latent_pooled, normed_fused_latent
        
#     elif args.model_type == 'r2plus1d':
#         att_thermal_flat = att_thermal.view(att_thermal.size(0), -1)  # [B, T*H*W]
#         att_visible_flat = att_visible.view(att_visible.size(0), -1)  # [B, T*H*W]
#         unnormed_thermal_flat = unnormed_thermal_vec.view(unnormed_thermal_vec.size(0), -1)  # [B, 512*T*H*W]
#         unnormed_visible_flat = unnormed_visible_vec.view(unnormed_visible_vec.size(0), -1)  # [B, 512*T*H*W]

#         att_thermal_flat = torch.nan_to_num(att_thermal_flat, nan=0.0, posinf=1.0, neginf=-1.0)
#         att_visible_flat = torch.nan_to_num(att_visible_flat, nan=0.0, posinf=1.0, neginf=-1.0)
#         unnormed_thermal_flat = torch.nan_to_num(unnormed_thermal_flat, nan=0.0, posinf=1.0, neginf=-1.0)
#         unnormed_visible_flat = torch.nan_to_num(unnormed_visible_flat, nan=0.0, posinf=1.0, neginf=-1.0)
#         att_map = torch.stack([att_thermal_flat, att_visible_flat], dim=-1)  # [B, T*H*W, 2]
#         att_softmax = softmax_fn(att_map)  # [B, T*H*W, 2]
#         latent_map = torch.stack([unnormed_thermal_flat, unnormed_visible_flat], dim=-1)  # [B, 512*T*H*W, 2]
#         fused_latent = (att_softmax * latent_map).sum(-1)  # [B, 512*T*H*W]
#         normed_fused_latent = F.normalize(fused_latent, p=2, dim=1)
    elif args.model_type == 'r2plus1d':


        B = unnormed_thermal_vec.size(0)

        # ✅ Global pool attention to get scalar weights per sample
        att_thermal_scalar = F.adaptive_avg_pool3d(att_thermal, (1, 1, 1))  # [B, 1, 1, 1, 1]
        att_visible_scalar = F.adaptive_avg_pool3d(att_visible, (1, 1, 1))  # [B, 1, 1, 1, 1]

        att_thermal_scalar = att_thermal_scalar.view(B)  # [B]
        att_visible_scalar = att_visible_scalar.view(B)  # [B]

        # Compute attention weights (softmax over modalities)
        att_weights = torch.stack([att_thermal_scalar, att_visible_scalar], dim=1)  # [B, 2]
        att_weights = F.softmax(att_weights, dim=1)  # [B, 2]

        # ✅ Global pool features directly (no flatten/reshape needed)
        thermal_pooled = F.adaptive_avg_pool3d(unnormed_thermal_vec, (1, 1, 1))  # [B, 512, 1, 1, 1]
        visible_pooled = F.adaptive_avg_pool3d(unnormed_visible_vec, (1, 1, 1))  # [B, 512, 1, 1, 1]

        thermal_pooled = thermal_pooled.view(B, -1)  # [B, 512]
        visible_pooled = visible_pooled.view(B, -1)  # [B, 512]

        # Handle NaN
        thermal_pooled = torch.nan_to_num(thermal_pooled, nan=0.0, posinf=1.0, neginf=-1.0)
        visible_pooled = torch.nan_to_num(visible_pooled, nan=0.0, posinf=1.0, neginf=-1.0)

        # ✅ Weighted fusion using attention weights
        fused_latent = (att_weights[:, 0:1] * thermal_pooled + 
                       att_weights[:, 1:2] * visible_pooled)  # [B, 512]

        # Normalize
        normed_fused_latent = F.normalize(fused_latent, p=2, dim=1)
        
    return fused_latent, normed_fused_latent
    

def generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec):
    if args.model_type == "r2plus1d":
        if unnormed_thermal_vec.size(2) != unnormed_visible_vec.size(2):
            unnormed_visible_vec = unnormed_visible_vec.mean(dim=2, keepdim=True)
            
    thermal_weight = unnormed_thermal_vec.view(unnormed_thermal_vec.size(0), unnormed_thermal_vec.size(1), -1).mean(-1)
    visible_weight = unnormed_visible_vec.view(unnormed_visible_vec.size(0), unnormed_visible_vec.size(1), -1).mean(-1)

    att_thermal = torch.einsum('bi,bijkm->bijkm', thermal_weight, unnormed_thermal_vec)
    att_visible = torch.einsum('bi,bijkm->bijkm', visible_weight, unnormed_visible_vec)

    sum_weights = torch.add(att_thermal, att_visible)
    
    epsilon = 1e-8
    sum_weights = torch.clamp(sum_weights, min=epsilon)

    att_thermal = torch.div(att_thermal, sum_weights)
    att_visible = torch.div(att_visible, sum_weights)
    
    acc_fn = nn.Sigmoid()
    
    att_map = torch.stack([att_thermal, att_visible], dim=-1)
    att_map = acc_fn(att_map)
    latent_map = torch.stack([unnormed_thermal_vec, unnormed_visible_vec], dim=-1)
    fused_latent = att_map * latent_map
    fused_latent = torch.sum(fused_latent, -1)
    
    if args.model_type == 'resnet':
        last_duration = int(math.ceil(args.sample_duration / 16))
        last_size = int(math.ceil(args.sample_size / 32))
        fused_latent = fused_latent.view(fused_latent.size(0), -1)
        normed_fused_latent = F.normalize(fused_latent, p=2, dim=1)
        
    elif args.model_type == "r2plus1d":
        fused_latent = F.adaptive_avg_pool3d(fused_latent, (1, 1, 1))  # [B, 512, 1, 1, 1]
        fused_latent = fused_latent.view(fused_latent.size(0), -1)      # [B, 512]
        normed_fused_latent = F.normalize(fused_latent, p=2, dim=1)
        
    elif args.model_type == "amfcfb":
        # AMFCFB: xử lý tensor 4D [B, C, H, W]
        num_dims = len(fused_latent.shape)
        if num_dims == 4:
            # Pool spatial dimensions: [B, C, H, W] -> [B, C]
            fused_latent_pooled = fused_latent.mean(dim=[2, 3])
        elif num_dims == 5:
            # Nếu là 5D: [B, C, D, H, W] -> [B, C]
            fused_latent_pooled = fused_latent.mean(dim=[2, 3, 4])
        else:
            fused_latent_pooled = fused_latent
        
        normed_fused_latent = F.normalize(fused_latent_pooled, p=2, dim=1)
        fused_latent = fused_latent_pooled  # Trả về tensor đã pool
    
    return fused_latent, normed_fused_latent



def generate_fused_vector3(args, unnormed_thermal_vec, unnormed_visible_vec):
    fused_latent = (unnormed_thermal_vec + unnormed_visible_vec) / 2

    fused_latent = F.adaptive_avg_pool3d(fused_latent, (1, 1, 1))
    fused_latent = fused_latent.view(fused_latent.size(0), -1)
    normed_fused_latent = F.normalize(fused_latent, p=2, dim=1)
    
    return fused_latent, normed_fused_latent
