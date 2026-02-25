import torch
from torch import nn
from models import resnet, mfcf, amfcfb
from models.mfcf import mfcf_r2plus1d_34
from utils.utils_function import _construct_depth_model, _construct_depth_model_stack
import os

def generate_model(args):
    assert args.model_type in ['resnet', 'r2plus1d', 'amfcfb',]
    
    if args.pre_train_model == False or args.mode == 'test':
        print('Without Pre-trained model')

        if args.model_type == 'amfcfb':
            channels = 3
            mem_items = 10
            features = 64
    
            print('=' * 80)
            print('Generating AMFCFBMemNet')
            print('=' * 80)
    
            model = amfcfb.AMFCFBMemNet(channels=channels, features=features, mem_items=mem_items)
         
            num_gpus = torch.cuda.device_count()
            if num_gpus > 1: 
                model = nn.DataParallel(model, device_ids=list(range(num_gpus)))
            else:
                model = model
            
        if args.model_type == 'resnet':
            assert args.model_depth in [18, 50, 101]
            if args.model_depth == 18:
                model = resnet.resnet18(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type=args.shortcut_type,
                    tracking=args.tracking,
                    pre_train=args.pre_train_model,
                    stack_channel=args.stack_channel
                )

            elif args.model_depth == 50:
                model = resnet.resnet50(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type=args.shortcut_type,
                    tracking=args.tracking,
                    pre_train=args.pre_train_model
                )

            elif args.model_depth == 101:
                model = resnet.resnet101(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type=args.shortcut_type,
                    tracking=args.tracking,
                    pre_train=args.pre_train_model
                )
            
            model = nn.DataParallel(model, device_ids=None)

        elif args.model_type == 'r2plus1d':
            print('=' * 80)
            print('Generating MFCF with R2Plus1D-34 backbone')
            print(f'Sample size: {args.sample_size}')
            print(f'Sample duration: {args.sample_duration}')
            print(f'Feature dim: {args.feature_dim}')
            print(f'Stack channel: {args.stack_channel}')
            print('=' * 80)
            
            model = mfcf_r2plus1d_34(
                sample_size=args.sample_size,
                sample_duration=args.sample_duration,
                output_dim=args.feature_dim,
                tracking=args.tracking,
                pre_train=False,
                stack_channel=args.stack_channel
            )
            
            model = nn.DataParallel(model, device_ids=None)
            
    else:
        print('Use Pre-trained model')
        if args.model_type == 'amfcfb':
            channels = 3
            mem_items = 10

            print('=' * 80)
            print('Initializing and Loading Pre-trained AMFCFBMemNet model')
            print(f'Configuration: channels={channels}, features={args.feature_dim}, mem_items={mem_items}')

            # Khởi tạo model với đúng cấu hình
            from models_multi.amfcfb import AMFCFBMemNet
            model = AMFCFBMemNet(channels=channels, features=args.feature_dim, mem_items=mem_items)

            if os.path.exists(pre_model_path):
                print(f'Loading pre-trained weights from: {pre_model_path}')

                try:
                    checkpoint = torch.load(pre_model_path, map_location='cpu')

                    # Handle different checkpoint formats
                    if 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                        print('   → Using checkpoint["state_dict"]')
                    elif 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                        print('   → Using checkpoint["model_state_dict"]')
                    else:
                        state_dict = checkpoint
                        print('   → Checkpoint is state_dict')

                    # Remove 'module.' prefix if exists (from DataParallel)
                    new_state_dict = {}
                    has_module_prefix = False
                    for k, v in state_dict.items():
                        if k.startswith('module.'):
                            has_module_prefix = True
                            name = k[7:]  # Remove 'module.' (7 characters)
                        else:
                            name = k
                        new_state_dict[name] = v

                    if has_module_prefix:
                        print('   → Removed "module." prefix from keys')

                    # Load weights with strict=True to ensure perfect match
                    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=True)

                    if len(missing_keys) == 0 and len(unexpected_keys) == 0:
                        print('✅ Pre-trained weights loaded successfully! (Perfect match)')
                    else:
                        print(f'⚠️  Loaded with mismatches:')
                        if missing_keys:
                            print(f'   Missing keys: {len(missing_keys)}')
                        if unexpected_keys:
                            print(f'   Unexpected keys: {len(unexpected_keys)}')

                    # Print checkpoint info
                    if 'epoch' in checkpoint:
                        print(f'   Checkpoint epoch: {checkpoint["epoch"]}')
                    if 'acc' in checkpoint:
                        print(f'   Checkpoint accuracy: {checkpoint["acc"]:.4f}')
                    if 'threshold' in checkpoint:
                        print(f'   Checkpoint threshold: {checkpoint["threshold"]:.4f}')

                    # Verify model architecture
                    total_params = sum(p.numel() for p in model.parameters())
                    print(f'   Total parameters: {total_params:,}')

                except Exception as e:
                    print(f'❌ Error loading checkpoint: {e}')
                    print('Training from scratch...')
                    model = AMFCFBMemNet(channels=channels, features=features, mem_items=mem_items)
            else:
                print(f'⚠️  Warning: Pre-trained model not found at {pre_model_path}')
                print('Training from scratch...')
                model = AMFCFBMemNet(channels=channels, features=features, mem_items=mem_items)

            print('=' * 80)

            
            num_gpus = torch.cuda.device_count()
            if num_gpus > 1: 
                model = nn.DataParallel(model, device_ids=list(range(num_gpus)))
            else:
                model = model
            
        if args.model_type == 'resnet':
            pre_model_path = './premodels/kinetics_resnet_' + str(args.model_depth) + '_RGB_16_best.pth'
            ###default pre-trained model is trained on kinetics dataset which has 600 classes
            if args.model_depth == 18:
                model = resnet.resnet18(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type='A',
                    tracking=args.tracking,
                    pre_train=True,
                )

            elif args.model_depth == 50:
                model = resnet.resnet50(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type='B',
                    tracking=args.tracking,
                    pre_train=True
                )

            elif args.model_depth == 101:
                model = resnet.resnet101(
                    output_dim=args.feature_dim,
                    sample_size=args.sample_size,
                    sample_duration=args.sample_duration,
                    shortcut_type='B',
                    tracking=args.tracking,
                    pre_train=True
                )

            model = nn.DataParallel(model, device_ids=None)
            model_dict = model.state_dict()
            pretrained_dict = torch.load(pre_model_path)['state_dict']
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            
            if args.stack_channel:
                model = _construct_depth_model_stack(model)
            else:
                model = _construct_depth_model(model)
        
        elif args.model_type == 'r2plus1d':
            print('=' * 80)
            print('Loading Pre-trained MFCF R2Plus1D-34 model')
            
            # pre_train_model argument should contain the path to pretrained weights
            if isinstance(args.pre_train_model, str):
                pre_model_path = args.pre_train_model
            else:
                # Default path if pre_train_model is just True
                pre_model_path = './premodels/mfcf_r2plus1d_34_best.pth'
            
            print(f'Pre-trained model path: {pre_model_path}')
            print('=' * 80)
            
            # Create model
            model = mfcf_r2plus1d_34(
                sample_size=args.sample_size,
                sample_duration=args.sample_duration,
                output_dim=args.feature_dim,
                tracking=args.tracking,
                pre_train=False,
                stack_channel=args.stack_channel
            )
            
            # Load pre-trained weights if file exists
            if os.path.exists(pre_model_path):
                print(f'Loading pre-trained weights from: {pre_model_path}')
                checkpoint = torch.load(pre_model_path, map_location='cpu')
                
                # Handle different checkpoint formats
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                
                # Remove 'module.' prefix if exists (from DataParallel)
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k.replace('module.', '') if k.startswith('module.') else k
                    new_state_dict[name] = v
                
                # Load weights
                model.load_state_dict(new_state_dict, strict=False)
                print('Pre-trained weights loaded successfully!')
                
                if 'epoch' in checkpoint:
                    print(f'Checkpoint epoch: {checkpoint["epoch"]}')
                if 'acc' in checkpoint:
                    print(f'Checkpoint accuracy: {checkpoint["acc"]:.4f}')
            else:
                print(f'Warning: Pre-trained model not found at {pre_model_path}')
                print('Training from scratch...')

            model = nn.DataParallel(model, device_ids=[0, 1])
        
    if args.use_cuda:
        model = model.cuda()
    
    return model