from data.dataset_multi import HAD_Classification
from core.model_multi import generate_model, generate_fused_vector2
from evaluation.val_model import classify_val_data
from utils.utils_function import l2_normalize
from data.temporal_transforms import TemporalSequentialCrop
from models_multi import resnet, mfcf_backbone, amfcfb_backbone

import torch
import torch.nn as nn
from data import spatial_transforms
import argparse
import torch.backends.cudnn as cudnn
import ast
import numpy as np
import os
from collections import OrderedDict

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ['DISPLAY'] = ':10.0'


def parse_args():
    parser = argparse.ArgumentParser(description='DAD validation on Videos')
    parser.add_argument('--root_path', default='./data/Abnormal_classification', 
                        type=str, help='root path of the dataset')
    parser.add_argument('--mode', default='val', type=str, help='only val here')
    parser.add_argument('--view', default='fused', type=str, help='thermal | visible | fused ')
    parser.add_argument('--feature_dim', default=128, type=int, help='To which dimension will video clip be embedded')
    parser.add_argument('--sample_duration', default=16, type=int, help='Temporal duration of each video clip')
    parser.add_argument('--sample_size', default=112, type=int, help='Height and width of inputs')
    parser.add_argument('--model_type', default='amfcfb', type=str, help='resnet | r2plus1d | amfcfb')
    parser.add_argument('--model_depth', default=18, type=int, help='Depth of model (resnet: 18|50|101, r2plus1d: 34)')
    parser.add_argument('--shortcut_type', default='A', type=str, help='Shortcut type of resnet (A | B)')
    parser.add_argument('--use_cuda', default=True, type=ast.literal_eval, help='If true, cuda is used.')
    parser.add_argument('--val_batch_size', default=1, type=int, help='Batch Size for validation data')
    parser.add_argument('--norm_value', default=255, type=int,
                        help='If 1, range of inputs is [0-255]. If 255, range of inputs is [0-1].')
    parser.add_argument('--n_threads', default=4, type=int, help='num of workers loading dataset')
    parser.add_argument('--tracking', default=True, type=ast.literal_eval, help='If true, BN uses tracking running stats')
    
    # Checkpoint paths
    parser.add_argument('--resume_thermal_path', 
                        default='./save_checkpoints/amfcfb_classification_new/best_model_amfcfb_fused_classify_thermal.pth',
                        type=str, help='path of trained thermal model')
    parser.add_argument('--resume_visible_path', 
                        default='./save_checkpoints/amfcfb_classification_new/best_model_amfcfb_fused_classify_visible.pth',
                        type=str, help='path of trained visible model')
    parser.add_argument('--resume_classify_head_path', 
                        default='./save_checkpoints/amfcfb_classification_new/best_model_amfcfb_fused_classify_head.pth',
                        type=str, help='path of trained classification head')
    
#     parser.add_argument('--resume_thermal_path', 
#                         default='./save_checkpoints/amfcfb_classification_final/checkpoint_amfcfb_fused_epoch_125_thermal.pth',
#                         type=str, help='path of trained thermal model')
#     parser.add_argument('--resume_visible_path', 
#                         default='./save_checkpoints/amfcfb_classification_final/checkpoint_amfcfb_fused_epoch_125_visible.pth',
#                         type=str, help='path of trained visible model')
#     parser.add_argument('--resume_classify_head_path', 
#                         default='./save_checkpoints/amfcfb_classification_final/checkpoint_amfcfb_fused_epoch_125_head.pth',
#                         type=str, help='path of trained classification head')
    
    parser.add_argument('--num_classes', default=6, type=int, help='number of output classes')
    parser.add_argument('--downsample', default=1, type=int, help='Downsampling. Select 1 frame out of N')

    args = parser.parse_args()
    return args


def remove_module_prefix(state_dict):
    """Remove 'module.' prefix from state_dict keys if exists"""
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace('module.', '') if k.startswith('module.') else k
        new_state_dict[name] = v
    return new_state_dict


if __name__ == '__main__':
    args = parse_args()

    torch.manual_seed(1)
    if args.use_cuda:
        torch.cuda.manual_seed(1)

    before_crop_duration = int(args.sample_duration * args.downsample)
    temporal_transform = TemporalSequentialCrop(before_crop_duration, args.downsample)

    print("========================================Loading Validation Data========================================")
    val_spatial_transform = spatial_transforms.Compose([
        spatial_transforms.Scale(args.sample_size),
        spatial_transforms.Resize(args.sample_size),
        spatial_transforms.ToTensor(args.norm_value),
        spatial_transforms.Normalize([0], [1])
    ])
    
    validation_abnormal_data = HAD_Classification(
        root_path=args.root_path,
        subset='validation',
        views=['thermal', 'visible'],
        sample_duration=before_crop_duration,
        type=None,
        spatial_transform=val_spatial_transform,
        temporal_transform=temporal_transform
    )

    validation_abnormal_loader = torch.utils.data.DataLoader(
        validation_abnormal_data,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.n_threads,
        pin_memory=True,
    )
    
    print("="*60)
    print("DEBUG Dataset:")
    sample = sample = validation_abnormal_data[0]  # Lấy sample đầu tiên
    print(f"Sample type: {type(sample)}")
    print(f"Sample length: {len(sample)}")
    print(f"Label (sample[2]): {sample[2]}")
    print("="*60)

    num_val_data = len(validation_abnormal_data)
    print(f'num_val_data: {num_val_data}')

    print("============================================Generating Model============================================")
    
    # Create models (CHỈ 1 LẦN)
    args.pre_train_model = False  # We're loading from checkpoint
    if args.model_type == 'resnet':
        thermal_model = generate_model(args, in_channels=1)
        visible_model = generate_model(args, in_channels=3)
        model_classify_head = resnet.ClassificationHead(args.num_classes, args.model_depth)
    elif args.model_type == 'r2plus1d':
        thermal_model = generate_model(args, in_channels=1)
        visible_model = generate_model(args, in_channels=3)
        model_classify_head = mfcf_backbone.ClassificationHead(args.num_classes, args.model_depth)
    elif args.model_type == 'amfcfb':
        thermal_model = generate_model(args, in_channels=1)
        visible_model = generate_model(args, in_channels=3)
        model_classify_head = amfcfb_backbone.ClassificationHead(in_dim=1536, hidden_dim=256, num_classes=args.num_classes)
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    # Unwrap DataParallel if exists
    if isinstance(thermal_model, nn.DataParallel):
        thermal_model = thermal_model.module
    if isinstance(visible_model, nn.DataParallel):
        visible_model = visible_model.module

    # Load thermal model
    print(f"Loading thermal model from: {args.resume_thermal_path}")
    thermal_checkpoint = torch.load(args.resume_thermal_path, map_location='cpu')
    thermal_state_dict = thermal_checkpoint.get('state_dict', thermal_checkpoint)
    thermal_model.load_state_dict(remove_module_prefix(thermal_state_dict))

    # Load visible model
    print(f"Loading visible model from: {args.resume_visible_path}")
    visible_checkpoint = torch.load(args.resume_visible_path, map_location='cpu')
    visible_state_dict = visible_checkpoint.get('state_dict', visible_checkpoint)
    visible_model.load_state_dict(remove_module_prefix(visible_state_dict))

    # Load classification head
    print(f"Loading classification head from: {args.resume_classify_head_path}")
    head_checkpoint = torch.load(args.resume_classify_head_path, map_location='cpu')
    head_state_dict = head_checkpoint.get('state_dict', head_checkpoint)
    model_classify_head.load_state_dict(remove_module_prefix(head_state_dict))

    # Move to GPU AFTER loading
    if args.use_cuda:
        thermal_model = thermal_model.cuda()
        visible_model = visible_model.cuda()
        model_classify_head = model_classify_head.cuda()

    # Define class mapping
    class_list = ["Normal", "fighting", "running", "bag_left_unattended", "biker", "carrier"]
    classes_map = {class_list[i]: i for i in range(len(class_list))}
    
    print(f"Model Type: {args.model_type}")
    print(f"Number of Classes: {args.num_classes}")
    print(f"Classes: {class_list}")

    print("==========================================Evaluating==========================================")
    cudnn.benchmark = True
    
    thermal_model.eval()
    visible_model.eval()
    model_classify_head.eval()

    accuracy = classify_val_data(thermal_model, visible_model, model_classify_head, 
                                 validation_abnormal_loader, classes_map, args)
    
    print("\n" + "="*60)
    print(f"VALIDATION ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("="*60)
