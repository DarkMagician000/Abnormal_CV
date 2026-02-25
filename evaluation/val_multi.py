import os
import torch
import torch.nn as nn
from data.dataset_multi import HAD
from data import spatial_transforms
from core.model_multi import generate_model, AttentionFusion, generate_fused_vector
import argparse
from utils.utils_function import AverageMeter
import torch.backends.cudnn as cudnn

import ast
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ['DISPLAY'] = ':10.0'

def parse_args():
    parser = argparse.ArgumentParser(description='Unified DAD Binary Classification on Videos (Multi-Modal Validation)')
    parser.add_argument('--root_path', default='./data/data_main_multi', type=str, help='root path of the dataset')
    parser.add_argument('--subset', default='validation', type=str, help='validation | test')
    parser.add_argument('--view', default='fused', type=str, help='fused for multi-modal')
    parser.add_argument('--feature_dim', default=512, type=int, help='Feature dimension')
    parser.add_argument('--sample_duration', default=32, type=int, help='Temporal duration of each video clip')
    parser.add_argument('--sample_size', default=112, type=int, help='Height and width of inputs')
    parser.add_argument('--model_type', default='mfcf', type=str, help='resnet | amfcfb | mfcf')
    parser.add_argument('--model_depth', default=34, type=int, help='Depth of resnet (18 | 50 | 101)')
    parser.add_argument('--shortcut_type', default='A', type=str, help='Shortcut type of resnet (A | B)')
    parser.add_argument('--pre_train_model', default=False, type=ast.literal_eval, help='Whether use pre-trained model')
    parser.add_argument('--use_cuda', default=True, type=ast.literal_eval, help='If true, cuda is used.')
    parser.add_argument('--val_batch_size', default=1, type=int, help='Batch Size for validation data')
    parser.add_argument('--n_threads', default=4, type=int, help='num of workers loading dataset')
    parser.add_argument('--tracking', default=True, type=ast.literal_eval, help='If true, BN uses tracking running stats')
    parser.add_argument('--norm_value', default=255, type=int, help='If 1, range of inputs is [0-255]. If 255, range of inputs is [0-1].')
    parser.add_argument('--manual_seed', default=1, type=int, help='Manually set random seed')
    parser.add_argument('--checkpoint_folder', default='./save_checkpoints/multi_unified', type=str, help='folder to store checkpoints')
    
    # Checkpoints
    parser.add_argument('--thermal_ckpt', default='', type=str, help='Thermal backbone checkpoint')
    parser.add_argument('--visible_ckpt', default='', type=str, help='Visible backbone checkpoint')
    parser.add_argument('--fusion_ckpt', default='', type=str, help='Fusion checkpoint (contains state_dict_thermal & state_dict_visible)')
    parser.add_argument('--head_ckpt', default='', type=str, help='Classification head checkpoint')
    
    parser.add_argument('--stack_channel', default=False, type=ast.literal_eval, help='If true, stack channel input image is used.')
    parser.add_argument('--fusion_method', default='sum', type=str, help='sum | concat')
    
    args = parser.parse_args()
    return args


def extract_features_multi(thermal_model, visible_model, fusion_thermal, fusion_visible, model_head, thermal_data, visible_data, args):
    """
    Forward pass switcher based on model_type for multi-modal logic (Identical to train_classify.py).
    """
    import torch.nn.functional as F

    if args.model_type == "amfcfb":
        # Data shape needs to be [B, T, C, H, W] for motion extraction logic
        if len(thermal_data.shape) == 5 and thermal_data.shape[1] != args.sample_duration:
            thermal_data = thermal_data.permute(0, 2, 1, 3, 4)
            visible_data = visible_data.permute(0, 2, 1, 3, 4)
            
        B_t, T_t, C_t, H_t, W_t = thermal_data.shape
        B_v, T_v, C_v, H_v, W_v = visible_data.shape
        T = min(T_t, T_v)
        
        if T < 2:
            return None
        
        thermal_feats_list = []
        visible_feats_list = []
        
        for idx_prev in range(T - 1):
            idx_curr = idx_prev + 1
            th_prev = thermal_data[:, idx_prev]
            th_curr = thermal_data[:, idx_curr]
            vi_prev = visible_data[:, idx_prev]
            vi_curr = visible_data[:, idx_curr]
            
            th_features = thermal_model(th_curr, th_prev)  
            vi_features = visible_model(vi_curr, vi_prev)  
            
            th_vec = F.adaptive_avg_pool2d(th_features, (1, 1))
            vi_vec = F.adaptive_avg_pool2d(vi_features, (1, 1))
            
            thermal_feats_list.append(th_vec)
            visible_feats_list.append(vi_vec)
            
        thermal_temporal = torch.stack(thermal_feats_list, dim=2)  
        visible_temporal = torch.stack(visible_feats_list, dim=2)  
        
        unnormed_thermal_vec = thermal_temporal.mean(dim=2)  
        unnormed_visible_vec = visible_temporal.mean(dim=2)  
        
        unnormed_thermal_vec = unnormed_thermal_vec.unsqueeze(2)
        unnormed_visible_vec = unnormed_visible_vec.unsqueeze(2)
        
    elif args.model_type == "resnet" or args.model_type == "mfcf" or args.model_type == "r2plus1d":
        # Data shape: [B, C, T, H, W] for 3D CNNs
        if len(thermal_data.shape) == 5 and thermal_data.shape[1] == args.sample_duration:
            thermal_data = thermal_data.permute(0, 2, 1, 3, 4)  
            visible_data = visible_data.permute(0, 2, 1, 3, 4)  
            
        if thermal_data.shape[1] == 1:
            thermal_data = thermal_data.repeat(1, 3, 1, 1, 1)  # Expand Grayscale to RGB

        if args.model_type == "resnet":
            unnormed_thermal_vec = thermal_model(thermal_data)[0]
            unnormed_visible_vec = visible_model(visible_data)[0]
        else:
            # mfcf backbone logic
            unnormed_thermal_vec = thermal_model(thermal_data)
            unnormed_visible_vec = visible_model(visible_data)
            
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    # Fusion Phase
    att_thermal = fusion_thermal(unnormed_thermal_vec)
    att_visible = fusion_visible(unnormed_visible_vec)
    
    _, fused_latent = generate_fused_vector(
        args, att_thermal, att_visible, unnormed_thermal_vec, unnormed_visible_vec
    )
    
    if len(fused_latent.shape) > 2:
        fused_latent = fused_latent.view(fused_latent.size(0), -1)

    logits = model_head(fused_latent)
    return logits


def print_evaluation_results(labels, preds, probs):
    """Print comprehensive evaluation results"""
    
    # Dataset Stats
    num_normal = np.sum(labels == 1)
    num_abnormal = np.sum(labels == 0)
    total_samples = len(labels)
    
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print()
    print("Dataset Statistics")
    print("="*80)
    print(f"  Total samples processed : {total_samples}")
    print(f"  Normal samples (1)      : {num_normal} ({num_normal/total_samples*100:.2f}%)")
    print(f"  Abnormal samples (0)    : {num_abnormal} ({num_abnormal/total_samples*100:.2f}%)")
    print("="*80)
    print()
    
    # Classification Report
    print("="*80)
    print("CLASSIFICATION REPORT")
    print("="*80)
    target_names = ['Abnormal (0)', 'Normal (1)']
    print(classification_report(labels, preds, target_names=target_names, digits=4))
    
    # Confusion Matrix
    print("CONFUSION MATRIX:")
    cm = confusion_matrix(labels, preds)
    print("                  Predicted")
    print("            Abnormal (0)   Normal (1)")
    print(f"Actual Ab (0)    {cm[0][0]:<12}  {cm[0][1]}")
    print(f"Actual No (1)    {cm[1][0]:<12}  {cm[1][1]}")
    print("="*80)
    print()
    
    # Detailed Metrics
    print("="*80)
    print("Detailed Per-Class Metrics")
    print("="*80)
    
    normal_precision = precision_score(labels, preds, pos_label=1)
    normal_recall = recall_score(labels, preds, pos_label=1)
    normal_f1 = f1_score(labels, preds, pos_label=1)
    
    print("Normal Class (1):")
    print(f"  Precision : {normal_precision:.4f}")
    print(f"  Recall    : {normal_recall:.4f}")
    print(f"  F1-Score  : {normal_f1:.4f}")
    print()
    
    abnormal_precision = precision_score(labels, preds, pos_label=0)
    abnormal_recall = recall_score(labels, preds, pos_label=0)
    abnormal_f1 = f1_score(labels, preds, pos_label=0)
    
    print("Abnormal Class (0):")
    print(f"  Precision : {abnormal_precision:.4f}")
    print(f"  Recall    : {abnormal_recall:.4f}")
    print(f"  F1-Score  : {abnormal_f1:.4f}")
    print("="*80)
    print()
    
    # Overall Metrics
    overall_acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro')
    weighted_f1 = f1_score(labels, preds, average='weighted')
    
    print("="*80)
    print("Overall Binary Classification Metrics")
    print("="*80)
    print(f"  Overall Accuracy : {overall_acc:.4f} ({overall_acc*100:.2f}%)")
    print(f"  Macro F1-Score   : {macro_f1:.4f}")
    print(f"  Weighted F1-Score: {weighted_f1:.4f}")
    
    try:
        auc_roc = roc_auc_score(labels, probs)
        print(f"  AUC-ROC          : {auc_roc:.4f}")
    except Exception as e:
        print(f"  AUC-ROC          : N/A (Error: {e})")
    print("="*80)
    print()


def load_checkpoint(model, ckpt_path, state_key='state_dict'):
    """Helper to load checkpoint accounting for DataParallel."""
    if ckpt_path == '':
        return
        
    print(f"Loading Checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    state_dict = checkpoint.get(state_key, checkpoint)
    
    if isinstance(model, nn.DataParallel) and not list(state_dict.keys())[0].startswith('module.'):
         model.module.load_state_dict(state_dict)
    elif not isinstance(model, nn.DataParallel) and list(state_dict.keys())[0].startswith('module.'):
         from collections import OrderedDict
         new_state_dict = OrderedDict()
         for k, v in state_dict.items(): new_state_dict[k[7:]] = v
         model.load_state_dict(new_state_dict)
    else:
         model.load_state_dict(state_dict)

def load_models_and_head(args):
    """Setup models and classification head based on model_type."""
    args.pre_train_model = False
    
    if args.model_type == 'amfcfb':
        from models.amfcfb import AMFCFBBackbone, ClassificationHead
        thermal_model = AMFCFBBackbone(channels=3, features=64, use_motion=True) # Assuming 3ch expansion
        visible_model = AMFCFBBackbone(channels=3, features=64, use_motion=True)
        fusion_thermal = AttentionFusion(input_channel=1536, sigmoid=False)
        fusion_visible = AttentionFusion(input_channel=1536, sigmoid=False)
        model_head = ClassificationHead(output_dim=2)  # Handles fused 1536 feature
        
    elif args.model_type == 'resnet':
        thermal_model = generate_model(args, in_channels=3)
        visible_model = generate_model(args, in_channels=3)
        fusion_thermal = AttentionFusion(input_channel=512, sigmoid=False)
        fusion_visible = AttentionFusion(input_channel=512, sigmoid=False)
        from models.resnet import ClassificationHead
        model_head = ClassificationHead(output_dim=2)
        
    elif args.model_type == 'mfcf' or args.model_type == 'r2plus1d':
        from models.new_mfcf import MFCFBackbone, ClassificationHead
        thermal_model = MFCFBackbone(pretrained=False)
        visible_model = MFCFBackbone(pretrained=False)
        fusion_thermal = AttentionFusion(input_channel=512, sigmoid=False)
        fusion_visible = AttentionFusion(input_channel=512, sigmoid=False)
        model_head = ClassificationHead(num_classes=2, in_channels=512)
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    if args.use_cuda:
        thermal_model = thermal_model.cuda()
        visible_model = visible_model.cuda()
        fusion_thermal = fusion_thermal.cuda()
        fusion_visible = fusion_visible.cuda()
        model_head = model_head.cuda()
            
        if torch.cuda.device_count() > 1:
            thermal_model = nn.DataParallel(thermal_model)
            visible_model = nn.DataParallel(visible_model)
            fusion_thermal = nn.DataParallel(fusion_thermal)
            fusion_visible = nn.DataParallel(fusion_visible)
            model_head = nn.DataParallel(model_head)
                
    return thermal_model, visible_model, fusion_thermal, fusion_visible, model_head


if __name__ == '__main__':
    args = parse_args()
    
    torch.manual_seed(args.manual_seed)
    if args.use_cuda:
        torch.cuda.manual_seed(args.manual_seed)

    print("========================================Loading Validation Data========================================")
    val_spatial_transform = spatial_transforms.Compose([
        spatial_transforms.Scale(args.sample_size),
        spatial_transforms.Resize(args.sample_size),
        spatial_transforms.ToTensor(args.norm_value),
        spatial_transforms.Normalize([0], [1])
    ])
    
    # Validate on both classes collectively
    validation_data = HAD(root_path=args.root_path,
                          subset=args.subset,
                          views=['thermal', 'visible'],
                          sample_duration=args.sample_duration,
                          type=None,
                          spatial_transform=val_spatial_transform,
                          model_type=args.model_type)

    validation_loader = torch.utils.data.DataLoader(
        validation_data, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.n_threads, pin_memory=True
    )

    print(f"Testing on {len(validation_data)} samples.")

    print("============================================Generating Unified Multi Model============================================")
    th_model, vi_model, fuse_th, fuse_vi, head = load_models_and_head(args)

    if args.thermal_ckpt != '':
        load_checkpoint(th_model, os.path.join(args.checkpoint_folder, args.thermal_ckpt))
    if args.visible_ckpt != '':
        load_checkpoint(vi_model, os.path.join(args.checkpoint_folder, args.visible_ckpt))
    
    if args.fusion_ckpt != '':
        fusion_path = os.path.join(args.checkpoint_folder, args.fusion_ckpt)
        load_checkpoint(fuse_th, fusion_path, 'state_dict_thermal')
        load_checkpoint(fuse_vi, fusion_path, 'state_dict_visible')

    if args.head_ckpt != '':
        load_checkpoint(head, os.path.join(args.checkpoint_folder, args.head_ckpt))
    
    print("==========================================!!!START EVALUATION!!!==========================================")
    cudnn.benchmark = True
    th_model.eval()
    vi_model.eval()
    fuse_th.eval()
    fuse_vi.eval()
    head.eval()
        
    all_labels = []
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for batch, (th_data, vi_data, targets) in enumerate(validation_loader):
            if args.use_cuda:
                th_data = th_data.cuda()
                vi_data = vi_data.cuda()
                targets = targets.cuda()
            
            # Map dataset target into Binary standard: Normal=1, Abnormal=0
            # Dataset naturally gives 0=abnormal, 1=normal. Assuming that's standard.
            
            outputs = extract_features_multi(th_model, vi_model, fuse_th, fuse_vi, head, th_data, vi_data, args)
            if outputs is None: continue
            
            probs = torch.softmax(outputs, dim=1)
            normal_probs = probs[:, 1].cpu().numpy()  # Prob of class 1 (Normal)
            preds = outputs.argmax(dim=1).cpu().numpy()
            
            all_labels.extend(targets.cpu().numpy())
            all_probs.extend(normal_probs)
            all_preds.extend(preds)
            
            if batch % 50 == 0:
                print(f"Processed {batch}/{len(validation_loader)} batches...")

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    
    print_evaluation_results(all_labels, all_preds, all_probs)
    print("==========================================!!!EVALUATION COMPLETED!!!==========================================")
