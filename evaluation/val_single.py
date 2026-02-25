import os
import torch
import torch.nn as nn
from data.dataset_single import HAD
from data import spatial_transforms
from core.model import generate_model
import argparse
from utils.utils_function import AverageMeter
import torch.backends.cudnn as cudnn
from data.temporal_transforms import TemporalSequentialCrop
from models.new_mfcf import build_mfcf_model  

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
    parser = argparse.ArgumentParser(description='Unified DAD Binary Classification on Videos (Validation)')
    parser.add_argument('--root_path', default='./data/data_main_multi', type=str, help='root path of the dataset')
    parser.add_argument('--subset', default='validation', type=str, help='validation | test')
    parser.add_argument('--view', default='thermal', type=str, help='thermal | visible | fused ')
    parser.add_argument('--feature_dim', default=512, type=int, help='To which dimension will video clip be embedded')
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
    parser.add_argument('--checkpoint_folder', default='./save_checkpoints/single_unified', type=str, help='folder to store checkpoints')
    
    parser.add_argument('--resume_path', default='', type=str, help='EXACT filename of previously trained model (e.g. best_model_mfcf_thermal.pth)')
    parser.add_argument('--resume_head_path', default='', type=str, help='EXACT filename of previously trained model head (e.g. best_model_head_mfcf_thermal.pth)')
    parser.add_argument('--stack_channel', default=False, type=ast.literal_eval, help='If true, stack channel input image is used.')
    
    args = parser.parse_args()
    return args


def extract_features(model, model_head, data, args):
    """
    Forward pass switcher based on model_type (Identical to train_single.py).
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

        logits = model(data)  # MFCF has head built-in
        return logits
        
    raise ValueError(f"Unknown model_type: {args.model_type}")


def print_evaluation_results(labels, preds, probs, best_threshold=0.5):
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


def load_model_and_head(args):
    """Setup model and classification head based on model_type."""
    model_head = None

    if args.model_type == 'amfcfb':
        from models.amfcfb import AMFCFBBackbone, ClassificationHead
        model = AMFCFBBackbone(channels=3, features=64, use_motion=True)
        model_head = ClassificationHead(output_dim=2)  
        
    elif args.model_type == 'resnet':
        model = generate_model(args)
        from models.resnet import ClassificationHead
        model_head = ClassificationHead(output_dim=2)  
        
    elif args.model_type == 'mfcf' or args.model_type == 'r2plus1d':
        model = build_mfcf_model(num_classes=2, pretrained_backbone=False)
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    if args.use_cuda:
        model = model.cuda()
        if model_head is not None:
            model_head = model_head.cuda()
            
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
            if model_head is not None:
                model_head = nn.DataParallel(model_head)
                
    return model, model_head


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
                          view=args.view,
                          sample_duration=args.sample_duration,
                          type=None,
                          spatial_transform=val_spatial_transform,
                          model_type=args.model_type)

    validation_loader = torch.utils.data.DataLoader(
        validation_data, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.n_threads, pin_memory=True
    )

    print(f"Testing on {len(validation_data)} samples.")

    print("============================================Generating Unified Single Model============================================")
    model, model_head = load_model_and_head(args)

    if args.resume_path != '':
        resume_path = os.path.join(args.checkpoint_folder, args.resume_path)
        print(f"Loading Model Checkpoint from {resume_path}...")
        resume_checkpoint = torch.load(resume_path, map_location='cpu')
        
        state_dict = resume_checkpoint.get('state_dict', resume_checkpoint)
        if isinstance(model, nn.DataParallel) and not list(state_dict.keys())[0].startswith('module.'):
             model.module.load_state_dict(state_dict)
        elif not isinstance(model, nn.DataParallel) and list(state_dict.keys())[0].startswith('module.'):
             from collections import OrderedDict
             new_state_dict = OrderedDict()
             for k, v in state_dict.items(): new_state_dict[k[7:]] = v
             model.load_state_dict(new_state_dict)
        else:
             model.load_state_dict(state_dict)
             
        if model_head is not None and args.resume_head_path != '':
            head_path = os.path.join(args.checkpoint_folder, args.resume_head_path)
            print(f"Loading Head Checkpoint from {head_path}...")
            head_checkpoint = torch.load(head_path, map_location='cpu')
            
            head_state_dict = head_checkpoint.get('state_dict', head_checkpoint)
            if isinstance(model_head, nn.DataParallel) and not list(head_state_dict.keys())[0].startswith('module.'):
                 model_head.module.load_state_dict(head_state_dict)
            elif not isinstance(model_head, nn.DataParallel) and list(head_state_dict.keys())[0].startswith('module.'):
                 from collections import OrderedDict
                 new_state_dict = OrderedDict()
                 for k, v in head_state_dict.items(): new_state_dict[k[7:]] = v
                 model_head.load_state_dict(new_state_dict)
            else:
                 model_head.load_state_dict(head_state_dict)
    
    print("==========================================!!!START EVALUATION!!!==========================================")
    cudnn.benchmark = True
    model.eval()
    if model_head is not None:
        model_head.eval()
        
    all_labels = []
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for batch, (data, targets) in enumerate(validation_loader):
            if args.use_cuda:
                data = data.cuda()
                targets = targets.cuda()
            
            # Map dataset target into Binary standard: Normal=1, Abnormal=0
            # Dataset naturally gives 0=abnormal, 1=normal. Assuming that's standard.
            
            outputs = extract_features(model, model_head, data, args)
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