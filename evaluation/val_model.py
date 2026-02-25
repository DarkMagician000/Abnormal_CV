import torch
import numpy as np
import os
from utils.utils_function import l2_normalize
from core.model_multi import generate_fused_vector, generate_fused_vector2, generate_fused_vector3
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import torch.nn.functional as F

def split_acc_diff_threshold(model, normal_vec, test_loader, args):
    """
    Search the threshold that split the scores the best and calculate the corresponding accuracy
    """
    total_batch = int(len(test_loader))
    total_n = 0
    total_a = 0
    threshold = np.arange(0., 1., 0.01)
    total_correct_a = np.zeros(threshold.shape[0])
    total_correct_n = np.zeros(threshold.shape[0])
    
    # KHỞI TẠO CÁC BIẾN TRƯỚC VÒNG LẶP
    all_labels = []
    all_predictions_per_threshold = [[] for _ in range(len(threshold))]
    
    for batch, batch_data in enumerate(test_loader):
        x, y = batch_data
        if args.use_cuda:
            x = x.cuda()
            y = y.cuda()
#         if x.shape[2] != 3 and x.shape[1] == 3:
#             x = x.permute(0, 2, 1, 3, 4)
#         if x.shape[1] < 4:
#             print(f"Skip batch {batch+1}/{total_batch} due to insufficient frames: {x.shape}")
#             continue
        if args.model_type == "amfcfb":
            outputs, _ = model(x)
        else:
            _, outputs = model(x)
        
        outputs = outputs.detach()
        if args.model_type == "amfcfb":
            outputs = outputs.mean(dim=(2, 3))
            
        n_num = torch.sum(y).cpu().detach().numpy()
        total_n += n_num
        total_a += (y.size(0) - n_num)
        
        similarity = torch.mm(outputs, normal_vec.t())
        
        # Store labels for this batch
        all_labels.extend(y.cpu().numpy())
        
        for i in range(len(threshold)):
            prediction = similarity >= threshold[i]  # 1: normal, 0: abnormal
            correct = prediction.squeeze() == y
            total_correct_a[i] += torch.sum(correct[~y.bool()])
            total_correct_n[i] += torch.sum(correct[y.bool()])

            # Convert to list (works for both scalar and array)
            pred_list = prediction.squeeze().cpu().numpy().tolist()
            if isinstance(pred_list, list):
                all_predictions_per_threshold[i].extend(pred_list)
            else:  # scalar
                all_predictions_per_threshold[i].append(pred_list)
            
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
    
    # Convert to numpy arrays
    all_labels = np.array(all_labels)
    
    # Calculate accuracies
    acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
    acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
    acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
    
    # Find best threshold
    best_acc = np.max(acc)
    idx = np.argmax(acc)
    best_threshold = idx * 0.01
    
    # Get predictions at best threshold
    best_predictions = np.array(all_predictions_per_threshold[idx])
    
    # Generate classification report
    print("\n" + "="*60)
    print(f"CLASSIFICATION REPORT AT BEST THRESHOLD: {best_threshold:.2f}")
    print("="*60)
    
    # Class names: 0 = Abnormal, 1 = Normal
    target_names = ['Abnormal', 'Normal']
    report = classification_report(all_labels, best_predictions, 
                                   target_names=target_names, 
                                   digits=4)
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, best_predictions)
    print("\nCONFUSION MATRIX:")
    print("                 Predicted")
    print("               Abnormal  Normal")
    print(f"Actual Abnormal    {cm[0][0]:>5}   {cm[0][1]:>5}")
    print(f"       Normal      {cm[1][0]:>5}   {cm[1][1]:>5}")
    
    # Additional metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, best_predictions, average='binary')
    
    print("\n" + "-"*60)
    print(f"Overall Metrics (Binary - Normal as Positive Class):")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print("-"*60 + "\n")
    
    return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a

def classify_val_data(thermal_model, visible_model, model_classify_head, validation_loader, classes_map, args):
    """
    Validate classification model and print detailed metrics
    """
    total_batch = int(len(validation_loader))
    epoch_acc_test_num = 0.0
    epoch_acc_test_len = 0.0
    
    # Lưu tất cả predictions và labels
    all_predictions = []
    all_labels = []

    for batch, batch_data in enumerate(validation_loader):
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        if args.use_cuda:
            batch_data[0] = batch_data[0].cuda()  # thermal data
            batch_data[1] = batch_data[1].cuda()  # visible data
            
        print(f"DEBUG - batch_data[2]: {batch_data[2]}")
        print(f"DEBUG - Available classes: {list(classes_map.keys())}")
        y_actual = torch.tensor([classes_map[i] for i in batch_data[2]])
        if args.use_cuda:
            y_actual = y_actual.cuda()

        if args.model_type == 'amfcfb':
            thermal_data = batch_data[0] 
            visible_data = batch_data[1]
            
            #print(f"Original thermal shape: {thermal_data.shape}")
            #print(f"Original visible shape: {visible_data.shape}")
            
            # ============= SỬA: Xử lý đúng các trường hợp shape =============
            # Case 1: [B, C, T, H, W] - shape chuẩn từ training
            if thermal_data.dim() == 5:
                # Permute [B, C, T, H, W] -> [B, T, C, H, W]
                thermal_data = thermal_data.permute(0, 2, 1, 3, 4)
                visible_data = visible_data.permute(0, 2, 1, 3, 4)
            
            # Case 2: [B, T, H, W] - thiếu channel dimension
            elif thermal_data.dim() == 4:
                # Thêm channel dimension
                thermal_data = thermal_data.unsqueeze(2)  # [B, T, H, W] -> [B, T, 1, H, W]
                visible_data = visible_data.unsqueeze(2)  # [B, T, H, W] -> [B, T, 3, H, W]
                #print(f"Added channel dim - thermal: {thermal_data.shape}")
            
            else:
                raise ValueError(f"Unexpected thermal_data shape: {thermal_data.shape}")
            # ============= KẾT THÚC =============
            
            B, T, C_t, H, W = thermal_data.shape
            _, _, C_v, _, _ = visible_data.shape
            
            #print(f"Final shape - B={B}, T={T}, C_t={C_t}, H={H}, W={W}")
            
            if T < 2:
                print(f"⚠️ Skipping validation batch {batch}: T={T} (need at least 2 frames)")
                continue

            thermal_feats_list = []
            visible_feats_list = []

            for idx_prev in range(T - 1):
                idx_curr = idx_prev + 1

                thermal_prev = thermal_data[:, idx_prev]     # [B, C, H, W]
                thermal_current = thermal_data[:, idx_curr]  # [B, C, H, W]

                visible_prev = visible_data[:, idx_prev]     # [B, C, H, W]
                visible_current = visible_data[:, idx_curr]  # [B, C, H, W]

                # Forward with motion extraction
                thermal_features = thermal_model(thermal_current, thermal_prev)  # [B, 1536, h, w]
                visible_features = visible_model(visible_current, visible_prev)  # [B, 1536, h, w]

                # Global average pooling to get vectors
                thermal_vec = F.adaptive_avg_pool2d(thermal_features, (1, 1))  # [B, 1536, 1, 1]
                visible_vec = F.adaptive_avg_pool2d(visible_features, (1, 1))  # [B, 1536, 1, 1]

                thermal_feats_list.append(thermal_vec)
                visible_feats_list.append(visible_vec)

            unnormed_thermal_vec = torch.stack(thermal_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1]
            unnormed_visible_vec = torch.stack(visible_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1]

            # Thêm dimension temporal giả để compatible với AttentionFusion
            unnormed_thermal_vec = unnormed_thermal_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
            unnormed_visible_vec = unnormed_visible_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
        elif args.model_type == 'resnet':
            unnormed_thermal_vec = thermal_model(batch_data[0])[0]
            unnormed_visible_vec = visible_model(batch_data[1])[0]
        else:
            unnormed_thermal_vec = thermal_model(batch_data[0])
            unnormed_visible_vec = visible_model(batch_data[1])
        
        fused_latent, normed_fused_latent = generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec)
        if args.model_type == 'amfcfb' and len(fused_latent.shape) > 2:
            fused_latent = fused_latent.mean(dim=[2, 3, 4])
        elif len(fused_latent.shape) > 2:
            fused_latent = fused_latent.view(fused_latent.size(0), -1)
            
        y_predicted = model_classify_head(fused_latent)
        
        pred = np.argmax(y_predicted.cpu().detach().numpy(), axis=1)
        actual = y_actual.cpu().numpy()
        
        # Lưu predictions và labels
        all_predictions.extend(pred)
        all_labels.extend(actual)
        
        epoch_acc_test_num += (actual == pred).sum().item()
        epoch_acc_test_len += len(actual)
    
    # Calculate overall accuracy
    test_acc = epoch_acc_test_num / epoch_acc_test_len
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # Reverse class mapping để lấy tên class
    class_names = [k for k, v in sorted(classes_map.items(), key=lambda x: x[1])]
    
    # Print detailed results
    print("\n" + "="*80)
    print("VALIDATION CLASSIFICATION REPORT")
    print("="*80)
    
    # Classification report
    report = classification_report(all_labels, all_predictions, 
                                   target_names=class_names,
                                   digits=4)
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_predictions)
    print("\nCONFUSION MATRIX:")
    print("-"*80)
    
    # Header
    header = "Actual/Predicted".ljust(20) + " ".join([name[:8].ljust(10) for name in class_names])
    print(header)
    print("-"*80)
    
    # Rows
    for i, class_name in enumerate(class_names):
        row = class_name[:18].ljust(20) + " ".join([str(cm[i][j]).ljust(10) for j in range(len(class_names))])
        print(row)
    
    print("-"*80)
    
    # Per-class accuracy
    print("\nPER-CLASS ACCURACY:")
    print("-"*80)
    for i, class_name in enumerate(class_names):
        class_total = cm[i].sum()
        class_correct = cm[i][i]
        class_acc = class_correct / class_total if class_total > 0 else 0
        print(f"{class_name:25s}: {class_correct:4d}/{class_total:4d} = {class_acc:.4f} ({class_acc*100:.2f}%)")
    
    print("-"*80)
    
    # Overall metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_predictions, average='weighted')
    
    print("\nOVERALL WEIGHTED METRICS:")
    print("-"*80)
    print(f"Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("-"*80)
    
    # Macro average
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average='macro')
    
    print("\nOVERALL MACRO METRICS:")
    print("-"*80)
    print(f"Precision: {precision_macro:.4f}")
    print(f"Recall:    {recall_macro:.4f}")
    print(f"F1-Score:  {f1_macro:.4f}")
    print("="*80 + "\n")
    
    return test_acc


