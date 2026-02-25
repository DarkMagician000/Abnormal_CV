# import torch
# import numpy as np
# import os
# from utils.utils_function import l2_normalize
# from core.model_multi import generate_fused_vector, generate_fused_vector2, generate_fused_vector3
# import torch.nn.functional as F


# def get_normal_vector(model, train_normal_loader_for_test, cal_vec_batch_size, feature_dim, use_cuda):
#     total_batch = int(len(train_normal_loader_for_test))
#     print("=====================================Calculating Average Normal Vector=====================================")
#     if use_cuda:
#         normal_vec = torch.zeros((1, 512)).cuda()
#     else:
#         normal_vec = torch.zeros((1, 512))
#     for batch, (normal_data, idx) in enumerate(train_normal_loader_for_test):
#         if use_cuda:
#             normal_data = normal_data.cuda()
#         _, outputs = model(normal_data)
#         outputs = outputs.detach()
#         normal_vec = (torch.sum(outputs, dim=0) + normal_vec * batch * cal_vec_batch_size) / (
#                 (batch + 1) * cal_vec_batch_size)
#         print(f'Calculating Average Normal Vector: Batch {batch + 1} / {total_batch}')
#     normal_vec = l2_normalize(normal_vec)
#     return normal_vec

# def split_acc_diff_threshold(model, normal_vec, test_loader, use_cuda):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(test_loader))
#     total_n = 0
#     total_a = 0
#     threshold = np.arange(0., 1., 0.01)
#     total_correct_a = np.zeros(threshold.shape[0])
#     total_correct_n = np.zeros(threshold.shape[0])
#     for batch, batch_data in enumerate(test_loader):
#         x, y = batch_data
#         if use_cuda:
#             x = x.cuda()
#             y = y.cuda()

#         _, outputs = model(x)
#         outputs = outputs.detach()
#         n_num = torch.sum(y).cpu().detach().numpy()
#         total_n += n_num
#         total_a += (y.size(0) - n_num)
#         similarity = torch.mm(outputs, normal_vec.t())
#         for i in range(len(threshold)):
#             prediction = similarity >= threshold[i]  # 1: normal, 0: abnormal
#             correct = prediction.squeeze() == y
#             total_correct_a[i] += torch.sum(correct[~y.bool()])
#             total_correct_n[i] += torch.sum(correct[y.bool()])
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         print('\n')
#     acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
#     acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
#     acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
#     best_acc = np.max(acc)
#     idx = np.argmax(acc)
#     best_threshold = idx * 0.01
#     return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


# def split_acc_diff_threshold_with_head(model, model_head, normal_vec, test_loader, use_cuda):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(test_loader))
#     # print("================================================Evaluating================================================")
#     total_n = 0
#     total_a = 0
#     threshold = np.arange(0., 1., 0.01)
#     total_correct_a = np.zeros(threshold.shape[0])
#     total_correct_n = np.zeros(threshold.shape[0])
#     for batch, batch_data in enumerate(test_loader):
#         if use_cuda:
#             batch_data[0] = batch_data[0].cuda() # data
#             batch_data[1] = batch_data[1].cuda() # label
#         n_num = torch.sum(batch_data[1]).cpu().detach().numpy()
#         total_n += n_num
#         total_a += (batch_data[0].size(0) - n_num)
#         outputs, normalized_outputs = model(batch_data[0])
#         normalized_vec = model_head(outputs)
#         normalized_vec = normalized_vec.detach()
#         similarity = torch.mm(normalized_vec, normal_vec.t())
#         for i in range(len(threshold)):
#             prediction = similarity >= threshold[i]  # If similarity between sample and average normal vector is smaller than threshold, then this sample is predicted as anormal driving which is set to 0
#             correct = prediction.squeeze() == batch_data[1]
#             total_correct_a[i] += torch.sum(correct[~batch_data[1].bool()])
#             total_correct_n[i] += torch.sum(correct[batch_data[1].bool()])
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         print('\n')
#     acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
#     acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
#     acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
#     best_acc = np.max(acc)
#     idx = np.argmax(acc)
#     best_threshold = idx * 0.01
#     return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a

# def split_acc_diff_threshold_multi_stack(model, normal_vec, test_loader, use_cuda):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(test_loader))
#     # print("================================================Evaluating================================================")
#     total_n = 0
#     total_a = 0
#     threshold = np.arange(0., 1., 0.01)
#     total_correct_a = np.zeros(threshold.shape[0])
#     total_correct_n = np.zeros(threshold.shape[0])
#     for batch, batch_data in enumerate(test_loader):
#         if use_cuda:
#             batch_data[0] = batch_data[0].cuda() # thermal data
#             batch_data[1] = batch_data[1].cuda() # visible data
#             batch_data[2] = batch_data[2].cuda() # label
#             input_batch_data = torch.cat((batch_data[0], batch_data[1]), dim=1).cuda()
            
#         n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
#         total_n += n_num
#         total_a += (batch_data[0].size(0) - n_num)
#         _, outputs = model(input_batch_data)
#         outputs = outputs.detach()
#         similarity = torch.mm(outputs, normal_vec.t())
#         for i in range(len(threshold)):
#             prediction = similarity >= threshold[i]  # If similarity between sample and average normal vector is smaller than threshold, then this sample is predicted as anormal driving which is set to 0
#             correct = prediction.squeeze() == batch_data[2]
#             total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
#             total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         print('\n')
#     acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
#     acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
#     acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
#     best_acc = np.max(acc)
#     idx = np.argmax(acc)
#     best_threshold = idx * 0.01
#     return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


# def split_acc_diff_threshold_multi(thermal_model, visible_model, fusion_thermal, fusion_visible, normal_vec, test_loader, args):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(test_loader))
#     # print("================================================Evaluating================================================")
#     total_n = 0
#     total_a = 0
#     threshold = np.arange(0., 1., 0.01)
#     total_correct_a = np.zeros(threshold.shape[0])
#     total_correct_n = np.zeros(threshold.shape[0])
#     for batch, batch_data in enumerate(test_loader):
#         if args.use_cuda:
#             batch_data[0] = batch_data[0].cuda() # thermal data
#             batch_data[1] = batch_data[1].cuda() # visible data
#             batch_data[2] = batch_data[2].cuda() # label
#         n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
#         total_n += n_num
#         total_a += (batch_data[0].size(0) - n_num)
        
#         if args.model_type == 'resnet':
#             unnormed_thermal_vec = thermal_model(batch_data[0])[0]
#             unnormed_visible_vec = visible_model(batch_data[1])[0]
#         elif args.model_type == 'amfcfb':
#             # ============================================
#             # AMFCFB: Duyệt tất cả cặp frame liên tiếp
#             # ============================================
#             thermal_data = batch_data[0]  # [B, T, 1, H, W]
#             visible_data = batch_data[1]  # [B, T, 3, H, W]

#             B, T, C_t, H, W = thermal_data.shape

#             thermal_feats_list = []
#             visible_feats_list = []

#             # Duyệt tất cả cặp liên tiếp: (0,1), (1,2), ..., (T-2, T-1)
#             for idx_prev in range(T - 1):
#                 idx_curr = idx_prev + 1

#                 thermal_prev = thermal_data[:, idx_prev]     # [B, 1, H, W]
#                 thermal_current = thermal_data[:, idx_curr]  # [B, 1, H, W]

#                 visible_prev = visible_data[:, idx_prev]     # [B, 3, H, W]
#                 visible_current = visible_data[:, idx_curr]  # [B, 3, H, W]

#                 # Forward with motion extraction
#                 thermal_features = thermal_model(thermal_current, thermal_prev)  # [B, 1536, h, w]
#                 visible_features = visible_model(visible_current, visible_prev)  # [B, 1536, h, w]

#                 # Global pooling
#                 thermal_vec = F.adaptive_avg_pool2d(thermal_features, (1, 1))  # [B, 1536, 1, 1]
#                 visible_vec = F.adaptive_avg_pool2d(visible_features, (1, 1))  # [B, 1536, 1, 1]

#                 thermal_feats_list.append(thermal_vec)
#                 visible_feats_list.append(visible_vec)

#             # Stack và average tất cả temporal features
#             unnormed_thermal_vec = torch.stack(thermal_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1]
#             unnormed_visible_vec = torch.stack(visible_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1]

#             # Add temporal dimension
#             unnormed_thermal_vec = unnormed_thermal_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
#             unnormed_visible_vec = unnormed_visible_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]

#         else:
#             unnormed_thermal_vec = thermal_model(batch_data[0])
#             unnormed_visible_vec = visible_model(batch_data[1])
            
#         att_thermal = fusion_thermal(unnormed_thermal_vec)
#         att_visible = fusion_visible(unnormed_visible_vec)
        
#         with torch.no_grad():
#             fused_latent, normed_fused_latent = generate_fused_vector(args, att_thermal, att_visible, unnormed_thermal_vec, unnormed_visible_vec)    
#             normed_fused_latent = normed_fused_latent.detach()
#         similarity = torch.mm(normed_fused_latent, normal_vec.t())
#         for i in range(len(threshold)):
#             prediction = similarity >= threshold[i]
#             correct = prediction.squeeze() == batch_data[2]
#             total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
#             total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         print('\n')
#     acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
#     acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
#     acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
#     best_acc = np.max(acc)
#     idx = np.argmax(acc)
#     best_threshold = idx * 0.01
#     return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


# def split_acc_diff_threshold_multi2(thermal_model, visible_model, normal_vec, test_loader, args):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(test_loader))
#     # print("================================================Evaluating================================================")
#     total_n = 0
#     total_a = 0
#     threshold = np.arange(0., 1., 0.01)
#     total_correct_a = np.zeros(threshold.shape[0])
#     total_correct_n = np.zeros(threshold.shape[0])
#     for batch, batch_data in enumerate(test_loader):
#         if args.use_cuda:
#             batch_data[0] = batch_data[0].cuda() # thermal data
#             batch_data[1] = batch_data[1].cuda() # visible data
#             batch_data[2] = batch_data[2].cuda() # label
#         n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
#         total_n += n_num
#         total_a += (batch_data[0].size(0) - n_num)
        
#         unnormed_thermal_vec = thermal_model(batch_data[0])
#         unnormed_visible_vec = visible_model(batch_data[1])
        
#         with torch.no_grad():
#             fused_latent, normed_fused_latent = generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec)    
#             normed_fused_latent = normed_fused_latent.detach()
        
#         similarity = torch.mm(normed_fused_latent, normal_vec.t())
#         for i in range(len(threshold)):
#             prediction = similarity >= threshold[i]  # If similarity between sample and average normal vector is smaller than threshold, then this sample is predicted as anormal driving which is set to 0
#             correct = prediction.squeeze() == batch_data[2]
#             total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
#             total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         print('\n')
#     acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
#     acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
#     acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
#     best_acc = np.max(acc)
#     idx = np.argmax(acc)
#     best_threshold = idx * 0.01
#     return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


# def split_acc_diff_threshold_multi_with_head(thermal_model, visible_model, fusion_thermal, fusion_visible, model_head, normal_vec, test_loader, args):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(test_loader))
#     # print("================================================Evaluating================================================")
#     total_n = 0
#     total_a = 0
#     threshold = np.arange(0., 1., 0.01)
#     total_correct_a = np.zeros(threshold.shape[0])
#     total_correct_n = np.zeros(threshold.shape[0])
#     for batch, batch_data in enumerate(test_loader):
#         if args.use_cuda:
#             batch_data[0] = batch_data[0].cuda() # thermal data
#             batch_data[1] = batch_data[1].cuda() # visible data
#             batch_data[2] = batch_data[2].cuda() # label
#         n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
#         total_n += n_num
#         total_a += (batch_data[0].size(0) - n_num)
        
#         unnormed_thermal_vec = thermal_model(batch_data[0])
#         unnormed_visible_vec = visible_model(batch_data[1])
        
#         att_thermal = fusion_thermal(unnormed_thermal_vec)
#         att_visible = fusion_visible(unnormed_visible_vec)
#         fused_latent, normed_fused_latent = generate_fused_vector(args, att_thermal, att_visible, unnormed_thermal_vec, unnormed_visible_vec)
        
#         normalized_vec = model_head(fused_latent)
#         normalized_vec = normalized_vec.detach()
#         similarity = torch.mm(normalized_vec, normal_vec.t())
#         for i in range(len(threshold)):
#             prediction = similarity >= threshold[i]  # If similarity between sample and average normal vector is smaller than threshold, then this sample is predicted as anormal driving which is set to 0
#             correct = prediction.squeeze() == batch_data[2]
#             total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
#             total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         print('\n')
#     acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
#     acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
#     acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
#     best_acc = np.max(acc)
#     idx = np.argmax(acc)
#     best_threshold = idx * 0.01
#     return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


# def cal_score(model_front_d, model_front_ir, model_top_d, model_top_ir, normal_vec_front_d, normal_vec_front_ir,
#               normal_vec_top_d, normal_vec_top_ir, test_loader_front_d, test_loader_front_ir, test_loader_top_d,
#               test_loader_top_ir, score_folder, use_cuda):
#     """
#     Generate and save scores of top_depth/top_ir/front_d/front_ir views
#     """
#     assert int(len(test_loader_front_d)) == int(len(test_loader_front_ir)) == int(len(test_loader_top_d)) == int(
#         len(test_loader_top_ir))
#     total_batch = int(len(test_loader_front_d))
#     sim_list = torch.zeros(0)
#     sim_1_list = torch.zeros(0)
#     sim_2_list = torch.zeros(0)
#     sim_3_list = torch.zeros(0)
#     sim_4_list = torch.zeros(0)
#     label_list = torch.zeros(0).type(torch.LongTensor)
#     for batch, (data1, data2, data3, data4) in enumerate(
#             zip(test_loader_front_d, test_loader_front_ir, test_loader_top_d, test_loader_top_ir)):
#         if use_cuda:
#             data1[0] = data1[0].cuda()
#             data1[1] = data1[1].cuda()
#             data2[0] = data2[0].cuda()
#             data2[1] = data2[1].cuda()
#             data3[0] = data3[0].cuda()
#             data3[1] = data3[1].cuda()
#             data4[0] = data4[0].cuda()
#             data4[1] = data4[1].cuda()

#         assert torch.sum(data1[1] == data2[1]) == torch.sum(data2[1] == data3[1]) == torch.sum(data3[1] == data4[1]) == \
#                data1[1].size(0)

#         out_1 = model_front_d(data1[0])[1].detach()
#         out_2 = model_front_ir(data2[0])[1].detach()
#         out_3 = model_top_d(data3[0])[1].detach()
#         out_4 = model_top_ir(data4[0])[1].detach()

#         sim_1 = torch.mm(out_1, normal_vec_front_d.t())
#         sim_2 = torch.mm(out_2, normal_vec_front_ir.t())
#         sim_3 = torch.mm(out_3, normal_vec_top_d.t())
#         sim_4 = torch.mm(out_4, normal_vec_top_ir.t())
#         sim = (sim_1 + sim_2 + sim_3 + sim_4) / 4

#         sim_list = torch.cat((sim_list, sim.squeeze().cpu()))
#         label_list = torch.cat((label_list, data1[1].squeeze().cpu()))
#         sim_1_list = torch.cat((sim_1_list, sim_1.squeeze().cpu()))
#         sim_2_list = torch.cat((sim_2_list, sim_2.squeeze().cpu()))
#         sim_3_list = torch.cat((sim_3_list, sim_3.squeeze().cpu()))
#         sim_4_list = torch.cat((sim_4_list, sim_4.squeeze().cpu()))
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')

#     np.save(os.path.join(score_folder, 'score_front_d.npy'), sim_1_list.numpy())
#     print('score_front_d.npy is saved')
#     np.save(os.path.join(score_folder, 'score_front_IR.npy'), sim_2_list.numpy())
#     print('score_front_IR.npy is saved')
#     np.save(os.path.join(score_folder, 'score_top_d.npy'), sim_3_list.numpy())
#     print('score_top_d.npy is saved')
#     np.save(os.path.join(score_folder, 'score_top_IR.npy'), sim_4_list.numpy())
#     print('score_top_IR.npy is saved')


# def classify_val_data(thermal_model, visible_model, model_classify_head, validation_loader, classes_map, args):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(validation_loader))
#     epoch_acc_test_num = 0.0
#     epoch_acc_test_len = 0.0

#     for batch, batch_data in enumerate(validation_loader):
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         if args.use_cuda:
#             batch_data[0] = batch_data[0].cuda() # thermal data
#             batch_data[1] = batch_data[1].cuda() # visible data
        
#         y_actual = torch.tensor([classes_map[i] for i in batch_data[2]])

#         if args.model_type == 'amfcfb':
#             thermal_data = batch_data[0] 
#             visible_data = batch_data[1]
            
#             #print(f"Original thermal shape: {thermal_data.shape}")
#             #print(f"Original visible shape: {visible_data.shape}")
            
#             # ============= SỬA: Xử lý đúng các trường hợp shape =============
#             # Case 1: [B, C, T, H, W] - shape chuẩn từ training
#             if thermal_data.dim() == 5:
#                 # Permute [B, C, T, H, W] -> [B, T, C, H, W]
#                 thermal_data = thermal_data.permute(0, 2, 1, 3, 4)
#                 visible_data = visible_data.permute(0, 2, 1, 3, 4)
            
#             # Case 2: [B, T, H, W] - thiếu channel dimension
#             elif thermal_data.dim() == 4:
#                 # Thêm channel dimension
#                 thermal_data = thermal_data.unsqueeze(2)  # [B, T, H, W] -> [B, T, 1, H, W]
#                 visible_data = visible_data.unsqueeze(2)  # [B, T, H, W] -> [B, T, 3, H, W]
#                 #print(f"Added channel dim - thermal: {thermal_data.shape}")
            
#             else:
#                 raise ValueError(f"Unexpected thermal_data shape: {thermal_data.shape}")
#             # ============= KẾT THÚC =============
            
#             B, T, C_t, H, W = thermal_data.shape
#             _, _, C_v, _, _ = visible_data.shape
            
#             #print(f"Final shape - B={B}, T={T}, C_t={C_t}, H={H}, W={W}")
            
#             if T < 2:
#                 print(f"⚠️ Skipping validation batch {batch}: T={T} (need at least 2 frames)")
#                 continue

#             thermal_feats_list = []
#             visible_feats_list = []

#             for idx_prev in range(T - 1):
#                 idx_curr = idx_prev + 1

#                 thermal_prev = thermal_data[:, idx_prev]     # [B, C, H, W]
#                 thermal_current = thermal_data[:, idx_curr]  # [B, C, H, W]

#                 visible_prev = visible_data[:, idx_prev]     # [B, C, H, W]
#                 visible_current = visible_data[:, idx_curr]  # [B, C, H, W]

#                 # Forward with motion extraction
#                 thermal_features = thermal_model(thermal_current, thermal_prev)  # [B, 1536, h, w]
#                 visible_features = visible_model(visible_current, visible_prev)  # [B, 1536, h, w]

#                 # Global average pooling to get vectors
#                 thermal_vec = F.adaptive_avg_pool2d(thermal_features, (1, 1))  # [B, 1536, 1, 1]
#                 visible_vec = F.adaptive_avg_pool2d(visible_features, (1, 1))  # [B, 1536, 1, 1]

#                 thermal_feats_list.append(thermal_vec)
#                 visible_feats_list.append(visible_vec)

#             unnormed_thermal_vec = torch.stack(thermal_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1]
#             unnormed_visible_vec = torch.stack(visible_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1]

#             # Thêm dimension temporal giả để compatible với AttentionFusion
#             unnormed_thermal_vec = unnormed_thermal_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
#             unnormed_visible_vec = unnormed_visible_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
#         elif args.model_type == 'resnet':
#             unnormed_thermal_vec = thermal_model(batch_data[0])[0]
#             unnormed_visible_vec = visible_model(batch_data[1])[0]
#         else:
#             unnormed_thermal_vec = thermal_model(batch_data[0])
#             unnormed_visible_vec = visible_model(batch_data[1])
        
#         fused_latent, normed_fused_latent = generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec)
# #         if args.model_type == 'amfcfb':
# #             fused_latent = fused_latent.mean(dim=[2, 3, 4])
            
#         y_predicted = model_classify_head(fused_latent)
        
#         pred = np.argmax(y_predicted.cpu().data, axis=1)
#         actual = y_actual.cpu().data
        
#         epoch_acc_test_num += (actual == pred).sum().item()
#         epoch_acc_test_len += len(actual)
    
#      # calculate test_acc
#     test_acc = epoch_acc_test_num / epoch_acc_test_len
    
#     return test_acc


# def classify_val_data_entropy(thermal_model, visible_model, model_head, validation_loader, args):
#     """
#     Search the threshold that split the scores the best and calculate the corresponding accuracy
#     """
#     total_batch = int(len(validation_loader))
#     epoch_acc_test_num = 0.0
#     epoch_acc_test_len = 0.0

#     for batch, batch_data in enumerate(validation_loader):
#         print(f'Evaluating: Batch {batch + 1} / {total_batch}')
#         if args.use_cuda:
#             batch_data[0] = batch_data[0].cuda() # thermal data
#             batch_data[1] = batch_data[1].cuda() # visible data
#             y_actual = batch_data[2].cuda() # ground truth
        
#         unnormed_thermal_vec = thermal_model(batch_data[0])
#         unnormed_visible_vec = visible_model(batch_data[1])
        
#         fused_latent, normed_fused_latent = generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec)    
#         y_predicted = model_head(fused_latent)
        
#         pred = np.argmax(y_predicted.cpu().data, axis=1)
#         actual = y_actual.cpu().data
        
#         epoch_acc_test_num += (actual == pred).sum().item()
#         epoch_acc_test_len += len(actual)
    
#      # calculate test_acc
#     test_acc = epoch_acc_test_num / epoch_acc_test_len
    
#     return test_acc


# import torch
# import torch.nn.functional as F
# import numpy as np

# def psnr(pred, target, max_val=1.0, eps=1e-8):
#     """
#     pred, target: [B,3,H,W], giá trị trong [0,1]
#     Trả về PSNR từng sample: [B]
#     """
#     mse = F.mse_loss(pred, target, reduction='none')  # [B,3,H,W]
#     mse = mse.view(mse.size(0), -1).mean(dim=1)       # [B]
#     psnr = 10 * torch.log10((max_val ** 2) / (mse + eps))
#     return psnr  # càng cao càng giống
  

# def memory_distance(bottleneck, memory_items):
#     """
#     bottleneck: [B,C,H',W']
#     memory_items: [M,C,1,1]
#     Trả về D(q,p) cho từng sample: [B]
#     D(q,p) = (1/K) * sum_k ||q_k - p_q||^2  (nearest memory item) [file:1]
#     """
#     B, C, H, W = bottleneck.shape
#     K = H * W

#     queries = bottleneck.view(B, C, K).permute(0, 2, 1)    # [B,K,C]
#     memory = memory_items.view(memory_items.size(0), C)    # [M,C]

#     queries_norm = F.normalize(queries, p=2, dim=-1)
#     memory_norm = F.normalize(memory, p=2, dim=-1)

#     sim = torch.einsum('bkc,mc->bkm', queries_norm, memory_norm)  # [B,K,M]

#     q_idx = sim.argmax(dim=-1)            # [B,K]
#     p_q = memory[q_idx]                   # [B,K,C]

#     diff_q = queries - p_q
#     dist_q = (diff_q ** 2).sum(dim=-1)    # [B,K]

#     D = dist_q.mean(dim=-1)               # [B]
#     return D

# from sklearn.metrics import roc_auc_score, accuracy_score

# @torch.no_grad()
# def evaluate_with_anomaly_score(model, dataloader, device, beta=0.6):
#     """
#     model: AMFCFBMemNet đã train
#     dataloader: trả (clip, label)
#         - clip: [B,T,C,H,W], T >= 5
#         - label: 1 = normal, 0 = abnormal
#     Trả về: AUC, accuracy, threshold, các mảng score & label
#     """
#     model.eval()

#     all_scores = []
#     all_labels = []

#     for clips, labels in dataloader:
#         clips = clips.to(device)          # [B,T,C,H,W]
#         labels = labels.to(device)
#         B, T, C, H, W = clips.shape
#         if T < 5:
#             continue

#         # 4 frame input, 1 frame target
#         inputs = clips[:, :4]             # [B,4,C,H,W]
#         gt = clips[:, 4]                  # [B,C,H,W]

#         pred, aux = model(inputs)         # pred: [B,3,H,W]
#         bottleneck = aux['bottleneck']    # [B,C',H',W']
#         if isinstance(model, torch.nn.DataParallel):
#             memory_items = model.module.memory.memory
#         else:
#             memory_items = model.memory.memory  # [M,C',1,1]

#         # 1) PSNR (càng thấp càng bất thường)
#         psnr_val = psnr(pred, gt)         # [B]

#         # 2) Memory distance (càng cao càng bất thường)
#         D_val = memory_distance(bottleneck, memory_items)  # [B]

#         # Lưu tạm raw để chuẩn hóa sau
#         all_scores.append(torch.stack([psnr_val, D_val], dim=1).cpu())  # [B,2]
#         all_labels.append(labels.cpu())

#     if len(all_scores) == 0:
#         return None

#     all_scores = torch.cat(all_scores, dim=0).numpy()  # [N,2]
#     all_labels = torch.cat(all_labels, dim=0).numpy()  # [N]

#     psnr_vals = all_scores[:, 0]
#     D_vals = all_scores[:, 1]

#     # Chuẩn hóa về [0,1]
#     psnr_min, psnr_max = psnr_vals.min(), psnr_vals.max()
#     D_min, D_max = D_vals.min(), D_vals.max()

#     psnr_norm = (psnr_vals - psnr_min) / (psnr_max - psnr_min + 1e-8)
#     D_norm = (D_vals - D_min) / (D_max - D_min + 1e-8)

#     # PSNR cao → normal, nên anomaly contribution = 1 - psnr_norm
#     anomaly_score = (1 - beta) * (1 - psnr_norm) + beta * D_norm  # [N]

#     # AUC (higher better)
#     auc = roc_auc_score(all_labels, anomaly_score)

#     # Chọn threshold theo Youden / đơn giản: median
#     thr = np.median(anomaly_score)
#     pred_labels = (anomaly_score >= thr).astype(np.int32)  # 1 = abnormal, 0 = normal

#     # Lưu ý: label gốc: 1=normal,0=abnormal → đảo lại để tính acc đúng:
#     # ground truth abnormal = (label==0)
#     gt_abnormal = (all_labels == 0).astype(np.int32)
#     acc = accuracy_score(gt_abnormal, pred_labels)

#     return {
#         'auc': auc,
#         'accuracy': acc,
#         'threshold': thr,
#         'scores': anomaly_score,
#         'labels': all_labels
#     }


import torch
import numpy as np
import os
from utils.utils_function import l2_normalize
from core.model_multi import generate_fused_vector, generate_fused_vector2, generate_fused_vector3
import torch.nn.functional as F


def get_normal_vector(model, train_normal_loader_for_test, cal_vec_batch_size, feature_dim, use_cuda):
    total_batch = int(len(train_normal_loader_for_test))
    print("=====================================Calculating Average Normal Vector=====================================")
    if use_cuda:
        normal_vec = torch.zeros((1, 512)).cuda()
    else:
        normal_vec = torch.zeros((1, 512))
    for batch, (normal_data, idx) in enumerate(train_normal_loader_for_test):
        if use_cuda:
            normal_data = normal_data.cuda()
        _, outputs = model(normal_data)
        outputs = outputs.detach()
        normal_vec = (torch.sum(outputs, dim=0) + normal_vec * batch * cal_vec_batch_size) / (
                (batch + 1) * cal_vec_batch_size)
        print(f'Calculating Average Normal Vector: Batch {batch + 1} / {total_batch}')
    normal_vec = l2_normalize(normal_vec)
    return normal_vec

def split_acc_diff_threshold(model, normal_vec, test_loader, use_cuda):
    """
    Search the threshold that split the scores the best and calculate the corresponding accuracy
    """
    total_batch = int(len(test_loader))
    total_n = 0
    total_a = 0
    threshold = np.arange(0., 1., 0.01)
    total_correct_a = np.zeros(threshold.shape[0])
    total_correct_n = np.zeros(threshold.shape[0])
    for batch, batch_data in enumerate(test_loader):
        x, y = batch_data
        if use_cuda:
            x = x.cuda()
            y = y.cuda()

        _, outputs = model(x)
        outputs = outputs.detach()
        n_num = torch.sum(y).cpu().detach().numpy()
        total_n += n_num
        total_a += (y.size(0) - n_num)
        similarity = torch.mm(outputs, normal_vec.t())
        for i in range(len(threshold)):
            prediction = similarity >= threshold[i]  # 1: normal, 0: abnormal
            correct = prediction.squeeze() == y
            total_correct_a[i] += torch.sum(correct[~y.bool()])
            total_correct_n[i] += torch.sum(correct[y.bool()])
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        print('\n')
    acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
    acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
    acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
    best_acc = np.max(acc)
    idx = np.argmax(acc)
    best_threshold = idx * 0.01
    return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


def split_acc_diff_threshold_with_head(model, model_head, normal_vec, test_loader, use_cuda):
    """
    Search the threshold that split the scores the best and calculate the corresponding accuracy
    """
    total_batch = int(len(test_loader))
    # print("================================================Evaluating================================================")
    total_n = 0
    total_a = 0
    threshold = np.arange(0., 1., 0.01)
    total_correct_a = np.zeros(threshold.shape[0])
    total_correct_n = np.zeros(threshold.shape[0])
    for batch, batch_data in enumerate(test_loader):
        if use_cuda:
            batch_data[0] = batch_data[0].cuda() # data
            batch_data[1] = batch_data[1].cuda() # label
        n_num = torch.sum(batch_data[1]).cpu().detach().numpy()
        total_n += n_num
        total_a += (batch_data[0].size(0) - n_num)
        outputs, normalized_outputs = model(batch_data[0])
        normalized_vec = model_head(outputs)
        normalized_vec = normalized_vec.detach()
        similarity = torch.mm(normalized_vec, normal_vec.t())
        for i in range(len(threshold)):
            prediction = similarity >= threshold[i]  # If similarity between sample and average normal vector is smaller than threshold, then this sample is predicted as anormal driving which is set to 0
            correct = prediction.squeeze() == batch_data[1]
            total_correct_a[i] += torch.sum(correct[~batch_data[1].bool()])
            total_correct_n[i] += torch.sum(correct[batch_data[1].bool()])
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        print('\n')
    acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
    acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
    acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
    best_acc = np.max(acc)
    idx = np.argmax(acc)
    best_threshold = idx * 0.01
    return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a

def split_acc_diff_threshold_multi_stack(model, normal_vec, test_loader, use_cuda):
    """
    Search the threshold that split the scores the best and calculate the corresponding accuracy
    """
    total_batch = int(len(test_loader))
    # print("================================================Evaluating================================================")
    total_n = 0
    total_a = 0
    threshold = np.arange(0., 1., 0.01)
    total_correct_a = np.zeros(threshold.shape[0])
    total_correct_n = np.zeros(threshold.shape[0])
    for batch, batch_data in enumerate(test_loader):
        if use_cuda:
            batch_data[0] = batch_data[0].cuda() # thermal data
            batch_data[1] = batch_data[1].cuda() # visible data
            batch_data[2] = batch_data[2].cuda() # label
            input_batch_data = torch.cat((batch_data[0], batch_data[1]), dim=1).cuda()
            
        n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
        total_n += n_num
        total_a += (batch_data[0].size(0) - n_num)
        _, outputs = model(input_batch_data)
        outputs = outputs.detach()
        similarity = torch.mm(outputs, normal_vec.t())
        for i in range(len(threshold)):
            prediction = similarity >= threshold[i]  # If similarity between sample and average normal vector is smaller than threshold, then this sample is predicted as anormal driving which is set to 0
            correct = prediction.squeeze() == batch_data[2]
            total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
            total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        print('\n')
    acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
    acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
    acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
    best_acc = np.max(acc)
    idx = np.argmax(acc)
    best_threshold = idx * 0.01
    return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


def split_acc_diff_threshold_multi(thermal_model, visible_model, fusion_thermal, fusion_visible, normal_vec, test_loader, args):
    """
    Search the threshold that split the scores the best and calculate the corresponding accuracy
    ✅ FIXED for dual-GPU setup + shape handling + handle corrupted batches
    """
    total_batch = int(len(test_loader))
    total_n = 0
    total_a = 0
    threshold = np.arange(0., 1., 0.01)
    total_correct_a = np.zeros(threshold.shape[0])
    total_correct_n = np.zeros(threshold.shape[0])
    
    for batch, batch_data in enumerate(test_loader):
        # ============================================
        # ✅ STEP 1: Fix shape TRƯỚC KHI gửi lên GPU
        # ============================================
        thermal_data = batch_data[0]
        visible_data = batch_data[1]
        
        # Debug ở batch đầu
        if batch == 0:
            print(f"🔍 Original thermal shape: {thermal_data.shape}")
            print(f"🔍 Original visible shape: {visible_data.shape}")
        
        # ✅ FIX: Xử lý RIÊNG cho thermal và visible
        if thermal_data.dim() == 5:
            if thermal_data.shape[1] == 1:  # [B, 1, T, H, W]
                thermal_data = thermal_data.permute(0, 2, 1, 3, 4)  # → [B, T, 1, H, W]
            elif thermal_data.shape[2] == 1:  # [B, T, 1, H, W] - already correct
                pass
        
        if visible_data.dim() == 5:
            if visible_data.shape[1] == 3:  # [B, 3, T, H, W]
                visible_data = visible_data.permute(0, 2, 1, 3, 4)  # → [B, T, 3, H, W]
            elif visible_data.shape[2] == 3:  # [B, T, 3, H, W] - already correct
                pass
        
        # ✅ CRITICAL: Kiểm tra temporal dimension TRƯỚC KHI gửi GPU
        thermal_T = thermal_data.shape[1]
        visible_T = visible_data.shape[1]
        
        if thermal_T < 2 or visible_T < 2:
            print(f"⚠️ Batch {batch}: Skipping due to insufficient frames (thermal_T={thermal_T}, visible_T={visible_T})")
            continue
        
        if thermal_T != visible_T:
            print(f"⚠️ Batch {batch}: Skipping due to temporal mismatch (thermal_T={thermal_T}, visible_T={visible_T})")
            continue
        
        # Verify shape sau khi convert
        if batch == 0:
            print(f"✅ Final thermal: {thermal_data.shape}")
            print(f"✅ Final visible: {visible_data.shape}")
        
        # ============================================
        # ✅ STEP 2: Send to GPUs SAU KHI đã fix shape
        # ============================================
        if args.use_cuda:
            thermal_data = thermal_data.cuda(0)  # thermal → GPU 0
            visible_data = visible_data.cuda(1)  # visible → GPU 1
            batch_data[2] = batch_data[2].cuda(0)  # label → GPU 0
        
        n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
        total_n += n_num
        total_a += (thermal_data.size(0) - n_num)
        
        # ============================================
        # ✅ STEP 3: Forward pass với shape đúng
        # ============================================
        if args.model_type == 'resnet':
            unnormed_thermal_vec = thermal_model(thermal_data)[0]  # on GPU 0
            unnormed_visible_vec = visible_model(visible_data)[0]  # on GPU 1
            
        elif args.model_type == 'amfcfb':
            B, T, C_t, H, W = thermal_data.shape
            
            thermal_feats_list = []
            visible_feats_list = []

            # Duyệt tất cả cặp frame liên tiếp
            for idx_prev in range(T - 1):
                idx_curr = idx_prev + 1

                thermal_prev = thermal_data[:, idx_prev]     # [B, C_t, H, W] on GPU 0
                thermal_current = thermal_data[:, idx_curr]  # [B, C_t, H, W] on GPU 0

                visible_prev = visible_data[:, idx_prev]     # [B, 3, H, W] on GPU 1
                visible_current = visible_data[:, idx_curr]  # [B, 3, H, W] on GPU 1

                # Forward (data already on correct GPU)
                thermal_features = thermal_model(thermal_current, thermal_prev)  # [B, 1536, h, w] on GPU 0
                visible_features = visible_model(visible_current, visible_prev)  # [B, 1536, h, w] on GPU 1

                # Global pooling
                thermal_vec = F.adaptive_avg_pool2d(thermal_features, (1, 1))  # [B, 1536, 1, 1]
                visible_vec = F.adaptive_avg_pool2d(visible_features, (1, 1))  # [B, 1536, 1, 1]

                thermal_feats_list.append(thermal_vec)
                visible_feats_list.append(visible_vec)

            # Stack and average
            unnormed_thermal_vec = torch.stack(thermal_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1] on GPU 0
            unnormed_visible_vec = torch.stack(visible_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1] on GPU 1

            # Add temporal dimension
            unnormed_thermal_vec = unnormed_thermal_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
            unnormed_visible_vec = unnormed_visible_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]

        else:  # r2plus1d
            unnormed_thermal_vec = thermal_model(thermal_data)  # on GPU 0
            unnormed_visible_vec = visible_model(visible_data)  # on GPU 1
        
        # ✅ CRITICAL: Move visible features to GPU 0 for fusion
        unnormed_visible_vec = unnormed_visible_vec.cuda(0)
        
        # Fusion (all on GPU 0 now)
        att_thermal = fusion_thermal(unnormed_thermal_vec)
        att_visible = fusion_visible(unnormed_visible_vec)
        
        with torch.no_grad():
            fused_latent, normed_fused_latent = generate_fused_vector(
                args, att_thermal, att_visible, unnormed_thermal_vec, unnormed_visible_vec
            )    
            normed_fused_latent = normed_fused_latent.detach()
        
        # Calculate similarity
        similarity = torch.mm(normed_fused_latent, normal_vec.t())
        
        # Evaluate across thresholds
        for i in range(len(threshold)):
            prediction = similarity >= threshold[i]
            correct = prediction.squeeze() == batch_data[2]
            total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
            total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
        
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
    
    # ✅ Handle edge case
    if total_n == 0 or total_a == 0:
        print("⚠️ Warning: No normal or abnormal samples found!")
        return 0.0, 0.0, 0.0, 0.0, [], [], []
    
    # Calculate accuracies
    acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
    acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
    acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
    
    best_acc = np.max(acc)
    idx = np.argmax(acc)
    best_threshold = idx * 0.01
    
    return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a

def split_acc_diff_threshold_multi2(thermal_model, visible_model, normal_vec, test_loader, args):
    """
    Search the threshold that split the scores the best and calculate the corresponding accuracy
    ✅ FIXED for dual-GPU setup
    """
    total_batch = int(len(test_loader))
    total_n = 0
    total_a = 0
    threshold = np.arange(0., 1., 0.01)
    total_correct_a = np.zeros(threshold.shape[0])
    total_correct_n = np.zeros(threshold.shape[0])
    
    for batch, batch_data in enumerate(test_loader):
        # ✅ FIXED: Send data to correct GPUs
        if args.use_cuda:
            batch_data[0] = batch_data[0].cuda(0)  # thermal data → GPU 0
            batch_data[1] = batch_data[1].cuda(1)  # visible data → GPU 1
            batch_data[2] = batch_data[2].cuda(0)  # label → GPU 0
            
        n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
        total_n += n_num
        total_a += (batch_data[0].size(0) - n_num)
        
        unnormed_thermal_vec = thermal_model(batch_data[0])  # on GPU 0
        unnormed_visible_vec = visible_model(batch_data[1])  # on GPU 1
        
        # ✅ CRITICAL: Move visible features to GPU 0
        unnormed_visible_vec = unnormed_visible_vec.cuda(0)
        
        with torch.no_grad():
            fused_latent, normed_fused_latent = generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec)    
            normed_fused_latent = normed_fused_latent.detach()
        
        similarity = torch.mm(normed_fused_latent, normal_vec.t())
        for i in range(len(threshold)):
            prediction = similarity >= threshold[i]
            correct = prediction.squeeze() == batch_data[2]
            total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
            total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        print('\n')
        
    acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
    acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
    acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
    best_acc = np.max(acc)
    idx = np.argmax(acc)
    best_threshold = idx * 0.01
    return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


def split_acc_diff_threshold_multi_with_head(thermal_model, visible_model, fusion_thermal, fusion_visible, model_head, normal_vec, test_loader, args):
    """
    Search the threshold that split the scores the best and calculate the corresponding accuracy
    ✅ FIXED for dual-GPU setup
    """
    total_batch = int(len(test_loader))
    total_n = 0
    total_a = 0
    threshold = np.arange(0., 1., 0.01)
    total_correct_a = np.zeros(threshold.shape[0])
    total_correct_n = np.zeros(threshold.shape[0])
    
    for batch, batch_data in enumerate(test_loader):
        # ✅ FIXED: Send data to correct GPUs
        if args.use_cuda:
            batch_data[0] = batch_data[0].cuda(0)  # thermal data → GPU 0
            batch_data[1] = batch_data[1].cuda(1)  # visible data → GPU 1
            batch_data[2] = batch_data[2].cuda(0)  # label → GPU 0
            
        n_num = torch.sum(batch_data[2]).cpu().detach().numpy()
        total_n += n_num
        total_a += (batch_data[0].size(0) - n_num)
        
        unnormed_thermal_vec = thermal_model(batch_data[0])  # on GPU 0
        unnormed_visible_vec = visible_model(batch_data[1])  # on GPU 1
        
        # ✅ CRITICAL: Move visible features to GPU 0
        unnormed_visible_vec = unnormed_visible_vec.cuda(0)
        
        att_thermal = fusion_thermal(unnormed_thermal_vec)
        att_visible = fusion_visible(unnormed_visible_vec)
        fused_latent, normed_fused_latent = generate_fused_vector(args, att_thermal, att_visible, unnormed_thermal_vec, unnormed_visible_vec)
        
        normalized_vec = model_head(fused_latent)
        normalized_vec = normalized_vec.detach()
        similarity = torch.mm(normalized_vec, normal_vec.t())
        
        for i in range(len(threshold)):
            prediction = similarity >= threshold[i]
            correct = prediction.squeeze() == batch_data[2]
            total_correct_a[i] += torch.sum(correct[~batch_data[2].bool()])
            total_correct_n[i] += torch.sum(correct[batch_data[2].bool()])
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        print('\n')
        
    acc_n = [(correct_n / total_n) for correct_n in total_correct_n]
    acc_a = [(correct_a / total_a) for correct_a in total_correct_a]
    acc = [((total_correct_n[i] + total_correct_a[i]) / (total_n + total_a)) for i in range(len(threshold))]
    best_acc = np.max(acc)
    idx = np.argmax(acc)
    best_threshold = idx * 0.01
    return best_acc, best_threshold, acc_n[idx], acc_a[idx], acc, acc_n, acc_a


def cal_score(model_front_d, model_front_ir, model_top_d, model_top_ir, normal_vec_front_d, normal_vec_front_ir,
              normal_vec_top_d, normal_vec_top_ir, test_loader_front_d, test_loader_front_ir, test_loader_top_d,
              test_loader_top_ir, score_folder, use_cuda):
    """
    Generate and save scores of top_depth/top_ir/front_d/front_ir views
    """
    assert int(len(test_loader_front_d)) == int(len(test_loader_front_ir)) == int(len(test_loader_top_d)) == int(
        len(test_loader_top_ir))
    total_batch = int(len(test_loader_front_d))
    sim_list = torch.zeros(0)
    sim_1_list = torch.zeros(0)
    sim_2_list = torch.zeros(0)
    sim_3_list = torch.zeros(0)
    sim_4_list = torch.zeros(0)
    label_list = torch.zeros(0).type(torch.LongTensor)
    for batch, (data1, data2, data3, data4) in enumerate(
            zip(test_loader_front_d, test_loader_front_ir, test_loader_top_d, test_loader_top_ir)):
        if use_cuda:
            data1[0] = data1[0].cuda()
            data1[1] = data1[1].cuda()
            data2[0] = data2[0].cuda()
            data2[1] = data2[1].cuda()
            data3[0] = data3[0].cuda()
            data3[1] = data3[1].cuda()
            data4[0] = data4[0].cuda()
            data4[1] = data4[1].cuda()

        assert torch.sum(data1[1] == data2[1]) == torch.sum(data2[1] == data3[1]) == torch.sum(data3[1] == data4[1]) == \
               data1[1].size(0)

        out_1 = model_front_d(data1[0])[1].detach()
        out_2 = model_front_ir(data2[0])[1].detach()
        out_3 = model_top_d(data3[0])[1].detach()
        out_4 = model_top_ir(data4[0])[1].detach()

        sim_1 = torch.mm(out_1, normal_vec_front_d.t())
        sim_2 = torch.mm(out_2, normal_vec_front_ir.t())
        sim_3 = torch.mm(out_3, normal_vec_top_d.t())
        sim_4 = torch.mm(out_4, normal_vec_top_ir.t())
        sim = (sim_1 + sim_2 + sim_3 + sim_4) / 4

        sim_list = torch.cat((sim_list, sim.squeeze().cpu()))
        label_list = torch.cat((label_list, data1[1].squeeze().cpu()))
        sim_1_list = torch.cat((sim_1_list, sim_1.squeeze().cpu()))
        sim_2_list = torch.cat((sim_2_list, sim_2.squeeze().cpu()))
        sim_3_list = torch.cat((sim_3_list, sim_3.squeeze().cpu()))
        sim_4_list = torch.cat((sim_4_list, sim_4.squeeze().cpu()))
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')

    np.save(os.path.join(score_folder, 'score_front_d.npy'), sim_1_list.numpy())
    print('score_front_d.npy is saved')
    np.save(os.path.join(score_folder, 'score_front_IR.npy'), sim_2_list.numpy())
    print('score_front_IR.npy is saved')
    np.save(os.path.join(score_folder, 'score_top_d.npy'), sim_3_list.numpy())
    print('score_top_d.npy is saved')
    np.save(os.path.join(score_folder, 'score_top_IR.npy'), sim_4_list.numpy())
    print('score_top_IR.npy is saved')


def classify_val_data(thermal_model, visible_model, model_classify_head, validation_loader, classes_map, args):
    """
    Classification validation function
    ✅ FULLY FIXED for dual-GPU setup
    - Thermal model on GPU 0
    - Visible model on GPU 1
    - Classification head on GPU 0
    """
    total_batch = int(len(validation_loader))
    epoch_acc_test_num = 0.0
    epoch_acc_test_len = 0.0

    for batch, batch_data in enumerate(validation_loader):
        if batch % 100 == 0:
            print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        
        # ✅ CRITICAL FIX 1: Send data to correct GPUs BEFORE any processing
        if args.use_cuda:
            batch_data[0] = batch_data[0].cuda(0)  # thermal data → GPU 0
            batch_data[1] = batch_data[1].cuda(1)  # visible data → GPU 1
        
        # Convert labels
        y_actual = torch.tensor([classes_map[i] for i in batch_data[2]])
        if args.use_cuda:
            y_actual = y_actual.cuda(0)  # labels → GPU 0

        if args.model_type == 'amfcfb':
            thermal_data = batch_data[0]  # Already on GPU 0
            visible_data = batch_data[1]  # Already on GPU 1
            
            # Handle different input shapes
            if thermal_data.dim() == 5:
                # [B, C, T, H, W] -> [B, T, C, H, W]
                thermal_data = thermal_data.permute(0, 2, 1, 3, 4)
                visible_data = visible_data.permute(0, 2, 1, 3, 4)
            elif thermal_data.dim() == 4:
                # [B, T, H, W] -> [B, T, 1, H, W]
                thermal_data = thermal_data.unsqueeze(2)
                visible_data = visible_data.unsqueeze(2)
            else:
                raise ValueError(f"Unexpected thermal_data shape: {thermal_data.shape}")
            
            B, T, C_t, H, W = thermal_data.shape
            _, _, C_v, _, _ = visible_data.shape
            
            if T < 2:
                print(f"⚠️ Skipping validation batch {batch}: T={T} (need at least 2 frames)")
                continue

            thermal_feats_list = []
            visible_feats_list = []

            # Process temporal frames
            for idx_prev in range(T - 1):
                idx_curr = idx_prev + 1

                thermal_prev = thermal_data[:, idx_prev]     # [B, C, H, W] on GPU 0
                thermal_current = thermal_data[:, idx_curr]  # [B, C, H, W] on GPU 0

                visible_prev = visible_data[:, idx_prev]     # [B, C, H, W] on GPU 1
                visible_current = visible_data[:, idx_curr]  # [B, C, H, W] on GPU 1

                # ✅ Forward pass (data already on correct GPU)
                thermal_features = thermal_model(thermal_current, thermal_prev)  # [B, 1536, h, w] on GPU 0
                visible_features = visible_model(visible_current, visible_prev)  # [B, 1536, h, w] on GPU 1

                # Global average pooling
                thermal_vec = F.adaptive_avg_pool2d(thermal_features, (1, 1))  # [B, 1536, 1, 1]
                visible_vec = F.adaptive_avg_pool2d(visible_features, (1, 1))  # [B, 1536, 1, 1]

                thermal_feats_list.append(thermal_vec)
                visible_feats_list.append(visible_vec)

            # Stack and average temporal features
            unnormed_thermal_vec = torch.stack(thermal_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1] on GPU 0
            unnormed_visible_vec = torch.stack(visible_feats_list, dim=1).mean(dim=1)  # [B, 1536, 1, 1] on GPU 1

            # Add temporal dimension for compatibility
            unnormed_thermal_vec = unnormed_thermal_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
            unnormed_visible_vec = unnormed_visible_vec.unsqueeze(2)  # [B, 1536, 1, 1, 1]
            
        elif args.model_type == 'resnet':
            unnormed_thermal_vec = thermal_model(batch_data[0])[0]  # on GPU 0
            unnormed_visible_vec = visible_model(batch_data[1])[0]  # on GPU 1
        else:
            unnormed_thermal_vec = thermal_model(batch_data[0])  # on GPU 0
            unnormed_visible_vec = visible_model(batch_data[1])  # on GPU 1
        
        # ✅ CRITICAL FIX 2: Move visible features to GPU 0 for fusion
        unnormed_visible_vec = unnormed_visible_vec.cuda(0)
        
        # Fusion (all on GPU 0 now)
        fused_latent, normed_fused_latent = generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec)
            
        # Classification (on GPU 0)
        y_predicted = model_classify_head(fused_latent)
        
        # Get predictions
        pred = np.argmax(y_predicted.cpu().data.numpy(), axis=1)
        actual = y_actual.cpu().numpy()
        
        epoch_acc_test_num += (actual == pred).sum().item()
        epoch_acc_test_len += len(actual)
    
    # Calculate test accuracy
    test_acc = epoch_acc_test_num / epoch_acc_test_len
    
    return test_acc


def classify_val_data_entropy(thermal_model, visible_model, model_head, validation_loader, args):
    """
    Classification validation with entropy
    ✅ FIXED for dual-GPU setup
    """
    total_batch = int(len(validation_loader))
    epoch_acc_test_num = 0.0
    epoch_acc_test_len = 0.0

    for batch, batch_data in enumerate(validation_loader):
        print(f'Evaluating: Batch {batch + 1} / {total_batch}')
        
        # ✅ FIXED: Send data to correct GPUs
        if args.use_cuda:
            batch_data[0] = batch_data[0].cuda(0)  # thermal data → GPU 0
            batch_data[1] = batch_data[1].cuda(1)  # visible data → GPU 1
            y_actual = batch_data[2].cuda(0)       # ground truth → GPU 0
        
        unnormed_thermal_vec = thermal_model(batch_data[0])  # on GPU 0
        unnormed_visible_vec = visible_model(batch_data[1])  # on GPU 1
        
        # ✅ CRITICAL: Move visible features to GPU 0
        unnormed_visible_vec = unnormed_visible_vec.cuda(0)
        
        fused_latent, normed_fused_latent = generate_fused_vector2(args, unnormed_thermal_vec, unnormed_visible_vec)    
        y_predicted = model_head(fused_latent)
        
        pred = np.argmax(y_predicted.cpu().data.numpy(), axis=1)
        actual = y_actual.cpu().numpy()
        
        epoch_acc_test_num += (actual == pred).sum().item()
        epoch_acc_test_len += len(actual)
    
    # Calculate test accuracy
    test_acc = epoch_acc_test_num / epoch_acc_test_len
    
    return test_acc


# ============================================================================
# Memory-based anomaly detection functions (keep original)
# ============================================================================

import torch
import torch.nn.functional as F
import numpy as np

def psnr(pred, target, max_val=1.0, eps=1e-8):
    """
    pred, target: [B,3,H,W], giá trị trong [0,1]
    Trả về PSNR từng sample: [B]
    """
    mse = F.mse_loss(pred, target, reduction='none')  # [B,3,H,W]
    mse = mse.view(mse.size(0), -1).mean(dim=1)       # [B]
    psnr = 10 * torch.log10((max_val ** 2) / (mse + eps))
    return psnr  # càng cao càng giống
  

def memory_distance(bottleneck, memory_items):
    """
    bottleneck: [B,C,H',W']
    memory_items: [M,C,1,1]
    Trả về D(q,p) cho từng sample: [B]
    D(q,p) = (1/K) * sum_k ||q_k - p_q||^2  (nearest memory item)
    """
    B, C, H, W = bottleneck.shape
    K = H * W

    queries = bottleneck.view(B, C, K).permute(0, 2, 1)    # [B,K,C]
    memory = memory_items.view(memory_items.size(0), C)    # [M,C]

    queries_norm = F.normalize(queries, p=2, dim=-1)
    memory_norm = F.normalize(memory, p=2, dim=-1)

    sim = torch.einsum('bkc,mc->bkm', queries_norm, memory_norm)  # [B,K,M]

    q_idx = sim.argmax(dim=-1)            # [B,K]
    p_q = memory[q_idx]                   # [B,K,C]

    diff_q = queries - p_q
    dist_q = (diff_q ** 2).sum(dim=-1)    # [B,K]

    D = dist_q.mean(dim=-1)               # [B]
    return D

from sklearn.metrics import roc_auc_score, accuracy_score

@torch.no_grad()
def evaluate_with_anomaly_score(model, dataloader, device, beta=0.6):
    """
    model: AMFCFBMemNet đã train
    dataloader: trả (clip, label)
        - clip: [B,T,C,H,W], T >= 5
        - label: 1 = normal, 0 = abnormal
    Trả về: AUC, accuracy, threshold, các mảng score & label
    """
    model.eval()

    all_scores = []
    all_labels = []

    for clips, labels in dataloader:
        clips = clips.to(device)          # [B,T,C,H,W]
        labels = labels.to(device)
        B, T, C, H, W = clips.shape
        if T < 5:
            continue

        # 4 frame input, 1 frame target
        inputs = clips[:, :4]             # [B,4,C,H,W]
        gt = clips[:, 4]                  # [B,C,H,W]

        pred, aux = model(inputs)         # pred: [B,3,H,W]
        bottleneck = aux['bottleneck']    # [B,C',H',W']
        if isinstance(model, torch.nn.DataParallel):
            memory_items = model.module.memory.memory
        else:
            memory_items = model.memory.memory  # [M,C',1,1]

        # 1) PSNR (càng thấp càng bất thường)
        psnr_val = psnr(pred, gt)         # [B]

        # 2) Memory distance (càng cao càng bất thường)
        D_val = memory_distance(bottleneck, memory_items)  # [B]

        # Lưu tạm raw để chuẩn hóa sau
        all_scores.append(torch.stack([psnr_val, D_val], dim=1).cpu())  # [B,2]
        all_labels.append(labels.cpu())

    if len(all_scores) == 0:
        return None

    all_scores = torch.cat(all_scores, dim=0).numpy()  # [N,2]
    all_labels = torch.cat(all_labels, dim=0).numpy()  # [N]

    psnr_vals = all_scores[:, 0]
    D_vals = all_scores[:, 1]

    # Chuẩn hóa về [0,1]
    psnr_min, psnr_max = psnr_vals.min(), psnr_vals.max()
    D_min, D_max = D_vals.min(), D_vals.max()

    psnr_norm = (psnr_vals - psnr_min) / (psnr_max - psnr_min + 1e-8)
    D_norm = (D_vals - D_min) / (D_max - D_min + 1e-8)

    # PSNR cao → normal, nên anomaly contribution = 1 - psnr_norm
    anomaly_score = (1 - beta) * (1 - psnr_norm) + beta * D_norm  # [N]

    # AUC (higher better)
    auc = roc_auc_score(all_labels, anomaly_score)

    # Chọn threshold theo Youden / đơn giản: median
    thr = np.median(anomaly_score)
    pred_labels = (anomaly_score >= thr).astype(np.int32)  # 1 = abnormal, 0 = normal

    # Lưu ý: label gốc: 1=normal,0=abnormal → đảo lại để tính acc đúng:
    # ground truth abnormal = (label==0)
    gt_abnormal = (all_labels == 0).astype(np.int32)
    acc = accuracy_score(gt_abnormal, pred_labels)

    return {
        'auc': auc,
        'accuracy': acc,
        'threshold': thr,
        'scores': anomaly_score,
        'labels': all_labels
    }
