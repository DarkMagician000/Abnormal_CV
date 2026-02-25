# Contrastive 3D Multimodal Feature Fusion for Abnormal Behavior Recognition in Low-Light Conditions

This repository contains the PyTorch implementation of the research presented in the paper **"Contrastive 3D Multimodal Feature Fusion for Abnormal Behavior Recognition in Low-Light Conditions"**. 

The code is designed to detect abnormal driving behaviors in low-light environments by combining Thermal and Visible modalities (Fused View) through Contrastive Learning representation followed by Binary Classification.

## 1. Dataset Preparation

We evaluate our method on the **Thermal-LLAB** dataset. 
- You can download the dataset from this link: [Insert Link Here]

After getting the dataset, extract the contents and arrange the folder structure as required by the dataloaders (`dataset_single.py` and `dataset_multi.py`). Update the `--root_path` argument in the execution scripts accordingly to point to your dataset directory.

## 2. Installation & Requirements

Ensure you have a working Python environment (preferably Python 3.8+) with PyTorch installed. To install all the required dependencies, run the following command:

```bash
pip install -r requirements.txt
```

*(Note: If `requirements.txt` is not present, the primary dependencies include `torch`, `torchvision`, `numpy`, `scikit-learn`, `tqdm`, and `matplotlib`.)*

## 3. Training Pipeline

The training process is divided into two main stages:
1. **Backbone Training (Contrastive Learning)**
2. **Classification Training (Binary Classification)**

### Step 3.1: Train the Backbone (`main_multi.py`)
First, we train the multimodality feature extractors (Backbones) and the Fusion mechanism using Contrastive Learning representation on the pre-processed normal vs abnormal clips.

```bash
python main_multi.py \
  --root_path ./data/Thermal-LLAB \
  --view fused \
  --model_type resnet \
  --model_depth 18 \
  --batch_size 16 \
  --epochs 100 \
  --learning_rate 0.01
```
*(Adjust parameters like `--model_type` (`resnet`, `r2plus1d`, `amfcfb`), batch size, and learning rate based on your hardware).*

### Step 3.2: Train the Classification Head (`train_classify.py`)
After finding the optimal feature representation via the backbone, use `train_classify.py` to freeze (or fine-tune) the backbone and train a Binary Classifier top-head (Normal=1 vs Abnormal=0).

```bash
python train_classify.py \
  --root_path ./data/Thermal-LLAB \
  --view fused \
  --model_type resnet \
  --model_depth 18 \
  --checkpoint_folder ./save_checkpoints/multi_backbone \
  --thermal_ckpt best_model_resnet_thermal.pth \
  --visible_ckpt best_model_resnet_visible.pth \
  --epochs 50 \
  --learning_rate 0.001
```

## 4. Validation Pipeline

Similarly, evaluating the models is split into analyzing the Backbone representations and the Final Classification results.

### Step 4.1: Backbone Validation (`val_multi.py`)
Use `val_multi.py` to review how well the models separate normal/abnormal vectors primarily relying on the backbone representation (and distance threshold approaches). 

```bash
python val_multi.py \
  --root_path ./data/Thermal-LLAB \
  --view fused \
  --model_type resnet \
  --checkpoint_folder ./save_checkpoints/multi_backbone \
  --thermal_ckpt best_model_resnet_thermal.pth \
  --visible_ckpt best_model_resnet_visible.pth \
  --fusion_ckpt best_model_resnet_fusion.pth
```
This will print out accuracy, score distributions, and detailed thresholding metrics.

### Step 4.2: Classification Validation (`val_classification.py`)
Use `val_classification.py` to review the final binary classification capabilities of the model (Accuracy, Precision, Recall, F1-Score, and Confusion Matrix).

```bash
python val_classification.py \
  --root_path ./data/Thermal-LLAB \
  --view fused \
  --model_type resnet \
  --checkpoint_folder ./save_checkpoints/multi_classifier \
  --resume_path best_classifier.pth \
  --resume_head_path best_head.pth
```

## Citation
If you find this code or research helpful, please consider citing our work:
```bibtex
@article{contrastive3Dmultimodal2024,
  title={Contrastive 3D Multimodal Feature Fusion for Abnormal Behavior Recognition in Low-Light Conditions},
  author={},
  journal={},
  year={2024}
}
```
