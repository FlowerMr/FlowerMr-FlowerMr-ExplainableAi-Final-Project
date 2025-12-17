
# XAI-Fair-SkinLesion-Classification

This repository contains the necessary steps and code to implement a deep learning model for skin lesion classification, explicitly focusing on **Explainability (XAI)** and **Fairness** across different skin tones, categorized by the Fitzpatrick Skin Type (FST) scale.

## 🎯 Project Goals

The primary objective is to develop a robust deep learning classifier (EfficientNet-B0) that not only achieves high diagnostic accuracy but also maintains equitable performance across protected groups (FST 1-2 for light skin vs. FST 5-6 for dark skin) and provides reliable explanations for its predictions.

## ✨ Key Features and Techniques

*   **Classification Model:** **EfficientNet-B0** utilized with transfer learning, initially freezing the backbone and training only the classifier layer. The model was later fine-tuned on the later blocks, specifically `blocks.15` and the `fc` layer.
*   **Data Management:** The project uses data from the **HAM10000** dataset, augmented with **Fitzpatrick17k** metadata to assign FST labels,. The fairness analysis and debiasing are demonstrated on the **DDI (Diverse Dermatology Images)** dataset,.
*   **Data Splitting:** A crucial **Patient-Level Split** method was used to separate the data into Train (7991 images / 5976 patients), Validation (1025 images / 747 patients), and Test sets (999 images / 747 patients), preventing leakage based on patient identity,.
*   **Fairness & Debiasing:**
    *   Fairness is assessed across skin tone groups (e.g., FST 12, 34, 56),.
    *   Fairness metric used is **Equalized Odds** (based on True Positive Rate differences),.
    *   **Sample Reweighting** was implemented using a `WeightedRandomSampler` on the training data to mitigate bias toward overrepresented groups,,.
*   **Explainable AI (XAI):**
    *   **Grad-CAM** is used to generate heatmaps highlighting the regions critical for the model's prediction.
    *   **Integrated Gradients (IG)** is used as a higher-fidelity XAI method, enabling comparison with Grad-CAM,. (Note: SHAP was included in the initial setup but skipped due to Out-of-Memory (OOM) errors),.
*   **Trust Score Metric:** A composite metric combining **Accuracy**, **Equalized Odds**, and **Explainability** (measured by the mean Intersection over Union (IoU) between Grad-CAM and Integrated Gradients maps),,.

## 🛠️ Installation and Setup

The project relies heavily on PyTorch and various external libraries for deep learning, XAI, and fairness assessment.

```bash
# Core libraries, including PyTorch, EfficientNet, MLflow, Captum
!pip install -q \
    torch torchvision torchaudio \
    efficientnet_pytorch \
    captum \
    scikit-learn pandas numpy matplotlib seaborn \
    mlflow opendatasets tqdm segmentation-models-pytorch 

# Install Grad-CAM directly from the source repository for compatibility
!pip install -q git+https://github.com/jacobgil/pytorch-grad-cam.git
```
The initial setup process also involves creating dedicated directories for data, checkpoints, results, and XAI outputs, and initializing MLflow tracking.

## 📂 Project Stages Overview

The project follows a modular structure, implemented across several distinct stages (as reflected in the Colab notebooks):

| Stage | Description | Key Outputs |
| :--- | :--- | :--- |
| **Stage 1** | Initial setup, library installation, Google Drive connection, and MLflow initialization,. | `requirements.txt`, `backup_stage_1.pkl`,. |
| **Stage 2-3** | Data loading (HAM10000), metadata merging (Fitzpatrick17k), cleaning, and **Patient-Level Splitting** into Train/Val/Test,. | `train.csv`, `test.csv`, `df_full.csv`. |
| **Stage 4** | Custom `Dataset` definition, augmentation, and implementation of **Weighted Random Sampler** for class imbalance,. | `class_map.pkl`, DataLoaders. |
| **Stage 5-6** | EfficientNet-B0 initialization (pretrained weights), freezing the backbone, training the classification head using Cross-Entropy Loss and Early Stopping,,. | `efficientnet_b0_best.pth`. |
| **Stage 7** | Fine-tuning of the final layers (`blocks.15` and `fc`) and final evaluation on the Test Set,. | `efficientnet_b0_finetuned.pth`, `test_results.pkl`. |
| **Stage 8 / XAI** | Generation and visualization of **Grad-CAM** heatmaps for correct and incorrect samples,. | Grad-CAM visualizations. |
| **Advanced/Fairness**| Implementing **Integrated Gradients (IG)**, applying Sample Reweighting/Debiasing, and calculating the final combined metrics (Equalized Odds, IoU, Trust Score),. | `ddi_debiased_final_model.pth`. |

## 📊 Final Results (Debiased Model on DDI Validation Set)

The final performance evaluation, particularly focusing on the model trained with "Smart Debiasing" (Reweighting + Validation/Early Stopping) on the DDI dataset, demonstrated improved fairness,.

| Metric | Value (HAM10000 Fine-tuned) | Value (DDI Debiased/Final) |
| :--- | :--- | :--- |
| **Test Accuracy (Macro)** | 0.4114 | **0.947** (Avg. across FST groups) |
| **AUC-macro** | 0.8592 | N/A (Binary classification in DDI) |
| **Equalized Odds** | N/A | **0.933** |
| **IoU (IG vs Grad-CAM)** | N/A | **0.598** |
| **Trust Score** | N/A | **0.529** |

The high final **Trust Score (0.529)** indicates a good balance between the model's high accuracy, achieved fairness (Equalized Odds 0.933), and the consistency of its explanations (IoU 0.598),.
```
