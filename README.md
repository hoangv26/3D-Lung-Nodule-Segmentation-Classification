# End-to-End 3D Deep Learning System for Early Lung Nodule Segmentation and Malignancy Classification

Early detection and accurate risk assessment of pulmonary nodules are critical for improving lung cancer survival rates. This project develops a comprehensive 3D Computer-Aided Diagnosis (CADx) pipeline using PyTorch and MONAI on the LIDC-IDRI chest CT dataset to assist radiologists in screening early-stage lesions.

## Core Workflow
* **Medical Image Preprocessing:** Standardize 3D voxel spacing, apply Hounsfield Unit (HU) lung windowing (-1000 to 400 HU), and extract lung parenchyma masks to remove background noise.
* **3D Nodule Detection & Segmentation:** Utilize a 3D U-Net / nnU-Net architecture to localize small pulmonary nodules and segment their exact 3D boundaries to compute lesion volume.
* **Malignancy Classification:** Implement a 3D DenseNet-121 classifier to analyze nodule morphology and distinguish between benign and malignant lesions while minimizing false positives.
* **Evaluation:** Validate performance using clinical metrics including Sensitivity, Dice Similarity Coefficient (DSC), and AUC-ROC.
