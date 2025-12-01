# Pet Image Classification with CNNs and Transfer Learning

This repository contains a three-phase project on image classification using convolutional neural networks (CNNs).  
The work starts from a simple CNN on CIFAR-10 and progresses toward custom CNNs and transfer learning on the Oxford-IIIT Pet dataset.

Project completed as part of the **Computational Intelligence** course.

---

## Project Overview

The project is organized into three main phases:

### Phase 1 — CNN on CIFAR-10 (`phase1_cifar10_cnn/`)
- Trains a basic convolutional neural network on the **CIFAR-10** dataset (10 object classes).
- Experiments with different training durations (e.g., 50 vs. 200 epochs).
- Compares training/validation accuracy and overfitting behavior.

### Phase 2 — Custom CNN on Oxford-IIIT Pet (`phase2_pets_custom_cnn/` + `src/` + `annotations/` + `metadata/`)
- Uses the **Oxford-IIIT Pet** dataset (37 classes of cats and dogs).
- Builds a custom PyTorch CNN model for pet breed classification.
- Includes:
  - Dataset preparation and augmentation notebooks.
  - Train/validation/test splits stored in `annotations_train_B2.csv`, `annotations_valid_B2.csv`, and `annotations_test_B2.csv`.
  - Helper files like `image_list_orig.txt` and `avoid_trimaps.txt` under `metadata/`.
- Training code for the custom CNN is implemented in `src/phase2-training.py`.

### Phase 3 — Transfer Learning on Oxford-IIIT Pet (`phase3_pets_transfer_learning/`)
- Applies **transfer learning** using pre-trained CNN architectures:
  - ResNet50
  - MobileNetV2
  - InceptionV3
- Fine-tunes the models on the Oxford-IIIT Pet dataset.
- Compares performance (accuracy and loss curves) across the different backbones.
