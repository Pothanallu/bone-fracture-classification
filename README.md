# Bone Fracture Classification using MobileNetV2

Deep learning model that classifies X-ray images as **Normal** or **Fractured** using transfer learning with MobileNetV2.

## Dataset
[Fracture Detection using X-ray Images (Kaggle)](https://www.kaggle.com/datasets/devbatrax/fracture-detection-using-x-ray-images)

| Split | Total | Normal | Fractured |
|-------|-------|--------|-----------|
| Training | 8,863 | 4,383 | 4,480 |
| Test | 600 | 240 | 360 |
| **Total** | **9,463** | **4,623** | **4,840** |

Format: JPG | Labels: Binary (Normal / Fractured)

## Approach
1. Image preprocessing and augmentation
2. Trained and compared four architectures separately: Simple CNN, VGG16, ResNet50, Inception, and MobileNetV2
3. Selected the best-performing model, **MobileNetV2** (transfer learning from ImageNet)
4. Evaluated on the held-out test set

## Model Comparison
| Model | Accuracy |
|-------|----------|
| Simple CNN | 60% |
| ResNet50 | 56% |
| Inception | 55% |
| VGG16 | 54% |
| **MobileNetV2** | **78%** |

## Results (MobileNetV2)
| Class | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| Normal | 0.89 | 0.73 | 0.80 |
| Fractured | 0.68 | 0.86 | 0.76 |

**Overall accuracy: 78%** (600 test images)

## Limitations
- Moderate accuracy, so this is a learning project and not for clinical use
- Could improve with fine-tuning, more augmentation, and a larger or cleaner dataset

## Tech Stack
Python, TensorFlow/Keras, MobileNetV2, NumPy, Matplotlib, Google Colab

## How to Run
1. Download the dataset from the Kaggle link above
2. Open `bone_fracture_mobilenetv2.ipynb` in Google Colab
3. Mount Google Drive, set the dataset path, and run all cells

## Disclaimer
For educational purposes only. Not a medical diagnostic tool.

## Author
Mahesh Pothan Allu
