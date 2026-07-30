# Brain Tumor Classification — MRI Deep Learning

A university deep learning project comparing four model architectures for
classifying brain MRI scans into four categories (tumor types / no tumor),
built and trained on Google Colab (GPU).

## Models compared

| Model | Description | Test Accuracy |
|---|---|---|
| MLP | Fully-connected baseline, ignores spatial structure | ~70% |
| CNN | Custom convolutional architecture, trained from scratch | ~94% |
| Transfer Learning (VGG16) | Pretrained on ImageNet, classifier head only trained | — |
| Fine-Tuning (VGG16) | Pretrained + last conv blocks & classifier unfrozen | ~97.5% (fastest convergence, ~90% val acc in 2 epochs) |

**Key finding:** fine-tuning a pretrained VGG16 achieved the best accuracy
and fastest convergence, benefiting from ImageNet-pretrained low-level
features (edges, textures) while adapting higher-level representations to
the MRI domain. Notably, the custom CNN trained from scratch matched
Fine-Tuning's test accuracy (94%), showing that a well-designed
architecture can close the gap with pretrained models given enough data.

## Approach

- **Data**: brain MRI scans split into train/val/test across 4 classes
- **Preprocessing**: resizing (96×96 for MLP/CNN, 224×224 for VGG16),
  normalization, data augmentation (including horizontal flip — justified
  by the anatomical symmetry of the brain)
- **Training**: Adam optimizer, `ReduceLROnPlateau` scheduler, early
  stopping on validation loss
- **Evaluation**: precision/recall/F1 per class (prioritized over raw
  accuracy, since a false negative — missing a tumor — carries far higher
  clinical cost than a false positive)

## Structure

Single notebook (`brain_tumor_classification.ipynb`) — all outputs
(training curves, prediction visualizations, confusion matrices) are
saved inline, so the notebook renders directly on GitHub with results
visible, no re-execution needed.

## Requirements

Built and run on Google Colab (GPU runtime). To reproduce:
```bash
pip install torch torchvision matplotlib scikit-learn
```
Data is expected under `/content/data/{train,val,test}/<class_name>/`
(Colab-specific paths — adjust for local runs).

## AI Disclosure

AI coding assistance (Claude) was used for a few implementation details:
the `RAMDatasetWrapper` transform argument, automatic `flat_dim`
computation via a dummy forward pass in the CNN, and the `EarlyStopping`
helper class. Model design choices, architecture comparisons, and
analysis are original.
