# PanNuke Nuclei Segmentation with DINO Self-Supervision

This project implements a deep learning pipeline for nuclei segmentation and classification on the [PanNuke dataset](https://jgamper.github.io/PanNukeDataset/). It leverages **DINO (Self-distillation with no labels)** to pre-train a Vision Transformer (ViT) backbone on histopathology images, followed by a segmentation task using a TransUNet-inspired architecture.

## 🌟 Key Features

*   **End-to-End Pipeline**: Automated workflow from data preprocessing to inference.
*   **Self-Supervised Learning**: Uses DINO to learn robust feature representations from unlabeled histopathology patches.
*   **Advanced Segmentation**: Fine-tunes a segmentation model (TransUNet) using the pre-trained ViT backbone.
*   **Efficient Data Handling**: Uses memory mapping (`numpy.memmap`) to handle large datasets without overloading RAM.
*   **Visualization**: Built-in tools to generate overlay visualizations of predictions vs. ground truth.

## 🛠️ Installation

1.  **Clone the repository**
    ```bash
    git clone <repository_url>
    cd pannuke_project
    ```

2.  **Install dependencies**
    ```bash
    pip install -r requirements.txt
    ```

    **Requirements:**
    *   Python 3.8+
    *   PyTorch >= 1.9.0
    *   torchvision
    *   timm
    *   albumentations
    *   opencv-python
    *   scikit-learn
    *   matplotlib

## 📂 Dataset Preparation

1.  Download the **PanNuke Dataset** (Fold 1, 2, 3).
2.  Organize the data in the `data/pannuke` directory as follows:
    ```
    data/pannuke/
    ├── Fold 1/
    │   ├── images.npy
    │   ├── masks.npy
    │   └── types.npy
    ├── Fold 2/
    └── Fold 3/
    ```
3.  The pipeline will automatically merge and split these into `train` and `test` sets.

## 🚀 Usage

The project is controlled by a single main script that handles the entire workflow.

### Run the Pipeline

```bash
python main_pipeline_fixed_dino_guard.py
```

You will be prompted to select a mode:

1.  **Train DINO (train)**:
    *   Extracts patches from the dataset.
    *   Runs DINO self-supervised pre-training.
    *   Trains the segmentation head.
    *   Evaluates and visualizes results.

2.  **Finetune with Official Weights (finetune)**:
    *   Downloads/Uses official DINO ViT-Small weights.
    *   Fine-tunes the segmentation model on your data.

3.  **Inference (inference)**:
    *   Uses an existing checkpoint to generate predictions and visualizations.

### Visualization Only

If you want to generate visualizations for existing predictions:

```bash
python visualize_predictions.py --split test --num_samples 20
```

## 📁 Project Structure

```
.
├── main_pipeline_fixed_dino_guard.py  # Main entry point
├── visualize_predictions.py           # Visualization utility
├── requirements.txt                   # Dependencies
├── data/                              # Dataset directory
├── dino/                              # DINO algorithm implementation
├── segmentor/                         # Segmentation model & training
│   ├── train_segmentor.py
│   ├── predict_segmentor.py
│   └── transunet.py                   # Model architecture
├── preprocess/                        # Data loading & processing
└── checkpoints/                       # Saved models
```

## 📊 Results

The pipeline generates:
*   **Metrics**: IoU and Dice scores for Background and Cells.
*   **Visualizations**: Saved in `visualizations/` folder, showing:
    *   Original Image
    *   Ground Truth Mask
    *   Predicted Mask
    *   Overlays for easy comparison

## 📝 License

[Your License Here]
