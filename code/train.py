import argparse
import logging
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

# Setup logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# Training configurations
DEFAULT_BASE_MODEL = "yolo26m.pt"
DATA_YAML_PATH = "D:\\CountPIG\\porkchop\\code\\merged_dataset\\data.yaml"
DEFAULT_EPOCHS = 150
DEFAULT_BATCH_SIZE = 8
PROJECT_DIR = "models"
RUN_NAME = "pig_detector_yolo26m"

# Determine target computation device
COMPUTE_DEVICE = "0" if torch.cuda.is_available() else "cpu"

def train_model(epochs, batch_size, model_name, device):
    """
    Train a YOLOv11 detection model on the custom livestock dataset.
    Augmentations are customized for top-down camera views.
    """
    logging.info(f"Target compute device: {device}")
    logging.info(f"Base model architecture: {model_name}")
    logging.info(f"Dataset config: {DATA_YAML_PATH}")
    logging.info(f"Total epochs: {epochs}")
    logging.info(f"Batch size: {batch_size}")

    dataset_path = Path("D:\\CountPIG\\porkchop\\code\\merged_dataset")
    for split in ["train", "val"]:
        img_dir = dataset_path / "images" / split
        lbl_dir = dataset_path / "labels" / split
        if not img_dir.exists():
            raise FileNotFoundError(f"Directory {img_dir} not found. Ensure dataset is placed correctly.")
        
        image_count = len(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg")))
        label_count = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
        logging.info(f"Split [{split}]: {image_count} images, {label_count} labels")

    logging.info("Initializing YOLOv11 model and starting training...")
    model = YOLO(model_name)

    # Begin fine-tuning with specific spatial parameters for top-down livestock monitoring
    results = model.train(
        data=DATA_YAML_PATH,
        epochs=epochs,
        imgsz=640,
        batch=batch_size,
        device=device,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,

        # Augmentation hyperparameters optimized for rotation-invariant top-down video feeds
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=180.0,      # Enable complete rotation to accommodate arbitrary orientation of animals
        translate=0.1,
        scale=0.6,          # Accommodates camera mounting height variations
        flipud=0.5,         # Vertical flipping is valid as top-down views have no fixed vertical direction
        fliplr=0.5,         # Horizontal flipping is valid
        mosaic=1.0,         # Combines images to improve occlusion robustness
        mixup=0.15,

        # Convergence tuning parameters
        patience=50,        # Early stopping patience
        optimizer="AdamW",
        cos_lr=True,        # Use cosine learning rate scheduler to prevent gradient oscillations
        lr0=0.001,
        close_mosaic=15,    # Disable mosaic augmentation during final epochs to refine bounding box boundaries
        cls=1.0,            # High classification loss weight to mitigate class imbalance
        label_smoothing=0.05,
        plots=True,
        save_period=10,
    )

    logging.info("Model training completed.")
    
    # Export trained weights to standard deployment path
    try:
        save_dir = Path(results.save_dir)
        best_weights = save_dir / "weights" / "best.pt"
        
        target_weights_dir = Path("models/pig_detector/weights")
        target_weights_dir.mkdir(parents=True, exist_ok=True)
        deployment_weights_path = target_weights_dir / "best.pt"
        
        if best_weights.exists():
            shutil.copy(best_weights, deployment_weights_path)
            logging.info(f"Weights copied to deployment path: {deployment_weights_path.resolve()}")
        else:
            fallback_weights = Path(f"runs/detect/{PROJECT_DIR}/{RUN_NAME}/weights/best.pt")
            if fallback_weights.exists():
                shutil.copy(fallback_weights, deployment_weights_path)
                logging.info(f"Fallback weights copied to deployment path: {deployment_weights_path.resolve()}")
            else:
                logging.warning(f"Could not locate best weights file at standard paths: {best_weights} or {fallback_weights}")
    except Exception as e:
        logging.error(f"Failed to copy model weights file: {e}", exc_info=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv11 Pig Detector")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--model", type=str, default=DEFAULT_BASE_MODEL, help="Base model (e.g. yolov11m.pt)")
    parser.add_argument("--device", type=str, default=COMPUTE_DEVICE, help="Compute device (cpu, 0, 1, etc.)")
    args = parser.parse_args()

    train_model(args.epochs, args.batch, args.model, args.device)
