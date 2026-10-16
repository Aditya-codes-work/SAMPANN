# ============================================================
# SAMPANN - MODULE 1
# Food Waste Detection using YOLOv8
# VS Code / local-machine version (Colab-specific code removed)
#
# Run from a terminal, e.g.:
#   python train_sampann.py --dataset "C:\path\to\dataset.zip"
#   python train_sampann.py --dataset "C:\path\to\dataset.zip" --remove-class food-images --visualize
#
# First-time setup (run once in your terminal, not in the script):
#   pip install -r requirements.txt
# ============================================================

import os
import cv2
import yaml
import glob
import random
import shutil
import zipfile
import argparse
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

warnings.filterwarnings("ignore")


# ============================================================
# STEP 0 : Environment setup
# ============================================================

def setup_environment(root="."):
    """Create the project folder and report GPU availability."""
    project_dir = os.path.join(root, "SAMPANN")

    if os.path.exists(project_dir):
        shutil.rmtree(project_dir)
    os.makedirs(project_dir)

    print("\nProject Folder Created:")
    print(project_dir)

    print("\n==============================")
    print("GPU INFORMATION")
    print("==============================")
    print("CUDA Available :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU :", torch.cuda.get_device_name(0))
    else:
        print("Running on CPU")

    print("\nEnvironment Ready!")
    return project_dir


# ============================================================
# STEP 1 : Extract dataset and locate data.yaml
# (replaces google.colab files.upload())
# ============================================================

def extract_dataset(zip_path, project_dir):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Dataset zip not found: {zip_path}")

    dataset_dir = os.path.join(project_dir, "dataset")
    if os.path.exists(dataset_dir):
        shutil.rmtree(dataset_dir)
    os.makedirs(dataset_dir)

    print("\nExtracting Dataset...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(dataset_dir)
    print("Dataset Extracted Successfully!")

    yaml_path = None
    for root, dirs, files_list in os.walk(dataset_dir):
        if "data.yaml" in files_list:
            yaml_path = os.path.join(root, "data.yaml")
            break

    if yaml_path is None:
        raise FileNotFoundError("data.yaml NOT FOUND inside the extracted dataset")

    print("\nYAML FOUND")
    print(yaml_path)

    return yaml_path


def load_class_names(yaml_path):
    with open(yaml_path, "r") as f:
        yaml_data = yaml.safe_load(f)

    dataset_root = os.path.dirname(yaml_path)

    names = yaml_data["names"]
    if isinstance(names, list):
        class_names = names
    else:
        class_names = [names[k] for k in sorted(names.keys())]

    print("\n" + "=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)
    print("Number of Classes :", len(class_names))
    print()
    for i, name in enumerate(class_names):
        print(f"{i} ---> {name}")
    print("=" * 70)

    return dataset_root, class_names


# ============================================================
# STEP 2 : Dataset audit (folder structure + counts)
# ============================================================

def count_files(folder, extensions):
    if not os.path.exists(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.lower().endswith(extensions)])


def audit_dataset(dataset_root):
    required_folders = [
        "train/images", "train/labels",
        "valid/images", "valid/labels",
        "test/images", "test/labels",
    ]

    print("\nChecking Folder Structure...\n")
    for folder in required_folders:
        full = os.path.join(dataset_root, folder)
        print(("✅ " if os.path.exists(full) else "❌ ") + folder)
    print("\nFolder Check Completed")

    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    for split in ["train", "valid", "test"]:
        image_dir = os.path.join(dataset_root, split, "images")
        label_dir = os.path.join(dataset_root, split, "labels")

        image_count = count_files(image_dir, (".jpg", ".jpeg", ".png"))
        label_count = count_files(label_dir, (".txt",))

        if image_count == 0 and label_count == 0:
            continue

        print(f"\n{split.upper()}")
        print("Images :", image_count)
        print("Labels :", label_count)

    print("\nDataset Summary Completed")


# ============================================================
# STEP 3 : Dataset health check
# ============================================================

def health_check(dataset_root, class_names):
    print("=" * 80)
    print("DATASET HEALTH CHECK")
    print("=" * 80)

    class_counter = Counter()
    missing_labels = []
    missing_images = []
    empty_labels = []
    corrupted_images = []
    invalid_class_ids = []

    for split in ["train", "valid", "test"]:
        print(f"\nChecking {split.upper()}")

        image_dir = os.path.join(dataset_root, split, "images")
        label_dir = os.path.join(dataset_root, split, "labels")

        if not os.path.exists(image_dir):
            continue

        images = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            images.extend(glob.glob(os.path.join(image_dir, ext)))

        for image_path in images:
            image_name = Path(image_path).stem
            label_path = os.path.join(label_dir, image_name + ".txt")

            if not os.path.exists(label_path):
                missing_labels.append(image_name)
                continue

            img = cv2.imread(image_path)
            if img is None:
                corrupted_images.append(image_name)

            with open(label_path, "r") as f:
                lines = f.readlines()

            if len(lines) == 0:
                empty_labels.append(image_name)

            for line in lines:
                values = line.strip().split()
                if len(values) == 0:
                    continue
                try:
                    cls = int(values[0])
                except ValueError:
                    continue

                class_counter[cls] += 1
                if cls >= len(class_names):
                    invalid_class_ids.append((image_name, cls))

        if os.path.exists(label_dir):
            for txt in os.listdir(label_dir):
                if not txt.endswith(".txt"):
                    continue
                image_name = txt.replace(".txt", "")
                found = any(
                    os.path.exists(os.path.join(image_dir, image_name + ext))
                    for ext in [".jpg", ".jpeg", ".png"]
                )
                if not found:
                    missing_images.append(image_name)

    print("\n" + "=" * 80)
    print("HEALTH REPORT")
    print("=" * 80)
    print("Missing Labels      :", len(missing_labels))
    print("Missing Images      :", len(missing_images))
    print("Empty Labels        :", len(empty_labels))
    print("Corrupted Images    :", len(corrupted_images))
    print("Invalid Class IDs   :", len(invalid_class_ids))
    print("=" * 80)

    print("\nCLASS DISTRIBUTION\n")
    for cls, n in sorted(class_counter.items()):
        print(f"{cls} --> {class_names[cls]} : {n}")

    errors = (
        len(missing_labels) + len(missing_images)
        + len(empty_labels) + len(corrupted_images)
        + len(invalid_class_ids)
    )
    score = max(0, 100 - errors)

    print("\n" + "=" * 80)
    print(f"DATASET HEALTH SCORE : {score}/100")
    print("=" * 80)

    for label, items in [
        ("First Missing Labels", missing_labels),
        ("First Missing Images", missing_images),
        ("Corrupted Images", corrupted_images),
        ("Invalid Class IDs", invalid_class_ids),
    ]:
        if items:
            print(f"\n{label}")
            print(items[:10])

    print("\nHEALTH CHECK COMPLETED")


# ============================================================
# STEP 4 : Visualize random annotated images
# (saved to disk in addition to plt.show(), since a plain
#  script blocks on plt.show() until the window is closed)
# ============================================================

def visualize_samples(dataset_root, class_names, project_dir):
    print("=" * 70)
    print("VISUALIZING RANDOM ANNOTATED IMAGES")
    print("=" * 70)

    colors = {i: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
              for i in range(len(class_names))}

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        image_paths.extend(glob.glob(os.path.join(dataset_root, "train", "images", ext)))

    print(f"Total Train Images : {len(image_paths)}")
    if not image_paths:
        print("No training images found, skipping visualization.")
        return

    samples = random.sample(image_paths, min(9, len(image_paths)))

    plt.figure(figsize=(18, 18))

    for idx, image_path in enumerate(samples):
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape

        label_path = os.path.join(dataset_root, "train", "labels", Path(image_path).stem + ".txt")

        if os.path.exists(label_path):
            with open(label_path) as f:
                lines = f.readlines()

            for line in lines:
                vals = line.strip().split()
                if len(vals) < 5:
                    continue

                cls = int(vals[0])
                x = float(vals[1]) * w
                y = float(vals[2]) * h
                bw = float(vals[3]) * w
                bh = float(vals[4]) * h

                x1, y1 = int(x - bw / 2), int(y - bh / 2)
                x2, y2 = int(x + bw / 2), int(y + bh / 2)

                cv2.rectangle(img, (x1, y1), (x2, y2), colors[cls], 2)
                cv2.putText(img, class_names[cls], (x1, max(25, y1)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[cls], 2)

        plt.subplot(3, 3, idx + 1)
        plt.imshow(img)
        plt.axis("off")

    plt.tight_layout()

    out_path = os.path.join(project_dir, "sample_visualization.png")
    plt.savefig(out_path)
    print(f"\nSaved visualization to: {out_path}")
    plt.show()

    print("\nVisualization Complete!")


# ============================================================
# STEP 5 : Dataset cleaner — remove an unwanted class
# ============================================================

def clean_dataset(dataset_root, class_names, project_dir, remove_class):
    print("=" * 80)
    print("DATASET CLEANER")
    print("=" * 80)

    clean_root = os.path.join(project_dir, "dataset_clean")
    if os.path.exists(clean_root):
        shutil.rmtree(clean_root)
    shutil.copytree(dataset_root, clean_root)
    print("Dataset copied successfully.")

    if remove_class not in class_names:
        print(f"\nClass '{remove_class}' not found. Nothing will be removed.")
        return clean_root

    remove_id = class_names.index(remove_class)
    print(f"\nRemoving Class : {remove_class}")
    print(f"Class ID       : {remove_id}")

    files_modified = 0
    annotations_removed = 0
    images_deleted = 0

    for split in ["train", "valid", "test"]:
        label_dir = os.path.join(clean_root, split, "labels")
        image_dir = os.path.join(clean_root, split, "images")

        if not os.path.exists(label_dir):
            continue

        for txt in os.listdir(label_dir):
            if not txt.endswith(".txt"):
                continue

            label_path = os.path.join(label_dir, txt)
            with open(label_path, "r") as f:
                lines = f.readlines()

            new_lines = []
            removed = False

            for line in lines:
                values = line.strip().split()
                if len(values) == 0:
                    continue

                cls = int(values[0])
                if cls == remove_id:
                    annotations_removed += 1
                    removed = True
                    continue

                new_lines.append(line)

            if removed:
                files_modified += 1
                with open(label_path, "w") as f:
                    f.writelines(new_lines)

            if len(new_lines) == 0:
                image_name = Path(txt).stem
                deleted = False
                for ext in [".jpg", ".jpeg", ".png"]:
                    img_path = os.path.join(image_dir, image_name + ext)
                    if os.path.exists(img_path):
                        os.remove(img_path)
                        deleted = True
                os.remove(label_path)
                if deleted:
                    images_deleted += 1

    print("\n" + "=" * 80)
    print("CLEANING REPORT")
    print("=" * 80)
    print(f"Files Modified          : {files_modified}")
    print(f"Annotations Removed     : {annotations_removed}")
    print(f"Images Deleted          : {images_deleted}")
    print("\nOriginal Dataset :", dataset_root)
    print("Clean Dataset :", clean_root)
    print("\nDataset Cleaning Completed Successfully!")

    return clean_root


# ============================================================
# STEP 6 : YOLOv8 training
# ============================================================

def train_model(clean_root, project_dir, epochs, batch):
    print("=" * 80)
    print("YOLOv8 TRAINING")
    print("=" * 80)

    clean_yaml = os.path.join(clean_root, "data.yaml")
    print("Dataset YAML:", clean_yaml)

    with open(clean_yaml, "r") as f:
        data = yaml.safe_load(f)

    print("\nClasses:", data["names"])
    print("Number of Classes:", len(data["names"]))

    print("\nLoading YOLOv8s...")
    model = YOLO("yolov8s.pt")
    print("Model Loaded Successfully!")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"\nTraining on device: {device}")

    results = model.train(
        data=clean_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        workers=2,
        project=project_dir,
        name="YOLOv8_FoodDetection",
        exist_ok=True,
        save=True,
        optimizer="AdamW",
        lr0=0.001,
        patience=20,
        cos_lr=True,
        mosaic=1.0,
        mixup=0.15,
        fliplr=0.5,
        flipud=0.0,
        scale=0.40,
        degrees=7,
        translate=0.10,
        shear=0.0,
        hsv_h=0.02,
        hsv_s=0.70,
        hsv_v=0.40,
        copy_paste=0.20,
        pretrained=True,
        verbose=True,
    )

    print("\nTraining Finished Successfully!")

    best_model = os.path.join(project_dir, "YOLOv8_FoodDetection", "weights", "best.pt")
    print("\nBest Model Saved At:")
    print(best_model)

    return results, best_model


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SAMPANN Module 1 - Food Waste Detection (YOLOv8)")
    parser.add_argument("--dataset", required=True, help="Path to the dataset .zip file")
    parser.add_argument("--root", default=".", help="Root folder to create the SAMPANN project in")
    parser.add_argument("--remove-class", default="food-images",
                         help="Class name to remove from the dataset before training")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--visualize", action="store_true", help="Show/save a sample of annotated images")
    parser.add_argument("--skip-training", action="store_true", help="Run audit/clean steps only, skip training")
    args = parser.parse_args()

    project_dir = setup_environment(args.root)
    yaml_path = extract_dataset(args.dataset, project_dir)
    dataset_root, class_names = load_class_names(yaml_path)

    audit_dataset(dataset_root)
    health_check(dataset_root, class_names)

    if args.visualize:
        visualize_samples(dataset_root, class_names, project_dir)

    clean_root = clean_dataset(dataset_root, class_names, project_dir, args.remove_class)

    if not args.skip_training:
        train_model(clean_root, project_dir, args.epochs, args.batch)
    else:
        print("\n--skip-training set, finishing here.")


if __name__ == "__main__":
    main()
