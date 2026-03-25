"""
Download Fire Detection Dataset from Kaggle
Dataset: DeepQuestAI/Fire-Detection (recommended)
Alternative: phylake1337/fire-dataset
"""

import os
import subprocess
import sys
import zipfile

# ─── Option 1: Download via kaggle CLI ────────────────────────────────────────
def download_kaggle(dataset="DeepQuestAI/Fire-Detection", output_dir="../dataset"):
    """
    Prerequisites:
    1. pip install kaggle
    2. Get API token from kaggle.com > Account > Create API Token
    3. Place kaggle.json in ~/.kaggle/kaggle.json
    """
    print(f"Downloading dataset: {dataset}")
    os.makedirs(output_dir, exist_ok=True)
    
    result = subprocess.run(
        ['kaggle', 'datasets', 'download', '-d', dataset, '-p', output_dir, '--unzip'],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        print("✅ Dataset downloaded successfully!")
        print(result.stdout)
    else:
        print("❌ Error:", result.stderr)
        print("→ Try manual download below")

# ─── Option 2: Manual structure setup ─────────────────────────────────────────
def setup_manual_structure(base_dir="../dataset"):
    """
    If you download the dataset manually from Kaggle,
    organize it in this structure:
    
    dataset/
    ├── train/
    │   ├── fire/          ← fire images
    │   ├── non_fire/      ← normal images
    │   └── smoke/         ← smoke images (optional)
    ├── test/
    │   ├── fire/
    │   ├── non_fire/
    │   └── smoke/
    └── valid/
        ├── fire/
        ├── non_fire/
        └── smoke/
    """
    for split in ['train', 'test', 'valid']:
        for cls in ['fire', 'non_fire', 'smoke']:
            path = os.path.join(base_dir, split, cls)
            os.makedirs(path, exist_ok=True)
    
    print("✅ Dataset folder structure created!")
    print(f"→ Place your images in: {os.path.abspath(base_dir)}")
    print("\nRecommended Kaggle datasets:")
    print("  1. https://www.kaggle.com/datasets/deepquestai/fire-detection")
    print("  2. https://www.kaggle.com/datasets/phylake1337/fire-dataset")
    print("  3. https://www.kaggle.com/datasets/kutaykutlu/forest-fire")

# ─── Option 3: Download dataset stats ─────────────────────────────────────────
def print_dataset_info(base_dir="../dataset"):
    total = 0
    for root, dirs, files in os.walk(base_dir):
        imgs = [f for f in files if f.lower().endswith(('.jpg','.jpeg','.png','.webp'))]
        if imgs:
            rel = os.path.relpath(root, base_dir)
            print(f"  {rel}: {len(imgs)} images")
            total += len(imgs)
    print(f"\nTotal images: {total}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true', help='Download from Kaggle')
    parser.add_argument('--dataset', default='DeepQuestAI/Fire-Detection')
    parser.add_argument('--setup', action='store_true', help='Setup folder structure')
    parser.add_argument('--info', action='store_true', help='Print dataset stats')
    args = parser.parse_args()

    if args.download:
        download_kaggle(args.dataset)
    elif args.setup:
        setup_manual_structure()
    elif args.info:
        print_dataset_info()
    else:
        setup_manual_structure()
        print("\nThen run: python download_dataset.py --download")
