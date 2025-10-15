#!/usr/bin/env python3
"""
MoGe-2 Single Image Inference with WildCamera Intrinsics

This script runs MoGe-2 on a single image with provided intrinsics from WildCamera.
Called by 2D-3D-Lifting/run_moge2.py

Usage:
    python run_single_with_intrinsics.py --image <path> --intrinsics <path> --output_dir <path>
"""

import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'

import argparse
import numpy as np
import torch
import cv2
from PIL import Image
from pathlib import Path
import sys

# Add MoGe to path
if (_package_root := str(Path(__file__).absolute().parent)) not in sys.path:
    sys.path.insert(0, _package_root)

from moge.model import import_model_class_by_version


def main():
    parser = argparse.ArgumentParser(description='MoGe-2 single image inference with intrinsics')
    parser.add_argument('--image', type=str, required=True, help='Input image path')
    parser.add_argument('--intrinsics', type=str, required=True, help='Intrinsics .npy file from WildCamera')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--model_version', type=str, default='v2', choices=['v1', 'v2'], help='Model version')
    parser.add_argument('--model_name', type=str, default='Ruicheng/moge-2-vitl', help='HuggingFace model name')
    parser.add_argument('--resolution_level', type=int, default=9, help='Resolution level (0-9)')
    args = parser.parse_args()

    # Load intrinsics from WildCamera
    intrinsics = np.load(args.intrinsics)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    # Load image and convert to tensor (following MoGe's infer.py)
    image_np = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    height, width = image_np.shape[:2]
    image_tensor = torch.tensor(image_np / 255, dtype=torch.float32, device='cuda').permute(2, 0, 1)

    # Calculate FOV from intrinsics
    fov_x = 2 * np.arctan(width / (2 * fx)) * 180 / np.pi
    print(f"Image size: {width}x{height}")
    print(f"WildCamera intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print(f"Calculated FOV: {fov_x:.2f}°")

    # Load MoGe model
    print(f"\nLoading MoGe {args.model_version} from {args.model_name}...")
    MoGeModel = import_model_class_by_version(args.model_version)
    model = MoGeModel.from_pretrained(args.model_name).to('cuda').eval()
    print("Model loaded")

    # Run inference
    print(f"\nRunning MoGe-{args.model_version} inference...")
    print(f"  Resolution level: {args.resolution_level}")
    print(f"  FOV hint: {fov_x:.2f}°")

    output = model.infer(
        image_tensor,  # Use tensor, not PIL Image
        resolution_level=args.resolution_level,
        apply_mask=True,
        fov_x=fov_x  # Use FOV from WildCamera intrinsics
    )

    print("Inference complete")

    # Extract outputs and convert to numpy
    points = output['points'].cpu().numpy()  # (H, W, 3)
    depth = output['depth'].cpu().numpy()    # (H, W)
    mask = output['mask'].cpu().numpy()      # (H, W)
    pred_intrinsics = output['intrinsics'].cpu().numpy()  # (3, 3)
    
    print(f"\nOutput shapes:")
    print(f"  Points: {points.shape}")
    print(f"  Depth: {depth.shape}")
    print(f"  Mask: {mask.shape}")
    print(f"  Predicted intrinsics: fx={pred_intrinsics[0,0]:.1f}, fy={pred_intrinsics[1,1]:.1f}")

    # Save outputs
    output_dir = Path(args.output_dir)
    (output_dir / 'depth').mkdir(parents=True, exist_ok=True)
    (output_dir / 'mask').mkdir(parents=True, exist_ok=True)
    (output_dir / 'intrinsics').mkdir(parents=True, exist_ok=True)
    (output_dir / 'points').mkdir(parents=True, exist_ok=True)

    image_name = Path(args.image).stem
    
    # Save as numpy arrays for 2D-3D-Lifting to read
    np.save(output_dir / 'depth' / f'{image_name}.npy', depth)
    np.save(output_dir / 'mask' / f'{image_name}.npy', mask)
    np.save(output_dir / 'intrinsics' / f'{image_name}.npy', pred_intrinsics)
    np.save(output_dir / 'points' / f'{image_name}.npy', points)
    
    print(f"\nOutputs saved to {output_dir}")
    print(f"  depth: {output_dir / 'depth' / f'{image_name}.npy'}")
    print(f"  mask: {output_dir / 'mask' / f'{image_name}.npy'}")
    print(f"  intrinsics: {output_dir / 'intrinsics' / f'{image_name}.npy'}")
    print(f"  points: {output_dir / 'points' / f'{image_name}.npy'}")


if __name__ == '__main__':
    main()

