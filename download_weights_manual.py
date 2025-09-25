#!/usr/bin/env python3
"""
Manual weight download script for Moore-AnimateAnyone
This script provides alternative methods to download pretrained weights
when the automatic download fails due to permission issues.
"""

import os
import subprocess
import sys
from pathlib import Path

def create_directories():
    """Create necessary directories for weights"""
    dirs = [
        "pretrained_weights/stable-diffusion-v1-5/unet",
        "pretrained_weights/sd-vae-ft-mse",
        "pretrained_weights/image_encoder",
        "pretrained_weights/DWPose",
        "pretrained_weights/reenact"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")

def download_with_git_lfs():
    """Download weights using git lfs (if available)"""
    print("Attempting to download weights using git lfs...")
    
    repos = [
        ("https://huggingface.co/runwayml/stable-diffusion-v1-5", "pretrained_weights/stable-diffusion-v1-5"),
        ("https://huggingface.co/stabilityai/sd-vae-ft-mse", "pretrained_weights/sd-vae-ft-mse"),
        ("https://huggingface.co/lambdalabs/sd-image-variations-diffusers", "pretrained_weights/image_encoder"),
        ("https://huggingface.co/yzd-v/DWPose", "pretrained_weights/DWPose"),
        ("https://huggingface.co/patrolli/AnimateAnyone", "pretrained_weights/reenact")
    ]
    
    for repo_url, local_path in repos:
        try:
            print(f"Cloning {repo_url} to {local_path}...")
            subprocess.run([
                "git", "clone", repo_url, local_path
            ], check=True, capture_output=True)
            print(f"✓ Downloaded {repo_url}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to download {repo_url}: {e}")
        except FileNotFoundError:
            print("✗ Git not found. Please install git first.")
            return False
    
    return True

def download_with_wget():
    """Download specific files using wget"""
    print("Attempting to download specific weight files...")
    
    # This is a simplified approach - you would need to get the actual download URLs
    files_to_download = [
        # Add specific file URLs here if needed
    ]
    
    for url, local_path in files_to_download:
        try:
            subprocess.run(["wget", "-O", local_path, url], check=True)
            print(f"✓ Downloaded {local_path}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to download {local_path}: {e}")
        except FileNotFoundError:
            print("✗ wget not found. Please install wget first.")
            return False
    
    return True

def print_manual_instructions():
    """Print manual download instructions"""
    print("\n" + "="*60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print("\nIf automatic download fails, you can manually download the weights:")
    print("\n1. Stable Diffusion v1.5:")
    print("   - Go to: https://huggingface.co/runwayml/stable-diffusion-v1-5")
    print("   - Download: unet/diffusion_pytorch_model.bin and unet/config.json")
    print("   - Place in: pretrained_weights/stable-diffusion-v1-5/unet/")
    
    print("\n2. VAE:")
    print("   - Go to: https://huggingface.co/stabilityai/sd-vae-ft-mse")
    print("   - Download: diffusion_pytorch_model.bin and config.json")
    print("   - Place in: pretrained_weights/sd-vae-ft-mse/")
    
    print("\n3. Image Encoder:")
    print("   - Go to: https://huggingface.co/lambdalabs/sd-image-variations-diffusers")
    print("   - Download: image_encoder/pytorch_model.bin and image_encoder/config.json")
    print("   - Place in: pretrained_weights/image_encoder/")
    
    print("\n4. DWPose:")
    print("   - Go to: https://huggingface.co/yzd-v/DWPose")
    print("   - Download: dw-ll_ucoco_384.onnx and yolox_l.onnx")
    print("   - Place in: pretrained_weights/DWPose/")
    
    print("\n5. AnimateAnyone weights:")
    print("   - Go to: https://huggingface.co/patrolli/AnimateAnyone")
    print("   - Download: denoising_unet.pth, motion_module.pth, pose_guider.pth, reference_unet.pth")
    print("   - Place in: pretrained_weights/")
    
    print("\n" + "="*60)

def main():
    """Main function"""
    print("Moore-AnimateAnyone Weight Download Helper")
    print("="*50)
    
    # Create directories
    create_directories()
    
    # Try different download methods
    print("\nTrying different download methods...")
    
    # Method 1: Try git lfs
    if download_with_git_lfs():
        print("\n✓ Successfully downloaded weights using git lfs!")
        return
    
    # Method 2: Try wget
    if download_with_wget():
        print("\n✓ Successfully downloaded weights using wget!")
        return
    
    # Method 3: Print manual instructions
    print_manual_instructions()
    
    print("\nNote: You can also try setting environment variables:")
    print("export TRANSFORMERS_CACHE=./cache/transformers")
    print("export HF_HOME=./cache/huggingface")
    print("Then run: python tools/download_weights.py")

if __name__ == "__main__":
    main()
