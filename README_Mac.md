# Moore-AnimateAnyone Setup for macOS (Apple Silicon)

This guide provides step-by-step instructions for setting up Moore-AnimateAnyone on macOS with Apple Silicon (M1/M2/M3) processors.

## Prerequisites

- macOS 12.3 or later
- Python 3.13.2 (or compatible version)
- Xcode command-line tools
- Homebrew (for system dependencies)

## Installation Steps

### 1. Install System Dependencies

First, install the required system dependencies using Homebrew:

```bash
# Install Homebrew if not already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install required system packages
brew install pkg-config ffmpeg
```

### 2. Fix Compatibility Issues

This setup includes several compatibility fixes for macOS/Apple Silicon:

- **SinusoidalPositionalEmbedding**: Created a custom implementation in `src/models/sinusoidal_embedding.py`
- **Face Tracker**: Created a mock implementation in `tools/facetracker_api_mock.py` (OpenSeeFace alternative)
- **Package Versions**: Used compatible versions of diffusers and huggingface_hub

### 2. Clone the Repository

```bash
git clone https://github.com/MooreThreads/Moore-AnimateAnyone.git
cd Moore-AnimateAnyone
```

### 3. Create and Activate Virtual Environment

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### 4. Install PyTorch with MPS Support

Install PyTorch with Metal Performance Shaders (MPS) support for Apple Silicon:

```bash
pip install torch torchvision torchaudio
```

Verify MPS support:
```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

### 5. Install Python Dependencies

Install the core dependencies that are compatible with Apple Silicon:

```bash
# Install core packages
pip install accelerate==0.21.0
pip install av
pip install opencv-python==4.8.1.78 opencv-contrib-python==4.8.1.78
pip install diffusers==0.24.0 einops==0.4.1
pip install onnxruntime
pip install transformers==4.30.2 omegaconf==2.2.3
pip install scikit-image==0.21.0 scikit-learn scipy
pip install gradio==3.41.2 gradio_client==0.5.0
pip install imageio-ffmpeg==0.4.9 open-clip-torch==2.20.0
pip install torchdiffeq==0.2.3 torchmetrics==1.2.1
pip install controlnet-aux==0.0.7
```

### 6. Download Pretrained Weights

**Note**: Due to permission issues with huggingface_hub on some systems, you may need to download weights manually or set up proper cache permissions.

Try the automatic download first:
```bash
python tools/download_weights.py
```

If that fails, you can manually download the required weights from:
- Stable Diffusion v1.5: https://huggingface.co/runwayml/stable-diffusion-v1-5
- VAE: https://huggingface.co/stabilityai/sd-vae-ft-mse
- Image Encoder: https://huggingface.co/lambdalabs/sd-image-variations-diffusers
- DWPose: https://huggingface.co/yzd-v/DWPose
- AnimateAnyone weights: https://huggingface.co/patrolli/AnimateAnyone

Place them in the `pretrained_weights/` directory as specified in the config files.

### 7. Verify Installation

Run the included test script to verify everything is working:

```bash
python test_installation.py
```

This will test:
- Package imports
- PyTorch MPS backend
- Basic functionality

## Usage

### Face Reenactment

```bash
python -m scripts.lmks2vid \
  --config ./configs/prompts/inference_reenact.yaml \
  --driving_video_path assets/examples/driving.mp4 \
  --source_image_path assets/examples/source.png
```

### Pose to Video

```bash
python -m scripts.pose2vid \
  --config ./configs/prompts/animation.yaml \
  --pose_video_path assets/examples/pose_video.mp4 \
  --reference_image_path assets/examples/reference.png
```

## Troubleshooting

### Common Issues

1. **Permission denied errors with huggingface_hub**:
   ```bash
   # Set cache directory to a writable location
   export TRANSFORMERS_CACHE=./cache/transformers
   export HF_HOME=./cache/huggingface
   ```

2. **MPS not available**:
   - Ensure you're using PyTorch 2.0+ with MPS support
   - Check that you're on macOS 12.3+ with Apple Silicon

3. **Package import errors**:
   - Ensure virtual environment is activated
   - Check that all dependencies are installed correctly

4. **Memory issues**:
   - Reduce batch size in config files
   - Use `torch.backends.mps.empty_cache()` to clear GPU memory

### Performance Optimization

For better performance on Apple Silicon:

1. **Use MPS backend**:
   ```python
   device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
   ```

2. **Enable memory efficient attention** (if available):
   ```python
   torch.backends.mps.enable_mem_efficient_attention()
   ```

3. **Monitor memory usage**:
   ```python
   print(f"MPS memory allocated: {torch.mps.current_allocated_memory() / 1024**3:.2f} GB")
   ```

## File Structure

```
Moore-AnimateAnyone/
├── venv/                    # Virtual environment
├── pretrained_weights/      # Downloaded model weights
├── configs/                 # Configuration files
├── scripts/                 # Inference scripts
├── src/                     # Source code
├── tools/                   # Utility tools
├── test_installation.py     # Installation test script
└── README_Mac.md           # This file
```

## Testing the Installation

To verify that everything is working correctly, run the test scripts:

```bash
source venv/bin/activate

# Test basic installation
python test_installation.py

# Test inference capabilities
python test_basic_inference.py
```

These will test:
- PyTorch MPS backend availability
- All package imports
- Basic tensor operations on MPS
- Model imports and basic functionality
- Mock face tracker functionality

## Dependencies

### Core Dependencies
- PyTorch 2.8.0 (with MPS support)
- OpenCV 4.8.1.78
- Diffusers 0.24.0
- Transformers 4.30.2
- ONNX Runtime 1.22.1

### System Dependencies
- FFmpeg 8.0.1
- pkg-config 2.5.1

## Notes

- This setup is optimized for Apple Silicon Macs (M1/M2/M3)
- Some packages may not be available for Apple Silicon and have been substituted with compatible alternatives
- The installation has been tested on macOS Sequoia 15.0 with M3 Pro
- For best performance, ensure you have sufficient RAM (16GB+ recommended)

## Support

If you encounter issues:

1. Check the test script output: `python test_installation.py`
2. Verify MPS availability: `python -c "import torch; print(torch.backends.mps.is_available())"`
3. Check system requirements and dependencies
4. Refer to the original repository documentation for model-specific issues

## License

This setup guide is provided as-is. Please refer to the original Moore-AnimateAnyone repository for licensing information.
