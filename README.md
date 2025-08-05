# Polygon Colorization using Conditional UNet

## Task
Train a UNet model that colors polygons based on input polygon images and specified color names.

## Dataset
- Polygon images and corresponding colored polygon images.
- Data mapping via JSON files containing polygon filename, color name, and output filename.
- Colors encoded as RGB and used for conditioning.

## Model Architecture
- UNet with 4 downsampling and upsampling layers.
- Color conditioning by concatenating color image tensor with polygon image channels (6 input channels).
- BatchNorm and ReLU activations after convolution layers.

## Training
- 20 epochs, batch size 8, learning rate 1e-3.
- Loss: MSELoss between predicted and target colored polygons.
- Optimizer: Adam.
- Experiment tracking with wandb.

## Results
- Training and validation losses steadily decreased.
- Model accurately colorizes polygons with specified colors.
- Some edge cases showed minor color bleeding or blurring.

## Learnings & Future Work
- Simple conditioning works well for this task.
- Potential improvements: using FiLM conditioning, augmentations, or larger UNet.
- Dataset augmentation could improve generalization.

## How to Run
- Train script: `train.py`
- Inference notebook: `inference.ipynb`
- Wandb project: [link to your wandb project]
