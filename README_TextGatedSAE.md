# Text-Gated Sparse Autoencoder for SDXL-Turbo

This module implements a text-gated sparse autoencoder system for SDXL-Turbo that enables text-controlled image editing by learning to gate SAE features using text embeddings from SDXL's text_encoder_2.

## Architecture Overview

The Text Gated SAE system learns to control the activation of pre-trained SAE features using text prompts, enabling precise text-guided image editing in SDXL-Turbo. The system operates on the pooled output of SDXL's text_encoder_2 (1280-dimensional) and applies interventions at 4 key transformer blocks in the UNet.

### Key Components

1. **Gate Matrices (W_gate_i)**: Transform text embeddings to gating vectors for each SAE block
2. **Magnitude Matrices (W_mag_i)**: Control the strength of feature activations  
3. **Straight-Through Estimator**: Enables gradient flow through binary gating decisions
4. **Frozen SAE Decoders**: Pre-trained decoders from 4 transformer blocks remain frozen

### Mathematical Formulation

Given pooled text embedding `x ∈ R^1280` from text_encoder_2:

For each SAE block i = 0,1,2,3:
1. **Gate Pre-activation**: `π_i(x) = ReLU(W_gate_i * x + b_gate_i)` where `W_gate_i ∈ R^5120×1280`
2. **Binary Gating**: `g_i(x) = I(π_i(x))` where `I` is the indicator function with straight-through gradient
3. **Magnitude**: `m_i(x) = W_mag_i * x + b_mag_i` where `W_mag_i ∈ R^5120×1280` 
4. **Gated Features**: `h_i(x) = g_i(x) ⊙ m_i(x)` (element-wise product)
5. **Combined Activation**: `combined_i = SAE_i(residual) + h_i(x)`
6. **Decoding**: `Δ_i = W_dec_i * combined_i` where `W_dec_i ∈ R^1280×5120` (frozen)

The final residual `Δ_i` is added to the UNet block output during forward pass.

## Files Structure

```
├── SAE/
│   └── text_gated_sae.py          # Core TextGatedSAE implementation
├── utils/
│   └── text_gated_hooks.py        # Hook functions for UNet integration
├── scripts/
│   └── train_text_gated_sae.py    # Training script
├── configs/
│   └── text_gated_sae_config.json # Configuration file
├── demo_text_gated_sae.py         # Interactive demo script
├── example_text_gated_sae.py      # Simple usage example
└── README_TextGatedSAE.md         # This documentation
```

## Installation and Dependencies

The system builds upon the existing SDXL-Unbox project. Ensure you have installed the base requirements:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Basic Usage

```python
from SAE.text_gated_sae import TextGatedSAE
from diffusers import StableDiffusionXLPipeline
from SDLens.hooked_sd_pipeline import HookedStableDiffusionXLPipeline

# Load SDXL-Turbo pipeline
base_pipeline = StableDiffusionXLPipeline.from_pretrained("stabilityai/sdxl-turbo")
pipeline = HookedStableDiffusionXLPipeline(base_pipeline)

# SAE checkpoint paths (pre-trained from original project)
sae_paths = [
    'checkpoints/unet.down_blocks.2.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final',
    'checkpoints/unet.mid_block.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final',
    'checkpoints/unet.up_blocks.0.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final',
    'checkpoints/unet.up_blocks.0.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final',
]

# Initialize Text Gated SAE
text_gated_sae = TextGatedSAE(
    text_embed_dim=1280,  # SDXL text_encoder_2 pooled_output dimension
    n_saes=4,
    sae_hidden_dim=5120,
    sae_output_dim=1280,
    sae_paths=sae_paths
)

# Get text embeddings from SDXL text_encoder_2
control_prompt = "make it more colorful and vibrant"
text_inputs = pipeline.tokenizer_2([control_prompt], return_tensors="pt")
pooled_embeds = pipeline.text_encoder_2(text_inputs.input_ids)[1]  # pooled_output

# Apply text gating
gated_outputs, info = text_gated_sae(pooled_embeds)
```

### 2. Image Generation Demo

```bash
# Run preset examples
python demo_text_gated_sae.py --mode examples

# Interactive demo with custom prompts
python demo_text_gated_sae.py --mode interactive

# Simple example with pre-trained models
python example_text_gated_sae.py
```

### 3. Training

```bash
# Train the Text Gated SAE model
python scripts/train_text_gated_sae.py

# Training configuration can be modified in scripts/train_text_gated_sae.py:
# - batch_size: Batch size for training (default: 2)
# - learning_rate: Learning rate (default: 1e-4) 
# - lambda_gate: Gate penalty weight (default: 0.01)
# - num_epochs: Training epochs (default: 10)
```

## Training Procedure

The training procedure for Text Gated SAE follows this architecture:

1. **Data Generation**:
   - Source latents: Pure noise for SDXL-Turbo (single-step generation)
   - Target latents: VAE-encoded target images generated with prompts
   - Text embeddings: pooled_output from text_encoder_2

2. **Forward Pass**:
   - Source latents pass through UNet with Text Gated SAE hooks at 4 positions:
     - `unet.down_blocks.2.attentions.1` (composition control)
     - `unet.mid_block.attentions.0` (abstract information)  
     - `unet.up_blocks.0.attentions.0` (detail control)
     - `unet.up_blocks.0.attentions.1` (style/color control)
   - At each position: residual = UNet_block_output - UNet_block_input
   - SAE encodes residual: sae_features = SAE_i.encode(residual)  
   - Text Gated SAE applies gating: h_i = g_i(text) ⊙ m_i(text)
   - Combined features: combined = sae_features + h_i
   - Decoded intervention: intervention = SAE_i.decoder(combined)
   - Updated output: UNet_block_output + intervention

3. **Loss Functions**:
   - `L_rec`: MSE between predicted and target VAE latents
   - `L_gate`: L1 penalty on gate pre-activations π_i(x) for sparsity

4. **Frozen Components**:
   - SDXL UNet, text encoders, VAE (entirely frozen)
   - Pre-trained SAE encoders and decoders (frozen)
   - Only trainable: Gate matrices W_gate_i, magnitude matrices W_mag_i, biases

## Configuration

Modify `configs/text_gated_sae_config.json` for different settings:

```json
{
  "model": {
    "text_embed_dim": 1280,
    "sae_hidden_dim": 5120,
    "sae_output_dim": 1280,
    "n_saes": 4
  },
  "training": {
    "batch_size": 4,
    "learning_rate": 1e-4,
    "lambda_gate": 0.01,
    "num_epochs": 100,
    "intervention_strength": 1.0
  },
  "sae_positions": [
    {
      "name": "down.2.1",
      "position": "unet.down_blocks.2.attentions.1",
      "role": "composition"
    },
    {
      "name": "mid.0",
      "position": "unet.mid_block.attentions.0", 
      "role": "abstract_info"
    },
    {
      "name": "up.0.0",
      "position": "unet.up_blocks.0.attentions.0",
      "role": "details"
    },
    {
      "name": "up.0.1",
      "position": "unet.up_blocks.0.attentions.1",
      "role": "style_color"
    }
  ]
}
```

## Key Features

### 1. Straight-Through Estimator for Binary Gating

The system uses a straight-through estimator for the binary gating function:

```python
def _straight_through_gate(self, pi_values):
    # Forward: binary indicator function
    gates = (pi_values > 0).float()
    # Backward: gradient flows through pi_values
    gates = gates + pi_values - pi_values.detach()
    return gates
```

### 2. Adaptive Dimension Support

The architecture can adapt to different SAE dimensions by inspecting loaded SAE checkpoints:

```python
def get_adaptive_dims(self, sample_text_embedding):
    text_dim = sample_text_embedding.size(-1)
    if len(self.saes) > 0:
        sae_hidden = self.saes[0].n_dirs
        sae_output = self.saes[0].d_model
    return text_dim, sae_hidden, sae_output
```

### 3. Hook-Based Integration with SDXL Pipeline

```python
from utils.text_gated_hooks import create_text_gated_position_hooks

# Create hooks for text-controlled generation
position_hooks = create_text_gated_position_hooks(
    text_gated_sae=text_gated_sae,
    pooled_text_embedding=control_text_embeds,
    intervention_strength=1.0
)

# Generate with text control
output = pipeline.run_with_hooks(
    prompt=base_prompt,
    position_hook_dict=position_hooks,
    num_inference_steps=1,  # SDXL-Turbo single step
    guidance_scale=0.0
)
```

## Example Use Cases

### 1. Style Enhancement
```python
from demo_text_gated_sae import TextGatedSAEDemo

demo = TextGatedSAEDemo()
demo.compare_generations(
    base_prompt="a painting of a landscape",
    control_prompt="impressionist style with visible brush strokes",
    intervention_strength=1.0
)
```

### 2. Attribute Control
```python
# Make images more vibrant
demo.compare_generations(
    base_prompt="a cat sitting on a chair",
    control_prompt="make it more colorful and vibrant",
    intervention_strength=1.2
)
```

### 3. Block-Specific Interventions
```python
# See effects of different transformer blocks
demo.block_specific_comparison(
    base_prompt="portrait of a person",
    control_prompt="smiling and happy expression",
    intervention_strength=1.0
)
```

### 4. Intervention Strength Analysis
```python
# Analyze different intervention strengths
demo.intervention_strength_analysis(
    base_prompt="modern city skyline",
    control_prompt="sunset lighting with warm colors",
    strengths=[0.0, 0.5, 1.0, 1.5, 2.0]
)
```

## Transformer Block Roles

Each SAE block controls different aspects of image generation:

- **down.2.1 (Block 0)**: **Composition** - Controls overall spatial layout and object positioning
- **mid.0 (Block 1)**: **Abstract Information** - Encodes high-level semantic content  
- **up.0.0 (Block 2)**: **Details** - Controls fine-grained textures and details
- **up.0.1 (Block 3)**: **Style/Color** - Controls artistic style, lighting, and color palette

## Performance Considerations

- **Memory**: Designed for batch size 2-4 on single GPU (with SDXL-Turbo)
- **Training Speed**: ~10 epochs sufficient for basic functionality, 100+ for full convergence
- **Inference Speed**: Single-step generation with SDXL-Turbo (~0.5s per image)
- **Quality**: Best results with descriptive control prompts that specify desired changes

## Troubleshooting

### Common Issues

1. **SAE Checkpoint Loading**: Ensure all 4 SAE checkpoint directories exist:
   ```
   checkpoints/unet.down_blocks.2.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final/
   checkpoints/unet.mid_block.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final/
   checkpoints/unet.up_blocks.0.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final/
   checkpoints/unet.up_blocks.0.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final/
   ```

2. **CUDA Memory**: Reduce batch size if encountering OOM errors

3. **Weak Interventions**: Increase `intervention_strength` parameter (try 1.5-2.0)

4. **Training Instability**: 
   - Use lower learning rate (1e-5)
   - Reduce `lambda_gate` penalty
   - Enable mixed precision training

### Quick Debug Commands

```bash
# Test basic functionality
python example_text_gated_sae.py

# Check SAE checkpoint loading
python -c "from SAE.sae import SparseAutoencoder; print('SAE loading:', SparseAutoencoder.load_from_disk('checkpoints/unet.down_blocks.2.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final'))"

# Verify SDXL-Turbo pipeline
python -c "from diffusers import StableDiffusionXLPipeline; pipe = StableDiffusionXLPipeline.from_pretrained('stabilityai/sdxl-turbo'); print('SDXL-Turbo loaded successfully')"
```

## Citation

If you use this implementation in your research, please cite:

```bibtex
@misc{surkov2024unpackingsdxlturbointerpreting,
    title={Unpacking SDXL Turbo: Interpreting Text-to-Image Models with Sparse Autoencoders}, 
    author={Viacheslav Surkov and Chris Wendler and Mikhail Terekhov and Justin Deschenaux and Robert West and Caglar Gulcehre},
    year={2024},
    eprint={2410.22366},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2410.22366}, 
}
```

## License

This implementation follows the same license as the original SDXL-Unbox project.
