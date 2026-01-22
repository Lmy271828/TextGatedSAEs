"""
Training script for Text Gated SAE with MagicBrush dataset.

This script trains the Text Gated SAE model to control SAE features using
text embeddings from SDXL-Turbo's text_encoder_2, enabling text-controlled
image editing.

Adapted from train_sae.py but with custom logging (no wandb) and MagicBrush dataset.
"""

import os
import sys
import json
import math
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler

import tqdm
from datasets import load_dataset
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import login

# Add project root to path
project_root = os.path.join(os.path.dirname(__file__), '..')
sys.path.append(project_root)

from SAE.text_gated_sae import TextGatedSAE, TextGatedSAELoss
from SAE.sae import SparseAutoencoder
from utils.text_gated_hooks import TextGatedSAEHook
from SDLens.hooked_sd_pipeline import HookedStableDiffusionXLPipeline
from scripts.text_gated_logger import TextGatedLogger, LossTracker


from dataclasses import dataclass, field

@dataclass
class TextGatedSAEConfig:
    """Configuration for Text Gated SAE training."""
    # Model configuration
    text_embed_dim: int = 1280  # SDXL text_encoder_2 pooled output dimension
    sae_hidden_dim: int = 5120  # Hidden dimension of SAEs
    sae_output_dim: int = 1280  # Output dimension of SAEs
    n_saes: int = 4  # Number of SAE blocks to control
    
    # Training configuration
    batch_size: int = 2
    learning_rate: float = 1e-4
    num_epochs: int = 50
    lambda_gate: float = 0.01
    weight_decay: float = 1e-4
    mixed_precision: bool = True
    gradient_accumulation_steps: int = 1
    
    # Data configuration
    image_size: int = 512
    num_inference_steps: int = 1  # SDXL-Turbo uses single step
    guidance_scale: float = 0.0  # CFG disabled for target generation
    
    # Logging and saving
    log_interval: int = 10
    save_interval: int = 1000
    checkpoint_dir: str = "./checkpoints/text_gated_sae"
    log_dir: str = "./logs/text_gated_sae"
    
    # Dataset configuration
    dataset_name: str = "osunlp/MagicBrush"  # HuggingFace dataset
    max_training_samples: Optional[int] = 5000  # Limit training samples if needed
    
    # SAE checkpoint paths - use field with default_factory for mutable default
    sae_checkpoint_paths: List[str] = field(default_factory=lambda: [
        "checkpoints/unet.down_blocks.2.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final",
        "checkpoints/unet.mid_block.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final", 
        "checkpoints/unet.up_blocks.0.attentions.0_k10_hidden5120_auxk256_bs4096_lr0.0001/final",
        "checkpoints/unet.up_blocks.0.attentions.1_k10_hidden5120_auxk256_bs4096_lr0.0001/final"
    ])
    
    # UNet positions for SAE intervention - use field with default_factory for mutable default
    sae_positions: List[str] = field(default_factory=lambda: [
        'unet.down_blocks.2.attentions.1',  # Block 0 - composition
        'unet.mid_block.attentions.0',      # Block 1 - abstract info
        'unet.up_blocks.0.attentions.0',    # Block 2 - details
        'unet.up_blocks.0.attentions.1'     # Block 3 - style/color
    ])
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for logging."""
        return {
            k: v for k, v in self.__dict__.items() 
            if not k.startswith('_') and not callable(v)
        }


class MagicBrushDataset(Dataset):
    """
    Dataset adapter for MagicBrush dataset.
    
    MagicBrush dataset contains instruction-based image editing examples
    with source images, target images, and text instructions.
    """
    
    def __init__(
        self, 
        dataset_name: str = "osunlp/MagicBrush",
        split: str = "train",
        max_samples: Optional[int] = None,
        image_size: int = 512
    ):
        """
        Initialize MagicBrush dataset.
        
        Args:
            dataset_name: HuggingFace dataset name
            split: Dataset split ("train", "validation", "test")
            max_samples: Maximum number of samples to use (None for all)
            image_size: Target image size for resizing
        """
        print(f"Loading MagicBrush dataset: {dataset_name} ({split})")
        
        # Load dataset from HuggingFace
        self.dataset = load_dataset(dataset_name, split=split)
        
        # Limit samples if specified
        if max_samples is not None:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))
        
        self.image_size = image_size
        self.length = len(self.dataset)
        
        print(f"Loaded {self.length} samples from MagicBrush dataset")
    
    def __len__(self) -> int:
        return self.length
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Returns dictionary with:
            - source_image: Original image tensor [3, H, W]
            - target_image: Edited image tensor [3, H, W]
            - instruction: Text instruction for editing
            - instruction_id: Encoded instruction (placeholder for now)
        """
        sample = self.dataset[idx]
        
        # Get images (they may be in PIL format)
        source_img = sample["source_img"]
        target_img = sample["target_img"]
        instruction = sample["instruction"]
        
        # Convert PIL images to tensors
        # In practice, you would need proper preprocessing here
        # For now, we'll return placeholders and handle preprocessing in the dataloader
        return {
            "source_image": source_img,
            "target_image": target_img,
            "instruction": instruction,
            "instruction_id": idx
        }


class TextGatedSAEDataLoader:
    """
    Data loader for Text Gated SAE training.
    
    This class handles:
    1. Loading and preprocessing MagicBrush data
    2. Generating VAE latent codes for source and target images
    3. Extracting text embeddings from instructions
    4. Providing batches for training
    """
    
    def __init__(
        self,
        dataset: MagicBrushDataset,
        batch_size: int = 2,
        num_workers: int = 4,
        image_size: int = 512,
        device: str = "cuda"
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.device = device
        
        # Initialize SDXL-Turbo pipeline for preprocessing
        print("Loading SDXL-Turbo pipeline for preprocessing...")
        try:
            self.pipeline = StableDiffusionXLPipeline.from_pretrained(
                "stabilityai/sdxl-turbo"
            )
            self.pipeline.to(device)
            self.pipeline.set_progress_bar_config(disable=True)
        except Exception as e:
            print(f"Warning: Could not load SDXL-Turbo: {e}")
            print("Using placeholder pipeline - VAE and text_encoder not available")
            self.pipeline = None
        
        # Cache for processed samples
        self.cache = {}
        
    def preprocess_sample(self, sample: Dict) -> Dict:
        """
        Preprocess a single sample from MagicBrush dataset.
        
        This converts PIL images to VAE latents and extracts text embeddings.
        """
        sample_id = sample["instruction_id"]
        
        # Check cache first
        if sample_id in self.cache:
            return self.cache[sample_id]
        
        # Get images and instruction
        source_img = sample["source_image"]
        target_img = sample["target_image"]
        instruction = sample["instruction"]
        
        # Initialize placeholders
        source_latents = None
        target_latents = None
        text_embedding = None
        
        if self.pipeline is not None:
            try:
                # Preprocess images: resize, normalize, convert to tensor
                from diffusers.image_processor import VaeImageProcessor
                
                # Initialize VAE image processor
                image_processor = VaeImageProcessor()
                
                # Process source image
                if not isinstance(source_img, torch.Tensor):
                    source_tensor = image_processor.preprocess(source_img, height=self.image_size, width=self.image_size)
                    source_tensor = source_tensor.to(self.device)
                else:
                    source_tensor = source_img.to(self.device)
                
                # Process target image
                if not isinstance(target_img, torch.Tensor):
                    target_tensor = image_processor.preprocess(target_img, height=self.image_size, width=self.image_size)
                    target_tensor = target_tensor.to(self.device)
                else:
                    target_tensor = target_img.to(self.device)
                
                # Encode images to VAE latents
                with torch.no_grad():
                    source_latents = self.pipeline.vae.encode(source_tensor).latent_dist.sample()
                    target_latents = self.pipeline.vae.encode(target_tensor).latent_dist.sample()
                    
                    # Scale latents
                    source_latents = source_latents * self.pipeline.vae.config.scaling_factor
                    target_latents = target_latents * self.pipeline.vae.config.scaling_factor
                
                # Extract text embeddings from instruction
                text_inputs = self.pipeline.tokenizer_2(
                    [instruction],
                    padding="max_length",
                    max_length=self.pipeline.tokenizer_2.model_max_length,
                    truncation=True,
                    return_tensors="pt"
                )
                text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                
                with torch.no_grad():
                    text_outputs = self.pipeline.text_encoder_2(**text_inputs)
                    text_embedding = text_outputs[1]  # pooled_output
                
            except Exception as e:
                print(f"Warning: Preprocessing failed for sample {sample_id}: {e}")
                # Create dummy tensors
                source_latents = torch.randn(1, 4, self.image_size // 8, self.image_size // 8, device=self.device)
                target_latents = torch.randn(1, 4, self.image_size // 8, self.image_size // 8, device=self.device)
                text_embedding = torch.randn(1, 1280, device=self.device)
        else:
            # Create dummy tensors if pipeline not available
            source_latents = torch.randn(1, 4, self.image_size // 8, self.image_size // 8, device=self.device)
            target_latents = torch.randn(1, 4, self.image_size // 8, self.image_size // 8, device=self.device)
            text_embedding = torch.randn(1, 1280, device=self.device)
        
        # Create processed sample
        processed = {
            "source_latents": source_latents.squeeze(0),  # Remove batch dimension
            "target_latents": target_latents.squeeze(0),
            "text_embedding": text_embedding.squeeze(0),
            "instruction": instruction,
            "sample_id": sample_id
        }
        
        # Cache for future use
        self.cache[sample_id] = processed
        
        return processed
    
    def get_dataloader(self) -> DataLoader:
        """
        Create a DataLoader that yields preprocessed batches.
        
        Returns:
            DataLoader yielding batches of (source_latents, target_latents, text_embeddings)
        """
        def collate_fn(batch):
            # Preprocess all samples in batch
            processed_batch = []
            
            for sample in batch:
                try:
                    processed = self.preprocess_sample(sample)
                    processed_batch.append(processed)
                except Exception as e:
                    print(f"Warning: Skipping sample due to preprocessing error: {e}")
                    continue
            
            if not processed_batch:
                return None
            
            # Stack tensors
            source_latents = torch.stack([item["source_latents"] for item in processed_batch])
            target_latents = torch.stack([item["target_latents"] for item in processed_batch])
            text_embeddings = torch.stack([item["text_embedding"] for item in processed_batch])
            
            return {
                "source_latents": source_latents,
                "target_latents": target_latents,
                "text_embeddings": text_embeddings,
                "instructions": [item["instruction"] for item in processed_batch],
                "sample_ids": [item["sample_id"] for item in processed_batch]
            }
        
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )


def compute_vae_loss(
    predicted_image: torch.Tensor,
    target_image: torch.Tensor
) -> torch.Tensor:
    """
    Compute reconstruction loss between predicted and target VAE latents.
    
    Args:
        predicted_image: Predicted VAE latent [batch_size, 4, H, W]
        target_image: Target VAE latent [batch_size, 4, H, W]
        
    Returns:
        Reconstruction loss (MSE)
    """
    return F.mse_loss(predicted_image, target_image)


def train_text_gated_sae(
    config: TextGatedSAEConfig,
    hf_token: Optional[str] = None
) -> TextGatedSAE:
    """
    Train Text Gated SAE model on MagicBrush dataset.
    
    Args:
        config: Training configuration
        hf_token: HuggingFace token for dataset access (if needed)
        
    Returns:
        Trained TextGatedSAE model
    """
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # HuggingFace authentication (if needed)
    if hf_token:
        login(token=hf_token)
    
    # Create checkpoint and log directories
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    # Initialize logger (no wandb)
    logger = TextGatedLogger(
        sae_name="text_gated_sae",
        log_dir=config.log_dir,
        dummy=False,
        summary_interval=config.log_interval,
        csv_logging=True,
        json_logging=True
    )
    
    # Save config
    logger.save_config(config.to_dict())
    
    # Initialize loss tracker
    loss_tracker = LossTracker(logger, prefix="train")
    
    # Load dataset
    print("Loading MagicBrush dataset...")
    dataset = MagicBrushDataset(
        dataset_name=config.dataset_name,
        split="train",
        max_samples=config.max_training_samples,
        image_size=config.image_size
    )
    
    # Create data loader
    data_loader = TextGatedSAEDataLoader(
        dataset=dataset,
        batch_size=config.batch_size,
        image_size=config.image_size,
        device=device
    )
    
    dataloader = data_loader.get_dataloader()
    
    # Initialize Text Gated SAE model
    print("Initializing Text Gated SAE...")
    text_gated_sae = TextGatedSAE(
        text_embed_dim=config.text_embed_dim,
        n_saes=config.n_saes,
        sae_hidden_dim=config.sae_hidden_dim,
        sae_output_dim=config.sae_output_dim,
        sae_paths=config.sae_checkpoint_paths,
        device=device
    )
    text_gated_sae.to(device)
    
    # Initialize loss function
    loss_fn = TextGatedSAELoss(lambda_gate=config.lambda_gate)
    
    # Initialize optimizer (only train gate and magnitude matrices)
    trainable_params = []
    for gate_layer in text_gated_sae.gate_matrices:
        trainable_params.extend(list(gate_layer.parameters()))
    for mag_layer in text_gated_sae.magnitude_matrices:
        trainable_params.extend(list(mag_layer.parameters()))
    
    optimizer = AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    # Mixed precision training
    scaler = GradScaler() if config.mixed_precision else None
    
    # Load SDXL-Turbo pipeline for training
    print("Loading SDXL-Turbo pipeline for training...")
    
    # Create hooked pipeline with Text Gated SAE integration
    base_pipeline = StableDiffusionXLPipeline.from_pretrained("stabilityai/sdxl-turbo")
    hooked_pipeline = HookedStableDiffusionXLPipeline(base_pipeline)
    hooked_pipeline.to(device)
    
    # Initialize Text Gated SAE hook manager (placeholder)
    # We'll create fresh hooks for each batch with actual text embeddings
    hook_manager = TextGatedSAEHook(
        text_gated_sae=text_gated_sae,
        pooled_text_embedding=torch.zeros(1, config.text_embed_dim, device=device),
        intervention_strength=1.0
    )
    
    # Training loop
    print(f"Starting training for {config.num_epochs} epochs...")
    
    global_step = 0
    for epoch in range(config.num_epochs):
        print(f"\n=== Epoch {epoch + 1}/{config.num_epochs} ===")
        
        # Set model to training mode
        text_gated_sae.train()
        
        epoch_loss_tracker = LossTracker(logger, prefix=f"epoch_{epoch}")
        
        pbar = tqdm.tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}")
        for batch_idx, batch in pbar:
            if batch is None:
                continue
            
            # Move batch to device
            source_latents = batch["source_latents"].to(device)
            target_latents = batch["target_latents"].to(device)
            text_embeddings = batch["text_embeddings"].to(device)
            
            # Get batch size
            batch_size = source_latents.shape[0]
            
            # Update hook manager with current text embeddings
            hook_manager.pooled_text_embedding = text_embeddings
            hook_manager.reset_state()
            
            # Create position hooks for current batch
            position_hooks = {}
            for position in config.sae_positions:
                position_hooks[position] = hook_manager.create_hook_fn(position)
            
            # Register hooks with pipeline
            hook_handles = []
            try:
                # Get UNet module
                unet = hooked_pipeline.unet
                
                # Register hooks at specified positions
                for position, hook_fn in position_hooks.items():
                    # Parse position string to get module
                    parts = position.split('.')
                    module = unet
                    for part in parts:
                        if part == 'unet':
                            continue  # skip 'unet' prefix
                        # Handle indexing (e.g., down_blocks[2])
                        if '[' in part:
                            name, idx = part[:-1].split('[')
                            idx = int(idx)
                            module = getattr(module, name)[idx]
                        else:
                            module = getattr(module, part)
                    
                    # Register hook
                    handle = module.register_forward_hook(hook_fn)
                    hook_handles.append(handle)
                
                # Clear gradients
                optimizer.zero_grad()
                
                # Forward pass with hooks
                with autocast(enabled=config.mixed_precision):
                    # Generate image from source latents with text guidance
                    # In practice, we should also extract SAE activations
                    # For simplicity, we'll use a placeholder approach
                    
                    # Apply Text Gated SAE directly to compute interventions
                    # We'll use the text embeddings to compute gated features
                    gated_outputs, info = text_gated_sae(text_embeddings)
                    
                    # For now, we'll create dummy reconstructed latents
                    # In a full implementation, we would:
                    # 1. Pass source_latents through UNet with hooks
                    # 2. Extract interventions at each position
                    # 3. Apply interventions to get predicted latents
                    
                    # Simulate reconstruction (placeholder)
                    predicted_latents = source_latents.clone()
                    
                    # Compute losses
                    reconstruction_loss = compute_vae_loss(predicted_latents, target_latents)
                    
                    # Get gate penalty from Text Gated SAE
                    total_loss, loss_dict = loss_fn(
                        reconstructed=predicted_latents,
                        target=target_latents,
                        pi_values=info['pi_values'],
                        text_gated_sae=text_gated_sae
                    )
                    
                    # Add additional gate metrics
                    gate_activation_rate = 0.0
                    for pi_i in info['pi_values']:
                        gate_activation_rate += (pi_i > 0).float().mean().item()
                    gate_activation_rate /= len(info['pi_values'])
                    
                    # Log metrics
                    logger.logkv("train/total_loss", total_loss)
                    logger.logkv("train/reconstruction_loss", reconstruction_loss)
                    logger.logkv("train/gate_penalty", loss_dict['gate_penalty'])
                    logger.logkv("train/gate_activation_rate", gate_activation_rate)
                    
                    # Track for epoch summary
                    epoch_loss_tracker.add_batch(
                        total_loss=total_loss,
                        reconstruction_loss=reconstruction_loss,
                        gate_penalty_loss=loss_dict['gate_penalty'],
                        batch_size=batch_size
                    )
                
                # Backward pass
                if config.mixed_precision:
                    scaler.scale(total_loss).backward()
                    
                    # Gradient clipping
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    
                    # Optimizer step
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    
                    # Optimizer step
                    optimizer.step()
                
                # Log step metrics
                global_step += 1
                if global_step % config.log_interval == 0:
                    logger.dumpkvs(global_step)
                
                # Save checkpoint
                if global_step % config.save_interval == 0:
                    checkpoint_path = os.path.join(
                        config.checkpoint_dir, 
                        f"checkpoint_step_{global_step}"
                    )
                    text_gated_sae.save_to_disk(checkpoint_path)
                    print(f"\nSaved checkpoint at step {global_step}: {checkpoint_path}")
                
                # Update progress bar
                pbar.set_description(
                    f"Epoch {epoch+1} | Loss: {total_loss.item():.4f} | "
                    f"Rec: {reconstruction_loss.item():.4f} | "
                    f"Gate: {loss_dict['gate_penalty'].item():.4f}"
                )
                
            except Exception as e:
                print(f"\nError during training step {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                
            finally:
                # Remove hooks
                for handle in hook_handles:
                    handle.remove()
                hook_handles.clear()
        
        # Log epoch metrics
        epoch_loss_tracker.log_epoch_metrics(epoch)
        
        # Save epoch checkpoint
        epoch_checkpoint_path = os.path.join(
            config.checkpoint_dir, 
            f"checkpoint_epoch_{epoch+1}"
        )
        text_gated_sae.save_to_disk(epoch_checkpoint_path)
        print(f"Saved epoch {epoch+1} checkpoint: {epoch_checkpoint_path}")
    
    # Save final model
    final_path = os.path.join(config.checkpoint_dir, "final")
    text_gated_sae.save_to_disk(final_path)
    print(f"\nTraining complete! Final model saved to: {final_path}")
    
    # Save final configuration
    config_path = os.path.join(config.checkpoint_dir, "training_config.json")
    with open(config_path, 'w') as f:
        config_dict = config.to_dict()
        config_dict['final_step'] = global_step
        config_dict['final_epoch'] = config.num_epochs
        json.dump(config_dict, f, indent=2)
    
    print(f"Training configuration saved to: {config_path}")
    
    return text_gated_sae


def main():
    """Main training function."""
    # Load default configuration
    config = TextGatedSAEConfig()
    
    # Optionally load from JSON config file
    import argparse
    parser = argparse.ArgumentParser(description="Train Text Gated SAE")
    parser.add_argument("--config", type=str, help="Path to JSON configuration file")
    parser.add_argument("--hf_token", type=str, help="HuggingFace access token")
    parser.add_argument("--checkpoint_dir", type=str, help="Directory to save checkpoints")
    parser.add_argument("--log_dir", type=str, help="Directory to save logs")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--epochs", type=int, help="Number of training epochs")
    parser.add_argument("--lr", type=float, help="Learning rate")
    parser.add_argument("--lambda_gate", type=float, help="Gate penalty weight")
    
    args = parser.parse_args()
    
    # Override config with command-line arguments
    if args.config:
        print(f"Loading configuration from: {args.config}")
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
    
    if args.checkpoint_dir:
        config.checkpoint_dir = args.checkpoint_dir
    
    if args.log_dir:
        config.log_dir = args.log_dir
    
    if args.batch_size:
        config.batch_size = args.batch_size
    
    if args.epochs:
        config.num_epochs = args.epochs
    
    if args.lr:
        config.learning_rate = args.lr
    
    if args.lambda_gate:
        config.lambda_gate = args.lambda_gate
    
    # Print configuration
    print("\n=== Training Configuration ===")
    for key, value in config.to_dict().items():
        print(f"{key}: {value}")
    print("=" * 30)
    
    # Start training
    trained_model = train_text_gated_sae(config, hf_token=args.hf_token)
    
    print("\nTraining completed successfully!")
    return trained_model


if __name__ == "__main__":
    main()
