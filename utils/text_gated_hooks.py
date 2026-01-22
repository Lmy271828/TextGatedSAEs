"""
Hook functions for Text Gated SAE integration in SDXL-Turbo pipeline.

This module provides hooks that integrate Text Gated SAE into the UNet forward pass,
allowing text-controlled feature modifications at specific transformer blocks.
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Optional, Callable, Tuple
from SAE.text_gated_sae import TextGatedSAE


class TextGatedSAEHook:
    """
    Hook manager for Text Gated SAE integration.
    
    This class manages the state and execution of text-gated feature modifications
    during UNet forward passes.
    """
    
    def __init__(
        self,
        text_gated_sae: TextGatedSAE,
        pooled_text_embedding: torch.Tensor,
        sae_positions: List[str] = None,
        cache_sae_activations: bool = True,
        intervention_strength: float = 1.0
    ):
        """
        Initialize Text Gated SAE Hook.
        
        Args:
            text_gated_sae: Text Gated SAE model
            pooled_text_embedding: Text embeddings from text_encoder_2.pooled_output
            sae_positions: UNet positions to apply interventions (default: 4 main blocks)
            cache_sae_activations: Whether to cache SAE activations for efficiency
            intervention_strength: Scaling factor for interventions
        """
        self.text_gated_sae = text_gated_sae
        self.pooled_text_embedding = pooled_text_embedding
        self.intervention_strength = intervention_strength
        self.cache_sae_activations = cache_sae_activations
        
        # Default SAE positions corresponding to the 4 key transformer blocks
        if sae_positions is None:
            self.sae_positions = [
                'unet.down_blocks.2.attentions.1',  # down.2.1 - composition
                'unet.mid_block.attentions.0',       # mid.0 - abstract info
                'unet.up_blocks.0.attentions.0',     # up.0.0 - details  
                'unet.up_blocks.0.attentions.1'      # up.0.1 - style/color
            ]
        else:
            self.sae_positions = sae_positions
        
        # State tracking
        self.current_step = 0
        self.cached_sae_activations = {}
        self.cached_gated_outputs = None
        self.position_to_index = {pos: idx for idx, pos in enumerate(self.sae_positions)}
    
    def reset_state(self):
        """Reset hook state for new generation."""
        self.current_step = 0
        self.cached_sae_activations.clear()
        self.cached_gated_outputs = None
    
    def create_hook_fn(self, position: str) -> Callable:
        """
        Create hook function for specific UNet position.
        
        Args:
            position: UNet module position (e.g., 'unet.down_blocks.2.attentions.1')
            
        Returns:
            Hook function that can be registered with PyTorch modules
        """
        sae_index = self.position_to_index.get(position)
        
        def text_gated_sae_hook(module, input, output):
            return self._apply_text_gated_intervention(
                module, input, output, position, sae_index
            )
        
        return text_gated_sae_hook
    
    def _apply_text_gated_intervention(
        self, 
        module, 
        input, 
        output, 
        position: str, 
        sae_index: Optional[int]
    ):
        """
        Apply text-gated intervention at specific UNet position.
        
        This function:
        1. Extracts the residual connection (output - input)
        2. Optionally computes SAE activations
        3. Applies text gating via Text Gated SAE
        4. Adds the intervention back to the UNet block output
        """
        if sae_index is None:
            return output  # Position not in our target list
        
        with torch.no_grad():
            device = output[0].device
            
            # Handle both conditional and unconditional branches
            if output[0].shape[0] == 2:  # CFG: [uncond, cond]
                return self._apply_intervention_cfg(module, input, output, sae_index, device)
            else:  # Single branch (Turbo mode)
                return self._apply_intervention_single(module, input, output, sae_index, device)
    
    def _apply_intervention_cfg(self, module, input, output, sae_index: int, device):
        """Apply intervention for Classifier-Free Guidance (2-batch format)."""
        # Compute residual (transformer output - input)
        diff = (output[0] - input[0]).permute(0, 2, 3, 1).to(self.text_gated_sae.device)
        diff_uncond, diff_cond = diff.chunk(2, dim=0)
        
        # Get SAE activations if needed
        if self.cache_sae_activations and sae_index < len(self.text_gated_sae.saes):
            sae = self.text_gated_sae.saes[sae_index]
            sae_activations = sae.encode(diff_cond)  # Only use conditional branch
        else:
            sae_activations = None
        
        # Prepare text embedding for batch processing
        batch_size = diff_cond.shape[0]
        if self.pooled_text_embedding.shape[0] == 1:
            text_embed = self.pooled_text_embedding.expand(batch_size, -1)
        else:
            text_embed = self.pooled_text_embedding[:batch_size]
        
        # Apply Text Gated SAE
        gated_outputs, info = self.text_gated_sae(
            text_embed, 
            [sae_activations] if sae_activations is not None else None
        )
        
        if len(gated_outputs) > sae_index:
            intervention = gated_outputs[sae_index] * self.intervention_strength
            
            # Apply intervention to conditional branch only
            intervention_spatial = intervention.permute(0, 3, 1, 2).to(device)
            
            # Create new output
            new_output = output[0].clone()
            new_output[1:] += intervention_spatial  # Apply to conditional branch
            
            return (new_output,)
        
        return output
    
    def _apply_intervention_single(self, module, input, output, sae_index: int, device):
        """Apply intervention for single-branch inference (Turbo mode)."""
        # Compute residual
        diff = (output[0] - input[0]).permute(0, 2, 3, 1).to(self.text_gated_sae.device)
        
        # Get SAE activations if needed
        if self.cache_sae_activations and sae_index < len(self.text_gated_sae.saes):
            sae = self.text_gated_sae.saes[sae_index]
            sae_activations = sae.encode(diff)
        else:
            sae_activations = None
        
        # Prepare text embedding
        batch_size = diff.shape[0]
        if self.pooled_text_embedding.shape[0] == 1:
            text_embed = self.pooled_text_embedding.expand(batch_size, -1)
        else:
            text_embed = self.pooled_text_embedding[:batch_size]
        
        # Apply Text Gated SAE
        gated_outputs, info = self.text_gated_sae(
            text_embed,
            [sae_activations] if sae_activations is not None else None
        )
        
        if len(gated_outputs) > sae_index:
            intervention = gated_outputs[sae_index] * self.intervention_strength
            intervention_spatial = intervention.permute(0, 3, 1, 2).to(device)
            
            return (output[0] + intervention_spatial,)
        
        return output


def create_text_gated_position_hooks(
    text_gated_sae: TextGatedSAE,
    pooled_text_embedding: torch.Tensor,
    sae_positions: Optional[List[str]] = None,
    intervention_strength: float = 1.0
) -> Dict[str, Callable]:
    """
    Create position-specific hooks for Text Gated SAE integration.
    
    Args:
        text_gated_sae: Text Gated SAE model
        pooled_text_embedding: Text embeddings from text_encoder_2.pooled_output  
        sae_positions: UNet positions to apply interventions
        intervention_strength: Scaling factor for interventions
        
    Returns:
        Dictionary mapping positions to hook functions
    """
    hook_manager = TextGatedSAEHook(
        text_gated_sae=text_gated_sae,
        pooled_text_embedding=pooled_text_embedding,
        sae_positions=sae_positions,
        intervention_strength=intervention_strength
    )
    
    position_hooks = {}
    for position in hook_manager.sae_positions:
        position_hooks[position] = hook_manager.create_hook_fn(position)
    
    return position_hooks


@torch.no_grad()
def text_gated_feature_intervention(
    text_gated_sae: TextGatedSAE,
    pooled_text_embedding: torch.Tensor,
    sae_index: int,
    intervention_strength: float = 1.0
) -> Callable:
    """
    Create a specific intervention hook for a single SAE position.
    
    Args:
        text_gated_sae: Text Gated SAE model
        pooled_text_embedding: Text embeddings
        sae_index: Index of the SAE to target (0-3)
        intervention_strength: Scaling factor for intervention
        
    Returns:
        Hook function for PyTorch module registration
    """
    def hook_fn(module, input, output):
        device = output[0].device
        
        # Compute residual
        diff = (output[0] - input[0]).permute(0, 2, 3, 1).to(text_gated_sae.device)
        
        # Handle batch dimension
        if diff.shape[0] == 2:  # CFG mode
            diff_uncond, diff_cond = diff.chunk(2, dim=0)
            target_diff = diff_cond
        else:  # Single branch
            target_diff = diff
        
        # Get SAE activations
        if sae_index < len(text_gated_sae.saes):
            sae = text_gated_sae.saes[sae_index]
            sae_activations = sae.encode(target_diff)
        else:
            sae_activations = None
        
        # Prepare text embedding
        batch_size = target_diff.shape[0]
        if pooled_text_embedding.shape[0] == 1:
            text_embed = pooled_text_embedding.expand(batch_size, -1)
        else:
            text_embed = pooled_text_embedding[:batch_size]
        
        # Apply Text Gated SAE
        gated_outputs, _ = text_gated_sae(
            text_embed,
            [sae_activations] if sae_activations is not None else None
        )
        
        if len(gated_outputs) > sae_index:
            intervention = gated_outputs[sae_index] * intervention_strength
            intervention_spatial = intervention.permute(0, 3, 1, 2).to(device)
            
            if diff.shape[0] == 2:  # CFG mode
                new_output = output[0].clone()
                new_output[1:] += intervention_spatial  # Apply to conditional branch
                return (new_output,)
            else:  # Single branch
                return (output[0] + intervention_spatial,)
        
        return output
    
    return hook_fn


@torch.no_grad() 
def text_gated_reconstruction_hook(
    text_gated_sae: TextGatedSAE,
    pooled_text_embedding: torch.Tensor,
    use_all_saes: bool = True
) -> Callable:
    """
    Create a hook that reconstructs features using all Text Gated SAEs.
    
    This can be used for analysis or to see the full reconstruction capability.
    
    Args:
        text_gated_sae: Text Gated SAE model
        pooled_text_embedding: Text embeddings
        use_all_saes: Whether to use all SAEs or just the text gating
        
    Returns:
        Hook function for reconstruction
    """
    def reconstruction_hook(module, input, output):
        device = output[0].device
        
        # Compute residual
        diff = (output[0] - input[0]).permute(0, 2, 3, 1).to(text_gated_sae.device)
        
        # Handle batch dimension
        if diff.shape[0] == 2:
            diff_uncond, diff_cond = diff.chunk(2, dim=0)
            target_diff = diff_cond
        else:
            target_diff = diff
        
        # Get all SAE activations if requested
        if use_all_saes:
            all_sae_activations = []
            for sae in text_gated_sae.saes:
                activations = sae.encode(target_diff)
                all_sae_activations.append(activations)
        else:
            all_sae_activations = None
        
        # Prepare text embedding
        batch_size = target_diff.shape[0]
        if pooled_text_embedding.shape[0] == 1:
            text_embed = pooled_text_embedding.expand(batch_size, -1)
        else:
            text_embed = pooled_text_embedding[:batch_size]
        
        # Apply Text Gated SAE with all activations
        gated_outputs, _ = text_gated_sae(text_embed, all_sae_activations)
        
        # Combine all outputs (this is for analysis purposes)
        if gated_outputs:
            combined_intervention = sum(gated_outputs) / len(gated_outputs)
            intervention_spatial = combined_intervention.permute(0, 3, 1, 2).to(device)
            
            if diff.shape[0] == 2:  # CFG mode
                new_output = input[0].clone()
                new_output[1:] += intervention_spatial
                return (new_output,)
            else:  # Single branch
                return (input[0] + intervention_spatial,)
        
        return output
    
    return reconstruction_hook
