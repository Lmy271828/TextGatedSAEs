"""
Text Gated Sparse Autoencoder implementation for SDXL text-to-image editing.

This module implements the text-gated mechanism that allows text prompts to control
SAE feature activations in different UNet blocks during image generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import json
from typing import List, Dict, Optional, Tuple
from .sae import SparseAutoencoder


class TextGatedSAE(nn.Module):
    """
    Text Gated Sparse Autoencoder that uses text embeddings to gate SAE features.
    
    This module takes pooled text embeddings and generates gating vectors and magnitude
    vectors for multiple SAE blocks, enabling text-controlled image editing.
    """
    
    def __init__(
        self,
        text_embed_dim: int,
        n_saes: int = 4,
        sae_hidden_dim: int = 5120,
        sae_output_dim: int = 1280,
        sae_paths: Optional[List[str]] = None,
        device: str = "cuda"
    ):
        """
        Initialize Text Gated SAE.
        
        Args:
            text_embed_dim: Dimension of text embeddings (pooled_output from text_encoder_2)
            n_saes: Number of SAE blocks to control (default: 4)
            sae_hidden_dim: Hidden dimension of SAEs (default: 5120)
            sae_output_dim: Output dimension of SAEs (default: 1280)
            sae_paths: Paths to pre-trained SAE checkpoints
            device: Device to run on
        """
        super().__init__()
        
        self.text_embed_dim = text_embed_dim
        self.n_saes = n_saes
        self.sae_hidden_dim = sae_hidden_dim
        self.sae_output_dim = sae_output_dim
        self.device = device
        
        # Gate matrices: W_gate_i for i = 0,1,2,3
        self.gate_matrices = nn.ModuleList([
            nn.Linear(text_embed_dim, sae_hidden_dim, bias=True)
            for _ in range(n_saes)
        ])
        
        # Magnitude matrices: W_mag_i for i = 0,1,2,3  
        self.magnitude_matrices = nn.ModuleList([
            nn.Linear(text_embed_dim, sae_hidden_dim, bias=True)
            for _ in range(n_saes)
        ])
        
        # Initialize magnitude matrices and biases to zero as specified
        for mag_layer in self.magnitude_matrices:
            nn.init.zeros_(mag_layer.weight)
            nn.init.zeros_(mag_layer.bias)
        
        # Load pre-trained SAEs (frozen)
        self.saes = nn.ModuleList()
        if sae_paths:
            for path in sae_paths:
                sae = SparseAutoencoder.load_from_disk(path)
                sae.requires_grad_(False)  # Freeze SAEs
                self.saes.append(sae)
        
        # Straight-through estimator for gating
        self.register_buffer('_dummy', torch.tensor(0.0))
    
    def _straight_through_gate(self, pi_values: torch.Tensor) -> torch.Tensor:
        """
        Apply straight-through estimator for binary gating.
        Forward: binary indicator function I(π_i(x) > 0)
        Backward: gradient flows through π_i(x)
        """
        # Forward pass: binary indicator
        gates = (pi_values > 0).float()
        
        # Straight-through estimator: use pi_values for gradients
        gates = gates + pi_values - pi_values.detach()
        
        return gates
    
    def forward(
        self, 
        pooled_text_embedding: torch.Tensor,
        sae_activations: Optional[List[torch.Tensor]] = None
    ) -> Tuple[List[torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Forward pass of Text Gated SAE.
        
        Args:
            pooled_text_embedding: Pooled text embedding from text_encoder_2 [batch_size, text_embed_dim]
            sae_activations: Optional pre-computed SAE activations for each block
            
        Returns:
            List of conditioned feature maps for each SAE block
            Dictionary containing intermediate values for loss computation
        """
        batch_size = pooled_text_embedding.size(0)
        
        # Compute π_i(x) = ReLU(W_gate_i * x + b_gate_i) for i = 0,1,2,3
        pi_values = []
        for i, gate_layer in enumerate(self.gate_matrices):
            pi_i = F.relu(gate_layer(pooled_text_embedding))  # [batch_size, sae_hidden_dim]
            pi_values.append(pi_i)
        
        # Compute g_i(x) = I(π_i(x)) using straight-through estimator
        gates = []
        for pi_i in pi_values:
            g_i = self._straight_through_gate(pi_i)  # [batch_size, sae_hidden_dim]
            gates.append(g_i)
        
        # Compute m_i(x) = W_mag_i * x + b_mag_i
        magnitudes = []
        for i, mag_layer in enumerate(self.magnitude_matrices):
            m_i = mag_layer(pooled_text_embedding)  # [batch_size, sae_hidden_dim]
            magnitudes.append(m_i)
        
        # Compute h_i(x) = g_i(x) * m_i(x) (element-wise product)
        gated_features = []
        for g_i, m_i in zip(gates, magnitudes):
            h_i = g_i * m_i  # [batch_size, sae_hidden_dim]
            gated_features.append(h_i)
        
        # Add SAE activations if provided and decode
        conditioned_outputs = []
        for i, h_i in enumerate(gated_features):
            if sae_activations is not None and i < len(sae_activations):
                # Add gated features to SAE activations
                combined_features = sae_activations[i] + h_i
            else:
                combined_features = h_i
            
            # Decode using corresponding SAE decoder (if available)
            if i < len(self.saes):
                # Reshape for spatial dimensions if needed (assuming 16x16 feature maps)
                if combined_features.dim() == 2:
                    # Reshape from [batch_size, sae_hidden_dim] to [batch_size, 16, 16, sae_hidden_dim]
                    spatial_size = int((combined_features.size(1) // self.sae_hidden_dim) ** 0.5) if combined_features.size(1) != self.sae_hidden_dim else 16
                    if combined_features.size(1) == self.sae_hidden_dim:
                        # Already in correct shape for decoding
                        decoded = self.saes[i].decoder(combined_features) + self.saes[i].pre_bias
                    else:
                        # Reshape spatial features
                        combined_features = combined_features.view(batch_size, spatial_size, spatial_size, -1)
                        decoded = self.saes[i].decoder(combined_features.view(-1, combined_features.size(-1)))
                        decoded = (decoded + self.saes[i].pre_bias).view(batch_size, spatial_size, spatial_size, -1)
                else:
                    # Handle spatial features [batch_size, h, w, hidden_dim]
                    orig_shape = combined_features.shape
                    flattened = combined_features.view(-1, combined_features.size(-1))
                    decoded = self.saes[i].decoder(flattened) + self.saes[i].pre_bias
                    decoded = decoded.view(*orig_shape[:-1], -1)
                
                conditioned_outputs.append(decoded)
            else:
                # No SAE decoder available, use identity
                conditioned_outputs.append(combined_features)
        
        # Return values for loss computation
        info = {
            'pi_values': pi_values,           # For L1 gate penalty
            'gates': gates,                   # Binary gates
            'magnitudes': magnitudes,         # Magnitude vectors
            'gated_features': gated_features  # Final gated features h_i
        }
        
        return conditioned_outputs, info
    
    def compute_gate_penalty(self, pi_values: List[torch.Tensor]) -> torch.Tensor:
        """
        Compute L1 penalty on gate activations: λ_gate * ||π_i(x)||_1
        """
        total_penalty = 0.0
        for pi_i in pi_values:
            total_penalty += pi_i.abs().sum()
        return total_penalty / len(pi_values)  # Average over SAE blocks
    
    def get_adaptive_dims(self, sample_text_embedding: torch.Tensor) -> Tuple[int, int, int]:
        """
        Adaptively determine dimensions from sample inputs via hooks.
        This allows the model to work with different architectures.
        """
        text_dim = sample_text_embedding.size(-1)
        
        # These can be overridden based on the specific SAE configurations
        sae_hidden = self.sae_hidden_dim
        sae_output = self.sae_output_dim
        
        # If SAEs are loaded, get actual dimensions
        if len(self.saes) > 0:
            sae_hidden = self.saes[0].n_dirs
            sae_output = self.saes[0].d_model
            
        return text_dim, sae_hidden, sae_output
    
    def save_to_disk(self, path: str):
        """Save Text Gated SAE to disk."""
        os.makedirs(path, exist_ok=True)
        
        config = {
            'text_embed_dim': self.text_embed_dim,
            'n_saes': self.n_saes,
            'sae_hidden_dim': self.sae_hidden_dim,
            'sae_output_dim': self.sae_output_dim,
        }
        
        with open(os.path.join(path, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        
        # Save only the trainable parameters (gate and magnitude matrices)
        trainable_state = {
            'gate_matrices': [layer.state_dict() for layer in self.gate_matrices],
            'magnitude_matrices': [layer.state_dict() for layer in self.magnitude_matrices],
        }
        
        torch.save(trainable_state, os.path.join(path, 'text_gated_sae.pth'))
    
    @classmethod
    def load_from_disk(
        cls, 
        path: str, 
        sae_paths: Optional[List[str]] = None,
        device: str = "cuda"
    ):
        """Load Text Gated SAE from disk."""
        with open(os.path.join(path, 'config.json'), 'r') as f:
            config = json.load(f)
        
        model = cls(
            text_embed_dim=config['text_embed_dim'],
            n_saes=config['n_saes'],
            sae_hidden_dim=config['sae_hidden_dim'],
            sae_output_dim=config['sae_output_dim'],
            sae_paths=sae_paths,
            device=device
        )
        
        # Load trainable parameters
        state = torch.load(os.path.join(path, 'text_gated_sae.pth'), map_location=device)
        
        for i, gate_state in enumerate(state['gate_matrices']):
            model.gate_matrices[i].load_state_dict(gate_state)
        
        for i, mag_state in enumerate(state['magnitude_matrices']):
            model.magnitude_matrices[i].load_state_dict(mag_state)
        
        return model.to(device)


class TextGatedSAELoss(nn.Module):
    """Loss function for Text Gated SAE training."""
    
    def __init__(self, lambda_gate: float = 0.01):
        super().__init__()
        self.lambda_gate = lambda_gate
    
    def forward(
        self,
        reconstructed: torch.Tensor,
        target: torch.Tensor,
        pi_values: List[torch.Tensor],
        text_gated_sae: TextGatedSAE
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total loss: L_rec + λ_gate * L_gate
        
        Args:
            reconstructed: Reconstructed VAE feature map
            target: Target VAE feature map
            pi_values: Gate pre-activations for penalty
            text_gated_sae: TextGatedSAE model for penalty computation
        
        Returns:
            Total loss and loss components dictionary
        """
        # Reconstruction loss (MSE)
        l_rec = F.mse_loss(reconstructed, target)
        
        # Gate penalty (L1 on pre-activations)
        l_gate = text_gated_sae.compute_gate_penalty(pi_values)
        
        # Total loss
        total_loss = l_rec + self.lambda_gate * l_gate
        
        loss_dict = {
            'total_loss': total_loss,
            'reconstruction_loss': l_rec,
            'gate_penalty': l_gate,
            'weighted_gate_penalty': self.lambda_gate * l_gate
        }
        
        return total_loss, loss_dict
