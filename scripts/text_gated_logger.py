"""
Custom logger for Text Gated SAE training without wandb.

This logger provides similar functionality to the wandb-based logger in train_sae.py
but writes logs to files and console instead.
"""

import torch
import json
import os
import csv
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List


class TextGatedLogger:
    """
    Logger for Text Gated SAE training without wandb.
    
    This logger records and tracks training metrics, loss components, 
    and saves logs to files for later analysis.
    """
    
    def __init__(
        self,
        sae_name: str,
        log_dir: str = "./logs",
        dummy: bool = False,
        summary_interval: int = 100,
        csv_logging: bool = True,
        json_logging: bool = True
    ):
        """
        Initialize Text Gated Logger.
        
        Args:
            sae_name: Name of the SAE being trained
            log_dir: Directory to save logs
            dummy: If True, logger is disabled (for distributed training rank > 0)
            summary_interval: Interval (in steps) to print summary statistics
            csv_logging: Whether to save logs as CSV files
            json_logging: Whether to save logs as JSON files
        """
        self.enabled = not dummy
        self.sae_name = sae_name
        self.log_dir = log_dir
        self.summary_interval = summary_interval
        
        # Logging settings
        self.csv_logging = csv_logging
        self.json_logging = json_logging
        
        # Tracked values
        self.vals: Dict[str, Any] = {}
        self.history: Dict[str, list] = {}
        self.step_history: List[int] = []
        self.current_step = 0
        
        # Create log directory
        if self.enabled:
            os.makedirs(self.log_dir, exist_ok=True)
            
            # Create initial log files
            self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file = os.path.join(self.log_dir, f"{self.sae_name}_{self.timestamp}.log")
            
            print(f"Created log directory: {self.log_dir}")
    
    def logkv(self, k: str, v: Any) -> Any:
        """
        Log a key-value pair.
        
        Args:
            k: Key for the metric
            v: Value to log (can be torch.Tensor, float, int, etc.)
            
        Returns:
            The original value v (for chaining in loss computations)
        """
        if not self.enabled:
            return v
        
        # Convert torch.Tensor to Python scalar if necessary
        if isinstance(v, torch.Tensor):
            if v.numel() == 1:
                v = v.item()
            else:
                v = v.detach().cpu().numpy()
        
        # Store in current values
        prefix = f'{self.sae_name}/' if self.sae_name else ''
        self.vals[f'{prefix}{k}'] = v
        
        return v
    
    def dumpkvs(self, step: int) -> None:
        """
        Dump current key-value pairs to history and optionally save to files.
        
        Args:
            step: Current training step
        """
        if not self.enabled:
            self.vals = {}
            return
        
        self.current_step = step
        
        # Add step to values
        self.vals['step'] = step
        
        # Add to history
        for k, v in self.vals.items():
            if k not in self.history:
                self.history[k] = []
            self.history[k].append(v)
        
        self.step_history.append(step)
        
        # Print summary if at interval
        if step % self.summary_interval == 0:
            self._print_summary()
        
        # Save to files if enabled
        if self.csv_logging:
            self._save_to_csv()
        
        if self.json_logging:
            self._save_to_json()
        
        # Clear current values
        self.vals = {}
    
    def _print_summary(self) -> None:
        """Print summary of recent metrics to console."""
        if not self.history:
            return
        
        # Get the most recent values
        recent = {k: v[-1] for k, v in self.history.items() if v}
        
        # Format output
        print(f"\n=== Step {self.current_step} Summary ===")
        
        # Group common metrics
        loss_metrics = {k: v for k, v in recent.items() if 'loss' in k.lower()}
        gate_metrics = {k: v for k, v in recent.items() if 'gate' in k.lower()}
        other_metrics = {k: v for k, v in recent.items() 
                        if k not in loss_metrics and k not in gate_metrics and k != 'step'}
        
        # Print losses
        if loss_metrics:
            print("Losses:")
            for k, v in sorted(loss_metrics.items()):
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")
                else:
                    print(f"  {k}: {v}")
        
        # Print gate metrics  
        if gate_metrics:
            print("\nGate Metrics:")
            for k, v in sorted(gate_metrics.items()):
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")
                else:
                    print(f"  {k}: {v}")
        
        # Print other metrics
        if other_metrics:
            print("\nOther Metrics:")
            for k, v in sorted(other_metrics.items()):
                if isinstance(v, float):
                    print(f"  {k}: {v:.6f}")
                else:
                    print(f"  {k}: {v}")
        
        print("=" * 40)
    
    def _save_to_csv(self) -> None:
        """Save current history to CSV file."""
        if not self.history:
            return
            
        try:
            csv_filename = os.path.join(self.log_dir, f"{self.sae_name}_{self.timestamp}.csv")
            file_exists = os.path.exists(csv_filename)
            
            with open(csv_filename, 'a', newline='') as f:
                writer = csv.writer(f)
                
                # Write header if file doesn't exist
                if not file_exists:
                    headers = ['step'] + [k for k in self.history.keys() if k != 'step']
                    writer.writerow(headers)
                
                # Write latest row
                row = [self.current_step]
                for k in self.history.keys():
                    if k != 'step':
                        row.append(self.history[k][-1] if self.history[k] else '')
                writer.writerow(row)
                
        except Exception as e:
            print(f"Warning: Failed to write CSV: {e}")
    
    def _save_to_json(self) -> None:
        """Save current history to JSON file."""
        try:
            json_filename = os.path.join(self.log_dir, f"{self.sae_name}_{self.timestamp}.json")
            
            # Prepare data for JSON serialization
            json_data = {
                'sae_name': self.sae_name,
                'timestamp': self.timestamp,
                'history': self.history,
                'step_history': self.step_history
            }
            
            # Convert numpy arrays to lists for JSON serialization
            def convert_for_json(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, torch.Tensor):
                    return obj.cpu().numpy().tolist() if obj.is_cuda else obj.numpy().tolist()
                return obj
            
            # Write to file
            with open(json_filename, 'w') as f:
                json.dump(json_data, f, default=convert_for_json, indent=2)
                
        except Exception as e:
            print(f"Warning: Failed to write JSON: {e}")
    
    def get_history(self, key: str) -> list:
        """
        Get history of a specific metric.
        
        Args:
            key: Metric key
            
        Returns:
            List of historical values for the metric
        """
        return self.history.get(key, [])
    
    def get_latest(self, key: str) -> Optional[Any]:
        """
        Get the latest value of a specific metric.
        
        Args:
            key: Metric key
            
        Returns:
            Latest value or None if not available
        """
        history = self.history.get(key)
        return history[-1] if history else None
    
    def reset_history(self) -> None:
        """Clear all history (useful between training runs)."""
        self.history.clear()
        self.step_history.clear()
        self.vals = {}
        self.current_step = 0
    
    def save_config(self, config: Dict[str, Any]) -> None:
        """
        Save configuration to file.
        
        Args:
            config: Configuration dictionary
        """
        if not self.enabled:
            return
            
        try:
            config_filename = os.path.join(self.log_dir, f"{self.sae_name}_{self.timestamp}_config.json")
            with open(config_filename, 'w') as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save config: {e}")


class LossTracker:
    """
    Helper class for tracking and aggregating different loss components.
    """
    
    def __init__(self, logger: TextGatedLogger, prefix: str = ""):
        """
        Initialize LossTracker.
        
        Args:
            logger: Logger to use for recording losses
            prefix: Prefix to add to loss names
        """
        self.logger = logger
        self.prefix = f"{prefix}_" if prefix else ""
        
        # Accumulators
        self.total_loss = 0.0
        self.reconstruction_loss = 0.0
        self.gate_penalty_loss = 0.0
        self.count = 0
    
    def add_batch(
        self,
        total_loss: torch.Tensor,
        reconstruction_loss: torch.Tensor,
        gate_penalty_loss: torch.Tensor,
        batch_size: int
    ) -> None:
        """
        Add losses from a batch.
        
        Args:
            total_loss: Total loss for the batch
            reconstruction_loss: Reconstruction loss component
            gate_penalty_loss: Gate penalty loss component
            batch_size: Size of the batch
        """
        # Convert tensors to floats
        total_loss_val = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        rec_loss_val = reconstruction_loss.item() if isinstance(reconstruction_loss, torch.Tensor) else reconstruction_loss
        gate_loss_val = gate_penalty_loss.item() if isinstance(gate_penalty_loss, torch.Tensor) else gate_penalty_loss
        
        # Accumulate
        self.total_loss += total_loss_val * batch_size
        self.reconstruction_loss += rec_loss_val * batch_size
        self.gate_penalty_loss += gate_loss_val * batch_size
        self.count += batch_size
    
    def compute_epoch_metrics(self) -> Dict[str, float]:
        """
        Compute average metrics for the epoch.
        
        Returns:
            Dictionary with average loss values
        """
        if self.count == 0:
            return {}
        
        return {
            f"{self.prefix}total_loss": self.total_loss / self.count,
            f"{self.prefix}reconstruction_loss": self.reconstruction_loss / self.count,
            f"{self.prefix}gate_penalty_loss": self.gate_penalty_loss / self.count
        }
    
    def log_epoch_metrics(self, epoch: int) -> None:
        """
        Log epoch metrics and reset accumulators.
        
        Args:
            epoch: Current epoch number
        """
        metrics = self.compute_epoch_metrics()
        for k, v in metrics.items():
            self.logger.logkv(k, v)
            # Also log without prefix for backward compatibility
            base_key = k.split('_')[-1]
            self.logger.logkv(f"epoch_{base_key}", v)
        
        self.logger.logkv("epoch", epoch)
        self.logger.dumpkvs(epoch * 1000)  # Use epoch * 1000 as step for epoch-level logging
        
        # Reset for next epoch
        self.reset()
    
    def reset(self) -> None:
        """Reset all accumulators."""
        self.total_loss = 0.0
        self.reconstruction_loss = 0.0
        self.gate_penalty_loss = 0.0
        self.count = 0
