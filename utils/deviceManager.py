"""
Device Manager Module
Manages PyTorch device selection (CPU/GPU) and memory optimization
"""

import torch
import logging
from typing import Optional, Union

logger = logging.getLogger(__name__)


class DeviceManager:
    """
    Enterprise-level device management for PyTorch
    """
    
    def __init__(self, preferredDevice: Optional[str] = None, gpuId: int = 0):
        """
        Initialize device manager
        
        Args:
            preferredDevice: Preferred device ('cuda', 'cpu', or None for auto)
            gpuId: GPU ID to use if multiple GPUs available
        """
        self.gpuId = gpuId
        self.device = self._selectDevice(preferredDevice)
        self._logDeviceInfo()
    
    def _selectDevice(self, preferredDevice: Optional[str]) -> torch.device:
        """
        Select appropriate device based on availability and preference
        
        Args:
            preferredDevice: User preference
            
        Returns:
            torch.device instance
        """
        if preferredDevice == 'cpu':
            return torch.device('cpu')
        
        if torch.cuda.is_available():
            if preferredDevice == 'cuda' or preferredDevice is None:
                deviceName = f'cuda:{self.gpuId}' if torch.cuda.device_count() > 1 else 'cuda'
                return torch.device(deviceName)
        
        # Fallback to CPU
        if preferredDevice == 'cuda':
            logger.warning("CUDA requested but not available. Falling back to CPU.")
        
        return torch.device('cpu')
    
    def _logDeviceInfo(self):
        """Log device information"""
        if self.device.type == 'cuda':
            logger.info(f"Using device: {self.device}")
            logger.info(f"GPU Name: {torch.cuda.get_device_name(self.device)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(self.device).total_memory / 1e9:.2f} GB")
            logger.info(f"CUDA Version: {torch.version.cuda}")
        else:
            logger.info(f"Using device: CPU")
    
    def getDevice(self) -> torch.device:
        """
        Get current device
        
        Returns:
            torch.device instance
        """
        return self.device
    
    def moveToDevice(self, data: Union[torch.Tensor, torch.nn.Module]) -> Union[torch.Tensor, torch.nn.Module]:
        """
        Move tensor or model to current device
        
        Args:
            data: Tensor or model to move
            
        Returns:
            Data on target device
        """
        return data.to(self.device)
    
    def emptyCache(self):
        """Empty CUDA cache if using GPU"""
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
            logger.debug("CUDA cache emptied")
    
    def getMemoryUsage(self) -> dict:
        """
        Get current memory usage
        
        Returns:
            Dictionary with memory statistics
        """
        if self.device.type == 'cuda':
            allocated = torch.cuda.memory_allocated(self.device) / 1e9
            reserved = torch.cuda.memory_reserved(self.device) / 1e9
            maxAllocated = torch.cuda.max_memory_allocated(self.device) / 1e9
            
            return {
                'allocated_gb': allocated,
                'reserved_gb': reserved,
                'max_allocated_gb': maxAllocated,
                'device': str(self.device)
            }
        else:
            return {
                'device': 'cpu',
                'message': 'Memory stats not available for CPU'
            }
    
    def resetPeakMemory(self):
        """Reset peak memory statistics"""
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
            logger.debug("Peak memory statistics reset")
    
    def setMemoryFraction(self, fraction: float = 0.9):
        """
        Set maximum memory fraction to use
        
        Args:
            fraction: Fraction of GPU memory to use (0.0 to 1.0)
        """
        if self.device.type == 'cuda':
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            logger.info(f"Set memory fraction to {fraction}")
    
    def isCudaAvailable(self) -> bool:
        """Check if CUDA is available"""
        return torch.cuda.is_available()
    
    def getCudaDeviceCount(self) -> int:
        """Get number of available CUDA devices"""
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    
    def synchronize(self):
        """Synchronize CUDA operations"""
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)


# Singleton instance
_deviceManagerInstance: Optional[DeviceManager] = None


def getDeviceManager(preferredDevice: Optional[str] = None, gpuId: int = 0) -> DeviceManager:
    """
    Get singleton instance of DeviceManager
    
    Args:
        preferredDevice: Preferred device
        gpuId: GPU ID
        
    Returns:
        DeviceManager instance
    """
    global _deviceManagerInstance
    
    if _deviceManagerInstance is None:
        _deviceManagerInstance = DeviceManager(preferredDevice, gpuId)
    
    return _deviceManagerInstance
