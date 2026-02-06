"""
Utility functions for configuration management.
"""
import yaml
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration manager for the project."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to configuration YAML file
        """
        # Find project root (where config directory exists)
        if Path(config_path).is_absolute():
            self.config_path = Path(config_path)
        else:
            # Get the directory containing this file (src/utils)
            current_file = Path(__file__).resolve()
            # Navigate up to project root (src/utils -> src -> project_root)
            project_root = current_file.parent.parent.parent
            self.config_path = project_root / config_path
        
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        with open(self.config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports nested keys with dot notation).
        
        Args:
            key: Configuration key (e.g., 'data.raw_data_path')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def __getitem__(self, key: str) -> Any:
        """Get configuration value using dict-like syntax."""
        return self.get(key)


# Global config instance
config = Config()
