"""
Configuration loader for LSTM sine wave demixer.

This module provides functionality to load configuration from YAML files and
environment variables, with environment variables taking precedence over
configuration file values.

Functions:
    load_config: Load configuration from YAML file and environment variables.
    get_env: Get value from environment variable with fallback.
    merge_configs: Merge two configuration dictionaries.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file and environment variables.

    Environment variables take precedence over configuration file values.
    Loads .env file if present in project root.

    Args:
        config_path (str, optional): Path to YAML configuration file.
            Defaults to "config/default.yaml".

    Returns:
        Dict[str, Any]: Configuration dictionary with all settings.

    Example:
        >>> config = load_config()
        >>> print(config['training']['batch_size'])
        256
        >>> config = load_config('config/custom.yaml')
    """
    # Load environment variables from .env file if it exists
    load_dotenv()

    # Determine config file path
    if config_path is None:
        config_path = get_env('CONFIG_PATH', 'config/default.yaml')

    # Load base configuration from YAML file
    config = load_yaml_config(config_path)

    # Override with environment variables
    config = apply_env_overrides(config)

    return config


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path (str): Path to YAML configuration file.

    Returns:
        Dict[str, Any]: Configuration dictionary.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        yaml.YAMLError: If config file is invalid YAML.
    """
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            f"Please create config/default.yaml or specify a valid path."
        )

    with open(config_file, 'r') as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise yaml.YAMLError(
                f"Error parsing configuration file {config_path}: {e}"
            )

    return config


def apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply environment variable overrides to configuration.

    Environment variables follow the pattern: SECTION_KEY=value
    For example: BATCH_SIZE=512 overrides config['training']['batch_size']

    Args:
        config (Dict[str, Any]): Base configuration dictionary.

    Returns:
        Dict[str, Any]: Configuration with environment variable overrides.
    """
    # Data overrides
    if 'DATA_DIR' in os.environ:
        config['data']['output_dir'] = os.getenv('DATA_DIR')

    # Paths overrides
    if 'CHECKPOINT_DIR' in os.environ:
        config['paths']['checkpoint_dir'] = os.getenv('CHECKPOINT_DIR')
    if 'PLOTS_DIR' in os.environ:
        config['paths']['plots_dir'] = os.getenv('PLOTS_DIR')
    if 'LOGS_DIR' in os.environ:
        config['paths']['logs_dir'] = os.getenv('LOGS_DIR')

    # Model overrides
    if 'LSTM_HIDDEN_SIZE' in os.environ:
        config['model']['hidden_size'] = int(os.getenv('LSTM_HIDDEN_SIZE'))

    # Training overrides
    if 'BATCH_SIZE' in os.environ:
        config['training']['batch_size'] = int(os.getenv('BATCH_SIZE'))
    if 'LEARNING_RATE' in os.environ:
        config['training']['learning_rate'] = float(os.getenv('LEARNING_RATE'))
    if 'NUM_EPOCHS' in os.environ:
        config['training']['epochs'] = int(os.getenv('NUM_EPOCHS'))

    # Seed overrides
    if 'SEED_GLOBAL' in os.environ:
        config['training']['seed'] = int(os.getenv('SEED_GLOBAL'))
        config['reproducibility']['seeds']['global'] = int(os.getenv('SEED_GLOBAL'))
    if 'SEED_DATA_TRAIN' in os.environ:
        config['data']['train_seed'] = int(os.getenv('SEED_DATA_TRAIN'))
        config['reproducibility']['seeds']['data_train'] = int(os.getenv('SEED_DATA_TRAIN'))
    if 'SEED_DATA_TEST' in os.environ:
        config['data']['test_seed'] = int(os.getenv('SEED_DATA_TEST'))
        config['reproducibility']['seeds']['data_test'] = int(os.getenv('SEED_DATA_TEST'))

    # Device overrides
    if 'DEVICE' in os.environ:
        config['device']['preference'] = os.getenv('DEVICE')

    # Logging overrides
    if 'LOG_LEVEL' in os.environ:
        config['logging']['level'] = os.getenv('LOG_LEVEL')

    return config


def get_env(key: str, default: Any = None) -> Any:
    """
    Get value from environment variable with fallback to default.

    Args:
        key (str): Environment variable name.
        default (Any, optional): Default value if env var not set.

    Returns:
        Any: Environment variable value or default.

    Example:
        >>> batch_size = get_env('BATCH_SIZE', 256)
        >>> data_dir = get_env('DATA_DIR', 'data/')
    """
    return os.getenv(key, default)


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two configuration dictionaries.

    Values from override dictionary take precedence over base dictionary.

    Args:
        base (Dict[str, Any]): Base configuration dictionary.
        override (Dict[str, Any]): Override configuration dictionary.

    Returns:
        Dict[str, Any]: Merged configuration dictionary.

    Example:
        >>> base = {'training': {'batch_size': 256, 'epochs': 20}}
        >>> override = {'training': {'batch_size': 512}}
        >>> merged = merge_configs(base, override)
        >>> print(merged['training']['batch_size'])
        512
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # Recursively merge nested dictionaries
            result[key] = merge_configs(result[key], value)
        else:
            # Override value
            result[key] = value

    return result


def save_config(config: Dict[str, Any], output_path: str) -> None:
    """
    Save configuration dictionary to YAML file.

    Args:
        config (Dict[str, Any]): Configuration dictionary to save.
        output_path (str): Path to output YAML file.

    Example:
        >>> config = load_config()
        >>> save_config(config, 'config/experiment_01.yaml')
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Configuration saved to: {output_path}")


def print_config(config: Dict[str, Any], indent: int = 0) -> None:
    """
    Pretty-print configuration dictionary.

    Args:
        config (Dict[str, Any]): Configuration dictionary to print.
        indent (int, optional): Indentation level. Defaults to 0.

    Example:
        >>> config = load_config()
        >>> print_config(config)
    """
    for key, value in config.items():
        if isinstance(value, dict):
            print('  ' * indent + f"{key}:")
            print_config(value, indent + 1)
        else:
            print('  ' * indent + f"{key}: {value}")


# Example usage
if __name__ == '__main__':
    print("Loading configuration...")

    try:
        config = load_config()
        print("\n=== Configuration Loaded ===\n")
        print_config(config)

        # Example: Access nested configuration
        print("\n=== Example Access ===")
        print(f"Batch size: {config['training']['batch_size']}")
        print(f"Learning rate: {config['training']['learning_rate']}")
        print(f"Hidden size: {config['model']['hidden_size']}")

    except Exception as e:
        print(f"Error loading configuration: {e}")
