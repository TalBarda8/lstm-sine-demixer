"""
Comprehensive unit tests for config_loader.py module.

Tests cover:
- Configuration loading from YAML files
- Environment variable overrides
- Configuration merging
- Error handling
"""

import sys
import os
import tempfile
import shutil

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import yaml

from config_loader import (
    load_config,
    load_yaml_config,
    apply_env_overrides,
    get_env,
    merge_configs,
    save_config,
    print_config
)


class TestLoadYamlConfig:
    """Test suite for load_yaml_config function."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_load_yaml_config_basic(self):
        """Test loading a basic YAML config."""
        config_path = os.path.join(self.temp_dir, 'test_config.yaml')
        config_data = {
            'training': {'batch_size': 256, 'epochs': 20},
            'model': {'hidden_size': 32}
        }

        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)

        loaded_config = load_yaml_config(config_path)

        assert loaded_config['training']['batch_size'] == 256
        assert loaded_config['training']['epochs'] == 20
        assert loaded_config['model']['hidden_size'] == 32

    def test_load_yaml_config_nested(self):
        """Test loading nested YAML config."""
        config_path = os.path.join(self.temp_dir, 'nested_config.yaml')
        config_data = {
            'level1': {
                'level2': {
                    'level3': {
                        'value': 42
                    }
                }
            }
        }

        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)

        loaded_config = load_yaml_config(config_path)

        assert loaded_config['level1']['level2']['level3']['value'] == 42

    def test_load_yaml_config_file_not_found(self):
        """Test loading non-existent config file."""
        with pytest.raises(FileNotFoundError):
            load_yaml_config('nonexistent_config.yaml')

    def test_load_yaml_config_invalid_yaml(self):
        """Test loading invalid YAML file."""
        config_path = os.path.join(self.temp_dir, 'invalid.yaml')

        with open(config_path, 'w') as f:
            f.write("invalid: yaml: content:\n  - broken")

        with pytest.raises(yaml.YAMLError):
            load_yaml_config(config_path)


class TestApplyEnvOverrides:
    """Test suite for apply_env_overrides function."""

    def setup_method(self):
        """Save original environment variables."""
        self.original_env = os.environ.copy()

    def teardown_method(self):
        """Restore original environment variables."""
        os.environ.clear()
        os.environ.update(self.original_env)

    def test_apply_env_overrides_data_dir(self):
        """Test DATA_DIR override."""
        config = {'data': {'output_dir': 'default_data/'}}
        os.environ['DATA_DIR'] = 'custom_data/'

        result = apply_env_overrides(config)

        assert result['data']['output_dir'] == 'custom_data/'

    def test_apply_env_overrides_checkpoint_dir(self):
        """Test CHECKPOINT_DIR override."""
        config = {'paths': {'checkpoint_dir': 'default_runs/'}}
        os.environ['CHECKPOINT_DIR'] = 'custom_runs/'

        result = apply_env_overrides(config)

        assert result['paths']['checkpoint_dir'] == 'custom_runs/'

    def test_apply_env_overrides_batch_size(self):
        """Test BATCH_SIZE override."""
        config = {'training': {'batch_size': 256}}
        os.environ['BATCH_SIZE'] = '512'

        result = apply_env_overrides(config)

        assert result['training']['batch_size'] == 512

    def test_apply_env_overrides_learning_rate(self):
        """Test LEARNING_RATE override."""
        config = {'training': {'learning_rate': 0.001}}
        os.environ['LEARNING_RATE'] = '0.0005'

        result = apply_env_overrides(config)

        assert result['training']['learning_rate'] == 0.0005

    def test_apply_env_overrides_num_epochs(self):
        """Test NUM_EPOCHS override."""
        config = {'training': {'epochs': 20}}
        os.environ['NUM_EPOCHS'] = '50'

        result = apply_env_overrides(config)

        assert result['training']['epochs'] == 50

    def test_apply_env_overrides_lstm_hidden_size(self):
        """Test LSTM_HIDDEN_SIZE override."""
        config = {'model': {'hidden_size': 32}}
        os.environ['LSTM_HIDDEN_SIZE'] = '64'

        result = apply_env_overrides(config)

        assert result['model']['hidden_size'] == 64

    def test_apply_env_overrides_seed_global(self):
        """Test SEED_GLOBAL override."""
        config = {
            'training': {'seed': 42},
            'reproducibility': {'seeds': {'global': 42}}
        }
        os.environ['SEED_GLOBAL'] = '999'

        result = apply_env_overrides(config)

        assert result['training']['seed'] == 999
        assert result['reproducibility']['seeds']['global'] == 999

    def test_apply_env_overrides_device(self):
        """Test DEVICE override."""
        config = {'device': {'preference': 'auto'}}
        os.environ['DEVICE'] = 'cpu'

        result = apply_env_overrides(config)

        assert result['device']['preference'] == 'cpu'

    def test_apply_env_overrides_log_level(self):
        """Test LOG_LEVEL override."""
        config = {'logging': {'level': 'INFO'}}
        os.environ['LOG_LEVEL'] = 'DEBUG'

        result = apply_env_overrides(config)

        assert result['logging']['level'] == 'DEBUG'

    def test_apply_env_overrides_multiple(self):
        """Test multiple overrides simultaneously."""
        config = {
            'training': {'batch_size': 256, 'learning_rate': 0.001},
            'model': {'hidden_size': 32}
        }
        os.environ['BATCH_SIZE'] = '512'
        os.environ['LEARNING_RATE'] = '0.0005'
        os.environ['LSTM_HIDDEN_SIZE'] = '64'

        result = apply_env_overrides(config)

        assert result['training']['batch_size'] == 512
        assert result['training']['learning_rate'] == 0.0005
        assert result['model']['hidden_size'] == 64

    def test_apply_env_overrides_no_env_vars(self):
        """Test that config is unchanged when no env vars set."""
        config = {
            'training': {'batch_size': 256},
            'model': {'hidden_size': 32}
        }

        # Clear all relevant env vars
        for key in ['BATCH_SIZE', 'LSTM_HIDDEN_SIZE', 'LEARNING_RATE']:
            os.environ.pop(key, None)

        result = apply_env_overrides(config)

        assert result['training']['batch_size'] == 256
        assert result['model']['hidden_size'] == 32


class TestGetEnv:
    """Test suite for get_env function."""

    def setup_method(self):
        """Save original environment variables."""
        self.original_env = os.environ.copy()

    def teardown_method(self):
        """Restore original environment variables."""
        os.environ.clear()
        os.environ.update(self.original_env)

    def test_get_env_existing_variable(self):
        """Test getting existing environment variable."""
        os.environ['TEST_VAR'] = 'test_value'

        result = get_env('TEST_VAR')

        assert result == 'test_value'

    def test_get_env_missing_with_default(self):
        """Test getting missing variable with default."""
        os.environ.pop('MISSING_VAR', None)

        result = get_env('MISSING_VAR', 'default_value')

        assert result == 'default_value'

    def test_get_env_missing_without_default(self):
        """Test getting missing variable without default."""
        os.environ.pop('MISSING_VAR', None)

        result = get_env('MISSING_VAR')

        assert result is None

    def test_get_env_numeric_string(self):
        """Test that numeric values are returned as strings."""
        os.environ['NUMERIC_VAR'] = '123'

        result = get_env('NUMERIC_VAR')

        assert result == '123'
        assert isinstance(result, str)


class TestMergeConfigs:
    """Test suite for merge_configs function."""

    def test_merge_configs_simple(self):
        """Test merging simple configs."""
        base = {'a': 1, 'b': 2}
        override = {'b': 3, 'c': 4}

        result = merge_configs(base, override)

        assert result == {'a': 1, 'b': 3, 'c': 4}

    def test_merge_configs_nested(self):
        """Test merging nested configs."""
        base = {
            'training': {'batch_size': 256, 'epochs': 20},
            'model': {'hidden_size': 32}
        }
        override = {
            'training': {'batch_size': 512},
            'evaluation': {'metrics': ['mse']}
        }

        result = merge_configs(base, override)

        assert result['training']['batch_size'] == 512
        assert result['training']['epochs'] == 20  # Preserved from base
        assert result['model']['hidden_size'] == 32  # Preserved from base
        assert result['evaluation']['metrics'] == ['mse']

    def test_merge_configs_deep_nesting(self):
        """Test merging deeply nested configs."""
        base = {
            'level1': {
                'level2': {
                    'level3': {
                        'value': 1,
                        'other': 2
                    }
                }
            }
        }
        override = {
            'level1': {
                'level2': {
                    'level3': {
                        'value': 999
                    }
                }
            }
        }

        result = merge_configs(base, override)

        assert result['level1']['level2']['level3']['value'] == 999
        assert result['level1']['level2']['level3']['other'] == 2

    def test_merge_configs_empty_override(self):
        """Test merging with empty override."""
        base = {'a': 1, 'b': 2}
        override = {}

        result = merge_configs(base, override)

        assert result == base

    def test_merge_configs_empty_base(self):
        """Test merging with empty base."""
        base = {}
        override = {'a': 1, 'b': 2}

        result = merge_configs(base, override)

        assert result == override

    def test_merge_configs_list_override(self):
        """Test that lists are replaced, not merged."""
        base = {'items': [1, 2, 3]}
        override = {'items': [4, 5]}

        result = merge_configs(base, override)

        assert result['items'] == [4, 5]

    def test_merge_configs_type_change(self):
        """Test that types can be changed in override."""
        base = {'value': 123}
        override = {'value': 'string'}

        result = merge_configs(base, override)

        assert result['value'] == 'string'


class TestSaveConfig:
    """Test suite for save_config function."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_save_config_creates_file(self):
        """Test that save_config creates a file."""
        config = {'training': {'batch_size': 256}}
        output_path = os.path.join(self.temp_dir, 'saved_config.yaml')

        save_config(config, output_path)

        assert os.path.exists(output_path)

    def test_save_config_creates_directory(self):
        """Test that save_config creates parent directories."""
        config = {'model': {'hidden_size': 32}}
        output_path = os.path.join(self.temp_dir, 'nested', 'dir', 'config.yaml')

        save_config(config, output_path)

        assert os.path.exists(output_path)

    def test_save_config_content(self):
        """Test that saved config can be loaded back."""
        config = {
            'training': {'batch_size': 256, 'epochs': 20},
            'model': {'hidden_size': 32}
        }
        output_path = os.path.join(self.temp_dir, 'config.yaml')

        save_config(config, output_path)

        # Load back and compare
        loaded_config = load_yaml_config(output_path)

        assert loaded_config == config

    def test_save_config_nested(self):
        """Test saving nested config."""
        config = {
            'level1': {
                'level2': {
                    'level3': {
                        'value': 42
                    }
                }
            }
        }
        output_path = os.path.join(self.temp_dir, 'nested_config.yaml')

        save_config(config, output_path)

        loaded_config = load_yaml_config(output_path)
        assert loaded_config['level1']['level2']['level3']['value'] == 42


class TestPrintConfig:
    """Test suite for print_config function."""

    def test_print_config_simple(self, capsys):
        """Test printing simple config."""
        config = {'a': 1, 'b': 2}

        print_config(config)

        captured = capsys.readouterr()
        assert 'a: 1' in captured.out
        assert 'b: 2' in captured.out

    def test_print_config_nested(self, capsys):
        """Test printing nested config."""
        config = {
            'training': {
                'batch_size': 256,
                'epochs': 20
            }
        }

        print_config(config)

        captured = capsys.readouterr()
        assert 'training:' in captured.out
        assert 'batch_size: 256' in captured.out
        assert 'epochs: 20' in captured.out

    def test_print_config_empty(self, capsys):
        """Test printing empty config."""
        config = {}

        print_config(config)

        captured = capsys.readouterr()
        # Should produce minimal output
        assert captured.out == ''


class TestLoadConfig:
    """Test suite for load_config function (integration tests)."""

    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.original_env = os.environ.copy()

    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
        os.environ.clear()
        os.environ.update(self.original_env)

    def test_load_config_with_custom_path(self):
        """Test loading config with custom path."""
        config_path = os.path.join(self.temp_dir, 'custom_config.yaml')
        config_data = {'training': {'batch_size': 512}}

        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)

        config = load_config(config_path)

        assert config['training']['batch_size'] == 512

    def test_load_config_with_env_override(self):
        """Test that env variables override config file."""
        config_path = os.path.join(self.temp_dir, 'config.yaml')
        config_data = {'training': {'batch_size': 256}}

        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)

        # Set environment override
        os.environ['BATCH_SIZE'] = '1024'

        config = load_config(config_path)

        assert config['training']['batch_size'] == 1024

    def test_apply_env_overrides_plots_dir(self):
        """Test PLOTS_DIR override."""
        config = {'paths': {'plots_dir': 'default_plots/'}}
        os.environ['PLOTS_DIR'] = 'custom_plots/'

        result = apply_env_overrides(config)

        assert result['paths']['plots_dir'] == 'custom_plots/'

    def test_apply_env_overrides_logs_dir(self):
        """Test LOGS_DIR override."""
        config = {'paths': {'logs_dir': 'default_logs/'}}
        os.environ['LOGS_DIR'] = 'custom_logs/'

        result = apply_env_overrides(config)

        assert result['paths']['logs_dir'] == 'custom_logs/'

    def test_apply_env_overrides_seed_data_train(self):
        """Test SEED_DATA_TRAIN override."""
        config = {
            'data': {'train_seed': 1},
            'reproducibility': {'seeds': {'data_train': 1}}
        }
        os.environ['SEED_DATA_TRAIN'] = '100'

        result = apply_env_overrides(config)

        assert result['data']['train_seed'] == 100
        assert result['reproducibility']['seeds']['data_train'] == 100

    def test_apply_env_overrides_seed_data_test(self):
        """Test SEED_DATA_TEST override."""
        config = {
            'data': {'test_seed': 2},
            'reproducibility': {'seeds': {'data_test': 2}}
        }
        os.environ['SEED_DATA_TEST'] = '200'

        result = apply_env_overrides(config)

        assert result['data']['test_seed'] == 200
        assert result['reproducibility']['seeds']['data_test'] == 200
