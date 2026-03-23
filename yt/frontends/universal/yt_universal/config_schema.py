"""
YAML configuration loader and validator for the Universal HDF5 Frontend.

Handles reading, validating, and merging user-provided configs with
auto-detected values from HDF5 introspection.
"""

import copy
import os

import yaml

from yt.utilities.logger import ytLogger as mylog

from .definitions import DEFAULT_CONFIG


def load_config(config_path):
    """Load and validate a YAML config file.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.

    Returns
    -------
    dict
        Validated configuration dictionary.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    return validate_config(config)


def validate_config(config):
    """Validate and fill defaults for a configuration dictionary.

    Parameters
    ----------
    config : dict
        Raw configuration dictionary.

    Returns
    -------
    dict
        Configuration with all required keys populated.
    """
    result = copy.deepcopy(DEFAULT_CONFIG)
    _deep_merge(result, config)

    # Validate geometry_type
    valid_types = ("grid", "particle", "octree", "unstructured")
    if result["geometry_type"] not in valid_types:
        raise ValueError(
            f"geometry_type must be one of {valid_types}, "
            f"got '{result['geometry_type']}'"
        )

    # Validate geometry
    valid_geoms = (
        "cartesian",
        "cylindrical",
        "spherical",
        "polar",
        "geographic",
        "internal_geographic",
        "spectral_cube",
    )
    if result["geometry"] not in valid_geoms:
        raise ValueError(
            f"geometry must be one of {valid_geoms}, " f"got '{result['geometry']}'"
        )

    # Validate domain
    domain = result["domain"]
    for key in ("left_edge", "right_edge"):
        if key in domain and len(domain[key]) != 3:
            raise ValueError(f"domain.{key} must have 3 elements")

    if "dimensions" in domain and len(domain["dimensions"]) != 3:
        raise ValueError("domain.dimensions must have 3 elements")

    # Validate units
    units = result["units"]
    for key in ("length", "mass", "time"):
        if key in units:
            if not isinstance(units[key], (list, tuple)) or len(units[key]) != 2:
                raise ValueError(
                    f"units.{key} must be [value, unit_string], got {units[key]}"
                )

    return result


def find_config_file(data_path):
    """Search for a YAML config file associated with a dataset.

    Searches for files with these patterns in the same directory:
    - {filename}.yaml
    - {filename}.yml
    - {filename}_yt.yaml
    - universal_config.yaml
    - yt_universal.yaml

    Parameters
    ----------
    data_path : str
        Path to the HDF5 data file.

    Returns
    -------
    str or None
        Path to config file if found, None otherwise.
    """
    directory = os.path.dirname(os.path.abspath(data_path))
    basename = os.path.splitext(os.path.basename(data_path))[0]

    candidates = [
        os.path.join(directory, f"{basename}.yaml"),
        os.path.join(directory, f"{basename}.yml"),
        os.path.join(directory, f"{basename}_yt.yaml"),
        os.path.join(directory, f"{basename}_yt.yml"),
        os.path.join(directory, "universal_config.yaml"),
        os.path.join(directory, "universal_config.yml"),
        os.path.join(directory, "yt_universal.yaml"),
        os.path.join(directory, "yt_universal.yml"),
    ]

    for candidate in candidates:
        if os.path.isfile(candidate):
            mylog.info("Found universal frontend config: %s", candidate)
            return candidate

    return None


def merge_configs(base, override):
    """Deep merge two config dictionaries, with override taking precedence.

    Parameters
    ----------
    base : dict
        Base configuration (e.g., auto-detected).
    override : dict
        Override configuration (e.g., user-provided).

    Returns
    -------
    dict
        Merged configuration.
    """
    result = copy.deepcopy(base)
    _deep_merge(result, override)
    return result


def _deep_merge(base, override):
    """Recursively merge override into base dict in place."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def save_config(config, output_path):
    """Save a configuration dictionary to a YAML file.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    output_path : str
        Path to save the YAML file.
    """
    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    mylog.info("Saved universal frontend config to: %s", output_path)
