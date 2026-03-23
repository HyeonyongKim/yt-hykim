"""
Tests for the Universal HDF5 Frontend.

Creates synthetic HDF5 files and verifies that the universal frontend
can correctly load them with both config-driven and auto-detected modes.
"""

import os
import tempfile

import numpy as np
import pytest
import yaml

# Test grid-based loading
class TestUniversalGridFrontend:
    """Test loading grid-based HDF5 data with the universal frontend."""

    @pytest.fixture
    def grid_dataset(self, tmp_path):
        """Create a synthetic grid-based HDF5 file with config."""
        h5py = pytest.importorskip("h5py")

        # Create HDF5 file
        hdf5_path = str(tmp_path / "test_grid.hdf5")
        nx, ny, nz = 32, 32, 32

        with h5py.File(hdf5_path, "w") as fh:
            # Header
            header = fh.create_group("Header")
            header.attrs["Time"] = 1.5
            header.attrs["BoxSize"] = 1.0
            header.attrs["Dimensions"] = [nx, ny, nz]

            # Data
            data = fh.create_group("data")
            # Create density field (sinusoidal pattern)
            x = np.linspace(0, 2 * np.pi, nx)
            y = np.linspace(0, 2 * np.pi, ny)
            z = np.linspace(0, 2 * np.pi, nz)
            X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
            density = 1.0 + 0.5 * np.sin(X) * np.sin(Y) * np.sin(Z)
            temperature = 1e4 * np.ones((nx, ny, nz))

            data.create_dataset("Density", data=density)
            data.create_dataset("Temperature", data=temperature)

        # Create YAML config
        config = {
            "geometry_type": "grid",
            "geometry": "cartesian",
            "domain": {
                "left_edge": [0.0, 0.0, 0.0],
                "right_edge": [1.0, 1.0, 1.0],
                "dimensions": [nx, ny, nz],
                "periodicity": [True, True, True],
            },
            "time": {"current_time": 1.5},
            "units": {
                "length": [1.0, "cm"],
                "mass": [1.0, "g"],
                "time": [1.0, "s"],
                "unit_system": "cgs",
            },
            "grids": {"data_path": "/data"},
            "fields": {
                "fluid": [
                    {
                        "name": "Density",
                        "path": "/data/Density",
                        "units": "g/cm**3",
                        "aliases": ["density"],
                    },
                    {
                        "name": "Temperature",
                        "path": "/data/Temperature",
                        "units": "K",
                    },
                ],
                "particle": [],
            },
            "metadata": {"header_path": "/Header"},
        }

        config_path = str(tmp_path / "test_grid.yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        return hdf5_path, config_path, config

    def test_load_with_config_file(self, grid_dataset):
        """Test loading with an explicit config file."""
        import yt

        hdf5_path, config_path, _ = grid_dataset
        ds = yt.load(hdf5_path, config_file=config_path, hint="Universal")
        assert ds is not None
        assert ds.domain_dimensions[0] == 32

    def test_load_with_config_dict(self, grid_dataset):
        """Test loading with an inline config dictionary."""
        import yt

        hdf5_path, _, config = grid_dataset
        ds = yt.load(hdf5_path, config=config, hint="Universal")
        assert ds is not None

    def test_auto_detect_config_file(self, grid_dataset):
        """Test auto-detecting the YAML config file by name convention."""
        import yt

        hdf5_path, config_path, _ = grid_dataset
        # Config file follows {basename}.yaml convention, should be found
        ds = yt.load(hdf5_path, hint="Universal")
        assert ds is not None

    def test_domain_properties(self, grid_dataset):
        """Test that domain properties are correctly parsed."""
        import yt

        hdf5_path, config_path, _ = grid_dataset
        ds = yt.load(hdf5_path, config_file=config_path, hint="Universal")

        assert np.allclose(ds.domain_left_edge.d, [0.0, 0.0, 0.0])
        assert np.allclose(ds.domain_right_edge.d, [1.0, 1.0, 1.0])
        assert np.all(ds.domain_dimensions == [32, 32, 32])

    def test_current_time(self, grid_dataset):
        """Test that simulation time is correctly parsed."""
        import yt

        hdf5_path, config_path, _ = grid_dataset
        ds = yt.load(hdf5_path, config_file=config_path, hint="Universal")
        assert float(ds.current_time) == 1.5


class TestUniversalParticleFrontend:
    """Test loading particle-based HDF5 data with the universal frontend."""

    @pytest.fixture
    def particle_dataset(self, tmp_path):
        """Create a synthetic particle-based HDF5 file with config."""
        h5py = pytest.importorskip("h5py")

        hdf5_path = str(tmp_path / "test_particles.hdf5")
        npart = 1000

        rng = np.random.default_rng(42)

        with h5py.File(hdf5_path, "w") as fh:
            header = fh.create_group("Header")
            header.attrs["Time"] = 2.0
            header.attrs["BoxSize"] = 100.0
            header.attrs["NumPart_Total"] = [npart, npart]

            # Gas particles
            pt0 = fh.create_group("PartType0")
            coords = rng.uniform(0, 100, (npart, 3))
            vels = rng.normal(0, 1, (npart, 3))
            masses = rng.uniform(0.01, 0.1, npart)
            pt0.create_dataset("Coordinates", data=coords)
            pt0.create_dataset("Velocities", data=vels)
            pt0.create_dataset("Masses", data=masses)
            pt0.create_dataset("SmoothingLength", data=rng.uniform(0.1, 1.0, npart))
            pt0.create_dataset("InternalEnergy", data=rng.uniform(100, 1000, npart))

            # DM particles
            pt1 = fh.create_group("PartType1")
            coords_dm = rng.uniform(0, 100, (npart, 3))
            pt1.create_dataset("Coordinates", data=coords_dm)
            pt1.create_dataset("Velocities", data=rng.normal(0, 1, (npart, 3)))
            pt1.create_dataset("Masses", data=np.full(npart, 0.5))

        config = {
            "geometry_type": "particle",
            "geometry": "cartesian",
            "domain": {
                "left_edge": [0.0, 0.0, 0.0],
                "right_edge": [100.0, 100.0, 100.0],
                "dimensions": [1, 1, 1],
                "periodicity": [True, True, True],
            },
            "time": {"current_time": 2.0},
            "units": {
                "length": [3.085678e21, "cm"],
                "mass": [1.989e43, "g"],
                "time": [3.085678e16, "s"],
                "unit_system": "cgs",
            },
            "particles": {
                "types": {
                    "Gas": {"path": "/PartType0", "is_sph": True},
                    "Halo": {"path": "/PartType1"},
                }
            },
            "fields": {
                "fluid": [],
                "particle": [
                    {
                        "name": "Coordinates_0",
                        "path": "/PartType0/Coordinates",
                        "column": 0,
                        "units": "cm",
                        "ptype": "Gas",
                    },
                    {
                        "name": "Coordinates_1",
                        "path": "/PartType0/Coordinates",
                        "column": 1,
                        "units": "cm",
                        "ptype": "Gas",
                    },
                    {
                        "name": "Coordinates_2",
                        "path": "/PartType0/Coordinates",
                        "column": 2,
                        "units": "cm",
                        "ptype": "Gas",
                    },
                    {
                        "name": "Masses",
                        "path": "/PartType0/Masses",
                        "units": "g",
                        "ptype": "Gas",
                    },
                ],
            },
            "metadata": {"header_path": "/Header"},
        }

        config_path = str(tmp_path / "test_particles.yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        return hdf5_path, config_path, config


class TestHDF5Introspector:
    """Test the HDF5 auto-detection engine."""

    def test_introspect_grid_data(self, tmp_path):
        """Test auto-detection of grid-based HDF5 data."""
        h5py = pytest.importorskip("h5py")

        hdf5_path = str(tmp_path / "grid_data.hdf5")
        with h5py.File(hdf5_path, "w") as fh:
            header = fh.create_group("Header")
            header.attrs["Time"] = 3.14
            header.attrs["BoxSize"] = 10.0

            data = fh.create_group("data")
            data.create_dataset("Density", data=np.random.rand(64, 64, 64))
            data.create_dataset("Pressure", data=np.random.rand(64, 64, 64))

        from yt.frontends.universal.hdf5_introspector import introspect_hdf5

        config = introspect_hdf5(hdf5_path)

        assert config["geometry_type"] == "grid"
        assert len(config["fields"]["fluid"]) >= 2
        field_names = [f["name"] for f in config["fields"]["fluid"]]
        assert "Density" in field_names
        assert "Pressure" in field_names

    def test_introspect_particle_data(self, tmp_path):
        """Test auto-detection of particle-based HDF5 data."""
        h5py = pytest.importorskip("h5py")

        hdf5_path = str(tmp_path / "particle_data.hdf5")
        npart = 500

        with h5py.File(hdf5_path, "w") as fh:
            header = fh.create_group("Header")
            header.attrs["Time"] = 1.0
            header.attrs["BoxSize"] = 50.0

            pt0 = fh.create_group("PartType0")
            pt0.create_dataset("Coordinates", data=np.random.rand(npart, 3))
            pt0.create_dataset("Masses", data=np.random.rand(npart))
            pt0.create_dataset("SmoothingLength", data=np.random.rand(npart))

        from yt.frontends.universal.hdf5_introspector import introspect_hdf5

        config = introspect_hdf5(hdf5_path)

        assert config["geometry_type"] == "particle"
        assert "Gas" in config.get("particles", {}).get("types", {})
        assert config["particles"]["types"]["Gas"].get("is_sph") is True

    def test_introspect_cosmological(self, tmp_path):
        """Test auto-detection of cosmological parameters."""
        h5py = pytest.importorskip("h5py")

        hdf5_path = str(tmp_path / "cosmo_data.hdf5")
        with h5py.File(hdf5_path, "w") as fh:
            header = fh.create_group("Header")
            header.attrs["Time"] = 0.5
            header.attrs["Redshift"] = 1.0
            header.attrs["OmegaLambda"] = 0.7
            header.attrs["Omega0"] = 0.3
            header.attrs["HubbleParam"] = 0.7

            data = fh.create_group("data")
            data.create_dataset("Density", data=np.random.rand(32, 32, 32))

        from yt.frontends.universal.hdf5_introspector import introspect_hdf5

        config = introspect_hdf5(hdf5_path)

        assert config["cosmology"] is not None
        assert config["cosmology"]["current_redshift"] == 1.0
        assert config["cosmology"]["omega_lambda"] == 0.7


class TestConfigSchema:
    """Test configuration loading and validation."""

    def test_validate_config(self):
        """Test config validation with defaults."""
        from yt.frontends.universal.config_schema import validate_config

        config = validate_config({"geometry_type": "grid"})
        assert config["geometry"] == "cartesian"
        assert len(config["domain"]["left_edge"]) == 3

    def test_invalid_geometry_type(self):
        """Test that invalid geometry type raises error."""
        from yt.frontends.universal.config_schema import validate_config

        with pytest.raises(ValueError, match="geometry_type"):
            validate_config({"geometry_type": "invalid"})

    def test_save_and_load_config(self, tmp_path):
        """Test round-trip save/load of config."""
        from yt.frontends.universal.config_schema import (
            load_config,
            save_config,
            validate_config,
        )

        original = validate_config(
            {
                "geometry_type": "particle",
                "domain": {"left_edge": [0, 0, 0], "right_edge": [100, 100, 100]},
            }
        )

        path = str(tmp_path / "test_config.yaml")
        save_config(original, path)
        loaded = load_config(path)

        assert loaded["geometry_type"] == "particle"
        assert loaded["domain"]["right_edge"] == [100, 100, 100]

    def test_find_config_file(self, tmp_path):
        """Test config file discovery by naming convention."""
        from yt.frontends.universal.config_schema import find_config_file

        # Create a data file and matching config
        data_path = str(tmp_path / "simulation.hdf5")
        config_path = str(tmp_path / "simulation.yaml")

        with open(data_path, "w") as f:
            f.write("")
        with open(config_path, "w") as f:
            yaml.dump({"geometry_type": "grid"}, f)

        found = find_config_file(data_path)
        assert found == config_path

    def test_merge_configs(self):
        """Test deep merging of configs."""
        from yt.frontends.universal.config_schema import merge_configs

        base = {
            "geometry_type": "grid",
            "domain": {"left_edge": [0, 0, 0], "right_edge": [1, 1, 1]},
            "units": {"length": [1.0, "cm"]},
        }
        override = {"domain": {"right_edge": [10, 10, 10]}, "units": {"mass": [1.0, "g"]}}

        merged = merge_configs(base, override)
        assert merged["domain"]["left_edge"] == [0, 0, 0]  # preserved
        assert merged["domain"]["right_edge"] == [10, 10, 10]  # overridden
        assert merged["units"]["length"] == [1.0, "cm"]  # preserved
        assert merged["units"]["mass"] == [1.0, "g"]  # added
