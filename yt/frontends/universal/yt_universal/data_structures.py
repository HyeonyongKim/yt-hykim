"""
Data structures for the Universal HDF5 Frontend.

Provides Dataset, Index, and Grid classes that adapt to any HDF5-based
simulation output using configuration files and/or auto-detection.

Supports grid, particle (SPH), octree, and unstructured mesh geometries.
"""

import os
import weakref

import numpy as np

from yt.data_objects.index_subobjects.grid_patch import AMRGridPatch
from yt.data_objects.static_output import Dataset
from yt.funcs import setdefaultattr
from yt.geometry.api import Geometry
from yt.geometry.grid_geometry_handler import GridIndex
from yt.utilities.logger import ytLogger as mylog
from yt.utilities.on_demand_imports import _h5py as h5py

from .config_schema import find_config_file, load_config, merge_configs, validate_config
from .fields import UniversalFieldInfo
from .hdf5_introspector import introspect_hdf5


# ============================================================
# Grid-based classes
# ============================================================


class UniversalGrid(AMRGridPatch):
    """A single grid patch for the universal frontend."""

    _id_offset = 0

    def __init__(self, id, index, level):
        super().__init__(id, filename=index.index_filename, index=index)
        self.Parent = None
        self.Children = []
        self.Level = level


class UniversalGridIndex(GridIndex):
    """Grid-based index for the universal frontend."""

    grid = UniversalGrid

    def __init__(self, ds, dataset_type="universal_grid"):
        self.dataset_type = dataset_type
        self.dataset = weakref.proxy(ds)
        self.index_filename = self.dataset.parameter_filename
        self.directory = os.path.dirname(self.index_filename)
        self.float_type = np.float64
        super().__init__(ds, dataset_type)

    def _detect_output_fields(self):
        self.field_list = []
        config = self.dataset._universal_config

        for field_def in config.get("fields", {}).get("fluid", []):
            ftype = self.dataset_type
            self.field_list.append((ftype, field_def["name"]))

        for field_def in config.get("fields", {}).get("particle", []):
            ptype = field_def.get("ptype", "io")
            self.field_list.append((ptype, field_def["name"]))

        mylog.info("Universal frontend detected %d fields", len(self.field_list))

    def _count_grids(self):
        config = self.dataset._universal_config
        grids_config = config.get("grids", {})

        if "levels" in grids_config:
            self._count_amr_grids(grids_config)
        else:
            self.num_grids = 1

    def _count_amr_grids(self, grids_config):
        levels_config = grids_config["levels"]
        fh = h5py.File(self.index_filename, "r")
        try:
            grp = fh[levels_config["path"]]
            self.num_grids = len(grp.keys())
        except (KeyError, AttributeError):
            self.num_grids = 1
        finally:
            fh.close()

    def _parse_index(self):
        config = self.dataset._universal_config
        grids_config = config.get("grids", {})

        if "levels" in grids_config:
            self._parse_amr_index(grids_config)
        else:
            self._parse_uniform_index()

    def _parse_uniform_index(self):
        self.grid_left_edge = np.array(
            [self.dataset.domain_left_edge.d], dtype=np.float64
        )
        self.grid_right_edge = np.array(
            [self.dataset.domain_right_edge.d], dtype=np.float64
        )
        self.grid_dimensions = np.array(
            [self.dataset.domain_dimensions], dtype=np.int32
        )
        self.grid_particle_count = np.zeros((1, 1), dtype=np.int32)
        self.grid_levels = np.zeros((1, 1), dtype=np.int32)
        self.grids = np.empty(1, dtype="object")
        self.grids[0] = self.grid(0, self, 0)
        self.max_level = 0

    def _parse_amr_index(self, grids_config):
        levels_config = grids_config["levels"]
        fh = h5py.File(self.index_filename, "r")

        try:
            grp = fh[levels_config["path"]]
            grid_keys = sorted(grp.keys())
            ng = len(grid_keys)

            self.grid_left_edge = np.zeros((ng, 3), dtype=np.float64)
            self.grid_right_edge = np.zeros((ng, 3), dtype=np.float64)
            self.grid_dimensions = np.zeros((ng, 3), dtype=np.int32)
            self.grid_particle_count = np.zeros((ng, 1), dtype=np.int32)
            self.grid_levels = np.zeros((ng, 1), dtype=np.int32)
            self.grids = np.empty(ng, dtype="object")

            level_attr = levels_config.get("level_attr", "Level")
            le_attr = levels_config.get("left_edge_attr", "LeftEdge")
            re_attr = levels_config.get("right_edge_attr", "RightEdge")
            dims_attr = levels_config.get("dimensions_attr", "Dimensions")

            for i, key in enumerate(grid_keys):
                grid_grp = grp[key]
                level = int(grid_grp.attrs.get(level_attr, 0))
                le = np.array(
                    grid_grp.attrs.get(le_attr, [0, 0, 0]), dtype=np.float64
                )
                re = np.array(
                    grid_grp.attrs.get(re_attr, [1, 1, 1]), dtype=np.float64
                )
                dims = np.array(
                    grid_grp.attrs.get(dims_attr, [64, 64, 64]), dtype=np.int32
                )

                self.grid_left_edge[i] = le
                self.grid_right_edge[i] = re
                self.grid_dimensions[i] = dims
                self.grid_levels[i] = level
                self.grids[i] = self.grid(i, self, level)

            self.max_level = int(self.grid_levels.max())
        finally:
            fh.close()

    def _populate_grid_objects(self):
        for g in self.grids:
            g._prepare_grid()
            g._setup_dx()

        if self.max_level > 0:
            for level in range(1, self.max_level + 1):
                children = [g for g in self.grids if g.Level == level]
                parents = [g for g in self.grids if g.Level == level - 1]
                for child in children:
                    for parent in parents:
                        if np.all(child.LeftEdge >= parent.LeftEdge) and np.all(
                            child.RightEdge <= parent.RightEdge
                        ):
                            child.Parent = parent
                            parent.Children.append(child)
                            break


# ============================================================
# Particle index classes
# ============================================================


def _make_particle_detect_fields(config):
    """Create a _detect_output_fields method from config.

    This is a factory that captures config in a closure so it can be
    used as an unbound method on dynamically-created index classes.
    """

    def _detect_output_fields(self):
        self.field_list = []
        for field_def in config.get("fields", {}).get("particle", []):
            ptype = field_def.get("ptype", "io")
            self.field_list.append((ptype, field_def["name"]))
        for field_def in config.get("fields", {}).get("fluid", []):
            ftype = self.dataset_type
            self.field_list.append((ftype, field_def["name"]))
        mylog.info("Universal frontend detected %d fields", len(self.field_list))

    return _detect_output_fields


def make_particle_index_class(config):
    """Create the appropriate particle index class based on config.

    Returns a class (not instance) that can be used as _index_class.
    """
    from yt.frontends.sph.data_structures import SPHParticleIndex
    from yt.geometry.particle_geometry_handler import ParticleIndex

    ptypes = config.get("particles", {}).get("types", {})
    has_sph = any(pt.get("is_sph", False) for pt in ptypes.values())

    detect_method = _make_particle_detect_fields(config)

    if has_sph:
        klass = type(
            "UniversalSPHIndex",
            (SPHParticleIndex,),
            {"_detect_output_fields": detect_method},
        )
    else:
        klass = type(
            "UniversalParticleIndex",
            (ParticleIndex,),
            {"_detect_output_fields": detect_method},
        )
    return klass


# ============================================================
# Geometry mapping
# ============================================================

GEOMETRY_MAP = {
    "cartesian": Geometry.CARTESIAN,
    "cylindrical": Geometry.CYLINDRICAL,
    "spherical": Geometry.SPHERICAL,
    "polar": Geometry.POLAR,
    "geographic": Geometry.GEOGRAPHIC,
    "internal_geographic": Geometry.INTERNAL_GEOGRAPHIC,
    "spectral_cube": Geometry.SPECTRAL_CUBE,
}


# ============================================================
# Main Dataset class
# ============================================================


class UniversalDataset(Dataset):
    """Universal HDF5 Dataset.

    Loads any HDF5 simulation data using a YAML config file and/or
    auto-detection. Supports grid, particle, octree, and unstructured
    mesh geometries.

    Parameters
    ----------
    filename : str
        Path to the HDF5 data file.
    dataset_type : str
        Internal type identifier. Auto-detected from config if None.
    config : dict, optional
        Configuration dictionary describing the data layout.
    config_file : str, optional
        Path to a YAML config file.
    storage_filename : str, optional
        Path for yt's internal storage.
    units_override : dict, optional
        Override unit definitions.
    unit_system : str
        Unit system to use (default: "cgs").
    default_species_fields : str, optional
        Default species fields.
    """

    _field_info_class = UniversalFieldInfo
    _load_requirements: list[str] = ["h5py", "yaml"]

    def __init__(
        self,
        filename,
        dataset_type=None,
        config=None,
        config_file=None,
        storage_filename=None,
        units_override=None,
        unit_system=None,
        default_species_fields=None,
    ):
        # Load and merge configuration
        self._universal_config = self._resolve_config(filename, config, config_file)
        geom_type = self._universal_config.get("geometry_type", "grid")

        # Determine unit system from config if not specified
        if unit_system is None:
            unit_system = self._universal_config.get("units", {}).get(
                "unit_system", "cgs"
            )

        # Set dataset_type based on geometry
        if dataset_type is None:
            if geom_type == "particle":
                dataset_type = "universal_particle"
            else:
                dataset_type = "universal_grid"

        # Set geometry
        geom_str = self._universal_config.get("geometry", "cartesian")
        self.geometry = GEOMETRY_MAP.get(geom_str, Geometry.CARTESIAN)

        # Set index class based on geometry type
        if geom_type == "grid":
            self._index_class = UniversalGridIndex
        elif geom_type == "particle":
            self._index_class = make_particle_index_class(self._universal_config)
        elif geom_type == "octree":
            from yt.geometry.oct_geometry_handler import OctreeIndex

            self._index_class = OctreeIndex
        elif geom_type == "unstructured":
            from yt.geometry.unstructured_mesh_handler import UnstructuredIndex

            self._index_class = UnstructuredIndex

        # Set fluid types
        if geom_type == "grid":
            self.fluid_types += ("universal_grid",)
        elif geom_type == "particle":
            self.fluid_types += ("universal_particle",)

        # Particle types from config
        ptypes = self._universal_config.get("particles", {}).get("types", {})
        if ptypes:
            ptype_names = tuple(ptypes.keys())
            self.particle_types = ptype_names
            self.particle_types_raw = ptype_names
        else:
            self.particle_types = ("io",)
            self.particle_types_raw = ("io",)

        super().__init__(
            filename,
            dataset_type,
            units_override=units_override,
            unit_system=unit_system,
            default_species_fields=default_species_fields,
        )
        self.storage_filename = storage_filename

    def _resolve_config(self, filename, config_dict, config_file):
        """Resolve configuration from multiple sources.

        Priority: explicit config_dict > config_file > auto-detected file > introspection
        """
        auto_config = None
        try:
            auto_config = introspect_hdf5(filename)
        except Exception as e:
            mylog.warning("HDF5 introspection failed: %s", e)

        file_config = None
        if config_file:
            file_config = load_config(config_file)
        else:
            found_file = find_config_file(filename)
            if found_file:
                file_config = load_config(found_file)

        # Merge: auto < file < explicit
        if auto_config and file_config:
            result = merge_configs(auto_config, file_config)
        elif file_config:
            result = validate_config(file_config)
        elif auto_config:
            result = validate_config(auto_config)
        else:
            result = validate_config({})

        if config_dict:
            result = merge_configs(result, validate_config(config_dict))

        return result

    def _parse_parameter_file(self):
        """Parse simulation parameters from config and HDF5."""
        config = self._universal_config
        domain = config.get("domain", {})

        # Domain edges
        self.domain_left_edge = np.array(
            domain.get("left_edge", [0.0, 0.0, 0.0]), dtype=np.float64
        )
        self.domain_right_edge = np.array(
            domain.get("right_edge", [1.0, 1.0, 1.0]), dtype=np.float64
        )
        self.domain_dimensions = np.array(
            domain.get("dimensions", [64, 64, 64]), dtype=np.int64
        )

        # Periodicity
        periodicity = domain.get("periodicity", [True, True, True])
        self._periodicity = tuple(bool(p) for p in periodicity)

        # Dimensionality
        self.dimensionality = 3

        # Unique identifier
        self.unique_identifier = os.path.getmtime(self.parameter_filename)

        # Parameters dict
        self.parameters = {}

        # Read HDF5 header attributes first (may provide time, cosmology, BoxSize)
        self._read_hdf5_header()

        # Time — config value takes precedence over HDF5 auto-read
        time_config = config.get("time", {})
        if "current_time" in time_config and time_config["current_time"] != 0.0:
            self.current_time = float(time_config["current_time"])
        elif "path" in time_config:
            self._read_hdf5_attribute_as_time(time_config["path"])
        elif not hasattr(self, "current_time") or self.current_time is None:
            self.current_time = 0.0

        # Cosmology
        cosmo = config.get("cosmology")
        if cosmo:
            self.cosmological_simulation = 1
            self.current_redshift = float(cosmo.get("current_redshift", 0.0))
            self.omega_lambda = float(cosmo.get("omega_lambda", 0.0))
            self.omega_matter = float(cosmo.get("omega_matter", 0.0))
            self.hubble_constant = float(cosmo.get("hubble_constant", 0.0))

            # If cosmology values are zero, try to fill from HDF5 header
            if self.current_redshift == 0.0 and "Redshift" in self.parameters:
                self.current_redshift = float(
                    np.atleast_1d(self.parameters["Redshift"]).flat[0]
                )
            if self.omega_lambda == 0.0 and "OmegaLambda" in self.parameters:
                self.omega_lambda = float(
                    np.atleast_1d(self.parameters["OmegaLambda"]).flat[0]
                )
            if self.omega_matter == 0.0 and "Omega0" in self.parameters:
                self.omega_matter = float(
                    np.atleast_1d(self.parameters["Omega0"]).flat[0]
                )
            if self.hubble_constant == 0.0 and "HubbleParam" in self.parameters:
                self.hubble_constant = float(
                    np.atleast_1d(self.parameters["HubbleParam"]).flat[0]
                )
        else:
            self.cosmological_simulation = 0

        # If domain edges are [0,0,0]->[1,1,1] and BoxSize is in header, use it
        if (
            np.allclose(self.domain_right_edge, [1.0, 1.0, 1.0])
            and "BoxSize" in self.parameters
        ):
            box_size = float(np.atleast_1d(self.parameters["BoxSize"]).flat[0])
            if box_size > 0:
                self.domain_left_edge = np.zeros(3, dtype=np.float64)
                self.domain_right_edge = np.ones(3, dtype=np.float64) * box_size
                mylog.info("Using BoxSize from HDF5 header: %s", box_size)

        # Refine by (for AMR)
        self.refine_by = config.get("refine_by", 2)

    def _read_hdf5_header(self):
        """Read HDF5 header attributes into self.parameters."""
        config = self._universal_config
        metadata = config.get("metadata", {})
        header_path = metadata.get("header_path")

        if not header_path:
            return

        try:
            fh = h5py.File(self.parameter_filename, "r")
            if header_path == "/":
                grp = fh
            else:
                grp = fh[header_path.strip("/")]

            for key, val in grp.attrs.items():
                if isinstance(val, np.ndarray) and val.size == 1:
                    val = val.item()
                elif isinstance(val, bytes):
                    val = val.decode("utf-8")
                self.parameters[str(key)] = val

            fh.close()
        except Exception as e:
            mylog.debug("Failed to read HDF5 header: %s", e)

    def _read_hdf5_attribute_as_time(self, path):
        """Read a specific HDF5 attribute as current_time."""
        try:
            fh = h5py.File(self.parameter_filename, "r")
            parts = path.strip("/").split("/")
            obj = fh
            for part in parts[:-1]:
                obj = obj[part]
            self.current_time = float(
                np.atleast_1d(obj.attrs.get(parts[-1], 0.0)).flat[0]
            )
            fh.close()
        except Exception:
            self.current_time = 0.0

    def _set_code_unit_attributes(self):
        """Set unit attributes from config."""
        config = self._universal_config
        units = config.get("units", {})

        if "length" in units:
            val, unit = units["length"]
            self.length_unit = self.quan(float(val), str(unit))
        else:
            self.length_unit = self.quan(1.0, "cm")

        if "mass" in units:
            val, unit = units["mass"]
            self.mass_unit = self.quan(float(val), str(unit))
        else:
            self.mass_unit = self.quan(1.0, "g")

        if "time" in units:
            val, unit = units["time"]
            self.time_unit = self.quan(float(val), str(unit))
        else:
            self.time_unit = self.quan(1.0, "s")

        if "velocity" in units:
            val, unit = units["velocity"]
            self.velocity_unit = self.quan(float(val), str(unit))

        if "magnetic" in units:
            val, unit = units["magnetic"]
            self.magnetic_unit = self.quan(float(val), str(unit))

        # Fallback for anything not set
        for key, unit in self.__class__.default_units.items():
            setdefaultattr(self, key, self.quan(1, unit))

    @classmethod
    def _is_valid(cls, filename: str, *args, **kwargs) -> bool:
        """Check if this file can be loaded with the universal frontend.

        Returns True if:
        1. A YAML config file is found alongside the HDF5 file, OR
        2. config= or config_file= was passed as kwarg

        Does NOT auto-detect bare HDF5 files to avoid conflicting with
        other frontends.
        """
        if cls._missing_load_requirements():
            return False

        # Check for config file alongside the data file
        config_file = find_config_file(filename)
        if config_file is not None:
            return True

        # Check if config was passed as kwarg
        if kwargs.get("config") is not None or kwargs.get("config_file") is not None:
            return True

        return False
