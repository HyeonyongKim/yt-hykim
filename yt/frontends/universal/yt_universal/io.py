"""
I/O handlers for the Universal HDF5 Frontend.

Reads data from arbitrary HDF5 files using paths defined in the
YAML configuration. Supports both grid-based and particle-based data.
"""

import numpy as np

from yt.utilities.io_handler import BaseIOHandler
from yt.utilities.logger import ytLogger as mylog


class UniversalGridIOHandler(BaseIOHandler):
    """I/O handler for grid-based universal frontend data."""

    _particle_reader = False
    _dataset_type = "universal_grid"

    def __init__(self, ds):
        super().__init__(ds)
        self._field_map = self._build_field_map()

    def _build_field_map(self):
        """Build a mapping from (ftype, fname) -> HDF5 path and options."""
        field_map = {}
        config = self.ds._universal_config

        for field_def in config.get("fields", {}).get("fluid", []):
            name = field_def["name"]
            path = field_def.get("path", "")
            ftype = self._dataset_type
            field_map[(ftype, name)] = {
                "path": path,
                "units": field_def.get("units", ""),
                "column": field_def.get("column"),
            }

        for field_def in config.get("fields", {}).get("particle", []):
            name = field_def["name"]
            path = field_def.get("path", "")
            ptype = field_def.get("ptype", "io")
            field_map[(ptype, name)] = {
                "path": path,
                "units": field_def.get("units", ""),
                "column": field_def.get("column"),
            }

        return field_map

    def _read_fluid_selection(self, chunks, selector, fields, size):
        """Read fluid data from HDF5 and apply geometric selection."""
        from yt.utilities.on_demand_imports import _h5py as h5py

        rv = {}
        chunks = list(chunks)

        fh = h5py.File(self.ds.parameter_filename, "r")
        try:
            for field in fields:
                ftype, fname = field
                field_info = self._field_map.get((ftype, fname))

                if field_info is None:
                    data = self._find_field_data(fh, fname)
                else:
                    path = field_info["path"]
                    col = field_info.get("column")
                    if path:
                        ds = fh[path.strip("/")]
                        if col is not None:
                            data = np.array(ds[..., col], dtype=np.float64)
                        else:
                            data = np.array(ds, dtype=np.float64)
                    else:
                        data = self._find_field_data(fh, fname)

                if data is None:
                    mylog.warning("Could not find data for field %s", field)
                    rv[field] = np.zeros(size, dtype=np.float64)
                    continue

                if len(data.shape) == 3:
                    for chunk in chunks:
                        for grid in chunk.objs:
                            mask = grid.select(selector)
                            if mask is None:
                                continue
                            rv[field] = data[mask].astype(np.float64)
                else:
                    rv[field] = data.ravel().astype(np.float64)
        finally:
            fh.close()

        return rv

    def _find_field_data(self, fh, field_name):
        """Search HDF5 file for a dataset matching the field name."""
        config = self.ds._universal_config
        grids_config = config.get("grids", {})
        data_path = grids_config.get("data_path", "/")

        try:
            if data_path.strip("/"):
                grp = fh[data_path.strip("/")]
            else:
                grp = fh
            if field_name in grp:
                return np.array(grp[field_name])
        except (KeyError, ValueError):
            pass

        def _search(grp, name):
            for key in grp.keys():
                if key == name and hasattr(grp[key], "shape"):
                    return np.array(grp[key])
                try:
                    result = _search(grp[key], name)
                    if result is not None:
                        return result
                except (AttributeError, TypeError):
                    continue
            return None

        return _search(fh, field_name)

    def _read_particle_coords(self, chunks, ptf):
        pass

    def _read_particle_fields(self, chunks, ptf, selector):
        pass

    def _read_chunk_data(self, chunk, fields):
        pass


class UniversalParticleIOHandler(BaseIOHandler):
    """I/O handler for particle-based universal frontend data.

    Handles multi-column datasets (e.g., Coordinates [N, 3]) and
    single-column datasets. Supports multi-file Gadget-style outputs.
    """

    _particle_reader = True
    _dataset_type = "universal_particle"

    def __init__(self, ds):
        super().__init__(ds)
        self._field_map = self._build_field_map()

    def _build_field_map(self):
        """Build field mapping from config."""
        field_map = {}
        config = self.ds._universal_config

        for field_def in config.get("fields", {}).get("particle", []):
            name = field_def["name"]
            path = field_def.get("path", "")
            ptype = field_def.get("ptype", "io")
            field_map[(ptype, name)] = {
                "path": path,
                "units": field_def.get("units", ""),
                "column": field_def.get("column"),
            }

        return field_map

    def _get_data_files(self):
        """Get list of data files (for multi-file datasets)."""
        import glob
        import os

        fn = self.ds.parameter_filename

        # Check if this is a multi-file dataset (e.g., snapshot_060.0.hdf5)
        base, ext = os.path.splitext(fn)
        if base.endswith(".0"):
            # Multi-file: find all parts
            pattern = base[:-1] + "*" + ext
            files = sorted(glob.glob(pattern))
            if files:
                return files

        return [fn]

    def _read_particle_coords(self, chunks, ptf):
        """Yield (ptype, (x, y, z), hsml) for each particle type."""
        from yt.utilities.on_demand_imports import _h5py as h5py

        for data_file in self._get_data_files():
            fh = h5py.File(data_file, "r")
            try:
                for ptype in sorted(ptf):
                    coords = self._read_particle_positions(fh, ptype)
                    if coords is None:
                        continue

                    x = coords[:, 0].astype(np.float64)
                    y = coords[:, 1].astype(np.float64)
                    z = coords[:, 2].astype(np.float64)

                    hsml = self._read_smoothing_length(fh, ptype)

                    yield ptype, (x, y, z), hsml
            finally:
                fh.close()

    def _read_particle_fields(self, chunks, ptf, selector):
        """Yield ((ptype, field), data) with selection applied."""
        from yt.utilities.on_demand_imports import _h5py as h5py

        for data_file in self._get_data_files():
            fh = h5py.File(data_file, "r")
            try:
                for ptype, field_list in sorted(ptf.items()):
                    coords = self._read_particle_positions(fh, ptype)
                    if coords is None:
                        continue

                    x = coords[:, 0].astype(np.float64)
                    y = coords[:, 1].astype(np.float64)
                    z = coords[:, 2].astype(np.float64)
                    mask = selector.select_points(x, y, z, 0.0)

                    if mask is None:
                        continue

                    for field in field_list:
                        field_info = self._field_map.get((ptype, field))
                        if field_info is None:
                            data = self._find_particle_field(fh, ptype, field)
                        else:
                            path = field_info["path"]
                            col = field_info.get("column")
                            try:
                                ds = fh[path.strip("/")]
                                if col is not None:
                                    data = np.array(ds[:, col], dtype=np.float64)
                                else:
                                    data = np.array(ds, dtype=np.float64).ravel()
                            except (KeyError, ValueError):
                                data = self._find_particle_field(fh, ptype, field)

                        if data is not None:
                            yield (ptype, field), data[mask]
            finally:
                fh.close()

    def _read_particle_positions(self, fh, ptype):
        """Read particle positions for a given type."""
        config = self.ds._universal_config
        ptypes = config.get("particles", {}).get("types", {})
        ptype_config = ptypes.get(ptype, {})
        base_path = ptype_config.get("path", f"/{ptype}")

        # Standard coordinate field names
        coord_names = [
            "Coordinates",
            "coordinates",
            "Position",
            "position",
            "Pos",
            "pos",
        ]

        try:
            grp_path = base_path.strip("/")
            if grp_path in fh:
                grp = fh[grp_path]
                for cname in coord_names:
                    if cname in grp:
                        return np.array(grp[cname], dtype=np.float64)
        except (KeyError, ValueError):
            pass

        # Try from field map: look for position fields
        pos_data = {}
        for (ft, fn), info in self._field_map.items():
            if ft != ptype:
                continue
            # Check for Coordinates_x, Coordinates_y, Coordinates_z pattern
            if fn.startswith("Coordinates_") or fn.startswith("Position_"):
                col = info.get("column")
                path = info.get("path", "")
                if col is not None and path:
                    try:
                        ds = fh[path.strip("/")]
                        if col not in pos_data:
                            pos_data[col] = np.array(ds[:, col], dtype=np.float64)
                    except (KeyError, ValueError):
                        continue

        if len(pos_data) >= 3:
            return np.column_stack([pos_data[0], pos_data[1], pos_data[2]])

        return None

    def _read_smoothing_length(self, fh, ptype):
        """Read smoothing length for SPH particles."""
        config = self.ds._universal_config
        ptypes = config.get("particles", {}).get("types", {})
        ptype_config = ptypes.get(ptype, {})

        if not ptype_config.get("is_sph", False):
            return 0.0

        base_path = ptype_config.get("path", f"/{ptype}")
        hsml_names = [
            "SmoothingLength",
            "smoothing_length",
            "Hsml",
            "hsml",
            "SML",
        ]

        try:
            grp_path = base_path.strip("/")
            if grp_path in fh:
                grp = fh[grp_path]
                for hname in hsml_names:
                    if hname in grp:
                        return np.array(grp[hname], dtype=np.float64)
        except (KeyError, ValueError):
            pass

        return 0.0

    def _find_particle_field(self, fh, ptype, field_name):
        """Search for a particle field in the HDF5 file."""
        config = self.ds._universal_config
        ptypes = config.get("particles", {}).get("types", {})
        ptype_config = ptypes.get(ptype, {})
        base_path = ptype_config.get("path", f"/{ptype}")

        try:
            grp_path = base_path.strip("/")
            if grp_path in fh:
                grp = fh[grp_path]
                if field_name in grp:
                    return np.array(grp[field_name], dtype=np.float64).ravel()
        except (KeyError, ValueError):
            pass

        return None

    def _read_fluid_selection(self, chunks, selector, fields, size):
        return {}

    def _read_chunk_data(self, chunk, fields):
        pass
