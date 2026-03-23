"""
HDF5 Introspection Engine for the Universal Frontend.

Automatically inspects HDF5 files to detect:
- Data geometry (grid vs. particle vs. octree)
- Field names, shapes, and types
- Domain metadata (box size, time, cosmology)
- Unit system (from /Units group or header)
- Data group structure

This module generates a COMPLETE configuration dictionary that can be
used directly to load the dataset — no other frontend needed.
"""

import os
import re

import numpy as np

from yt.utilities.logger import ytLogger as mylog

from .definitions import (
    DEFAULT_CONFIG,
    KNOWN_BOXSIZE_ATTRS,
    KNOWN_DATA_GROUPS,
    KNOWN_DIMENSION_ATTRS,
    KNOWN_HEADER_GROUPS,
    KNOWN_PARTICLE_GROUP_PATTERNS,
    KNOWN_REDSHIFT_ATTRS,
    KNOWN_TIME_ATTRS,
)


def introspect_hdf5(filename):
    """Introspect an HDF5 file and generate a complete configuration.

    This is the core auto-detection engine. It inspects the HDF5 file
    structure and attempts to build a self-sufficient config that can
    load the dataset without any native frontend.

    Parameters
    ----------
    filename : str
        Path to the HDF5 file.

    Returns
    -------
    dict
        Auto-detected configuration dictionary.
    """
    import h5py

    config = {
        "geometry_type": None,
        "geometry": "cartesian",
        "domain": {},
        "time": {},
        "cosmology": None,
        "units": {
            "length": [1.0, "cm"],
            "mass": [1.0, "g"],
            "time": [1.0, "s"],
            "unit_system": "cgs",
        },
        "fields": {"fluid": [], "particle": []},
        "metadata": {},
        "grids": {},
        "particles": {},
    }

    with h5py.File(filename, "r") as fh:
        # Step 1: Catalog the top-level structure
        top_groups = list(fh.keys())
        mylog.info("HDF5 top-level groups: %s", top_groups)

        # Step 2: Find header/metadata and extract everything we can
        header_info = _find_header(fh, top_groups)
        if header_info:
            config["metadata"]["header_path"] = header_info["path"]
            _extract_domain_from_header(header_info, config)
            _extract_time_from_header(header_info, config)
            _extract_cosmology_from_header(header_info, config)

        # Step 3: Extract units from /Units group or header
        _extract_units(fh, top_groups, config)

        # Step 4: Also check /Parameters group (Gadget-4 etc.)
        _extract_parameters(fh, top_groups, config)

        # Step 5: Detect geometry type and catalog fields
        particle_groups = _find_particle_groups(fh, top_groups)
        data_groups = _find_data_groups(fh, top_groups)

        if particle_groups and not data_groups:
            config["geometry_type"] = "particle"
            _catalog_particle_fields(fh, particle_groups, config)
        elif data_groups and not particle_groups:
            config["geometry_type"] = "grid"
            _catalog_grid_fields(fh, data_groups, config)
        elif particle_groups and data_groups:
            # Mixed: determine primary type by which has more data
            n_part = sum(
                _count_datasets(fh, path) for path in particle_groups.values()
            )
            n_grid = sum(_count_datasets(fh, g) for g in data_groups)
            if n_part > n_grid:
                config["geometry_type"] = "particle"
            else:
                config["geometry_type"] = "grid"
            _catalog_particle_fields(fh, particle_groups, config)
            _catalog_grid_fields(fh, data_groups, config)
        else:
            # Last resort: detect from dataset shapes
            config["geometry_type"] = _detect_from_shapes(fh, top_groups, config)

        # Step 6: Fill in missing domain info
        if "left_edge" not in config["domain"]:
            config["domain"]["left_edge"] = [0.0, 0.0, 0.0]
        if "right_edge" not in config["domain"]:
            config["domain"]["right_edge"] = [1.0, 1.0, 1.0]
        if "dimensions" not in config["domain"]:
            config["domain"]["dimensions"] = _infer_dimensions(fh, config)
        if "periodicity" not in config["domain"]:
            config["domain"]["periodicity"] = [True, True, True]

        if config["geometry_type"] is None:
            config["geometry_type"] = "grid"
            mylog.warning(
                "Could not auto-detect geometry type. Defaulting to 'grid'. "
                "Please provide a YAML config for correct loading."
            )

    return config


def _count_datasets(fh, path):
    """Count the number of datasets in an HDF5 group."""
    try:
        grp = fh[path.strip("/")]
        return len([k for k in grp.keys() if hasattr(grp[k], "shape")])
    except Exception:
        return 0


def _find_header(fh, top_groups):
    """Find header/metadata group in HDF5 file."""
    # First pass: known header group names
    for group_name in top_groups:
        if group_name in KNOWN_HEADER_GROUPS:
            try:
                grp = fh[group_name]
                attrs = dict(grp.attrs)
                return {"path": f"/{group_name}", "attrs": attrs, "group": grp}
            except Exception:
                continue

    # Second pass: any group containing typical metadata attributes
    # (catches non-standard header names like "SimInfo", "RunInfo", etc.)
    metadata_markers = set(KNOWN_TIME_ATTRS + KNOWN_BOXSIZE_ATTRS + KNOWN_REDSHIFT_ATTRS)
    for group_name in top_groups:
        try:
            grp = fh[group_name]
            if not hasattr(grp, "attrs"):
                continue
            attrs = dict(grp.attrs)
            if any(attr in attrs for attr in metadata_markers):
                mylog.info("Found metadata in non-standard group: %s", group_name)
                return {"path": f"/{group_name}", "attrs": attrs, "group": grp}
        except (AttributeError, TypeError, KeyError):
            continue

    # Check root attributes
    root_attrs = dict(fh.attrs)
    if root_attrs:
        return {"path": "/", "attrs": root_attrs, "group": fh}

    return None


def _extract_domain_from_header(header_info, config):
    """Extract domain information from header attributes."""
    attrs = header_info["attrs"]

    # Box size
    for attr_name in KNOWN_BOXSIZE_ATTRS:
        if attr_name in attrs:
            box_size = float(np.atleast_1d(attrs[attr_name]).flat[0])
            if box_size > 0:
                config["domain"]["left_edge"] = [0.0, 0.0, 0.0]
                config["domain"]["right_edge"] = [box_size, box_size, box_size]
                mylog.info("Auto-detected BoxSize: %s", box_size)
            break

    # Dimensions
    for attr_name in KNOWN_DIMENSION_ATTRS:
        if attr_name in attrs:
            dims = np.atleast_1d(attrs[attr_name])
            if len(dims) >= 3:
                config["domain"]["dimensions"] = [int(d) for d in dims[:3]]
            elif len(dims) == 1:
                d = int(dims[0])
                config["domain"]["dimensions"] = [d, d, d]
            mylog.info("Auto-detected dimensions: %s", config["domain"]["dimensions"])
            break


def _extract_time_from_header(header_info, config):
    """Extract simulation time from header."""
    attrs = header_info["attrs"]
    for attr_name in KNOWN_TIME_ATTRS:
        if attr_name in attrs:
            config["time"]["current_time"] = float(
                np.atleast_1d(attrs[attr_name]).flat[0]
            )
            config["time"]["path"] = f"{header_info['path']}/{attr_name}"
            mylog.info(
                "Auto-detected current_time: %s", config["time"]["current_time"]
            )
            break


def _extract_cosmology_from_header(header_info, config):
    """Extract cosmological parameters if present."""
    attrs = header_info["attrs"]
    cosmo = {}

    for attr_name in KNOWN_REDSHIFT_ATTRS:
        if attr_name in attrs:
            cosmo["current_redshift"] = float(
                np.atleast_1d(attrs[attr_name]).flat[0]
            )
            break

    for attr_name in ["OmegaLambda", "omega_lambda", "OmegaL"]:
        if attr_name in attrs:
            cosmo["omega_lambda"] = float(np.atleast_1d(attrs[attr_name]).flat[0])
            break

    for attr_name in ["Omega0", "OmegaMatter", "omega_matter", "OmegaM"]:
        if attr_name in attrs:
            cosmo["omega_matter"] = float(np.atleast_1d(attrs[attr_name]).flat[0])
            break

    for attr_name in ["HubbleParam", "hubble_constant", "H0", "h"]:
        if attr_name in attrs:
            cosmo["hubble_constant"] = float(
                np.atleast_1d(attrs[attr_name]).flat[0]
            )
            break

    if cosmo:
        config["cosmology"] = cosmo
        mylog.info("Auto-detected cosmological parameters: %s", cosmo)


def _extract_units(fh, top_groups, config):
    """Extract unit system from /Units group (Gadget, AREPO, SWIFT, etc.).

    Reads CGS conversion factors:
      UnitLength_in_cm, UnitMass_in_g, UnitVelocity_in_cm_per_s
    and computes time_unit = length_unit / velocity_unit.
    """
    units_group_names = ["Units", "units", "Unit"]
    for uname in units_group_names:
        if uname in top_groups:
            try:
                grp = fh[uname]
                uattrs = dict(grp.attrs)

                if "UnitLength_in_cm" in uattrs:
                    config["units"]["length"] = [
                        float(uattrs["UnitLength_in_cm"]),
                        "cm",
                    ]
                if "UnitMass_in_g" in uattrs:
                    config["units"]["mass"] = [
                        float(uattrs["UnitMass_in_g"]),
                        "g",
                    ]
                if "UnitVelocity_in_cm_per_s" in uattrs:
                    uv = float(uattrs["UnitVelocity_in_cm_per_s"])
                    ul = config["units"]["length"][0]
                    config["units"]["time"] = [ul / uv, "s"]
                    config["units"]["velocity"] = [uv, "cm/s"]

                mylog.info("Auto-detected units from /%s group", uname)
                return
            except Exception:
                continue

    # Some codes store unit info in the Header attributes
    # (e.g., RAMSES-style: unit_l, unit_d, unit_t)
    header_path = config.get("metadata", {}).get("header_path")
    if header_path:
        try:
            if header_path == "/":
                grp = fh
            else:
                grp = fh[header_path.strip("/")]
            attrs = dict(grp.attrs)

            # RAMSES-style
            if "unit_l" in attrs and "unit_d" in attrs and "unit_t" in attrs:
                ul = float(attrs["unit_l"])
                ud = float(attrs["unit_d"])
                ut = float(attrs["unit_t"])
                config["units"]["length"] = [ul, "cm"]
                config["units"]["time"] = [ut, "s"]
                # mass = density * length^3
                config["units"]["mass"] = [ud * ul ** 3, "g"]
                mylog.info("Auto-detected RAMSES-style units from header")
        except Exception:
            pass


def _extract_parameters(fh, top_groups, config):
    """Extract additional parameters from /Parameters group (Gadget-4 etc.)."""
    param_group_names = ["Parameters", "parameters", "Config", "config"]
    for pname in param_group_names:
        if pname in top_groups:
            try:
                grp = fh[pname]
                attrs = dict(grp.attrs)
                # Store for later use
                if "parameters" not in config:
                    config["parameters"] = {}
                for key, val in attrs.items():
                    if isinstance(val, np.ndarray) and val.size == 1:
                        val = val.item()
                    elif isinstance(val, bytes):
                        val = val.decode("utf-8")
                    config["parameters"][str(key)] = val
            except Exception:
                continue


def _find_particle_groups(fh, top_groups):
    """Find particle-type groups in HDF5 file.

    Returns dict mapping particle type name -> HDF5 path.
    """
    particle_groups = {}

    ptype_map = {
        "0": "Gas",
        "1": "Halo",
        "2": "Disk",
        "3": "Bulge",
        "4": "Stars",
        "5": "BH",
    }

    for group_name in top_groups:
        # Skip non-groups
        try:
            _ = fh[group_name].keys()
        except AttributeError:
            continue

        # Check for PartTypeN pattern
        match = re.match(r"PartType(\d+)", group_name)
        if match:
            # Only count if group has actual datasets (not empty)
            try:
                grp = fh[group_name]
                if len(grp.keys()) > 0:
                    ptype_name = ptype_map.get(match.group(1), group_name)
                    particle_groups[ptype_name] = f"/{group_name}"
            except Exception:
                pass
            continue

        # Check known particle group names
        for pattern in KNOWN_PARTICLE_GROUP_PATTERNS:
            if pattern in group_name and group_name not in KNOWN_HEADER_GROUPS:
                try:
                    grp = fh[group_name]
                    if len(grp.keys()) > 0:
                        particle_groups[group_name] = f"/{group_name}"
                except Exception:
                    pass
                break

        # Check if group has typical particle datasets (Coordinates + Masses)
        if group_name not in KNOWN_HEADER_GROUPS and group_name not in [
            p.strip("/") for p in particle_groups.values()
        ]:
            try:
                sub_keys = list(fh[group_name].keys())
                has_coords = any(
                    k in sub_keys
                    for k in ["Coordinates", "coordinates", "Position", "Pos"]
                )
                if has_coords:
                    particle_groups[group_name] = f"/{group_name}"
            except (AttributeError, TypeError):
                continue

    return particle_groups


def _find_data_groups(fh, top_groups):
    """Find grid/mesh data groups in HDF5 file."""
    data_groups = []

    # Skip groups that are particle types
    skip_patterns = ["PartType", "Header", "Units", "Parameters", "Config"]

    for group_name in top_groups:
        if any(group_name.startswith(s) for s in skip_patterns):
            continue

        if group_name in KNOWN_DATA_GROUPS:
            data_groups.append(group_name)
            continue

        # Check if group contains 3D array datasets (grid data)
        try:
            sub_items = list(fh[group_name].keys())
            for item_name in sub_items:
                item = fh[group_name][item_name]
                if hasattr(item, "shape") and len(item.shape) == 3:
                    if group_name not in data_groups:
                        data_groups.append(group_name)
                    break
        except (AttributeError, TypeError):
            continue

    # Also check root-level datasets that are 3D arrays
    for name in top_groups:
        try:
            item = fh[name]
            if hasattr(item, "shape") and len(item.shape) == 3:
                if "/" not in data_groups:
                    data_groups.append("/")
                break
        except Exception:
            continue

    return data_groups


def _catalog_particle_fields(fh, particle_groups, config):
    """Catalog all particle fields found in the HDF5 file."""
    ptypes_config = {}

    for ptype_name, path in particle_groups.items():
        try:
            grp = fh[path.strip("/")]
        except KeyError:
            continue

        ptype_conf = {"path": path}

        # Check for SPH marker
        has_smoothing = any(
            k in grp for k in ["SmoothingLength", "smoothing_length", "Hsml"]
        )
        if has_smoothing:
            ptype_conf["is_sph"] = True

        ptypes_config[ptype_name] = ptype_conf

        # Catalog fields
        for field_name in sorted(grp.keys()):
            try:
                ds = grp[field_name]
                if not hasattr(ds, "shape"):
                    continue

                shape = ds.shape
                if len(shape) == 1:
                    config["fields"]["particle"].append(
                        {
                            "name": field_name,
                            "path": f"{path}/{field_name}",
                            "units": "",
                            "ptype": ptype_name,
                        }
                    )
                elif len(shape) == 2:
                    ncols = shape[1]
                    suffixes = (
                        ["_x", "_y", "_z"]
                        if ncols == 3
                        else [f"_{i}" for i in range(ncols)]
                    )
                    for col in range(ncols):
                        config["fields"]["particle"].append(
                            {
                                "name": f"{field_name}{suffixes[col]}",
                                "path": f"{path}/{field_name}",
                                "column": col,
                                "units": "",
                                "ptype": ptype_name,
                            }
                        )
            except Exception:
                continue

    config["particles"] = {"types": ptypes_config}


def _catalog_grid_fields(fh, data_groups, config):
    """Catalog all grid/fluid fields found in the HDF5 file."""
    for group_name in data_groups:
        try:
            if group_name == "/":
                grp = fh
            else:
                grp = fh[group_name]
        except KeyError:
            continue

        if not config.get("grids"):
            config["grids"] = {
                "data_path": f"/{group_name}" if group_name != "/" else "/"
            }

        for field_name in sorted(grp.keys()):
            try:
                ds = grp[field_name]
                if not hasattr(ds, "shape"):
                    continue
                shape = ds.shape

                if len(shape) == 3:
                    path = (
                        f"/{group_name}/{field_name}"
                        if group_name != "/"
                        else f"/{field_name}"
                    )
                    config["fields"]["fluid"].append(
                        {
                            "name": field_name,
                            "path": path,
                            "units": "",
                            "shape": list(shape),
                        }
                    )
                    if "dimensions" not in config["domain"]:
                        config["domain"]["dimensions"] = list(shape)
            except Exception:
                continue


def _detect_from_shapes(fh, top_groups, config):
    """Last resort: detect geometry from dataset shapes."""

    def _scan_group(grp, prefix=""):
        results = []
        try:
            for name in grp.keys():
                path = f"{prefix}/{name}"
                item = grp[name]
                if hasattr(item, "shape"):
                    results.append((path, item.shape, item.dtype))
                elif hasattr(item, "keys"):
                    results.extend(_scan_group(item, path))
        except Exception:
            pass
        return results

    all_datasets = _scan_group(fh)

    has_3d = any(len(shape) == 3 for _, shape, _ in all_datasets)
    has_2d_nx3 = any(
        len(shape) == 2 and shape[1] in (3, 4) for _, shape, _ in all_datasets
    )

    if has_3d:
        for path, shape, dtype in all_datasets:
            if len(shape) == 3 and np.issubdtype(dtype, np.number):
                config["fields"]["fluid"].append(
                    {"name": path.split("/")[-1], "path": path, "units": ""}
                )
                if "dimensions" not in config["domain"]:
                    config["domain"]["dimensions"] = list(shape)
        return "grid"
    elif has_2d_nx3:
        for path, shape, dtype in all_datasets:
            if np.issubdtype(dtype, np.number):
                if len(shape) == 1:
                    config["fields"]["particle"].append(
                        {
                            "name": path.split("/")[-1],
                            "path": path,
                            "units": "",
                            "ptype": "io",
                        }
                    )
                elif len(shape) == 2 and shape[1] in (3, 4):
                    base = path.split("/")[-1]
                    for col in range(min(shape[1], 3)):
                        config["fields"]["particle"].append(
                            {
                                "name": f"{base}_{col}",
                                "path": path,
                                "column": col,
                                "units": "",
                                "ptype": "io",
                            }
                        )
        return "particle"

    return None


def _infer_dimensions(fh, config):
    """Infer grid dimensions from field shapes."""
    for field in config.get("fields", {}).get("fluid", []):
        if "shape" in field:
            return field["shape"]
    return [64, 64, 64]


def generate_config_interactive(filename):
    """Generate a config by inspecting HDF5 file and printing findings.

    Parameters
    ----------
    filename : str
        Path to the HDF5 file.

    Returns
    -------
    dict
        Auto-detected configuration.
    """
    config = introspect_hdf5(filename)

    print(f"\n{'='*60}")
    print(f"Universal Frontend - HDF5 Introspection")
    print(f"File: {filename}")
    print(f"{'='*60}\n")

    print(f"Detected geometry type: {config['geometry_type']}")
    print(f"Geometry: {config['geometry']}")
    print(f"\nDomain:")
    for k, v in config["domain"].items():
        print(f"  {k}: {v}")

    if config.get("time"):
        print(f"\nTime: {config['time']}")

    if config.get("cosmology"):
        print(f"\nCosmology: {config['cosmology']}")

    print(f"\nUnits:")
    for k, v in config["units"].items():
        print(f"  {k}: {v}")

    if config["fields"]["fluid"]:
        print(f"\nFluid fields ({len(config['fields']['fluid'])}):")
        for f in config["fields"]["fluid"]:
            print(f"  - {f['name']} @ {f['path']}")

    if config["fields"]["particle"]:
        print(f"\nParticle fields ({len(config['fields']['particle'])}):")
        for f in config["fields"]["particle"]:
            ptype = f.get("ptype", "io")
            print(f"  - ({ptype}) {f['name']} @ {f['path']}")

    if config.get("particles", {}).get("types"):
        print(f"\nParticle types:")
        for ptype, info in config["particles"]["types"].items():
            sph = " [SPH]" if info.get("is_sph") else ""
            print(f"  - {ptype}: {info['path']}{sph}")

    print(f"\n{'='*60}")
    print("To save this config:")
    print(f"  from yt.frontends.universal.config_schema import save_config")
    print(f"  save_config(config, '{os.path.splitext(filename)[0]}.yaml')")
    print(f"{'='*60}\n")

    return config
