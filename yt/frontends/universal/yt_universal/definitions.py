"""
Definitions and YAML config schema for the Universal HDF5 Frontend.

The universal frontend allows loading arbitrary HDF5 simulation data
by providing a YAML configuration file that describes the data layout,
field mappings, units, and geometry.

Example YAML config (grid-based):
---
geometry_type: grid          # grid | particle | octree
geometry: cartesian          # cartesian | cylindrical | spherical | polar

domain:
  left_edge: [0.0, 0.0, 0.0]
  right_edge: [1.0, 1.0, 1.0]
  dimensions: [128, 128, 128]
  periodicity: [true, true, true]

time:
  current_time: 0.0
  path: "/Header/Time"       # HDF5 attribute/dataset path (optional)

cosmology:                   # omit entirely for non-cosmological
  current_redshift: 0.0
  omega_lambda: 0.7
  omega_matter: 0.3
  hubble_constant: 0.7

units:
  length: [1.0, "cm"]
  mass: [1.0, "g"]
  time: [1.0, "s"]
  velocity: [1.0, "cm/s"]   # optional
  magnetic: [1.0, "gauss"]   # optional
  unit_system: "cgs"         # cgs | mks | code

# For grid data: describe the HDF5 group layout
grids:
  # If single-level uniform grid:
  data_path: "/data"          # HDF5 group containing field datasets
  # If AMR:
  # levels:
  #   path: "/Grids"
  #   level_attr: "Level"
  #   left_edge_attr: "LeftEdge"
  #   right_edge_attr: "RightEdge"
  #   dimensions_attr: "Dimensions"

# For particle data:
# particles:
#   types:
#     Gas:
#       path: "/PartType0"
#       mass: 0.0             # fixed mass, or null to read from field
#     DarkMatter:
#       path: "/PartType1"
#       mass: 0.001

fields:
  fluid:
    - name: "Density"
      path: "/data/Density"     # HDF5 dataset path
      units: "g/cm**3"
      aliases: ["density", "rho"]
      display_name: "Density"
    - name: "Temperature"
      path: "/data/Temperature"
      units: "K"
      aliases: ["temperature"]
  particle:
    - name: "particle_position_x"
      path: "/PartType0/Coordinates"
      column: 0               # column index for multi-column datasets
      units: "cm"
    - name: "particle_position_y"
      path: "/PartType0/Coordinates"
      column: 1
      units: "cm"
    - name: "particle_position_z"
      path: "/PartType0/Coordinates"
      column: 2
      units: "cm"
    - name: "particle_mass"
      path: "/PartType0/Masses"
      units: "g"

# Optional: metadata paths in HDF5 for auto-reading
metadata:
  header_path: "/Header"       # HDF5 group with simulation metadata
  parameters_path: "/Parameters"
---

Example YAML config (particle-based, Gadget-like):
---
geometry_type: particle
geometry: cartesian

domain:
  left_edge: [0.0, 0.0, 0.0]
  right_edge: [100.0, 100.0, 100.0]
  path: "/Header"              # auto-read BoxSize
  box_size_attr: "BoxSize"

units:
  length: [3.085678e21, "cm"]  # kpc
  mass: [1.989e43, "g"]        # 1e10 Msun
  time: [3.085678e16, "s"]     # kpc / (km/s)
  unit_system: "cgs"

particles:
  types:
    Gas:
      path: "/PartType0"
      is_sph: true
    Halo:
      path: "/PartType1"
    Disk:
      path: "/PartType2"
    Bulge:
      path: "/PartType3"
    Stars:
      path: "/PartType4"
    BH:
      path: "/PartType5"
---
"""

# Standard field name mappings (common names -> yt standard names)
STANDARD_FIELD_ALIASES = {
    # Fluid fields
    "density": ("gas", "density"),
    "rho": ("gas", "density"),
    "Density": ("gas", "density"),
    "temperature": ("gas", "temperature"),
    "Temperature": ("gas", "temperature"),
    "pressure": ("gas", "pressure"),
    "Pressure": ("gas", "pressure"),
    "velocity_x": ("gas", "velocity_x"),
    "velocity_y": ("gas", "velocity_y"),
    "velocity_z": ("gas", "velocity_z"),
    "VelocityX": ("gas", "velocity_x"),
    "VelocityY": ("gas", "velocity_y"),
    "VelocityZ": ("gas", "velocity_z"),
    "x-velocity": ("gas", "velocity_x"),
    "y-velocity": ("gas", "velocity_y"),
    "z-velocity": ("gas", "velocity_z"),
    "magnetic_field_x": ("gas", "magnetic_field_x"),
    "magnetic_field_y": ("gas", "magnetic_field_y"),
    "magnetic_field_z": ("gas", "magnetic_field_z"),
    # Particle fields
    "Coordinates": "particle_position",
    "Velocities": "particle_velocity",
    "Masses": "particle_mass",
    "ParticleIDs": "particle_index",
    "SmoothingLength": "smoothing_length",
    "InternalEnergy": "thermal_energy",
}

# Known HDF5 group patterns for auto-detection
KNOWN_HEADER_GROUPS = ["Header", "header", "Parameters", "parameters", "Info", "info"]
KNOWN_DATA_GROUPS = [
    "data",
    "Data",
    "Fields",
    "fields",
    "Grid",
    "grid",
    "Mesh",
    "mesh",
]
KNOWN_PARTICLE_GROUP_PATTERNS = [
    "PartType",
    "Particles",
    "particles",
    "DarkMatter",
    "Gas",
    "Stars",
    "BH",
]

# Common HDF5 attributes that hold simulation metadata
KNOWN_TIME_ATTRS = ["Time", "time", "current_time", "CurrentTime", "t"]
KNOWN_BOXSIZE_ATTRS = ["BoxSize", "box_size", "DomainSize", "domain_size"]
KNOWN_REDSHIFT_ATTRS = ["Redshift", "redshift", "z", "CurrentRedshift"]
KNOWN_DIMENSION_ATTRS = [
    "Dimensions",
    "dimensions",
    "NumCells",
    "num_cells",
    "GridDimensions",
]

# Default config template
DEFAULT_CONFIG = {
    "geometry_type": "grid",
    "geometry": "cartesian",
    "domain": {
        "left_edge": [0.0, 0.0, 0.0],
        "right_edge": [1.0, 1.0, 1.0],
        "dimensions": [64, 64, 64],
        "periodicity": [True, True, True],
    },
    "time": {"current_time": 0.0},
    "cosmology": None,
    "units": {
        "length": [1.0, "cm"],
        "mass": [1.0, "g"],
        "time": [1.0, "s"],
        "unit_system": "cgs",
    },
    "fields": {"fluid": [], "particle": []},
    "metadata": {},
}

# Supported geometry types and their required index classes
GEOMETRY_TYPE_MAP = {
    "grid": "GridIndex",
    "particle": "SPHParticleIndex",
    "octree": "OctreeIndex",
    "unstructured": "UnstructuredIndex",
}
