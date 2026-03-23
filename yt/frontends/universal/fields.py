"""
Field information for the Universal HDF5 Frontend.

Dynamically builds field definitions from the YAML configuration,
mapping user-defined field names, units, and aliases to yt's
internal field system.
"""

from yt.fields.field_info_container import FieldInfoContainer
from yt.utilities.logger import ytLogger as mylog

from .definitions import STANDARD_FIELD_ALIASES


class UniversalFieldInfo(FieldInfoContainer):
    """Field info container that builds field definitions from config.

    Unlike other frontends where fields are hardcoded, this container
    reads field definitions from the universal config at setup time.
    """

    known_other_fields = ()
    known_particle_fields = ()

    def __init__(self, ds, field_list, slice_info=None):
        # Build known fields from config before calling super().__init__
        config = ds._universal_config
        self._build_known_fields(config)
        super().__init__(ds, field_list, slice_info)

    def _build_known_fields(self, config):
        """Build known_other_fields and known_particle_fields from config."""
        fluid_fields = []
        particle_fields = []

        for field_def in config.get("fields", {}).get("fluid", []):
            name = field_def["name"]
            units = field_def.get("units", "")
            aliases = field_def.get("aliases", [])
            display = field_def.get("display_name", name)
            fluid_fields.append((name, (units, aliases, display)))

        for field_def in config.get("fields", {}).get("particle", []):
            name = field_def["name"]
            units = field_def.get("units", "")
            aliases = field_def.get("aliases", [])
            display = field_def.get("display_name", name)
            particle_fields.append((name, (units, aliases, display)))

        # Set as class attributes (FieldInfoContainer reads these)
        self.__class__.known_other_fields = tuple(fluid_fields)
        self.__class__.known_particle_fields = tuple(particle_fields)

    def setup_fluid_fields(self):
        """Set up fluid field aliases and derived fields."""
        config = self.ds._universal_config

        for field_def in config.get("fields", {}).get("fluid", []):
            name = field_def["name"]
            units = field_def.get("units", "")
            ftype = self.ds.dataset_type

            # Register the on-disk field
            if (ftype, name) in self.field_list:
                self.add_output_field(
                    (ftype, name),
                    sampling_type="cell",
                    units=units,
                )

            # Add standard aliases if the field name is recognized
            if name in STANDARD_FIELD_ALIASES:
                target = STANDARD_FIELD_ALIASES[name]
                if isinstance(target, tuple):
                    try:
                        self.alias(target, (ftype, name), units=units)
                    except Exception:
                        pass

            # Add user-specified aliases
            for alias in field_def.get("aliases", []):
                try:
                    self.alias(("gas", alias), (ftype, name), units=units)
                except Exception:
                    pass

    def setup_particle_fields(self, ptype):
        """Set up particle field aliases."""
        super().setup_particle_fields(ptype)

        config = self.ds._universal_config
        for field_def in config.get("fields", {}).get("particle", []):
            if field_def.get("ptype", "io") != ptype:
                continue

            name = field_def["name"]
            units = field_def.get("units", "")

            # Standard particle field aliases
            if name in STANDARD_FIELD_ALIASES:
                target = STANDARD_FIELD_ALIASES[name]
                if isinstance(target, str):
                    try:
                        self.alias((ptype, target), (ptype, name), units=units)
                    except Exception:
                        pass
