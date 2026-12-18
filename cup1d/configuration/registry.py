"""Registry of the CM2026 configuration options and the checks that the code and the defaults agree.

The registry of top-level options is ``_CONFIG_GROUPS`` in :mod:`cup1d.configuration.cm2026`
(every option, with its group). :func:`check_registry` checks that

1. every registered option is declared in exactly one defaults file (the general defaults or one
   layer), and every option a defaults file declares is registered;
2. every registered option is read somewhere in the code (no dead options), except the options
   read by other packages (:data:`EXTERNAL_OPTIONS`);
3. every ``args.<name>`` the code reads is a registered option, an attribute ``Args`` derives from
   them, or a runtime attribute (:data:`RUNTIME_ATTRIBUTES`): no option is used without being declared;
4. every key of the fixed-structure nested options (``mcmc``, ``minimizer``, ...) is read
   somewhere in the code. Model sections (``fid_igm``, ``fid_cont``, ...) are left out: their keys
   are built from family names and suffixes.

Unknown keys in a user YAML raise (top-level and nested, ``loader.apply_overrides``), so a YAML
cannot set an option that is not declared. ``tests/test_config_registry.py`` runs the checks.
"""

from __future__ import annotations

import re
from pathlib import Path

from cup1d.configuration.cm2026 import _CONFIG_GROUPS, layer_options, make_cm2026_defaults

# options read only by other packages (lya_interface reads the cobaya_* options)
EXTERNAL_OPTIONS = frozenset({"cobaya_camb_extra_args", "cobaya_snapshot_nodes"})
# attributes set on Args at run time, not configuration options
RUNTIME_ATTRIBUTES = frozenset({"config_path", "config_loader"})
# nested options whose keys are built from family names and suffixes in the code
MODEL_SECTIONS = frozenset({"igm_params", "fid_igm", "fid_arinyo", "fid_cont", "fid_syst", "true_igm", "true_cont",
                            "true_syst"})

_PACKAGE = Path(__file__).resolve().parents[1]
# args.<name> or getattr(args, "<name>"), not module paths such as configuration.args.Args
_ARGS_READ = re.compile(r"(?<![\w.])args\.([A-Za-z_]\w*)|getattr\(\s*(?:self\.)?args\s*,\s*[\"'](\w+)[\"']")


def registered_options() -> dict[str, str]:
    """``{option: group}`` for every top-level option of ``_CONFIG_GROUPS``."""
    return {name: group for group, names in _CONFIG_GROUPS for name in names}


def _code_sources() -> dict[str, str]:
    """Source of every module of the package, without the registry itself and ``_CONFIG_GROUPS``."""
    sources = {}
    for path in sorted(_PACKAGE.rglob("*.py")):
        if "old_code" in path.parts or path.name == "registry.py":
            continue
        text = path.read_text(encoding="utf-8")
        if path.name == "cm2026.py":
            text = re.sub(r"_CONFIG_GROUPS = \(.*?\n\)\n", "", text, count=1, flags=re.S)
        sources[str(path.relative_to(_PACKAGE.parent))] = text
    return sources


def check_registry() -> list[str]:
    """Return the disagreements between the registry, the defaults files and the code.

    Returns
    -------
    list of str
        One message per problem; empty when everything agrees.
    """
    from cup1d.configuration.args import Args

    problems = []
    registered = registered_options()
    layers = layer_options()

    # 1. declared in exactly one defaults file, and registered
    declared_in = {}
    for layer, names in layers.items():
        for name in names:
            declared_in.setdefault(name, []).append(layer)
    for name in registered:
        where = declared_in.get(name, [])
        if name == "path_ic":  # set by the loader (machine path), never in a file
            continue
        if len(where) != 1:
            problems.append(f"option {name} is declared in {len(where)} defaults files ({where}), expected 1")
    for name in declared_in.keys() - registered.keys():
        problems.append(f"option {name} is declared in {declared_in[name]} but not registered in _CONFIG_GROUPS")

    sources = _code_sources()
    code = "\n".join(sources.values())

    # 2. every option is read somewhere
    for name in registered:
        if name not in EXTERNAL_OPTIONS and not re.search(rf"\b{re.escape(name)}\b", code):
            problems.append(f"option {name} is never read by the code (dead option, or add it to EXTERNAL_OPTIONS)")

    # 3. every args.<name> read is declared
    # some helpers take either Args or its configuration dict: dict methods are fine
    known = set(registered) | set(dir(Args)) | set(vars(Args())) | RUNTIME_ATTRIBUTES | set(dir(dict))
    for module, text in sources.items():
        for match in _ARGS_READ.finditer(text):
            name = match.group(1) or match.group(2)
            if name not in known:
                problems.append(f"{module} reads args.{name}, which is not a declared option")

    # 4. keys of the fixed-structure nested options are read somewhere
    defaults = make_cm2026_defaults("mock")
    for name, value in defaults.items():
        if not isinstance(value, dict) or name in MODEL_SECTIONS | EXTERNAL_OPTIONS:
            continue
        for key in value:
            if not re.search(rf"[\"'.]{re.escape(str(key))}\b", code):
                problems.append(f"option {name}.{key} is never read by the code")
    return sorted(set(problems))
