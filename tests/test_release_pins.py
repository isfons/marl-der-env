"""The env's pip pin names the interface tag of the interface version in this tree."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTERFACE = "packages/marl-der-interface"


def _project(path: Path) -> dict:
    return tomllib.loads(path.read_text())["project"]


def test_env_pins_the_interface_tag_of_its_version():
    version = _project(ROOT / INTERFACE / "pyproject.toml")["version"]
    deps = _project(ROOT / "pyproject.toml")["dependencies"]
    (pin,) = [d for d in deps if d.startswith("marl-der-interface")]
    assert pin.endswith(f"@interface-v{version}#subdirectory={INTERFACE}"), pin
