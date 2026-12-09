"""The dataset owns its house setups: no config reads files outside this repository."""

import json

import pytest

from marl_der_env.paths import project_root

DATASET = project_root() / "data/datasets/10_prosumers_diverse"
CONFIGS = ["env_config", "env_config_dt"]


def read(name: str) -> dict:
    return json.loads((DATASET / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", CONFIGS)
def test_config_reads_the_house_setups_of_its_dataset(name):
    assert read(name)["data"]["prosumers"] == "setup"


def test_twin_and_training_share_the_ev_semantics():
    assert read("env_config_dt")["safety"] == read("env_config")["safety"]
    assert read("env_config_dt")["cost"] == read("env_config")["cost"]


def test_every_house_has_its_data_file():
    houses = sorted(p.stem for p in (DATASET / "setup").glob("house*.json"))
    assert houses == [f"house{i}" for i in range(10)]
    for house in houses:
        assert (DATASET / f"{house}.csv").exists(), house
