import json

import pytest

from council_graph_bench import corpus, handwritten, inputs, scenarios

corpus.use_arena()


@pytest.fixture(scope="session")
def cfg():
    return handwritten.council_config()


@pytest.fixture(scope="session")
def events():
    return corpus.events()


@pytest.fixture(scope="session")
def rounds():
    return corpus.rounds()


@pytest.fixture(scope="session")
def base():
    return scenarios.base_inputs()


@pytest.fixture(scope="session")
def specs():
    return json.loads((corpus.DATA / "scenarios.json").read_text())["scenarios"]


def build(spec, base, k):
    return scenarios.to_inputs(spec, base, 9_000_000 + k)
