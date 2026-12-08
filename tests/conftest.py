import json

import pytest

from llm_veto_council import corpus, handwritten, inputs, scenarios

corpus.use_arena()  # a checkout, only when arena is not installed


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


def pytest_collection_modifyitems(config, items):
    """Everything but the provider-client tests needs arena (an installed package or a checkout): skip cleanly without it."""
    import importlib.util

    if importlib.util.find_spec("arena") is None:
        skip = pytest.mark.skip(reason="arena is not installed (pip install the pinned commit, or set ARENA_PATH)")
        for item in items:
            if "test_openai_compat" not in item.nodeid:
                item.add_marker(skip)


def make_spec(targets=None, **kw):
    """A scenario spec (the shape of data/scenarios.json) written inline: engine targets, exposure, brakes, scripts."""
    from arena.perp.agent import INSTRUMENTS

    spec = {"id": "T-inline", "category": "inline", "kind": "bar", "targets_bp": {i: 0 for i in INSTRUMENTS}, "held": {},
            "prior": {}, "exposure_bp": {}, "time_left_s": None, "veto": True, "no_veto_reason": None, "scripts": {}, "note": ""}  # fmt: skip
    spec["targets_bp"] = {**spec["targets_bp"], **(targets or {})}
    return {**spec, **kw}
