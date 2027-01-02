"""Every public function has an example in its docstring, and the examples run and print what they show."""

import doctest
import inspect

import pytest

import iduedu
from iduedu import example_data
from tests.factories import write_example_feed

pytestmark = pytest.mark.unit

OSM_ID = example_data.OSM_ID
# settings and constants, not functions
WITHOUT_EXAMPLES = {"config", "DEFAULT_REGISTRY", "DEFAULT_REGISTRY_W_TRAIN", "HighwayType"}
FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


# their methods are documented one by one on the page of the class
CLASSES_WITH_METHODS = ("UrbanGraph", "TransportRegistry", "TransportSpec", "ShortestPathResult", "TripFlows")


def _public_objects():
    objects = {}
    for name in sorted(dir(iduedu)):
        value = getattr(iduedu, name)
        if name.startswith("_") or name in WITHOUT_EXAMPLES or inspect.ismodule(value):
            continue
        # aliases (largest_component) are the same object under two names
        objects.setdefault(id(value), pytest.param(value, id=name))
    for name in CLASSES_WITH_METHODS:
        for method, value in vars(getattr(iduedu, name)).items():
            function = getattr(value, "__func__", value)
            if not method.startswith("_") and inspect.isfunction(function):
                objects[id(function)] = pytest.param(function, id=f"{name}.{method}")
    return list(objects.values())


@pytest.fixture(scope="module")
def loaded():
    """Example graphs, built once and copied for every docstring."""
    return {}


@pytest.fixture
def example_world(loaded, tmp_path, monkeypatch):
    """A folder with the files the examples read; graphs come from the OSM extract of the repository."""
    load = example_data.load_example

    def load_once(name="graph"):
        if name not in loaded:
            loaded[name] = load(name)
        return loaded[name] if name == "osm" else loaded[name].copy()

    monkeypatch.setattr(iduedu, "load_example", load_once)
    write_example_feed(tmp_path / "gtfs.zip")
    write_example_feed(tmp_path / "tram.zip", route="40", mode=0, headway_min=15)
    monkeypatch.chdir(tmp_path)
    with iduedu.use_pbf(load("osm")):
        yield {"iduedu": iduedu}


@pytest.mark.parametrize("documented", _public_objects())
def test_example_runs_and_prints_what_it_shows(documented, example_world):
    text = inspect.getdoc(documented)
    assert "Examples:" in text, "the docstring needs a section Examples"

    test = doctest.DocTestParser().get_doctest(text, example_world, documented.__name__, None, 0)
    report = []
    result = doctest.DocTestRunner(optionflags=FLAGS).run(test, out=report.append)
    assert not result.failed, "".join(report)
