import pytest

from mojo_opset.functions import _dispatch as loader


@pytest.fixture(autouse=True)
def isolated_dispatch_cache(monkeypatch):
    monkeypatch.setattr(loader, "_DISPATCH_STATE", (None, {}))
