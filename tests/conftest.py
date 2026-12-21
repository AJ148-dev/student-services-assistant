import os
import tempfile

# Must be set before app modules are imported
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="ssa_test_"))
os.environ.setdefault("MOCK_LLM", "true")
os.environ.setdefault("MOCK_EMBED", "true")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="session")
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c
