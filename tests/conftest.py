"""Pytest configuration and test fixtures for Clinical Trials Knowledge Base."""

import pytest
from starlette.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    """FastAPI TestClient fixture with lifespan context."""
    with TestClient(app) as test_client:
        yield test_client
