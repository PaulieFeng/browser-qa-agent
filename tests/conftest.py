import pytest

from qa_agent.demo_server import serve_demo


@pytest.fixture(scope="session")
def demo_url():
    """The demo shop with every seeded bug on. Add ?bugs=none or ?bugs=id1,id2 to choose."""
    with serve_demo() as url:
        yield url
