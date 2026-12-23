import pytest

SAVED_DATA_FIXTURES = {'matches', 'projection'}


def pytest_configure(config):
    config.addinivalue_line('markers', 'saved_data: reads the downloaded data or generated pages, so new data can change the result')


def pytest_collection_modifyitems(items):
    for item in items:
        if SAVED_DATA_FIXTURES & set(getattr(item, 'fixturenames', ())):
            item.add_marker(pytest.mark.saved_data)
