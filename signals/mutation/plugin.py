"""Records, for every failing test, the type of the exception that failed it."""
import os
import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    yield
    if call.excinfo is not None:
        with open(os.environ["FAILURE_LOG"], "a") as f:
            f.write(f"{call.when} {call.excinfo.type.__name__}\n")
