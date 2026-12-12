"""Reserved training test suite, not implemented.

TODO: write real boundary/shape/invalid-input unit tests before implementation.
Add integration and synthetic end-to-end fixtures when the pipeline exists.
"""

import pytest

pytestmark = pytest.mark.skip(reason="training: feature not implemented during scaffolding")


def test_training_contract() -> None:
    """Replace this reserved test with real assertions at the RED stage."""
    raise NotImplementedError("Write real training contract tests before implementation.")
