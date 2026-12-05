import pytest

from pipecat.utils.text.trailing_number import ends_with_number


@pytest.mark.parametrize(
    "text",
    [
        "It's five oh three.",
        "address 42",
        "주소는 오.",
        "번호는 하나.",
        "계정은 공",
    ],
)
def test_ends_with_number(text):
    assert ends_with_number(text)


@pytest.mark.parametrize("text", ["nothing here", "하나씩", "", "... "])
def test_does_not_match_non_number_endings(text):
    assert not ends_with_number(text)
