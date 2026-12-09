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


@pytest.mark.parametrize(
    "text",
    [
        "제 번호는 공일공",
        "제 번호는 공일공 일이삼사",
        "공일공, 일이삼사, 오육칠팔",
        "공 일 공 일 이",
        "공일공 일이삼사 오륙칠",
        "010 일이",
        "하나 둘 셋 넷",
        "삼만 오천",
        "오천",
        "백만",
        "3만",
        "십이만 오천.",
        "계좌는 일이삼사오",
    ],
)
def test_korean_number_in_parts_or_an_amount_holds(text):
    assert ends_with_number(text)


@pytest.mark.parametrize(
    "text",
    [
        "이것 좀 봐 주세요",
        "사장님",
        "오늘",
        "일정이 어떻게 되나요",
        "내일 이사",
        "우리 사이",
        "오이 주세요",
        "만일",
        "삼만 오천 원",
        "공일공 일이삼사 오육칠팔 번이에요",
        "천만에요",
        "이사 일정 오이",
    ],
)
def test_ordinary_korean_words_with_number_syllables_do_not_hold(text):
    assert not ends_with_number(text)


@pytest.mark.parametrize(
    "text", ["nothing here", "하나씩", "", "... ", "twenty-one flavors", "room 5th"]
)
def test_does_not_match_non_number_endings(text):
    assert not ends_with_number(text)
