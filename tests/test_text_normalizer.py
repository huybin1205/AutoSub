from src.stt.text_normalizer import convert_spoken_numbers_en, normalize_english_asr


def test_spoken_numbers_cardinals_and_scales() -> None:
    assert convert_spoken_numbers_en("i have twenty three apples") == "i have 23 apples"
    assert convert_spoken_numbers_en("one hundred fifty items") == "150 items"
    assert convert_spoken_numbers_en("two thousand five hundred") == "2500"
    assert convert_spoken_numbers_en("three million five hundred thousand") == "3,500,000"


def test_spoken_years_decimals_percent_currency() -> None:
    assert convert_spoken_numbers_en("in twenty twenty six") == "in 2026"
    assert convert_spoken_numbers_en("back in nineteen ninety nine") == "back in 1999"
    assert convert_spoken_numbers_en("version two point five") == "version 2.5"
    assert convert_spoken_numbers_en("up twenty five percent") == "up 25%"
    assert convert_spoken_numbers_en("costs fifty dollars") == "costs $50"


def test_pronoun_one_is_not_converted() -> None:
    assert convert_spoken_numbers_en("one of the best") == "one of the best"
    assert convert_spoken_numbers_en("this one is great") == "this one is great"
    assert convert_spoken_numbers_en("no one knows") == "no one knows"


def test_natural_casing_and_hotword_preservation() -> None:
    res = normalize_english_asr(
        "HELLO I USE CHATGPT AND KUBERNETES IN TWENTY TWENTY SIX",
        enable_itn=True,
        hotwords=["ChatGPT", "Kubernetes"],
    )
    assert res == "Hello I use ChatGPT and Kubernetes in 2026"
