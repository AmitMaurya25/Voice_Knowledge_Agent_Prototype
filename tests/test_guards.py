import pytest

from app.guards import (
    ValidationError,
    check_citations,
    check_confirmation,
    clean_text,
    normalize_machine_id,
    token_hash,
    tokens_match,
)


@pytest.mark.parametrize("text,confidence,reason", [
    ("haan", None, "ok"),
    ("Haan.", None, "ok"),
    ("ji", None, "ok"),
    ("yes", None, "ok"),
    ("log karo", None, "ok"),
    ("हाँ", None, "ok"),
    ("ठीक है", None, "ok"),
    ("ஆமா", None, "ok"),
    ("சரி", None, "ok"),
    ("sure thing", None, "ok"),
    ("haan par ruko", None, "negation"),
    ("yes but wait", None, "negation"),
    ("nahi", None, "negation"),
    ("ek minute", None, "negation"),
    ("M-14 par log karo", None, "negation"),
    ("", None, "empty_transcript"),
    ("   ", None, "empty_transcript"),
    ("maybe", None, "no_affirmative"),
    ("I think yes we should check the gearbox oil level now", None, "too_long"),
    ("kar do bhai aur ticket bhi bana do please", None, "too_long"),
    ("ok", 0.3, "low_confidence"),
    ("ok", 0.9, "ok"),
])
def test_three_layer_confirmation(text, confidence, reason):
    assert check_confirmation(text, confidence).reason == reason


def test_negation_reports_cancel_only_for_explicit_refusal():
    assert check_confirmation("nahi", None).cancel_requested is True
    assert check_confirmation("haan par ruko", None).cancel_requested is False


def test_negation_is_checked_before_affirmative():
    # "haan" is present, but the sentence also hesitates. Negation wins.
    assert check_confirmation("haan par ruko", None).ok is False


@pytest.mark.parametrize("raw,expected", [
    ("M-14", "M-14"), ("m14", "M-14"), ("M 014", "M-14"), ("  m-7 ", "M-7"),
])
def test_machine_id_normalizes(raw, expected):
    assert normalize_machine_id(raw) == expected


@pytest.mark.parametrize("raw", ["hello", "M-", "", None, 123, "ABCD-12"])
def test_machine_id_rejects_malformed(raw):
    with pytest.raises(ValidationError):
        normalize_machine_id(raw)


def test_clean_text_strips_control_characters_and_collapses_space():
    assert clean_text("unusual\x00  noise\n\tnow", 100, "symptom") == "unusual noise now"


def test_clean_text_enforces_length_and_minimum():
    with pytest.raises(ValidationError):
        clean_text("x" * 201, 200, "symptom")
    with pytest.raises(ValidationError):
        clean_text("ok", 200, "symptom", min_len=3)
    with pytest.raises(ValidationError):
        clean_text(None, 200, "symptom")


def test_citation_check_flags_ids_not_returned_this_turn():
    text = "Follow SOP-M14-004, then see TKT-77102 and TKT-99999."
    missing = check_citations(text, {"SOP-M14-004", "TKT-77102"}, {"M-14"})
    assert missing == ["TKT-99999"]


def test_citation_check_flags_machine_not_grounded():
    missing = check_citations("Machine M-99 needs attention.", set(), {"M-14"})
    assert missing == ["machine:M-99"]


def test_token_is_stored_hashed_and_compared_in_constant_time_helper():
    stored = token_hash("secret-token")
    assert stored != "secret-token"
    assert tokens_match("secret-token", stored)
    assert not tokens_match("guess", stored)
