"""Provider selection (Gemini or Groq key), .env loading, and the modes they produce. No network."""

import pytest

from app.config import ROOT_DIR, load_dotenv_file, load_settings, resolve_provider

KEY_VARS = ("GEMINI_API_KEY", "GROQ_API_KEY", "MODEL_PROVIDER", "ALLOW_TEXT_INPUT", "GROQ_MODEL")


@pytest.fixture()
def clean_env(monkeypatch):
    for name in KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("requested, gemini, groq, expected", [
    ("auto", "", "", "offline"),
    ("auto", "g", "", "gemini"),
    ("auto", "", "q", "groq"),
    ("auto", "g", "q", "gemini"),   # both keys: voice by default
    ("groq", "g", "q", "groq"),     # both keys: text answers from Groq, voice off
    ("gemini", "g", "q", "gemini"),
    ("gemini", "", "q", "offline"),  # asked for Gemini, no Gemini key: do not silently switch
    ("groq", "g", "", "offline"),
])
def test_provider_resolution_matrix(requested, gemini, groq, expected):
    assert resolve_provider(requested, gemini, groq) == expected


def test_env_keys_select_modes(clean_env):
    clean_env.setenv("GROQ_API_KEY", "gsk_test")
    settings = load_settings()
    assert settings.provider == "groq"
    assert settings.voice_enabled is False
    assert settings.allow_text_input is True  # text is the only input in Groq mode
    assert settings.groq_model == "openai/gpt-oss-120b"

    clean_env.setenv("GEMINI_API_KEY", "g_test")
    settings = load_settings()
    assert settings.provider == "gemini" and settings.voice_enabled is True
    assert settings.allow_text_input is False  # live voice keeps typed input off by default


def test_invalid_model_provider_fails_fast(clean_env):
    clean_env.setenv("MODEL_PROVIDER", "openai")
    with pytest.raises(ValueError, match="MODEL_PROVIDER"):
        load_settings()


def test_dotenv_file_is_read_and_real_env_wins(clean_env, tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=from_file\nGROQ_MODEL=openai/gpt-oss-20b\n", encoding="utf-8")
    monkeypatch.setattr("app.config.ROOT_DIR", tmp_path)
    monkeypatch.setenv("GROQ_MODEL", "from_shell")
    load_dotenv_file()
    settings = load_settings()
    assert settings.groq_api_key == "from_file"  # the file supplies the key
    assert settings.groq_model == "from_shell"   # the real environment wins over the file


def test_example_env_documents_both_keys():
    text = (ROOT_DIR / "config.env.example").read_text(encoding="utf-8")
    for name in ("GEMINI_API_KEY=", "GROQ_API_KEY=", "MODEL_PROVIDER=", "GROQ_MODEL=", "MAX_UPLOAD_MB="):
        assert name in text, name
