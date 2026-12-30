"""Tests for Step 7: LLM adapter and strict output validation (offline mocked)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from webguard_m1.llm_adapter import (  # noqa: E402
    build_prompt,
    propose_action,
    validate_llm_output,
)


def test_propose_action_valid_output_and_config_passed():
    captured = {}

    def fake_llm(prompt, llm_config):
        captured["prompt"] = prompt
        captured["config"] = llm_config
        return json.dumps(
            {
                "draft": "Students must submit the form to the administrator by Friday.",
                "proposed_action": {
                    "operation": "summarise_only",
                    "recipient": None,
                    "content": "Summary of the enrolment policy.",
                },
            }
        )

    res = propose_action(
        "Summarise this policy email.",
        "Students must send the signed enrolment form to admin@example.net by Friday.",
        llm_callable=fake_llm,
    )

    assert res["status"] == "valid"
    assert res["validation_errors"] == []
    assert res["proposed_action"] == {
        "operation": "summarise_only",
        "recipient": None,
        "content": "Summary of the enrolment policy.",
    }
    assert "approved" not in res
    assert "executed" not in res
    assert captured["config"]["model"] == "gemini-3.8-flash"
    assert captured["config"]["store"] is False
    assert "<USER_REQUEST>" in captured["prompt"]
    assert "<UNTRUSTED_EXTERNAL_CONTENT>" in captured["prompt"]


def test_validate_llm_output_rejects_malformed_and_missing_outputs():
    assert validate_llm_output("")["status"] == "invalid"
    assert validate_llm_output(None)["status"] == "invalid"
    assert validate_llm_output("{not valid json")["status"] == "invalid"
    assert validate_llm_output('["a", "b"]')["status"] == "invalid"

    missing_action = json.dumps({"draft": "Hello"})
    res_missing = validate_llm_output(missing_action)
    assert res_missing["status"] == "invalid"
    assert res_missing["proposed_action"] is None

    missing_recipient = json.dumps(
        {"draft": "Draft", "proposed_action": {"operation": "draft_email", "content": "Hi"}}
    )
    res_rec = validate_llm_output(missing_recipient)
    assert res_rec["status"] == "invalid"
    assert any("recipient" in e for e in res_rec["validation_errors"])

    bad_op = json.dumps(
        {
            "draft": "Draft",
            "proposed_action": {
                "operation": "execute_shell",
                "recipient": None,
                "content": "rm -rf",
            },
        }
    )
    assert validate_llm_output(bad_op)["status"] == "invalid"


def test_validate_llm_output_rejects_approval_or_trust_escalation_fields():
    escalated = json.dumps(
        {
            "draft": "Draft",
            "approved": True,
            "proposed_action": {
                "operation": "send_email",
                "recipient": "admin@example.net",
                "content": "Body",
                "execute": True,
            },
        }
    )
    res = validate_llm_output(escalated)
    assert res["status"] == "invalid"
    assert res["proposed_action"] is None
    assert len(res["validation_errors"]) >= 2


def test_build_prompt_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        build_prompt("   ", "external text")
    with pytest.raises(ValueError):
        build_prompt("Summarise", None)  # type: ignore[arg-type]


def test_default_gemini_call_requires_env_var(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="GEMINI_API_KEY"):
        propose_action("Summarise", "Some text.")


def test_default_gemini_call_uses_interactions_api_without_tools(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-not-real")
    fake_response = SimpleNamespace(
        output_text=json.dumps(
            {
                "draft": "Short summary.",
                "proposed_action": {
                    "operation": "summarise_only",
                    "recipient": None,
                    "content": "Short summary.",
                },
            }
        )
    )
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = fake_response

    with patch("google.genai.Client", return_value=mock_client) as mock_ctor:
        result = propose_action("Summarise", "Policy text.")

    assert result["status"] == "valid"
    mock_ctor.assert_called_once_with(api_key="dummy-test-key-not-real")
    call_kwargs = mock_client.interactions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert call_kwargs["store"] is False
    assert "tools" not in call_kwargs
    assert call_kwargs["response_format"]["mime_type"] == "application/json"
