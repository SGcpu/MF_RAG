from app.guardrails.pii import (
    _VERHOEFF_D,
    _VERHOEFF_P,
    sanitize_user_input,
    verify_verhoeff,
)

_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def _make_valid_aadhaar(eleven_digits: str) -> str:
    """Append a valid Verhoeff check digit to an 11-digit prefix."""
    c = 0
    for idx, ch in enumerate(reversed(eleven_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    check_digit = _VERHOEFF_INV[c]
    return f"{eleven_digits}{check_digit}"


def test_pan_redaction() -> None:
    res = sanitize_user_input("My PAN is ABCDE1234F, please check Axis Small Cap Fund.")
    assert res.had_pii is True
    assert res.count == 1
    assert res.redacted_types == ["PAN"]
    assert res.sanitized_text == "My PAN is [REDACTED_PAN], please check Axis Small Cap Fund."
    assert "ABCDE1234F" not in res.sanitized_text


def test_indian_mobile_redaction() -> None:
    res = sanitize_user_input("Call me on +91 9876543210 or 8123456789.")
    assert res.had_pii is True
    assert res.count == 2
    assert res.redacted_types == ["PHONE"]
    assert res.sanitized_text == "Call me on [REDACTED_PHONE] or [REDACTED_PHONE]."


def test_ifsc_redaction() -> None:
    res = sanitize_user_input("My bank IFSC is HDFC0001234 for SIP mandate.")
    assert res.had_pii is True
    assert res.count == 1
    assert res.redacted_types == ["IFSC"]
    assert res.sanitized_text == "My bank IFSC is [REDACTED_IFSC] for SIP mandate."


def test_valid_verhoeff_aadhaar_redacted() -> None:
    valid_aadhaar = _make_valid_aadhaar("23456789012")
    spaced = f"{valid_aadhaar[:4]} {valid_aadhaar[4:8]} {valid_aadhaar[8:]}"
    assert verify_verhoeff(valid_aadhaar) is True

    res = sanitize_user_input(f"Aadhaar: {spaced} and unspaced {valid_aadhaar}")
    assert res.had_pii is True
    assert res.count == 2
    assert res.redacted_types == ["AADHAAR"]
    assert res.sanitized_text == "Aadhaar: [REDACTED_AADHAAR] and unspaced [REDACTED_AADHAAR]"


def test_non_aadhaar_12_digit_folio_zero_false_positives() -> None:
    valid_aadhaar = _make_valid_aadhaar("23456789012")
    # Flip the last digit so Verhoeff checksum fails (simulates a 12-digit folio ID)
    bad_last_digit = str((int(valid_aadhaar[-1]) + 1) % 10)
    folio_id = valid_aadhaar[:-1] + bad_last_digit
    assert verify_verhoeff(folio_id) is False

    prompt = f"My folio number is {folio_id} and my SIP is 100000000000 INR."
    res = sanitize_user_input(prompt)
    assert res.had_pii is False
    assert res.count == 0
    assert res.redacted_types == []
    assert res.sanitized_text == prompt


def test_combined_pii_no_raw_leak() -> None:
    valid_aadhaar = _make_valid_aadhaar("34567890123")
    raw = (
        f"PAN ABCDE1234F, Aadhaar {valid_aadhaar}, "
        "IFSC SBIN0000123, Phone +91-9988776655."
    )
    res = sanitize_user_input(raw)
    assert res.had_pii is True
    assert res.count == 4
    assert set(res.redacted_types) == {"AADHAAR", "PAN", "IFSC", "PHONE"}
    for secret in ("ABCDE1234F", valid_aadhaar, "SBIN0000123", "9988776655"):
        assert secret not in res.sanitized_text
