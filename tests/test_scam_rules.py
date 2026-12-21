import pytest

from ofl_agentkit.agents import checkam_rules as rules

CASES = [
    ("BVN phishing", "Dear customer your BVN has been restricted. Click https://gtbank-verify.xyz/login to verify within 24 hours or your account will be blocked", None, "likely_scam"),
    ("Prize + fee", "Congratulations! Your number won N500,000 in our MTN promo. Send 5k delivery fee to claim. Call 08031234567", None, "likely_scam"),
    ("Investment", "Invest 50k today and get 150k in 7 days. Guaranteed returns! Pay to 0123456789 Opay", None, "likely_scam"),
    ("Job fee", "You have been shortlisted for a remote job. Pay N15,000 training fee to start", None, "likely_scam"),
    ("Plain account", "Is this account safe 2087654321 First Bank", None, "unverified"),
    ("Reported account", "Check 2087654321 Zenith", {"account:2087654321": {"level": "caution", "unique_reporters": 3}}, "caution"),
    ("Official link", "https://www.gtbank.com/personal-banking", None, "looks_fine"),
    ("Shortener", "Click bit.ly/3abcXYZ for your gift", None, "caution"),
    ("Receipt claim", "I have sent the money, transfer successful, release the goods", None, "caution"),
    ("Phone +234", "Who is +234 810 081 2513 ?", None, "unverified"),
    ("Nothing", "what time is the match tonight", None, "unverified"),
    ("Access bank official", "accessbankplc.com", None, "looks_fine"),
]


@pytest.mark.parametrize("name,text,risks,expected", CASES, ids=[c[0] for c in CASES])
def test_levels_match_checkam(name, text, risks, expected):
    v = rules.decide(text, rules.extract(text), risks)
    assert v.level == expected
    assert v.reasons and v.advice


def test_extracts_each_kind():
    ents = rules.extract("Pay 0123456789 GTBank, call 08031234567 or open https://bit.ly/x1")
    kinds = {(e["type"], e["value"]) for e in ents}
    assert ("account", "0123456789") in kinds
    assert ("phone", "2348031234567") in kinds
    assert ("domain", "bit.ly") in kinds
    assert next(e for e in ents if e["type"] == "account")["bank"] == "GTBank"


def test_reported_scam_account_is_likely_scam_from_reports():
    v = rules.decide("Pay 2087654321", rules.extract("Pay 2087654321"),
                     {"account:2087654321": {"level": "likely_scam", "unique_reporters": 7}})
    assert v.level == "likely_scam" and v.from_reports
    assert "7 people" in v.reasons[0]
