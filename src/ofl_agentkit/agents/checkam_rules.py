"""CheckAm scam rules (rules-v1), ported from the CheckAm WhatsApp checker by OpenFraudLabs.

Pure functions: no network, no database. They power the scam-check showcase agent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

LEVELS = ["likely_scam", "caution", "unverified", "looks_fine"]
RANK = {"looks_fine": 0, "unverified": 1, "caution": 2, "likely_scam": 3}
LABEL_TYPE = {"account": "account", "phone": "number", "url": "link", "domain": "website"}

BANKS = [
    (r"\b(gt ?bank|gtb|guaranty trust)\b", "GTBank"), (r"\bfirst ?bank\b", "First Bank"), (r"\bzenith\b", "Zenith Bank"),
    (r"\baccess\b", "Access Bank"), (r"\buba\b", "UBA"), (r"\bfidelity\b", "Fidelity Bank"), (r"\bunion ?bank\b", "Union Bank"),
    (r"\bsterling\b", "Sterling Bank"), (r"\bwema\b", "Wema Bank"), (r"\bpolaris\b", "Polaris Bank"), (r"\bstanbic\b", "Stanbic IBTC"),
    (r"\bfcmb\b", "FCMB"), (r"\becobank\b", "Ecobank"), (r"\bkeystone\b", "Keystone Bank"), (r"\bo ?pay\b", "OPay"),
    (r"\bpalm ?pay\b", "PalmPay"), (r"\bmoniepoint\b", "Moniepoint"), (r"\bkuda\b", "Kuda"), (r"\bprovidus\b", "Providus Bank"),
    (r"\bjaiz\b", "Jaiz Bank"), (r"\bunity ?bank\b", "Unity Bank"), (r"\bvfd\b", "VFD"), (r"\bfairmoney\b", "FairMoney"), (r"\bpaga\b", "Paga"),
]
OFFICIAL = {
    "gtbank.com": "GTBank", "zenithbank.com": "Zenith Bank", "firstbanknigeria.com": "First Bank",
    "accessbankplc.com": "Access Bank", "ubagroup.com": "UBA", "cbn.gov.ng": "Central Bank of Nigeria",
    "nimc.gov.ng": "NIMC", "efcc.gov.ng": "EFCC", "kuda.com": "Kuda", "moniepoint.com": "Moniepoint",
}
BRAND_WORDS = re.compile(r"(gtbank|gtb|firstbank|zenith|accessbank|uba|opay|palmpay|moniepoint|kuda|cbn|nimc|efcc|mtn|airtel|glo|whatsapp|paypal)")
BAIT_WORDS = re.compile(r"(verify|verification|update|secure|login|signin|account|bvn|nin|reward|bonus|promo|claim|unlock|support|helpdesk)")
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "cutt.ly", "is.gd", "rb.gy", "shorturl.at", "tiny.cc", "rebrand.ly", "s.id", "t.ly", "goo.gl", "ow.ly"}
RISKY_TLDS = {"xyz", "top", "click", "live", "online", "site", "link", "vip", "shop", "icu", "buzz", "tk", "ml", "ga", "cf", "gq", "rest", "cyou", "sbs"}
TLDS = "com|ng|net|org|gov|edu|xyz|top|info|online|site|link|live|click|app|io|co|me|biz|shop|store|vip|cc|tk|ml|ga|cf|gq|icu|buzz|rest|cyou|sbs|ly|gl|at|id"
URL_RE = re.compile(rf"\b((?:https?://|www\.)[^\s<>\"']+|[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:{TLDS})\b(?:/[^\s<>\"']*)?)", re.I)
PHONE_RE = re.compile(r"(?:\+?234[\s-]?|\b0)([789][01](?:[\s-]?\d){8})\b")
ACCOUNT_RE = re.compile(r"\b(\d{3}[\s-]?\d{3}[\s-]?\d{4})\b")

ADVICE = {
    "likely_scam": "Do not click, reply or send money. Block the sender. If you already paid, call your bank right away.",
    "caution": "Be careful. Don't send money or share codes until you have confirmed who you are dealing with.",
    "unverified": "No warning signs is not a guarantee. If money is involved, pay only after you have verified the person or business.",
    "looks_fine": "This looks fine, but still never share your PIN, OTP or BVN with anyone.",
}


def detect_bank(text: str) -> str | None:
    for pat, name in BANKS:
        if re.search(pat, text, re.I):
            return name
    return None


def host_of(url: str) -> str:
    u = re.sub(r"^https?://", "", url.lower())
    u = re.sub(r"^www\.", "", u)
    return re.split(r"[/?#:]", u)[0]


def extract(text: str) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()

    def add(e: dict) -> None:
        k = e["type"] + ":" + e["value"]
        if k not in seen:
            seen.add(k)
            out.append(e)

    scrub = text
    for m in URL_RE.finditer(text):
        raw = re.sub(r"[.,);!?]+$", "", m.group(1))
        if "@" in raw or re.fullmatch(r"\d+(\.\d+)+", raw):
            continue
        host = host_of(raw)
        if "." not in host:
            continue
        value = re.sub(r"/+$", "", re.sub(r"^www\.", "", re.sub(r"^https?://", "", raw.lower())))
        add({"type": "url", "value": value})
        add({"type": "domain", "value": host})
        scrub = scrub.replace(m.group(1), " ", 1)

    for m in list(PHONE_RE.finditer(scrub)):
        add({"type": "phone", "value": "234" + re.sub(r"\D", "", m.group(1))})
        scrub = scrub.replace(m.group(0), " ", 1)

    bank = detect_bank(text)
    for m in ACCOUNT_RE.finditer(scrub):
        digits = re.sub(r"\D", "", m.group(1))
        if len(digits) == 10:
            e = {"type": "account", "value": digits}
            if bank:
                e["bank"] = bank
            add(e)
    return out


def text_signals(text: str) -> dict[str, bool]:
    t = text.lower()
    return {
        "credential": bool(re.search(r"\b(bvn|nin|otp|pin|password|cvv|card details|card number|token)\b", t)
                           and re.search(r"(verify|update|confirm|send|enter|share|provide|link|click|validate)", t)),
        "urgency": bool(re.search(r"(block(ed)?|suspend(ed)?|restrict(ed)?|deactivat|within \d+ ?(hours|hrs|minutes)|immediately|last warning|urgent|expire)", t)),
        "prize": bool(re.search(r"(congratulations|congrats|you (have )?won|winner|lucky (number|draw)|cash prize|you are selected|giveaway)", t)),
        "fee": bool(re.search(r"((delivery|processing|registration|activation|clearance|transfer|training|form|logistics) fee|pay .{0,30}to (claim|receive|unlock|activate|start)|send .{0,20}(k|naira|₦|n\d))", t)),
        "investment": bool(re.search(r"(double your|guaranteed (returns?|profit|income)|\d+ ?% (daily|weekly|monthly|profit)|invest .{0,30}(get|receive|earn)|forex signal|crypto investment|profit in \d+ ?(days?|hours?))", t)),
        "job": bool(re.search(r"(you (have been|are) shortlisted|work from home|remote job|job offer|hiring now|earn .{0,20}daily)", t)),
        "impersonation": bool(re.search(r"(\bcbn\b|\befcc\b|\bnimc\b|customer care|bank official|account officer|head office)", t)),
        "receipt": bool(re.search(r"(transfer (was )?successful|payment (was )?successful|debit alert|credit alert|transaction receipt|i have (sent|paid|transferred))", t)),
    }


@dataclass
class Verdict:
    level: str
    reasons: list[str] = field(default_factory=list)
    advice: str = ""
    from_reports: bool = False


def decide(text: str, entities: list[dict], risks: dict[str, dict] | None = None) -> Verdict:
    risks = risks or {}
    level = "unverified"
    reasons: list[str] = []
    from_reports = False

    def raise_(lvl: str, why: str) -> None:
        nonlocal level
        if RANK[lvl] > RANK[level] or level == "looks_fine":
            level = lvl
        if why not in reasons:
            reasons.append(why)

    s = text_signals(text)
    has_link = any(e["type"] == "url" for e in entities)

    # 1. Report history (strongest evidence)
    for e in entities:
        r = risks.get(e["type"] + ":" + e["value"])
        if not r:
            continue
        who = f"This {LABEL_TYPE.get(e['type'], e['type'])} ({e['value']})"
        if r["level"] == "likely_scam":
            raise_("likely_scam", f"{who} has been reported by {r['unique_reporters']} people for scams.")
            from_reports = True
        elif r["level"] == "caution":
            raise_("caution", f"{who} has been reported by {r['unique_reporters']} people. We can't confirm it is a scam.")
            from_reports = True

    # 2. Link signals
    official_only = has_link
    for e in [x for x in entities if x["type"] == "domain"]:
        d = e["value"]
        tld = d.split(".")[-1]
        if d in OFFICIAL:
            continue
        official_only = False
        brand = BRAND_WORDS.search(re.sub(r"[^a-z]", "", d))
        if brand and (BAIT_WORDS.search(d) or tld in RISKY_TLDS or "-" in d):
            raise_("likely_scam" if s["credential"] else "caution",
                   f'The link {d} uses the name "{brand.group(1)}" but is not its official website.')
        elif d in SHORTENERS:
            raise_("caution", f"The link is shortened ({d}), which hides where it really goes.")
        elif tld in RISKY_TLDS:
            raise_("caution", f"The link ends in .{tld}, a cheap web address often used by scam sites.")

    # 3. Message patterns
    if s["credential"] and (has_link or s["urgency"] or s["impersonation"]):
        raise_("likely_scam", "It asks for your BVN, NIN, PIN, OTP or card details. Banks and government agencies never ask for these by message.")
    elif s["credential"]:
        raise_("caution", "It mentions your BVN, PIN, OTP or card details. Never share these with anyone.")
    if s["prize"] and s["fee"]:
        raise_("likely_scam", "It says you won something but asks you to pay a fee first. Real prizes never need a fee.")
    elif s["prize"]:
        raise_("caution", "It says you won a prize. Check whether you actually entered any promo.")
    if s["investment"]:
        raise_("likely_scam", "It promises guaranteed or very high returns. Real investments never guarantee profit.")
    if s["job"] and s["fee"]:
        raise_("likely_scam", "It offers a job but asks you to pay first. Genuine employers do not charge you to start.")
    if s["urgency"] and not reasons:
        raise_("caution", "It pressures you to act fast. Scammers use urgency so you don't stop to check.")
    if s["receipt"]:
        raise_("caution" if level == "unverified" else level,
               "If someone says they have paid you, confirm the money in your own bank app before releasing goods. A screenshot or SMS is not proof.")

    # 4. Nothing suspicious, and every link is an official site we know
    if not reasons and official_only:
        d = next(e["value"] for e in entities if e["type"] == "domain")
        level = "looks_fine"
        reasons.append(f"The link goes to {d}, the official website of {OFFICIAL[d]}.")
    if not reasons:
        reasons.append("We have no reports or warning signs for this yet." if entities
                       else "We found no account number, phone number or link to check, and no common scam wording.")
    return Verdict(level=level, reasons=reasons[:3], advice=ADVICE[level], from_reports=from_reports)
