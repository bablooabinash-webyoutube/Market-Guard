"""Grounded Gemini explanation with strict code-based number & safety checks.

Why guard an LLM with deterministic code?
LLMs can sound confident while inventing numbers or drifting into trading advice.
Every number Gemini writes MUST match our pre-computed fact sheet, and zero
advice/direction words are allowed — otherwise we show a fixed fallback sentence.
"""

import os
import re
from google import genai

# Current fast default Gemini model (never use deprecated 1.5/2.0/2.5 models).
GEMINI_MODEL = "gemini-helium"

SYSTEM_INSTRUCTION = (
    "You are an educational statistics tutor for MarketGuard. "
    "Write 2 or 3 short, plain-English sentences explaining ONLY expected movement size and risk "
    "using ONLY the exact numbers given in the fact sheet below. "
    "If the fact sheet says 'No reliable daily risk signal', repeat that plainly with the historical rate "
    "and do NOT use words like Green, Amber, or Red. "
    "Describe past coverage strictly as past coverage of a recent-volatility range — NEVER as the accuracy of the forecast range. "
    "Do NOT invent, calculate, or add any new numbers. "
    "Do NOT predict up/down price direction. "
    "Do NOT use words like buy, sell, hold, recommend, bullish, bearish, straddle, strangle, "
    "guaranteed, or target price. Never suggest any trade or options strategy."
)

# Regex matches plain numbers and comma-formatted numbers like 25,109.10.
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")

_FORBIDDEN_PATTERNS = [
    r"\bbuy\b",
    r"\bsell\b",
    r"\bhold\b",
    r"\brecommend\w*\b",
    r"\bbullish\b",
    r"\bbearish\b",
    r"\bstraddle\b",
    r"\bstrangle\b",
    r"\biron condor\b",
    r"\bcall option\b",
    r"\bput option\b",
    r"\bguaranteed\b",
    r"\btarget price\b",
    r"\bshould invest\b",
    r"\bwill rise\b",
    r"\bwill fall\b",
    r"\bgoing up\b",
    r"\bgoing down\b",
    r"\bbreakout\b",
]
_FORBIDDEN_RE = re.compile("|".join(_FORBIDDEN_PATTERNS), flags=re.IGNORECASE)
_TRAFFIC_LIGHT_RE = re.compile(r"\b(green|amber|red)\b", flags=re.IGNORECASE)


def extract_numbers(text: str) -> list[float]:
    """Extract all numeric tokens from text, ignoring thousands commas."""
    return [float(tok.replace(",", "")) for tok in _NUMBER_RE.findall(text)]


def build_fact_sheet(snapshot: dict) -> str:
    """Serialize ONLY computed snapshot facts into the exact text sent to Gemini."""
    r5 = snapshot["range_5d"]
    r21 = snapshot["range_21d"]
    c5 = snapshot["coverage_5d"]
    c21 = snapshot["coverage_21d"]

    lines = [
        f"Asset: {snapshot['label']} ({snapshot['ticker']}) | Lane: {snapshot['lane']}",
        f"Data date: {snapshot['data_date']}",
        f"Latest price: {snapshot['price']:.2f}",
        f"RSI-14 (neutral context): {snapshot['rsi_14']:.1f}",
        f"Recent 21-day realised volatility: {snapshot['rv_21d_pct']:.2f}%",
        (
            f"Next 5-day volatility forecast ({snapshot['forecast_rv_5d_model']}): "
            f"{snapshot['forecast_rv_5d_pct']:.2f}%"
        ),
        (
            f"5-day 1-SD forecast range: +/-{r5['move_pct']*100:.2f}% "
            f"({r5['low']:.2f} to {r5['high']:.2f})"
        ),
        (
            f"Past coverage of a recent-volatility 5-day 1-SD range (NOT forecast-range accuracy): "
            f"{c5['coverage']*100:.1f}%"
        ),
        (
            f"Next 21-day volatility forecast ({snapshot['forecast_rv_21d_model']}): "
            f"{snapshot['forecast_rv_21d_pct']:.2f}%"
        ),
        (
            f"21-day 1-SD forecast range: +/-{r21['move_pct']*100:.2f}% "
            f"({r21['low']:.2f} to {r21['high']:.2f})"
        ),
        (
            f"Past coverage of a recent-volatility 21-day 1-SD range (NOT forecast-range accuracy): "
            f"{c21['coverage']*100:.1f}%"
        ),
        "Normal distribution 1-SD reference: 68.3%",
    ]

    if snapshot.get("risk_prob") is not None:
        if snapshot.get("risk_has_signal", False):
            lines.append(
                f"5-day high-volatility risk ({snapshot['risk_model']}): "
                f"{snapshot['risk_light']} ({snapshot['risk_prob']*100:.1f}%)"
            )
        else:
            lines.append(
                f"5-day high-volatility risk ({snapshot['risk_model']}): "
                f"{snapshot['risk_light']} (historical rate: {snapshot['risk_prob']*100:.1f}%)"
            )
    else:
        lines.append(f"5-day high-volatility risk: {snapshot['risk_light']}")

    if snapshot.get("vol_pred_next_day") is not None:
        lines.append(
            f"Next-day volume forecast ({snapshot['vol_model']}): "
            f"{snapshot['vol_pred_next_day']:,.0f} shares"
        )

    if snapshot.get("vix_comparison") is not None:
        v = snapshot["vix_comparison"]
        lines.append(
            f"India VIX implied volatility: {v['india_vix_pct']:.2f}% "
            f"(spread vs 21-day forecast: {v['spread_pp']:+.2f} percentage points)"
        )

    return "\n".join(lines)


def fallback_explanation(snapshot: dict) -> str:
    """Fixed, deterministic explanation built directly from computed numbers."""
    r5 = snapshot["range_5d"]
    r21 = snapshot["range_21d"]
    c5_pct = snapshot["coverage_5d"]["coverage"] * 100
    msg = (
        f"As of {snapshot['data_date']}, {snapshot['label']} closed at {snapshot['price']:.2f} "
        f"with a 5-day volatility forecast of {snapshot['forecast_rv_5d_pct']:.2f}% "
        f"(1-SD swing zone {r5['low']:.2f} to {r5['high']:.2f}, or +/-{r5['move_pct']*100:.2f}%) "
        f"and a 21-day forecast of {snapshot['forecast_rv_21d_pct']:.2f}% "
        f"({r21['low']:.2f} to {r21['high']:.2f}). "
        f"Past coverage of a recent-volatility 5-day 1-SD range was {c5_pct:.1f}% "
        f"(vs 68.3% for a Normal curve); note this measures recent trailing volatility, "
        f"not the accuracy of the forecast range. "
    )
    if snapshot.get("risk_prob") is not None:
        if snapshot.get("risk_has_signal", False):
            msg += (
                f"High-volatility 5-day risk is {snapshot['risk_light']} "
                f"({snapshot['risk_prob']*100:.1f}%). "
            )
        else:
            msg += (
                f"There is no reliable daily risk signal for the next 5 days "
                f"(historical rate: {snapshot['risk_prob']*100:.1f}%). "
            )
    else:
        msg += f"High-volatility 5-day risk is {snapshot['risk_light']}. "
    if snapshot.get("vix_comparison") is not None:
        v = snapshot["vix_comparison"]
        msg += (
            f"India VIX stands at {v['india_vix_pct']:.2f}% "
            f"({v['spread_pp']:+.2f} percentage points vs the 21-day forecast). "
        )
    msg += "These figures estimate movement size only, never price direction or advice."
    return msg


def _number_is_allowed(value: float, allowed: list[float]) -> bool:
    """True if `value` matches some allowed fact-sheet number (exact or rounded to 1-2 dp)."""
    for ref in allowed:
        if (
            abs(value - ref) < 1e-6
            or abs(value - round(ref, 2)) < 1e-6
            or abs(value - round(ref, 1)) < 1e-6
        ):
            return True
    return False


def verify_explanation(
    text: str,
    fact_sheet: str,
    forbid_traffic_lights: bool = False,
) -> tuple[bool, str]:
    """Check that generated text is short, advice-free, and uses ONLY fact-sheet numbers."""
    cleaned = (text or "").strip()
    if len(cleaned) < 10:
        return False, "Response was empty or too short"
    if len(cleaned) > 700:
        return False, "Response exceeded 700-character limit"

    bad_word = _FORBIDDEN_RE.search(cleaned)
    if bad_word:
        return False, f"Contained forbidden advisory/direction term: '{bad_word.group(0)}'"

    if forbid_traffic_lights:
        light_word = _TRAFFIC_LIGHT_RE.search(cleaned)
        if light_word:
            return False, f"Used traffic-light label '{light_word.group(0)}' when no reliable risk signal exists"

    allowed = extract_numbers(fact_sheet)
    for num in extract_numbers(cleaned):
        if not _number_is_allowed(num, allowed):
            return False, f"Unverified number not in fact sheet: {num}"

    return True, "OK"


def explain_snapshot(snapshot: dict, api_key: str | None = None) -> dict:
    """Generate a verified Gemini summary or cleanly return the fixed fallback."""
    fact_sheet = build_fact_sheet(snapshot)
    fallback = fallback_explanation(snapshot)
    key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()

    if not key:
        return {
            "text": fallback,
            "source": "fallback",
            "reason": "GEMINI_API_KEY not set — showing fixed computed summary.",
            "fact_sheet": fact_sheet,
        }

    try:
        client = genai.Client(api_key=key)
        interaction = client.interactions.create(
            model=GEMINI_MODEL,
            input=fact_sheet,
            system_instruction=SYSTEM_INSTRUCTION,
            store=False,
            timeout=15.0,
        )
        candidate = (interaction.output_text or "").strip()
    except Exception as exc:
        return {
            "text": fallback,
            "source": "fallback",
            "reason": f"Gemini API call failed ({type(exc).__name__}) — showing fallback.",
            "fact_sheet": fact_sheet,
        }

    ok, reason = verify_explanation(
        candidate,
        fact_sheet,
        forbid_traffic_lights=not snapshot.get("risk_has_signal", False),
    )
    if not ok:
        return {
            "text": fallback,
            "source": "fallback",
            "reason": f"Blocked Gemini output ({reason}) — showing fallback.",
            "fact_sheet": fact_sheet,
            "raw_rejected": candidate,
        }

    return {
        "text": candidate,
        "source": "gemini (verified)",
        "reason": "All numbers and non-advisory checks passed.",
        "fact_sheet": fact_sheet,
    }


if __name__ == "__main__":
    from src.predict import predict_core_asset

    snap = predict_core_asset("^NSEI")
    res = explain_snapshot(snap)
    print(f"=== LIVE DEFAULT RESULT (source={res['source']}) ===")
    print("Reason:", res["reason"])
    print("Text:  ", res["text"])

    sheet = res["fact_sheet"]
    tests = [
        ("Safe simulated text", "As of 2026-12-30, NIFTY 50 sits at 25,109.10 with a 5-day volatility forecast of 11.6% and India VIX at 13.45%. There is no reliable daily risk signal (historical rate 20.5%)."),
        ("Hallucinated number", "NIFTY 50 has a 5-day forecast of 19.50% and could move 4.2%."),
        ("Advisory language", "With historical rate 20.5%, you should buy NIFTY calls because it looks bullish."),
        ("Unwanted risk light", "NIFTY 50 has Green risk at 20.5% for the next 5 days."),
    ]
    print("\n=== VERIFIER GUARDRAIL DEMO ===")
    for name, sample in tests:
        ok, why = verify_explanation(sample, sheet, forbid_traffic_lights=not snap["risk_has_signal"])
        print(f"  {name:22s} -> ok={str(ok):5s} | {why}")
