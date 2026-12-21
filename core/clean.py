
import re

from environment import pilot

PHONETIC_LETTERS = (
    r"alpha|bravo|charlie|delta|echo|foxtrot|golf|hotel|india|juliet|"
    r"kilo|lima|mike|november|oscar|papa|quebec|romeo|sierra|tango|"
    r"uniform|victor|whiskey|x-ray|xray|yankee|zulu"
)

def normalize_for_embedding(text: str) -> str:
    """Replace high-variance ATC entities with generic placeholders before embedding."""
    cleaned = text
    # 
 # Sort longest-first so longer callsigns match before shorter substrings
    escaped_callsigns = "|".join(
        re.escape(cs) for cs in sorted(pilot.callsigns, key=len, reverse=True)
    ) 
    cleaned = re.sub(
        rf"\b(?:{escaped_callsigns})\b",
        "callsign",
        cleaned,
        flags=re.IGNORECASE,
    )


    # 3. Mask airline callsigns + flight numbers (e.g., "Delta 402", "Southwest eight eleven")
    cleaned = re.sub(
        r"\b(?:delta|american|united|southwest|skyhawk|cessna|cherokee)\s+[a-z0-9\-]+(?:\s+[a-z0-9\-]+){0,2}\b",
        "callsign",
        cleaned,
        flags=re.IGNORECASE,
    )

    # 4. Mask ATIS phonetic code after "information" (e.g., "Information Bravo" -> "Information ATIS")
    cleaned = re.sub(
        rf"\binformation\s+(?:{PHONETIC_LETTERS})\b",
        "information ATIS",
        cleaned,
        flags=re.IGNORECASE,
    )

    # 5. Mask standalone numeric values (altitudes, headings, frequencies, squawks)
    cleaned = re.sub(r"\b\d+(?:[.,]\d+)?\b", "number", cleaned)

    # Collapse extra spaces
    return re.sub(r"\s+", " ", cleaned).strip()


def clean_text(raw_text):

    return normalize_for_embedding(raw_text)