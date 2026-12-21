from typing import Literal, Optional
from pydantic import BaseModel, Field
import ollama

# 1. Lock the allowed intents using Literal so the model cannot invent labels
ATCIntent = Literal[
    "REQ_CLEARANCE",
    "REQ_TAXI",
    "REQ_TAKEOFF",
    "CLIMB_MAINTAIN",
    "DESCEND_MAINTAIN",
    "HEADING_ASSIGN",
    "FREQUENCY_CHANGE",
    "SQUAWK_CODE",
    "LANDING_CLEARANCE",
    "UNKNOWN",
]


# 2. Define the exact output structure as a typed Pydantic model
class ATCTransmission(BaseModel):
    facility_called: Optional[str] = Field(
        default=None,
        description="ATC facility addressed (e.g., 'Randolph Clearance', 'Tower', 'Ground'), or null if omitted.",
    )
    callsign: Optional[str] = Field(
        default=None,
        description="Aircraft tail number or airline callsign normalized, or informal name (e.g., 'N123AB', 'Delta 402', 'Boar 03'), or null.",
    )
    intent: ATCIntent = Field(
        description="Primary pilot action or request. Use 'UNKNOWN' if unclear or off-topic."
    )
    flight_rules: Optional[Literal["IFR", "VFR"]] = Field(
        default=None,
        description="'IFR' or 'VFR' if mentioned, otherwise null.",
    )
    destination: Optional[str] = Field(
        default=None,
        description="Destination airport name or ICAO code if mentioned, otherwise null.",
    )
    atis_code: Optional[str] = Field(
        default=None,
        description="Single phonetic ATIS letter (e.g., 'Bravo', 'Alpha'), or null.",
    )
    runway: Optional[str] = Field(
        default=None,
        description="Runway designator normalized to digits/side (e.g., '15L', '32R'), or null.",
    )
    altitude: Optional[str] = Field(
        default=None,
        description="Target altitude or flight level normalized (e.g., '8000', 'FL240'), or null.",
    )
    heading: Optional[str] = Field(
        default=None,
        description="Three-digit magnetic heading normalized (e.g., '270', '090'), or null.",
    )
    frequency: Optional[str] = Field(
        default=None,
        description="Radio frequency normalized with decimal (e.g., '124.8', '121.9'), or null.",
    )
    squawk: Optional[str] = Field(
        default=None,
        description="Four-digit transponder squawk code (e.g., '4521', '1200'), or null.",
    )


SYSTEM_PROMPT = """You are an Air Traffic Control (ATC) radio transcript parser.
Extract structured flight data from noisy speech-to-text pilot transmissions.

Rules:
- Normalize spoken numbers into standard aviation digits ('two seven zero' -> '270', 'flight level two four zero' -> 'FL240', 'one two four point eight' -> '124.8', 'three two left' -> '32L').
- Convert spoken phonetic tail numbers when obvious ('November one two three alpha bravo' -> 'N123AB').
- NEVER guess or fabricate missing values. If a field is not explicitly stated in the transcript, return null.
- If the transmission is radio chatter, a check-in without a request/readback, or unintelligible, set intent to 'UNKNOWN'.
"""


def parse_atc_transcript(
    transcript: str, model: str = "qwen2.5:3b"
) -> ATCTransmission:
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Transcript: {transcript}"},
        ],
        # Enforce Pydantic JSON schema via Ollama's grammar-constrained decoding
        format=ATCTransmission.model_json_schema(),
        options={
            "temperature": 0.0,  # Deterministic extraction
            "num_predict": 150,  # Cap max tokens since ATC JSON is compact
        },
        keep_alive="10m",  # Keep model pinned in unified memory between PTT presses
    )

    # Validate and deserialize JSON directly into a typed ATCTransmission instance
    return ATCTransmission.model_validate_json(response.message.content)


# --- Quick Benchmark Across Scrambled & Edge-Case Pilot Lines ---
if __name__ == "__main__":
    test_lines = [
        "Randolph Clearance, Boar 03, IFR to Dallas Love, with Information Bravo.",
        "Out of three thousand for eight thousand, November seven two whiskey.",
        "Two seven zero on the heading, Delta four zero two.",
        "Over to departure on one two four point eight, Skyhawk three four alpha.",
        "Tower, Cessna niner one bravo, holding short of runway three two left, ready for departure.",
        "Checking in with you at flight level two four zero with information Bravo.",
    ]

    for line in test_lines:
        parsed = parse_atc_transcript(line)
        print(f"\nRAW:    {line}")
        print(f"INTENT: {parsed.intent} | CALLSIGN: {parsed.callsign}")
        # Print only non-null extracted slots
        slots = parsed.model_dump(exclude={"intent", "callsign"}, exclude_none=True)
        print(f"SLOTS:  {slots}")
