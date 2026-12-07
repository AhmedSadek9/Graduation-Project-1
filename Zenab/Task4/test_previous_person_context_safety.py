"""Synthetic previous-person context safety regression test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memory_integration import FaceMemoryBridge


def main():
    bridge = FaceMemoryBridge(data_mode="demo")

    known = {
        "status": "recognized",
        "person_id": "person-001",
        "recognition_confidence": 0.95,
    }

    question = "Tell me about him."

    initial = bridge.process(known, intent="identify_person")
    print("INITIAL KNOWN STATUS:", initial["status"])
    assert initial["status"] != "face_not_recognized_abstain"

    rejection_cases = [
        ("unknown", {"status": "unknown", "person_id": None}),
        ("no_face", {"status": "no_face", "person_id": None}),
        ("no_valid_face", {"status": "no_valid_face", "person_id": None}),
        (
            "invalid_unknown_id",
            {
                "status": "recognized",
                "person_id": "unknown-001",
                "recognition_confidence": 0.95,
            },
        ),
    ]

    for label, face_result in rejection_cases:
        # Use the SAME bridge, after a known-person request.
        bridge.process(known, intent="identify_person")

        result = bridge.process(
            face_result,
            intent="retrieve_memory",
            question=question,
        )

        assert result["can_speak_personal_memory"] is False, label
        assert result["person_id"] is None, label
        assert result["status"].endswith("_abstain"), label
        assert "person-001" not in result["spoken_text"], label

        print(f"PASS: {label} -> {result['status']}")

    print("\nPREVIOUS-PERSON BRIDGE SAFETY: PASS")
    print("MODE: SYNTHETIC DEMO")
    print("SCOPE: FACE-MEMORY BRIDGE ONLY")


if __name__ == "__main__":
    main()
