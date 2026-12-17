from pathlib import Path
import street_policy as policy

SHA256 = "f210436e00dd7e71cd399ff22461faaa6db39a499295aebfbcb0ab96a2709ad1"

def load():
    original = policy.POLICY_SHA256
    try:
        policy.POLICY_SHA256 = SHA256
        return policy.Policy(Path(__file__).resolve().parent / "organizer")
    finally:
        policy.POLICY_SHA256 = original
