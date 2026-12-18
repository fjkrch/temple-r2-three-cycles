from pathlib import Path
import street_policy as policy

SHA256 = "f210436e00dd7e71cd399ff22461faaa6db39a499295aebfbcb0ab96a2709ad1"

HASHES = {
    "bearhuss-01": "83e4fa29b088f10a8f38200ae8585b5d809eb8859e42f16da9da6a81692ab274",
    "bearhuss-03": "08f6b17ded09ec7ca3aa45e372d343ef3cf534ed65d92ab205e421a28eaf7c80",
    "robotics-01": "f6d0227584e7eddc20c7c7735d791dd644dd3a136ec2e72453979c7330ed3822",
    "robotics-02": "d7e2683575c3ed6ff58d108e5f536caab2da94d28d4c0f1969c173d3acc330fd",
    "bearhuss-02": "d900c4be05e3c9cf50e76dd699fe767848b637129db2f9282a63ec11ceabfe10",
    "robotics-03": "42250f742a6037e19130f681b947eaf08e24d23f4405c584e150eeeca1336517",
    "robotics": "42250f742a6037e19130f681b947eaf08e24d23f4405c584e150eeeca1336517",
    "organizer": SHA256,
    "gsf": "7bec52d5240b89d98b4c838ce2d1822f0e48eaee3c35778a5e9817e82be61acd",
    "bearhuss": "d900c4be05e3c9cf50e76dd699fe767848b637129db2f9282a63ec11ceabfe10",
}

def load(name="organizer"):
    original = policy.POLICY_SHA256
    try:
        policy.POLICY_SHA256 = HASHES[name]
        return policy.Policy(Path(__file__).resolve().parent / name)
    finally:
        policy.POLICY_SHA256 = original
