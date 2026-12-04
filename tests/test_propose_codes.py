import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "propose_codes", Path(__file__).parents[1] / "scripts" / "propose_codes.py"
)
assert spec and spec.loader
propose_codes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(propose_codes)


def test_normalize_code_fixes_case_spaces_and_dashes():
    assert propose_codes.normalize_code("j7n hgwv dg9txj") == "J7N-HGWV-DG9-TXJ"
    assert propose_codes.normalize_code("Pokemon.com/Redeem") is None


def test_pick_code_takes_the_highest_score_sum():
    reads = [
        ("J7N-HGWV-DG9-TXJ", 0.6),
        ("J7N-HGWV-DG9-TXJ", 0.5),
        ("J7N-HGWV-DG8-TXJ", 0.9),
    ]
    assert propose_codes.pick_code(reads) == ("J7N-HGWV-DG9-TXJ", 1.1)
    assert propose_codes.pick_code([]) == ("", 0.0)
