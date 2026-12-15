from datasets.ted_g3d import querywise_fmax, relationship, score_rankings
import pytest

def test_other_positive_levels_are_ignored_and_unknown_policy_is_explicit():
    assert querywise_fmax(["?", "2", "1", "-", "1"], 3, "1", False) == pytest.approx(4/6)
    assert querywise_fmax(["?", "2", "1", "-", "1"], 3, "1", True) == pytest.approx(4/7)
    assert querywise_fmax([], 3, "1", True) == 0
    assert querywise_fmax([], 0, "1", True) is None

def test_identity_exclusion_changes_denominator_and_keeps_empty_queries():
    q=("1","2","3","4");truth={"same":q,"remote":("1","2","3","5"),"unknown":None}
    result=score_rankings({"q":["unknown","same","remote"]},{"q":q},truth,{"q":["same"]})["q"]
    assert result["optimistic"]["topology"] == 1
    assert result["conservative"]["topology"] == pytest.approx(2/3)
    assert result["optimistic"]["superfamily"] is None
    assert result["unlabelled"]["10"]["fraction"] == .5
    assert relationship(q+("1",),q+("1",),True)=="3"
    assert relationship(q+("1",),q+("1",),False)=="2"


