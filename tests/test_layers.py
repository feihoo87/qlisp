import json

import numpy as np
import pytest

from qlisp import U3, applySeq, bind_layers, idle, layer, param, read, seq2mat

ORDER = ("Q9", "Q2", "Q1")


def test_sparse_broadcast_parameter_and_simulator():
    template = [idle(20e-9), U3(param("a")), layer("CZ_A"), U3(Q2="H")]
    table = np.array([[0.2, 0.4, 0.9], [-0.7, 1.0, 2.0], [0, 0.2, 0.0]])
    patterns = {"CZ_A": [("CZ", "Q9", "Q1")]}
    bound = bind_layers(template, ORDER, {"a": table})
    assert hash(bound) == hash(bind_layers(json.loads(json.dumps(bound)), ORDER))
    assert bind_layers([(("u3", {"Q2": "H"}), "*")], ORDER) == bound[-1:]
    seq = [(("u3", *v), i) for i, v in enumerate(table)] + [("CZ", 0, 2), ("H", 1)]
    ref = seq2mat(seq)
    actual = seq2mat(template, order=ORDER, parameters={"a": table}, patterns=patterns)
    assert abs(np.vdot(ref, actual)) / 8 == pytest.approx(1.0)
    np.testing.assert_allclose(
        applySeq(bound, order=ORDER, patterns=patterns), actual[:, 0], atol=1e-13
    )
    table[:] = 0
    assert bound[1][0][1][0][0] == 0.2
    assert bind_layers([U3(0, 1, 2)], ORDER)[0][0][1] == ((0.0, 1.0, 2.0),) * 3
    assert read == ("read", "*")


@pytest.mark.parametrize(
    "bad",
    [
        (("u3", np.zeros((2, 3))), "*"),
        (("u3", {"Q4": "H"}), "*"),
        (("u3", {"Q2": "CZ"}), "*"),
        (("u3", 0, np.nan, 1), "*"),
        (("idle", -1), "*"),
        ("CZ_A", "Q1", "*"),
        U3(param("missing")),
    ],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        bind_layers([bad], ORDER)


def test_vz_and_broadcast():
    assert U3(0, 1, 2) == U3((0, 1, 2)) == U3(np.arange(3))
    np.testing.assert_allclose(
        seq2mat([(("VZ", -0.7), "Q1")], order=ORDER), seq2mat([(("P", -0.7), 2)])
    )
    ref = seq2mat([("H", i) for i in range(3)])
    assert abs(np.vdot(ref, seq2mat([U3("H")], order=ORDER))) / 8 == pytest.approx(1.0)
    with pytest.raises(ValueError, match="terminate"):
        applySeq([read, U3("H")], order=ORDER)

def test_parallel_r_broadcast_and_register_order():
    from qlisp import R_all, X_all
    assert X_all == U3("X")
    payload=[R_all(param("p")), R_all(0.)]
    bound = bind_layers(payload,ORDER,{"p":[.4,.5,.6]})
    assert bound[1][0][1] == (0.,)*3
    assert bind_layers(json.loads(json.dumps(bound)), ORDER) == bound
    assert seq2mat([R_all(.3)],order=ORDER) == pytest.approx(
        seq2mat([(("R",.3),i) for i in range(3)]))
    for v in ([.1,.2],[0,0,float("nan")], True, []):
        with pytest.raises(ValueError):
            bind_layers([R_all(v)],ORDER)
