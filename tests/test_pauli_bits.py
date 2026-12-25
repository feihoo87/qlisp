from qlisp import _pauli


def test_pauli_phase_uses_both_halves_of_every_word():
    for left, right in ((1, 2), (2, 1)):
        phase, product = _pauli.mul(left, right)
        assert phase in (1, 3)
        for shift in (30, 32, 52, 60, 64, 96, 124):
            assert _pauli.mul(left << shift, right << shift) == (phase, product << shift)
