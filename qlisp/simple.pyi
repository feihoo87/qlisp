from typing import Callable

import numpy as np


def regesterGateMatrix(gate: str,
                       mat: Callable | np.ndarray,
                       N: int | None = ...,
                       docs: str = ...):
    ...


def applySeq(seq: list[tuple], psi0=None, ignores:list[str]=..., extra_gates=None, *, order=None, patterns=None, parameters=None) -> np.ndarray:
    ...


def seq2mat(seq: list[tuple], U=None, ignores:list[str]=..., extra_gates=None, *, order=None, patterns=None, parameters=None) -> np.ndarray:
    ...


def measure(circ: list[tuple]=[], rho0=None, A=None) -> np.ndarray:
    ...
