"""Pure QLisp constructors and binding for synchronous, register-wide operations."""

from collections.abc import Mapping
from math import isfinite
from numbers import Real

import numpy as np

from .matricies import Unitary2Angles
from .simple import gate2mat


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("Expected a finite real parameter")
    return float(x)


def _triple(row):
    if isinstance(row, str):
        matrix, n = gate2mat(row)
        if n != 1:
            raise ValueError(f"{row} is not a single-qubit gate")
        row = Unitary2Angles(matrix)[:3]
    if not isinstance(row, (list, tuple, np.ndarray)) or np.ndim(row) != 1 or len(row) != 3:
        raise ValueError("Expected (theta, phi, lambda)")
    return tuple(map(_number, row))


def param(name):
    if not isinstance(name, str) or not name:
        raise ValueError("Expected a parameter name")
    return ("param", name)


def layer(name, *args):
    if not isinstance(name, str) or not name or name == "*":
        raise ValueError("Expected a layer name")
    return ((name, *args) if args else name, "*")


def idle(duration):
    if isinstance(duration, tuple) and duration[:1] == ("param",):
        return layer("idle", duration)
    if _number(duration) < 0:
        raise ValueError("Negative idle duration")
    return layer("idle", float(duration))


read = layer("read")


def R_all(phases):
    """One parallel pi/2 slot. Supply a phase in radians or one per register row."""
    if isinstance(phases, Real):
        return layer("R_all", _number(phases))
    if isinstance(phases, (list, tuple)) and len(phases) == 2 and phases[0] == "param":
        return layer("R_all", param(phases[1]))
    if not isinstance(phases, (list, tuple, np.ndarray)) or np.ndim(phases) != 1 or not len(phases):
        raise ValueError("Expected a phase or a nonempty phase vector")
    return layer("R_all", tuple(map(_number, phases)))


def _payload(value):
    if isinstance(value, Mapping):
        if not all(isinstance(q, str) and q for q in value):
            raise ValueError("Sparse U3 requires named qubits")
        return ("by_qubit", tuple(sorted((q, _triple(v)) for q, v in value.items())))
    if isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[0], str):
        if value[0] == "param":
            return param(value[1])
        if value[0] == "by_qubit":
            entries = dict(value[1])
            if len(entries) != len(value[1]):
                raise ValueError("Repeated U3 target")
            return _payload(entries)
    if not isinstance(value, (tuple, list, np.ndarray)) or np.ndim(value) != 2:
        raise ValueError("Expected an (N, 3) angle array or qubit mapping")
    return tuple(_triple(row) for row in value)


def U3(*angles, **by_qubit):
    """Broadcast three radians, supply N rows, or name qubits. Omitted rows implement I."""
    if by_qubit and not angles:
        angles = (by_qubit,)
    elif by_qubit:
        raise ValueError("Do not mix positional and named U3 parameters")
    if len(angles) == 3:
        return layer("u3", *_triple(angles))
    if len(angles) == 1:
        value = angles[0]
        if isinstance(value, str) or (
            isinstance(value, (tuple, list, np.ndarray))
            and (not isinstance(value, np.ndarray) or value.ndim > 0)
            and len(value) == 3
            and isinstance(value[0], Real)
        ):
            return layer("u3", *_triple(value))
        return layer("u3", _payload(value))
    raise ValueError("Expected three angles or a single U3 table")


X_all = U3("X")


def bind_layers(circuit, order, parameters=None):
    """Resolve * parameters into immutable rows in the explicit register order."""
    order = tuple(order)
    if (
        not order
        or len(set(order)) != len(order)
        or not all(isinstance(q, str) and q != "*" for q in order)
    ):
        raise ValueError("Expected an ordered register of distinct qubit names")
    values = {} if parameters is None else parameters
    used = set()

    def bind(v):
        if (
            isinstance(v, (list, tuple))
            and len(v) == 2
            and isinstance(v[0], str)
            and v[0] == "param"
        ):
            key = param(v[1])[1]
            if key not in values:
                raise ValueError(f"Unbound parameter {key}")
            used.add(key)
            return values[key]
        return v

    result = []
    for gate, *targets in circuit:
        if len(targets) == 1 and isinstance(targets[0], (list, tuple)):
            targets = list(targets[0])
        if "*" not in targets:
            result.append(
                (
                    tuple(gate) if isinstance(gate, list) else gate,
                    targets[0] if len(targets) == 1 else tuple(targets),
                )
            )
            continue
        if targets != ["*"]:
            raise ValueError("Wildcard must be the only target")
        name, *args = (gate,) if isinstance(gate, str) else gate
        args = tuple(bind(v) for v in args)
        if name == "u3":
            op, _ = U3(*args)
            if len(op) == 4:
                rows = (op[1:],) * len(order)
            elif op[1][:1] == ("by_qubit",):
                table = dict(op[1][1])
                unknown = set(table).difference(order)
                if unknown:
                    raise ValueError(f"Unknown U3 targets {sorted(unknown)}")
                rows = tuple(table.get(q, (0.0, 0.0, 0.0)) for q in order)
            else:
                rows = op[1]
            if rows[:1] == ("param",) or len(rows) != len(order):
                raise ValueError(f"Expected {len(order)} U3 rows")
            result.append(layer(name, rows))
        elif name == "R_all":
            if len(args) != 1:
                raise ValueError("R_all takes a phase or a vector")
            value = R_all(args[0])[0][1]
            rows = (value,) * len(order) if isinstance(value, Real) else value
            if len(rows) != len(order) or rows[0] == "param":
                raise ValueError(f"Expected {len(order)} R phases")
            result.append(layer(name, rows))
        elif name == "idle":
            if len(args) != 1:
                raise ValueError("idle takes a duration in seconds")
            result.append(idle(*args))
        else:
            result.append(layer(name, *args))
    if set(values) != used:
        raise ValueError(f"Unused layer parameters {set(values) - used}")
    return tuple(result)


def expand_layers(circuit, order, patterns=None, parameters=None):
    """Logical reference for seq2mat/applySeq. Patterns map names to ordinary QLisp."""
    order = tuple(order)
    indices = {q: i for i, q in enumerate(order)}
    result = [("Barrier", tuple(range(len(order))))]

    def append(st):
        gate, *targets = st
        if len(targets) == 1 and isinstance(targets[0], (tuple, list)):
            targets = targets[0]
        names = tuple(indices.get(q) if isinstance(q, str) else q for q in targets)
        if not all(isinstance(q, int) and 0 <= q < len(order) for q in names):
            raise ValueError(f"Target outside register {targets}")
        result.append((gate, *names))

    bound = bind_layers(circuit, order, parameters)
    for index, (gate, target) in enumerate(bound):
        if target != "*":
            append((gate, target))
            continue
        name, *args = (gate,) if isinstance(gate, str) else gate
        if name == "u3":
            result.extend((("u3", *a), i) for i, a in enumerate(args[0]))
        elif name == "R_all":
            result.extend((("R", phi), i) for i, phi in enumerate(args[0]))
        elif name == "idle":
            result.append((("Delay", args[0]), tuple(range(len(order)))))
        elif args:
            raise ValueError(f"Unexpected parameters for {name}")
        elif name == "read":
            if index != len(bound) - 1:
                raise ValueError("Global read must terminate the circuit")
            result.extend((("Measure", i), i) for i in range(len(order)))
        elif name == "X_all":
            result.extend(("X", i) for i in range(len(order)))
        elif patterns is not None and name in patterns:
            for statement in patterns[name]:
                append(statement)
        else:
            raise ValueError(f"No logical pattern for {name}")
    return result
