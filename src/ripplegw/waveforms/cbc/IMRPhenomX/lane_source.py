"""Generate C++ that evaluates a traced function of one point and one frequency.

The generated code works on several points at once (see ``lanes.h``).
It has two parts: ``setup`` holds all that does not depend on the frequency, and ``step`` holds the rest.
Arrays are unrolled, equal expressions are computed once, and unused ones are left out.
"""

import contextlib
from fractions import Fraction
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core

from ripplegw.waveforms.cbc.IMRPhenomX import LALSimIMRPhenomX_precession as angles
from ripplegw.waveforms.cbc.IMRPhenomX import initialize_MSA_system as msa

_INFIX = {
    "add": "+",
    "add_any": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
    "and": "&",
    "or": "|",
}
_COMPARE = ("lt", "le", "gt", "ge", "eq", "ne")
_MASKS = ("not", "bits", "signbit")
_CALLS = [
    "abs",
    "acos",
    "asin",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "cos",
    "exp",
    "log",
    "max",
    "min",
    "pow",
    "rem",
    "sign",
    "sin",
    "sqrt",
    "tan",
    "tanh",
]
_MOVES = [
    "broadcast_in_dim",
    "concatenate",
    "copy",
    "expand_dims",
    "gather",
    "reshape",
    "rev",
    "slice",
    "squeeze",
    "stack",
    "stop_gradient",
    "transpose",
    "unstack",
    "scatter",
    "copy_p",
]

_NESTED = ("jit", "custom_jvp_call", "cond", "ellint_F")

_ellint = core.Primitive("ellint_F")
_ellint.def_abstract_eval(lambda phi, k: phi)


def _elliptic_sine(u, m, max_iter=6):
    """Return sn(u|m) by the ascending algebraic form of the Landen transformation."""
    # sn(u, k) = (1 + k1) s / (1 + k1 s^2) with s = sn(u / (1 + k1), k1); DLMF 22.7.2.
    a, c = 1.0, jnp.sqrt(m)
    ratios = []
    for _ in range(max_iter):
        b = jnp.sqrt((a - c) * (a + c))
        a, c = 0.5 * (a + b), 0.5 * (a - b)
        ratios.append(c / a)
    s = jnp.sin(a * u)
    for k in reversed(ratios):
        s = (1.0 + k) * s / (1.0 + k * s * s)
    return s, None, None


def _ellint_bind(phi, k):
    return _ellint.bind(jnp.asarray(phi, float), jnp.asarray(k, float))


@contextlib.contextmanager
def native_functions():
    """Replace the functions that the kernel computes in another way than XLA."""
    with (
        mock.patch.object(msa, "ellint_F", _ellint_bind),
        mock.patch.object(msa, "gsl_sf_elljac_e", _elliptic_sine),
        mock.patch.object(msa, "cbrt_cr", jnp.cbrt),
        mock.patch.object(angles, "cbrt_cr", jnp.cbrt),
    ):
        # JAX keeps the traces of inner functions: none may cross this border.
        jax.clear_caches()
        try:
            yield
        finally:
            jax.clear_caches()


class _Complex:
    """A complex number of two expressions."""

    __slots__ = ("im", "re")

    def __init__(self, re, im):
        self.re, self.im = re, im


class _Graph:
    """Expressions of scalars: constants are Python numbers and the others are indices of nodes."""

    def __init__(self):
        self.nodes, self.known, self.varies = [], {}, []
        # Nodes that are a coefficient times a power of the frequency.
        self.terms = {}

    def node(self, op, *args, extra=None):
        key = (
            op,
            extra,
            *((type(a).__name__, a.value if isinstance(a, _Node) else a) for a in args),
        )
        if key not in self.known:
            self.known[key] = _Node(len(self.nodes))
            self.nodes.append((op, args, extra))
            self.varies.append(
                op in ("frequency", "input")
                or any(isinstance(a, _Node) and self.varies[a.value] for a in args)
            )
        return self.known[key]

    def scalar(self, op, *args):
        """Return one real or boolean operation, with trivial ones removed."""
        if not any(isinstance(a, _Node) for a in args):
            return _fold(op, args)
        if op == "select" and args[1] is True and args[2] is False:
            return args[0]
        if op == "select" and args[1] is False and args[2] is True:
            return self.node("not", args[0])
        # An operation on a choice of two constants is a choice of two results.
        places = [i for i, a in enumerate(args) if isinstance(a, _Node)]
        if op != "select" and len(places) == 1:
            name, inner, _ = self.nodes[args[places[0]].value]
            if name == "select" and not any(isinstance(v, _Node) for v in inner[1:]):
                results = (
                    _fold(op, [v if isinstance(a, _Node) else a for a in args])
                    for v in inner[1:]
                )
                return self.scalar("select", inner[0], *results)
        if (
            op in ("add", "add_any", "mul")
            and isinstance(args[0], _Node)
            and isinstance(args[1], _Node)
        ):
            args = tuple(sorted(args, key=lambda a: a.value))
        if op in ("add", "add_any"):
            for x, y in (args, args[::-1]):
                if not isinstance(y, _Node) and y == 0:
                    return x
        elif op == "sub" and not isinstance(args[1], _Node) and args[1] == 0:
            return args[0]
        elif op == "mul":
            for x, y in (args, args[::-1]):
                if not isinstance(y, _Node) and y == 1:
                    return x
        elif op == "pow" and not isinstance(args[1], _Node):
            return self.power(args[0], float(args[1]))
        elif op == "select":
            if not isinstance(args[0], _Node):
                return args[1] if args[0] else args[2]
            if args[1] is args[2]:
                return args[1]
        simpler = self.separate(op, args)
        return self.node(op, *args) if simpler is None else simpler

    def split(self, x):
        """Return the coefficient and the exponent of a term in the frequency, or None for any other expression."""
        if not isinstance(x, _Node) or not self.varies[x.value]:
            return x, Fraction(0)
        return self.terms.get(x.value)

    def term(self, coefficient, exponent):
        """Return a coefficient times a power of the frequency."""
        if not exponent:
            return coefficient
        power = self.frequency_power(exponent)
        if not isinstance(coefficient, _Node) and coefficient == 1:
            return power
        out = self.node("mul", coefficient, power)
        self.terms[out.value] = coefficient, exponent
        return out

    def frequency_power(self, exponent):
        """Return a power of the frequency, from its square and cube roots and products."""
        if exponent < 0:
            out = self.node("div", 1.0, self.frequency_power(-exponent))
        elif exponent == 1:
            out = self.node("frequency")
        elif exponent in (Fraction(1, 2), Fraction(1, 3)):
            root = "sqrt" if exponent == Fraction(1, 2) else "cbrt"
            out = self.node(root, self.frequency_power(Fraction(1)))
        elif exponent == Fraction(1, 6):
            out = self.node("sqrt", self.frequency_power(Fraction(1, 3)))
        else:
            half = Fraction(int(exponent / 2)) if exponent >= 2 else None
            first = half or next(
                x
                for x in (Fraction(1), Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))
                if x < exponent
            )
            parts = (
                self.frequency_power(first),
                self.frequency_power(exponent - first),
            )
            out = self.node("mul", *sorted(parts, key=lambda a: a.value))
        self.terms[out.value] = 1.0, exponent
        return out

    def separate(self, op, args):
        """Take the powers of the frequency out of an operation, so that ``setup`` can do the rest.

        The frequency is positive.
        """
        if not any(isinstance(a, _Node) and self.varies[a.value] for a in args):
            return None
        parts = [self.split(a) for a in args]
        if op == "div" and parts[1] is not None:
            (c, n), top = parts[1], parts[0]
            if top is not None:
                return self.term(self.scalar("div", top[0], c), top[1] - n)
            return self.scalar(
                "mul", args[0], self.term(self.scalar("div", 1.0, c), -n)
            )
        if any(x is None for x in parts):
            return None
        c, n = parts[0]
        if op == "mul":
            return self.term(self.scalar("mul", c, parts[1][0]), n + parts[1][1])
        if op in ("abs", "neg"):
            return self.term(self.scalar(op, c), n)
        if op in ("sqrt", "cbrt"):
            n /= 2 if op == "sqrt" else 3
            return self.term(self.scalar(op, c), n) if 6 % n.denominator == 0 else None
        if op == "log":
            log = self.node("log", self.frequency_power(Fraction(1)))
            return self.scalar(
                "add", self.scalar("log", c), self.scalar("mul", float(n), log)
            )
        return None

    def power(self, x, exponent):
        """Return a power, by products when the exponent is a multiple of a half or of a third."""
        third = round(3 * exponent)
        if third % 3 and abs(third) <= 32 and third / 3 == exponent:
            # A negative number has no real power of this kind, but it has a cube root.
            c, n = self.split(x) or (x, Fraction(0))
            c = self.scalar("select", self.scalar("ge", c, 0.0), c, float("nan"))
            positive = self.term(c, n)
            return self.power(self.scalar("cbrt", positive), float(third))
        double = 2 * exponent
        if double != int(double) or abs(exponent) > 32:
            return self.scalar(
                "exp", self.scalar("mul", exponent, self.scalar("log", x))
            )
        whole, result, square = int(abs(double)) // 2, None, x
        while whole:
            if whole & 1:
                result = (
                    square if result is None else self.scalar("mul", result, square)
                )
            whole >>= 1
            if whole:
                square = self.scalar("mul", square, square)
        if int(double) % 2:
            root = self.scalar("sqrt", x)
            result = root if result is None else self.scalar("mul", result, root)
        if result is None:
            return 1.0
        return self.scalar("div", 1.0, result) if exponent < 0 else result

    def vanishes(self, x):
        """Return whether an expression is a product with an exact zero."""
        if not isinstance(x, _Node):
            return x == 0
        op, args, _ = self.nodes[x.value]
        return op == "mul" and any(self.vanishes(a) for a in args)

    def times(self, x, y):
        """Multiply inside a complex product, where an exact zero stays zero."""
        if any(not isinstance(a, _Node) and a == 0 for a in (x, y)):
            return 0.0
        return self.scalar("mul", x, y)


class _Node:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


_NUMPY = {
    "add_any": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
    "eq": np.equal,
    "ne": np.not_equal,
    "and": np.logical_and,
    "or": np.logical_or,
    "not": np.logical_not,
    "neg": np.negative,
    "max": np.maximum,
    "min": np.minimum,
    "acos": np.arccos,
    "asin": np.arcsin,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "atanh": np.arctanh,
    "select": np.where,
}


def _fold(op, args):
    return (_NUMPY[op] if op in _NUMPY else getattr(np, op))(*args).item()


def _parts(x):
    if isinstance(x, complex):
        return x.real, x.imag
    return (x.re, x.im) if isinstance(x, _Complex) else (x, 0.0)


class _Reader:
    """Turn a jaxpr into expressions."""

    def __init__(self):
        self.graph = _Graph()

    def evaluate(self, jaxpr, consts, args):
        env = dict(zip(jaxpr.constvars, consts, strict=True))
        env.update(zip(jaxpr.invars, args, strict=True))
        for eq in jaxpr.eqns:
            values = [v.val if hasattr(v, "val") else env[v] for v in eq.invars]
            if eq.primitive.name not in _NESTED and all(_constant(v) for v in values):
                out = eq.primitive.bind(*values, **eq.params)
                out = out if eq.primitive.multiple_results else [out]
                out = [np.asarray(x) for x in out]
            else:
                out = self.step(eq, [_objects(v) for v in values], values)
            for var, x in zip(eq.outvars, out, strict=True):
                if np.shape(x) != var.aval.shape:
                    raise ValueError(f"Wrong shape from {eq.primitive.name}")
                env[var] = x
        return [v.val if hasattr(v, "val") else env[v] for v in jaxpr.outvars]

    def step(self, eq, args, values):
        op, p = eq.primitive.name, eq.params
        # The factors of a matrix are not used: the systems are solved by a function of lanes.h.
        unused = self.graph.node("unused")
        if op == "lu" or (
            op != "custom_linear_solve"
            and any(x is unused for a in args for x in a.flat)
        ):
            return [_filled(v.aval.shape, unused) for v in eq.outvars]
        if op == "jit":
            return self.evaluate(p["jaxpr"].jaxpr, p["jaxpr"].consts, values)
        if op == "custom_jvp_call":
            return self.evaluate(p["call_jaxpr"].jaxpr, p["call_jaxpr"].consts, values)
        if op == "cond" and _constant(values[0]):
            branch = p["branches"][int(values[0])]
            return self.evaluate(branch.jaxpr, branch.consts, values[1:])
        if op == "cond":
            if len(p["branches"]) != 2:
                raise ValueError("Expected two branches")
            no, yes = (
                self.evaluate(b.jaxpr, b.consts, values[1:]) for b in p["branches"]
            )
            return [
                self.each("select", args[0], _objects(y), _objects(n))
                for y, n in zip(yes, no, strict=True)
            ]
        if op == "custom_linear_solve":
            return self.linear(p, args)
        if op == "dynamic_slice" and args[0].ndim == 1 and p["slice_sizes"] == (1,):
            chosen = args[0][0]
            for i, x in enumerate(args[0][1:], 1):
                chosen = self.one(
                    "select", self.one("eq", args[1].item(), i), x, chosen
                )
            return [_filled((1,), chosen)]
        if op in _MOVES:
            return self.move(eq, values)
        if op in ("reduce_sum", "reduce_or"):
            return [
                self.total(args[0], p["axes"], "add" if op == "reduce_sum" else "or")
            ]
        if op == "dot_general":
            return [self.dot(p, *args)]
        if op == "integer_pow":
            return [self.each("pow", args[0], _filled((), float(p["y"])))]
        if op == "square":
            return [self.each("mul", args[0], args[0])]
        if op == "select_n":
            return [self.each("select", args[0], args[2], args[1])]
        if op == "bitcast_convert_type" and p["new_dtype"] == np.int64:
            return [self.each("bits", *args)]
        if op == "shift_right_arithmetic" and np.all(args[1] == 63):
            # All bits of the sign: a condition.
            return [self.each("signbit", args[0])]
        if op == "convert_element_type":
            old, new = eq.invars[0].aval.dtype, p["new_dtype"]
            if old == bool and np.issubdtype(new, np.inexact):
                return [
                    self.each("select", args[0], _filled((), 1.0), _filled((), 0.0))
                ]
            # Only a condition may become an integer, so every integer here is still a condition.
            if np.issubdtype(old, np.inexact) != np.issubdtype(new, np.inexact):
                raise ValueError(f"Unexpected conversion from {old} to {new}")
            return [args[0]]
        return [self.each(op, *args)]

    def each(self, op, *args):
        return np.vectorize(lambda *x: self.one(op, *x), otypes=[object])(*args)

    def one(self, op, *args):
        g = self.graph
        if op == "complex":
            if any(isinstance(a, (_Complex, complex)) for a in args):
                raise TypeError(f"Nested complex number {args}")
            # JAX writes 1j * x as complex(0 * x, 1 * x). The other part keeps an x that is not finite.
            return _Complex(*(0.0 if g.vanishes(a) else a for a in args))
        if op in ("real", "imag", "conj"):
            re, im = _parts(args[0])
            return {"real": re, "imag": im, "conj": _Complex(re, self.negative(im))}[op]
        if op == "ellint_F":
            return g.node(op, *args)
        if not any(isinstance(a, (_Complex, complex)) for a in args):
            return self.negative(args[0]) if op == "neg" else g.scalar(op, *args)
        args = [_Complex(a.real, a.imag) if isinstance(a, complex) else a for a in args]
        if op == "select":
            (a, b), (c, d) = _parts(args[1]), _parts(args[2])
            return _Complex(g.scalar(op, args[0], a, c), g.scalar(op, args[0], b, d))
        a, b = _parts(args[0])
        if op == "neg":
            return _Complex(self.negative(a), self.negative(b))
        if op == "exp":
            size = g.scalar("exp", a)
            return _Complex(
                g.times(size, g.scalar("cos", b)), g.times(size, g.scalar("sin", b))
            )
        if op == "abs":
            return g.scalar("sqrt", g.scalar("add", g.times(a, a), g.times(b, b)))
        c, d = _parts(args[1])
        if op in ("add", "add_any", "sub"):
            return _Complex(g.scalar(op, a, c), g.scalar(op, b, d))
        if op == "div":
            size = g.scalar("add", g.times(c, c), g.times(d, d))
            c, d = g.scalar("div", c, size), self.negative(g.scalar("div", d, size))
        elif op != "mul":
            raise ValueError(f"Unsupported complex operation {op}")
        return _Complex(
            g.scalar("sub", g.times(a, c), g.times(b, d)),
            g.scalar("add", g.times(a, d), g.times(b, c)),
        )

    def negative(self, x):
        return self.graph.scalar("neg", x) if isinstance(x, _Node) else -x

    def total(self, x, axes, op="add"):
        rest = [i for i in range(x.ndim) if i not in axes]
        shape = [x.shape[i] for i in rest]
        flat = np.transpose(x, (*rest, *axes)).reshape(int(np.prod(shape)), -1)
        out = np.empty(len(flat), dtype=object)
        for i, row in enumerate(flat):
            value = row[0]
            for item in row[1:]:
                value = self.one(op, value, item)
            out[i] = value
        return out.reshape(shape)

    def dot(self, p, x, y):
        (cx, cy), (bx, by) = p["dimension_numbers"]
        fx = [i for i in range(x.ndim) if i not in (*cx, *bx)]
        fy = [i for i in range(y.ndim) if i not in (*cy, *by)]
        shape = [x.shape[i] for i in (*bx, *fx)] + [y.shape[i] for i in fy]
        batch, inner = (int(np.prod([x.shape[i] for i in d])) for d in (bx, cx))
        x = np.transpose(x, (*bx, *fx, *cx)).reshape(batch, -1, 1, inner)
        y = np.transpose(y, (*by, *fy, *cy)).reshape(batch, 1, -1, inner)
        return self.total(self.each("mul", x, y), (3,)).reshape(shape)

    def linear(self, p, args):
        first = p["const_lengths"].matvec
        if first != 1:
            raise ValueError("Expected one matrix")
        matrix, right = args[0], args[-1]
        if matrix.shape != (len(right), len(right)) or right.ndim != 1:
            raise ValueError("Unexpected shape of a linear system")
        whole = self.graph.node("solve", *matrix.ravel(), *right, extra=len(right))
        return [
            np.array(
                [self.graph.node("item", whole, extra=i) for i in range(len(right))],
                dtype=object,
            )
        ]

    def move(self, eq, values):
        """Apply an operation that only moves elements to their positions."""
        op = eq.primitive.name
        count = len(values)
        if op == "gather":
            count = 1
        moved, pool, start = [], [], 0
        for i, v in enumerate(values):
            if i < count and not (op == "scatter" and i == 1):
                x = _objects(v)
                moved.append(jnp.arange(start, start + x.size).reshape(x.shape))
                pool.append(x.ravel())
                start += x.size
            elif _constant(v):
                moved.append(jnp.asarray(v))
            else:
                raise ValueError("Positions must be constant")
        pool = np.concatenate(pool)
        params = dict(eq.params)
        if op == "gather" and params.get("fill_value") is not None:
            raise ValueError("Unexpected fill value")
        out = eq.primitive.bind(*moved, **params)
        out = out if eq.primitive.multiple_results else [out]
        for x in out:
            if np.any((np.asarray(x) < 0) | (np.asarray(x) >= start)):
                raise ValueError("A position lies outside the array")
        return [pool[np.asarray(x)] for x in out]


def _filled(shape, value):
    out = np.empty(shape, dtype=object)
    out[...] = value
    return out


def _constant(x):
    return np.asarray(x).dtype != object


def _objects(x):
    x = np.asarray(x)
    return x if x.dtype == object else x.astype(object)


def _token(x):
    if isinstance(x, _Node):
        return f"v{x.value}"
    if isinstance(x, bool):
        return "~M{}" if x else "M{}"
    if not np.isfinite(x):
        return "all(NAN)" if np.isnan(x) else f"all({'-' if x < 0 else ''}INFINITY)"
    return f"all({float(x).hex()})"


def _statement(index, node):
    op, args, extra = node
    names = [_token(a) for a in args]
    kind = "V"
    if op == "solve":
        size = extra * extra
        return (
            f"V v{index}[{extra}]; {{ const V a[] = {{{', '.join(names[:size])}}}; "
            f"const V b[] = {{{', '.join(names[size:])}}}; solve<{extra}>(a, b, v{index}); }}"
        )
    if op == "item":
        text = f"{names[0]}[{extra}]"
    elif op in _INFIX:
        text = f"{names[0]} {_INFIX[op]} {names[1]}"
        if op in (*_COMPARE, "and", "or"):
            kind = "M"
    elif op == "neg":
        text = f"-{names[0]}"
    elif op in _MASKS:
        kind, text = (
            "M",
            {"not": "~{}", "bits": "bits({})", "signbit": "{} >> 63"}[op].format(
                names[0]
            ),
        )
    elif op == "select":
        text = f"pick({', '.join(names)})"
    elif op in _CALLS or op == "ellint_F":
        text = f"{op}({', '.join(names)})"
    else:
        raise ValueError(f"Unsupported operation {op}")
    return f"const {kind} v{index} = {text};"


def source(function, size, name, inputs=0):
    """Generate the code of ``function(point, frequency)``, which returns arrays of real numbers.

    With ``inputs``, the function takes a third argument: a vector of values that the caller
    supplies at each frequency.

    Args:
        function: Function of a vector of parameters and of one frequency, traceable by JAX.
        size (int): Number of parameters.
        name (str): Name of the C++ structure that holds the code.
        inputs (int): Number of values that the caller supplies at each frequency.

    Returns:
        str: A structure with ``setup(point, kept)`` and ``step(frequency, kept, out)``, or
        ``step(frequency, kept, input, out)`` if there are inputs.
    """
    if not jax.config.x64_enabled:
        raise RuntimeError("Enable double precision before importing ripple")
    with native_functions():
        extra_argument = (jnp.ones(inputs),) if inputs else ()
        closed = jax.make_jaxpr(function)(
            jnp.ones(size), jnp.asarray(20.0), *extra_argument
        )
    reader = _Reader()
    graph = reader.graph
    graph.frequency_power(Fraction(1))
    point = np.array([graph.node("point", extra=i) for i in range(size)], dtype=object)
    given = [graph.node("input", extra=i) for i in range(inputs)]
    given = [np.array(given, dtype=object)] if inputs else []
    results = reader.evaluate(
        closed.jaxpr,
        [np.asarray(c) for c in closed.consts],
        [point, _filled((), graph.node("frequency")), *given],
    )
    outputs = [x for r in results for x in np.ravel(_objects(r))]
    if any(isinstance(x, (_Complex, complex)) for x in outputs):
        raise ValueError("Expected real outputs")
    live, stack = set(), [x.value for x in outputs if isinstance(x, _Node)]
    while stack:
        i = stack.pop()
        if i not in live:
            live.add(i)
            stack.extend(a.value for a in graph.nodes[i][1] if isinstance(a, _Node))
    # Values that cross from the setup to the step, or that are outputs of the setup.
    kept = {}
    for i in sorted(live):
        if graph.varies[i]:
            for a in graph.nodes[i][1]:
                if isinstance(a, _Node) and not graph.varies[a.value]:
                    kept.setdefault(a.value, len(kept))
    for x in outputs:
        if isinstance(x, _Node) and not graph.varies[x.value]:
            kept.setdefault(x.value, len(kept))
    masks = {i for i in live if graph.nodes[i][0] in (*_COMPARE, *_MASKS, "and", "or")}
    setup, step = [], []
    for i in sorted(live):
        op, _, extra = graph.nodes[i]
        lines = step if graph.varies[i] else setup
        if op == "point":
            lines.append(f"const V v{i} = point[{extra}];")
        elif op == "frequency":
            lines.append(f"const V v{i} = all(frequency);")
        elif op == "input":
            lines.append(f"const V v{i} = input[{extra}];")
        else:
            lines.append(_statement(i, graph.nodes[i]))
    for i, place in kept.items():
        if graph.nodes[i][0] == "solve":
            raise ValueError("A whole solution cannot be kept")
        setup.append(f"kept[{place}] = {f'real(v{i})' if i in masks else f'v{i}'};")
    head = [
        f"const {'M' if i in masks else 'V'} v{i} = {f'bits(kept[{k}])' if i in masks else f'kept[{k}]'};"
        for i, k in kept.items()
    ]
    tail = [f"out[{i}] = {_token(x)};" for i, x in enumerate(outputs)]
    body = "\n    ".join
    return f"""struct {name} {{
  static constexpr int parameters = {size}, size = {len(kept)}, outputs = {len(outputs)}{f", inputs = {inputs}" if inputs else ""};
  static void setup(const lanes::V* point, lanes::V* kept) {{
    using namespace lanes;
    {body(setup)}
  }}
  // Every call is inlined here: a call would save and restore all vector registers.
  __attribute__((flatten)) static void step(double frequency, const lanes::V* kept, {"const lanes::V* input, " if inputs else ""}lanes::V* out) {{
    using namespace lanes;
    {body([*head, *step, *tail])}
  }}
}};
"""
