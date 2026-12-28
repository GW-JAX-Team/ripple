"""Generate native scalar arithmetic from ripple's fixed aligned coefficient trace.

Only the operations used by native._pack are supported. Small arrays are
unrolled at build time. The two large QNM tables remain read-only operands.
"""

import jax
import numpy as np

from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD_utils as tables

_OPERATORS = {
    "add": "+",
    "add_any": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "lt": "<",
    "ge": ">=",
    "gt": ">",
    "ne": "!=",
}


def _literal(value):
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("Nonfinite coefficient literal")
        return value.hex()
    return str(int(value))


def _constant(value):
    if np.size(value) > 1024:
        # JAX may wrap NumPy constants in distinct arrays during tracing.
        array = np.asarray(value)
        for name, table in (("rd", tables.QNMData_fRD), ("damp", tables.QNMData_fdamp)):
            if array.dtype == table.dtype and np.array_equal(array, table):
                return name
        raise ValueError("Unexpected aligned table")
    return np.vectorize(_literal, otypes=[object])(np.asarray(value))


def _scalar(op, params, x, *rest):
    if op in _OPERATORS:
        return f"({x} {_OPERATORS[op]} {rest[0]})"
    if op in ("atan", "exp", "log", "floor", "sqrt"):
        return f"{op}({x})"
    if op == "abs":
        return f"fabs({x})"
    if op == "neg":
        return f"(-{x})"
    if op in ("square", "integer_pow"):
        exponent = 2 if op == "square" else params["y"]
        return f"({x} * {x})" if exponent == 2 else f"pow({x}, {float(exponent)})"
    if op == "pow":
        return f"pow({x}, {rest[0]})"
    if op in ("min", "max"):
        sign = "<" if op == "min" else ">"
        return f"({x} {sign} {rest[0]} ? {x} : {rest[0]})"
    if op == "select_n" and len(rest) == 2:
        return f"({x} ? {rest[1]} : {rest[0]})"
    if op == "convert_element_type":
        dtype = params["new_dtype"]
        if dtype == np.float64:
            return f"double({x})"
        if dtype == np.int32:
            # Saturate even for nonphysical proposals before indexing the QNM grid.
            return f"int(fmax(-2147483648., fmin(2147483647., double({x}))))"
    raise ValueError(f"Unsupported aligned coefficient operation {op}")


class _Emitter:
    def __init__(self):
        self.names = {}

    def expression(self, op, params, *args):
        def scalar(*items):
            expr = _scalar(op, params, *items)
            return self.names.setdefault(expr, f"v{len(self.names)}")

        return np.vectorize(scalar, otypes=[object])(*args)

    def evaluate(self, closed, args):
        graph = closed.jaxpr
        env = dict(zip(graph.invars, args, strict=True))
        env.update(zip(graph.constvars, map(_constant, closed.consts), strict=True))

        def read(var):
            return _constant(var.val) if hasattr(var, "val") else env[var]

        for eq in graph.eqns:
            values = [read(v) for v in eq.invars]
            results = self.step(eq.primitive.name, eq.params, values)
            for var, result in zip(eq.outvars, results, strict=True):
                if np.shape(result) != var.aval.shape:
                    raise ValueError("Unexpected coefficient shape")
                env[var] = result
        return [read(v) for v in graph.outvars]

    def step(self, op, p, args):
        x = args[0]
        if op == "jit":
            return self.evaluate(p["jaxpr"], args)
        if op == "cond":
            left, right = [self.evaluate(b, args[1:]) for b in p["branches"]]
            return [
                self.expression("select_n", {}, x, a, b)
                for a, b in zip(left, right, strict=True)
            ]
        if op == "unstack" and p["axis"] == 0:
            return list(x)
        if op == "concatenate":
            return [np.concatenate(args, axis=p["dimension"])]
        if op == "squeeze":
            return [np.squeeze(x, axis=p["dimensions"])]
        if op == "broadcast_in_dim":
            shape = [1] * len(p["shape"])
            for index, length in zip(
                p["broadcast_dimensions"], np.shape(x), strict=True
            ):
                shape[index] = length
            return [np.broadcast_to(np.reshape(x, shape), p["shape"])]
        if op == "slice" and p["strides"] is None:
            indices = tuple(
                slice(a, b)
                for a, b in zip(p["start_indices"], p["limit_indices"], strict=True)
            )
            return [x[indices]]
        if (
            op == "dynamic_slice"
            and isinstance(x, str)
            and x in ("rd", "damp")
            and p["slice_sizes"] == (1,)
        ):
            index = args[1].item()
            return [
                np.array(
                    [f"{x}[int(fmin(qnm_size-1., fmax(0., double({index}))))]"],
                    dtype=object,
                )
            ]
        return [self.expression(op, p, *args)]


class _PowerEmitter(_Emitter):
    """Reuse roots in the two walk setup warps only."""

    def __init__(self):
        super().__init__()
        self.constants = {}

    def power(self, x, exponent):
        # The derivative trace has (a - 1) exponents. Match those exact
        # operations too, without rounding arbitrary powers to thirds.
        def bind(expr):
            return self.names.setdefault(expr, f"v{len(self.names)}")

        k = _THIRDS.get(exponent)
        if k is None:
            if exponent in (0.75, -0.25):
                quarter = bind(f"sqrt(sqrt({x}))")
                return bind(
                    f"({quarter} * sqrt({x}))" if exponent > 0 else f"(1.0 / {quarter})"
                )
            return None
        n, remainder = divmod(abs(k), 3)
        terms = [x] * n
        if remainder:
            # Fractional powers come from positive mass-frequency products.
            # Preserve the non-real domain of pow for negative bases.
            root = bind(f"({x} < 0.0 ? NAN : cbrt({x}))")
            terms.extend([root] * remainder)
        if not terms:
            return "1.0"
        result = terms[0]
        for term in terms[1:]:
            result = bind(f"({result} * {term})")
        return bind(f"(1.0 / {result})") if k < 0 else result

    def expression(self, op, params, *args):
        if op not in ("pow", "integer_pow", "sub"):
            return super().expression(op, params, *args)

        def literal(token):
            if token in self.constants:
                return self.constants[token]
            if token.startswith(("0x", "-0x")):
                return float.fromhex(token)
            return None

        def scalar(x, *rest):
            if op != "sub":
                exponent = params["y"] if op == "integer_pow" else literal(rest[0])
                value = self.power(x, exponent)
                if value is not None:
                    return value
            expr = _scalar(op, params, x, *rest)
            name = self.names.setdefault(expr, f"v{len(self.names)}")
            if op == "sub":
                left, right = literal(x), literal(rest[0])
                if left is not None and right is not None:
                    self.constants[name] = left - right
            return name

        return np.vectorize(scalar, otypes=[object])(*args)


_THIRDS = {n / 3.0 - shift: n - 3 * shift for n in range(-12, 16) for shift in (0, 1)}


def _emit(lines, graph, size, factored):
    prefix = "factored_" if factored else ""
    emitter = _PowerEmitter() if factored else _Emitter()
    params = np.array([f"p[{i}]" for i in range(size)], dtype=object)
    (outputs,) = emitter.evaluate(graph, [params, f"p[{size}]", f"p[{size + 1}]"])
    lines.append("template<int Part=0>")
    lines.append(
        f"RIPPLE_LOCAL void {prefix}pack{size}(const double* p, const double* rd, const double* damp, double* out) {{"
    )
    lines.extend(
        f"  const auto {name} = {expr};" for expr, name in emitter.names.items()
    )
    # Assign each output to one warp. Shared inputs (joins, mass) have
    # a single writer. Each specialization computes its own dependencies
    # directly from p, so no intermediate reads cross the warp boundary.
    if len(outputs) != (64 if size == 7 else 81):
        raise ValueError("Unexpected aligned coefficient layout")
    for i, value in enumerate(outputs):
        amplitude = i < 7 or 35 <= i < 49 or i in (55, 56, 66, 68, 70, 71, 72)
        # The amplitude warp also computes the mass powers. Give it
        # sole ownership of the three inputs it reads before the barrier.
        if factored and i in (53, 54, 62):
            amplitude = True
        role = 2 if amplitude else 1
        mask = f"Part==0 || Part=={role}"
        if factored and amplitude:
            # The concurrent walk can compute the shape (3) without
            # distance. Only the two normalization terms (4) need it.
            mask += " || Part==4" if i in (56, 68) else " || Part==3"
        lines.append(f"  if constexpr ({mask}) out[{i}] = {value};")
    lines.append("}")


def source(pack, *, factored=False):
    """Trace both models once when explicitly compiling the native library."""
    if not jax.config.x64_enabled or tables.PhenomD_coeff_table.dtype != np.float64:
        raise RuntimeError("Enable double precision before importing ripple")
    lines = [f"constexpr int qnm_size = {len(tables.QNMData_fRD)};"]
    for size in (7, 9):
        graph = jax.make_jaxpr(pack)(np.ones(size), np.float64(25), np.float64(1))
        _emit(lines, graph, size, False)
        if factored:
            _emit(lines, graph, size, True)
    return "\n".join(lines)
