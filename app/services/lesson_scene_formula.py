"""Formula scenes: "formula → put in the numbers → answer", for maths and physics.

One template, ``formula``, covers mensuration, interest, progressions and the physics
formulas of Classes 5-10. The planner names a formula id and gives its inputs; the result is
computed here with exact fractions (π = 22/7 unless the step uses 3.14). The frontend
recomputes it with the same expression when the student moves a slider.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, fmt, fmt_q, register


@dataclass
class Var:
    sym: str
    name: str
    unit: str
    lo: float
    hi: float
    step: float = 1


@dataclass
class Formula:
    expr: str  # Python-style: + - * / ** ( ), sqrt(), pi
    result: str  # what we find, in words
    result_sym: str
    unit: str
    text: str  # how the formula reads, e.g. "length × width"
    sub: str  # with placeholders, e.g. "{l} × {w}"
    vars: list[Var]
    lo: int = 5
    hi: int = 10
    shape: str = "none"  # picture hint for the frontend
    subject: str = "math"
    rule: str = ""  # extra validity check (Python expr on the vars), e.g. triangle inequality
    derived: dict[str, str] = field(default_factory=dict)


def V(sym, name, unit, lo, hi, step=1):
    return Var(sym, name, unit, lo, hi, step)


L = lambda u="cm": V("l", "length", u, 1, 100)  # noqa: E731
FORMULAS: dict[str, Formula] = {
    # --- Mensuration (2D) ---
    "rectangle_area": Formula("l * w", "area", "A", "cm²", "length × width", "{l} × {w}",
                              [L(), V("w", "width", "cm", 1, 100)], 4, 10, "rectangle"),
    "rectangle_perimeter": Formula("2 * (l + w)", "perimeter", "P", "cm", "2 × (length + width)", "2 × ({l} + {w})",
                                   [L(), V("w", "width", "cm", 1, 100)], 4, 10, "rectangle"),
    "square_area": Formula("a ** 2", "area", "A", "cm²", "side × side", "{a} × {a}", [V("a", "side", "cm", 1, 100)], 4, 10, "square"),
    "square_perimeter": Formula("4 * a", "perimeter", "P", "cm", "4 × side", "4 × {a}", [V("a", "side", "cm", 1, 100)], 4, 10, "square"),
    "triangle_area": Formula("b * h / 2", "area", "A", "cm²", "½ × base × height", "½ × {b} × {h}",
                             [V("b", "base", "cm", 1, 100), V("h", "height", "cm", 1, 100)], 6, 10, "triangle"),
    "parallelogram_area": Formula("b * h", "area", "A", "cm²", "base × height", "{b} × {h}",
                                  [V("b", "base", "cm", 1, 100), V("h", "height", "cm", 1, 100)], 7, 10, "parallelogram"),
    "trapezium_area": Formula("(a + b) * h / 2", "area", "A", "cm²", "½ × (sum of parallel sides) × height",
                              "½ × ({a} + {b}) × {h}",
                              [V("a", "parallel side 1", "cm", 1, 100), V("b", "parallel side 2", "cm", 1, 100),
                               V("h", "height", "cm", 1, 100)], 8, 10, "trapezium"),
    "rhombus_area": Formula("d1 * d2 / 2", "area", "A", "cm²", "½ × diagonal 1 × diagonal 2", "½ × {d1} × {d2}",
                            [V("d1", "diagonal 1", "cm", 1, 100), V("d2", "diagonal 2", "cm", 1, 100)], 8, 10, "rhombus"),
    "quadrilateral_area": Formula("d * (h1 + h2) / 2", "area", "A", "cm²", "½ × diagonal × (sum of perpendiculars)",
                                  "½ × {d} × ({h1} + {h2})",
                                  [V("d", "diagonal", "cm", 1, 100), V("h1", "perpendicular 1", "cm", 1, 100),
                                   V("h2", "perpendicular 2", "cm", 1, 100)], 8, 10, "quadrilateral"),
    "circle_area": Formula("pi * r ** 2", "area", "A", "cm²", "π × r × r", "π × {r} × {r}",
                           [V("r", "radius", "cm", 1, 100)], 7, 10, "circle"),
    "circle_circumference": Formula("2 * pi * r", "circumference", "C", "cm", "2 × π × r", "2 × π × {r}",
                                    [V("r", "radius", "cm", 1, 100)], 7, 10, "circle"),
    "sector_area": Formula("theta / 360 * pi * r ** 2", "sector area", "A", "cm²", "(θ/360) × π × r × r",
                           "({theta}/360) × π × {r} × {r}",
                           [V("theta", "angle", "°", 1, 360), V("r", "radius", "cm", 1, 100)], 10, 10, "sector"),
    "arc_length": Formula("theta / 360 * 2 * pi * r", "arc length", "l", "cm", "(θ/360) × 2 × π × r",
                          "({theta}/360) × 2 × π × {r}",
                          [V("theta", "angle", "°", 1, 360), V("r", "radius", "cm", 1, 100)], 10, 10, "sector"),
    "heron": Formula("sqrt(s * (s - a) * (s - b) * (s - c))", "area", "A", "cm²", "√(s(s − a)(s − b)(s − c))",
                     "√({s} × ({s} − {a}) × ({s} − {b}) × ({s} − {c}))",
                     [V("a", "side a", "cm", 1, 100), V("b", "side b", "cm", 1, 100), V("c", "side c", "cm", 1, 100)],
                     9, 10, "triangle", rule="a + b > c and b + c > a and a + c > b",
                     derived={"s": "(a + b + c) / 2"}),
    "pythagoras": Formula("sqrt(a ** 2 + b ** 2)", "longest side (hypotenuse)", "c", "cm", "√(a² + b²)",
                          "√({a}² + {b}²)", [V("a", "side a", "cm", 1, 100), V("b", "side b", "cm", 1, 100)],
                          7, 10, "right_triangle"),
    # --- Mensuration (3D) ---
    "cube_volume": Formula("a ** 3", "volume", "V", "cm³", "side × side × side", "{a} × {a} × {a}",
                           [V("a", "side", "cm", 1, 50)], 5, 10, "cube"),
    "cuboid_volume": Formula("l * b * h", "volume", "V", "cm³", "length × breadth × height", "{l} × {b} × {h}",
                             [L(), V("b", "breadth", "cm", 1, 100), V("h", "height", "cm", 1, 100)], 5, 10, "cuboid"),
    "cuboid_surface_area": Formula("2 * (l * b + b * h + h * l)", "surface area", "S", "cm²",
                                   "2 × (lb + bh + hl)", "2 × ({l}×{b} + {b}×{h} + {h}×{l})",
                                   [L(), V("b", "breadth", "cm", 1, 100), V("h", "height", "cm", 1, 100)], 8, 10, "cuboid"),
    "cube_surface_area": Formula("6 * a ** 2", "surface area", "S", "cm²", "6 × side × side", "6 × {a} × {a}",
                                 [V("a", "side", "cm", 1, 50)], 8, 10, "cube"),
    "cylinder_volume": Formula("pi * r ** 2 * h", "volume", "V", "cm³", "π × r × r × h", "π × {r} × {r} × {h}",
                               [V("r", "radius", "cm", 1, 50), V("h", "height", "cm", 1, 100)], 8, 10, "cylinder"),
    "cylinder_curved_area": Formula("2 * pi * r * h", "curved surface area", "CSA", "cm²", "2 × π × r × h",
                                    "2 × π × {r} × {h}", [V("r", "radius", "cm", 1, 50), V("h", "height", "cm", 1, 100)],
                                    8, 10, "cylinder"),
    "cone_volume": Formula("pi * r ** 2 * h / 3", "volume", "V", "cm³", "⅓ × π × r × r × h", "⅓ × π × {r} × {r} × {h}",
                           [V("r", "radius", "cm", 1, 50), V("h", "height", "cm", 1, 100)], 9, 10, "cone"),
    "cone_curved_area": Formula("pi * r * sl", "curved surface area", "CSA", "cm²", "π × r × l", "π × {r} × {sl}",
                                [V("r", "radius", "cm", 1, 50), V("sl", "slant height", "cm", 1, 100)], 9, 10, "cone"),
    "sphere_volume": Formula("4 * pi * r ** 3 / 3", "volume", "V", "cm³", "4/3 × π × r × r × r", "4/3 × π × {r} × {r} × {r}",
                             [V("r", "radius", "cm", 1, 50)], 9, 10, "sphere"),
    "sphere_surface_area": Formula("4 * pi * r ** 2", "surface area", "S", "cm²", "4 × π × r × r", "4 × π × {r} × {r}",
                                   [V("r", "radius", "cm", 1, 50)], 9, 10, "sphere"),
    "hemisphere_volume": Formula("2 * pi * r ** 3 / 3", "volume", "V", "cm³", "2/3 × π × r × r × r", "2/3 × π × {r} × {r} × {r}",
                                 [V("r", "radius", "cm", 1, 50)], 9, 10, "sphere"),
    "hemisphere_curved_area": Formula("2 * pi * r ** 2", "curved surface area", "CSA", "cm²", "2 × π × r × r",
                                      "2 × π × {r} × {r}", [V("r", "radius", "cm", 1, 50)], 9, 10, "sphere"),
    "cone_on_hemisphere_volume": Formula("pi * r ** 2 * h / 3 + 2 * pi * r ** 3 / 3", "volume", "V", "cm³",
                                         "cone + hemisphere = ⅓πr²h + ⅔πr³", "⅓ × π × {r}² × {h} + ⅔ × π × {r}³",
                                         [V("r", "radius", "cm", 1, 50), V("h", "cone height", "cm", 1, 100)], 10, 10, "cone"),
    "cylinder_with_cone_volume": Formula("pi * r ** 2 * h1 + pi * r ** 2 * h2 / 3", "volume", "V", "cm³",
                                         "cylinder + cone = πr²h₁ + ⅓πr²h₂", "π × {r}² × {h1} + ⅓ × π × {r}² × {h2}",
                                         [V("r", "radius", "cm", 1, 50), V("h1", "cylinder height", "cm", 1, 100),
                                          V("h2", "cone height", "cm", 1, 100)], 10, 10, "cylinder"),
    "frustum_volume": Formula("pi * h * (R ** 2 + r ** 2 + R * r) / 3", "volume", "V", "cm³", "⅓ × π × h × (R² + r² + Rr)",
                              "⅓ × π × {h} × ({R}² + {r}² + {R}×{r})",
                              [V("R", "bigger radius", "cm", 1, 50), V("r", "smaller radius", "cm", 1, 50),
                               V("h", "height", "cm", 1, 100)], 10, 10, "cone", rule="R > r"),
    "segment_area_quarter": Formula("pi * r ** 2 / 4 - r ** 2 / 2", "area of the minor segment (90°)", "A", "cm²",
                                    "quarter circle − right triangle = πr²/4 − r²/2", "π × {r}² ÷ 4 − {r}² ÷ 2",
                                    [V("r", "radius", "cm", 1, 100)], 10, 10, "sector"),
    # --- Commercial maths / numbers ---
    "percent_of": Formula("p * x / 100", "part", "", "", "(percent ÷ 100) × amount", "({p} ÷ 100) × {x}",
                          [V("p", "percent", "%", 0, 100), V("x", "amount", "", 1, 100000)], 5, 10, "percent"),
    "simple_interest": Formula("P * R * T / 100", "simple interest", "SI", "₹", "P × R × T ÷ 100", "{P} × {R} × {T} ÷ 100",
                               [V("P", "principal", "₹", 1, 1000000), V("R", "rate", "% per year", 0, 50),
                                V("T", "time", "years", 1, 30)], 7, 10, "money"),
    "compound_amount": Formula("P * (1 + R / 100) ** n", "amount", "A", "₹", "P × (1 + R/100)ⁿ", "{P} × (1 + {R}/100)^{n}",
                               [V("P", "principal", "₹", 1, 1000000), V("R", "rate", "% per year", 0, 50),
                                V("n", "years", "years", 1, 10)], 8, 10, "money"),
    "profit_percent": Formula("(sp - cp) * 100 / cp", "profit percent", "", "%", "(SP − CP) ÷ CP × 100",
                              "({sp} − {cp}) ÷ {cp} × 100",
                              [V("cp", "cost price", "₹", 1, 1000000), V("sp", "selling price", "₹", 1, 1000000)], 7, 10, "money"),
    "discount": Formula("mp * d / 100", "discount", "", "₹", "marked price × discount% ÷ 100", "{mp} × {d} ÷ 100",
                        [V("mp", "marked price", "₹", 1, 1000000), V("d", "discount", "%", 0, 100)], 8, 10, "money"),
    "ap_nth_term": Formula("a + (n - 1) * d", "nth term", "aₙ", "", "a + (n − 1) × d", "{a} + ({n} − 1) × {d}",
                           [V("a", "first term", "", -1000, 1000), V("n", "term number", "", 1, 100),
                            V("d", "common difference", "", -100, 100)], 10, 10, "ap"),
    "ap_sum": Formula("n * (2 * a + (n - 1) * d) / 2", "sum of n terms", "Sₙ", "", "n/2 × (2a + (n − 1)d)",
                      "{n}/2 × (2 × {a} + ({n} − 1) × {d})",
                      [V("a", "first term", "", -1000, 1000), V("n", "number of terms", "", 1, 100),
                       V("d", "common difference", "", -100, 100)], 10, 10, "ap"),
    "distance_points": Formula("sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)", "distance", "d", "units",
                               "√((x₂ − x₁)² + (y₂ − y₁)²)", "√(({x2} − {x1})² + ({y2} − {y1})²)",
                               [V("x1", "x₁", "", -50, 50), V("y1", "y₁", "", -50, 50), V("x2", "x₂", "", -50, 50),
                                V("y2", "y₂", "", -50, 50)], 10, 10, "points"),
    # --- Physics ---
    "speed": Formula("d / t", "speed", "v", "m/s", "distance ÷ time", "{d} ÷ {t}",
                     [V("d", "distance", "m", 1, 100000), V("t", "time", "s", 1, 10000)], 6, 10, "motion", "science"),
    "distance": Formula("v * t", "distance", "d", "m", "speed × time", "{v} × {t}",
                        [V("v", "speed", "m/s", 1, 1000), V("t", "time", "s", 1, 10000)], 6, 10, "motion", "science"),
    "acceleration": Formula("(v - u) / t", "acceleration", "a", "m/s²", "(final speed − first speed) ÷ time",
                            "({v} − {u}) ÷ {t}",
                            [V("u", "first speed", "m/s", 0, 1000), V("v", "final speed", "m/s", 0, 1000),
                             V("t", "time", "s", 1, 1000)], 9, 10, "motion", "science"),
    "motion_v": Formula("u + a * t", "final speed", "v", "m/s", "u + a × t", "{u} + {a} × {t}",
                        [V("u", "first speed", "m/s", 0, 1000), V("a", "acceleration", "m/s²", -50, 50),
                         V("t", "time", "s", 0, 1000)], 9, 10, "motion", "science"),
    "motion_s": Formula("u * t + a * t ** 2 / 2", "distance", "s", "m", "u × t + ½ × a × t²", "{u} × {t} + ½ × {a} × {t}²",
                        [V("u", "first speed", "m/s", 0, 1000), V("a", "acceleration", "m/s²", -50, 50),
                         V("t", "time", "s", 0, 1000)], 9, 10, "motion", "science"),
    "force": Formula("m * a", "force", "F", "N", "mass × acceleration", "{m} × {a}",
                     [V("m", "mass", "kg", 0, 100000), V("a", "acceleration", "m/s²", 0, 1000)], 9, 10, "force", "science"),
    "momentum": Formula("m * v", "momentum", "p", "kg m/s", "mass × velocity", "{m} × {v}",
                        [V("m", "mass", "kg", 0, 100000), V("v", "velocity", "m/s", 0, 1000)], 9, 10, "force", "science"),
    "weight": Formula("m * g", "weight", "W", "N", "mass × g", "{m} × {g}",
                      [V("m", "mass", "kg", 0, 100000), V("g", "g", "m/s²", 1, 10, 0.1)], 9, 10, "force", "science"),
    "pressure": Formula("F / A", "pressure", "P", "Pa", "force ÷ area", "{F} ÷ {A}",
                        [V("F", "force", "N", 0, 1000000), V("A", "area", "m²", 0.001, 10000, 0.001)], 8, 10, "pressure", "science"),
    "density": Formula("m / vol", "density", "ρ", "g/cm³", "mass ÷ volume", "{m} ÷ {vol}",
                       [V("m", "mass", "g", 0, 100000), V("vol", "volume", "cm³", 1, 100000)], 8, 10, "density", "science"),
    "work": Formula("F * d", "work", "W", "J", "force × distance", "{F} × {d}",
                    [V("F", "force", "N", 0, 100000), V("d", "distance", "m", 0, 10000)], 9, 10, "work", "science"),
    "kinetic_energy": Formula("m * v ** 2 / 2", "kinetic energy", "KE", "J", "½ × m × v²", "½ × {m} × {v}²",
                              [V("m", "mass", "kg", 0, 10000), V("v", "speed", "m/s", 0, 1000)], 9, 10, "energy", "science"),
    "potential_energy": Formula("m * g * h", "potential energy", "PE", "J", "m × g × h", "{m} × {g} × {h}",
                                [V("m", "mass", "kg", 0, 10000), V("g", "g", "m/s²", 1, 10, 0.1),
                                 V("h", "height", "m", 0, 10000)], 9, 10, "energy", "science"),
    "power_work": Formula("W / t", "power", "P", "W", "work ÷ time", "{W} ÷ {t}",
                          [V("W", "work", "J", 0, 1000000), V("t", "time", "s", 1, 100000)], 9, 10, "energy", "science"),
    "ohms_law_v": Formula("I * R", "voltage", "V", "V", "current × resistance", "{I} × {R}",
                          [V("I", "current", "A", 0, 100, 0.1), V("R", "resistance", "Ω", 0, 10000)], 10, 10, "circuit", "science"),
    "ohms_law_i": Formula("V / R", "current", "I", "A", "voltage ÷ resistance", "{V} ÷ {R}",
                          [V("V", "voltage", "V", 0, 1000), V("R", "resistance", "Ω", 1, 10000)], 10, 10, "circuit", "science"),
    "electric_power": Formula("V * I", "power", "P", "W", "voltage × current", "{V} × {I}",
                              [V("V", "voltage", "V", 0, 1000), V("I", "current", "A", 0, 100, 0.1)], 10, 10, "circuit", "science"),
    "series_resistance": Formula("R1 + R2 + R3", "total resistance", "R", "Ω", "R₁ + R₂ + R₃", "{R1} + {R2} + {R3}",
                                 [V("R1", "R₁", "Ω", 0, 10000), V("R2", "R₂", "Ω", 0, 10000), V("R3", "R₃", "Ω", 0, 10000)],
                                 10, 10, "circuit", "science"),
    "parallel_resistance": Formula("1 / (1 / R1 + 1 / R2)", "total resistance", "R", "Ω", "1 ÷ (1/R₁ + 1/R₂)",
                                   "1 ÷ (1/{R1} + 1/{R2})", [V("R1", "R₁", "Ω", 1, 10000), V("R2", "R₂", "Ω", 1, 10000)],
                                   10, 10, "circuit", "science"),
    "electric_energy": Formula("P * t / 1000", "energy used", "E", "kWh", "power (W) × hours ÷ 1000", "{P} × {t} ÷ 1000",
                               [V("P", "power", "W", 0, 100000), V("t", "time", "hours", 0, 1000)], 10, 10, "circuit", "science"),
    "heat_produced": Formula("I ** 2 * R * t", "heat produced", "H", "J", "I² × R × t", "{I}² × {R} × {t}",
                             [V("I", "current", "A", 0, 100, 0.1), V("R", "resistance", "Ω", 0, 10000),
                              V("t", "time", "s", 0, 100000)], 10, 10, "circuit", "science"),
    "lens_power": Formula("100 / f", "power of lens", "P", "D", "100 ÷ focal length (cm)", "100 ÷ {f}",
                          [V("f", "focal length", "cm", -500, 500)], 10, 10, "lens", "science", rule="f != 0"),
    "wave_speed": Formula("f * lam", "wave speed", "v", "m/s", "frequency × wavelength", "{f} × {lam}",
                          [V("f", "frequency", "Hz", 0, 100000), V("lam", "wavelength", "m", 0, 10000, 0.01)], 9, 10, "wave", "science"),
}

_ALLOWED_FUNCS = {"sqrt"}


def _eval(node: ast.AST, env: dict[str, Fraction | float]) -> Fraction | float:
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise SceneError(f"unknown name {node.id}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand, env)
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, env), _eval(node.right, env)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if b == 0:
                raise SceneError("division by zero")
            return a / b
        if isinstance(node.op, ast.Pow):
            if isinstance(b, Fraction) and b.denominator == 1 and abs(b) <= 12:
                return a ** int(b)
            return float(a) ** float(b)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        x = _eval(node.args[0], env)
        if x < 0:
            raise SceneError("square root of a negative number")
        if isinstance(x, Fraction):
            n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
            if n * n == x.numerator and d * d == x.denominator:
                return Fraction(n, d)
        return math.sqrt(float(x))
    raise SceneError("formula uses something not allowed")


def evaluate(expr: str, env: dict) -> Fraction | float:
    return _eval(ast.parse(expr, mode="eval"), env)


def _num(raw, var: Var) -> Fraction:
    if raw is None or isinstance(raw, bool):
        raise SceneError(f"missing {var.name}")
    try:
        x = Fraction(str(raw))
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError(f"{var.name} is not a number") from exc
    if not var.lo <= x <= var.hi:
        raise SceneError(f"{var.name}={x} outside {var.lo}..{var.hi}")
    return x


def _fill(template: str, env: dict) -> str:
    out = template
    for k in sorted(env, key=len, reverse=True):
        out = out.replace("{" + k + "}", fmt(env[k]))
    return out


_VAR_ALIAS = {"w": ["b", "breadth", "width"], "b": ["w", "breadth", "width", "base"], "l": ["length"],
              "h": ["height"], "r": ["radius"], "a": ["side"], "d": ["distance"], "t": ["time"]}


def _formula(p: dict, c: SceneCtx) -> dict:
    fid = str(p.get("formula") or "").strip().lower()
    f = FORMULAS.get(fid)
    if not f:
        raise SceneError(f"unknown formula {fid!r}")
    if c.cls is not None and not f.lo <= c.cls <= f.hi:
        raise SceneError(f"{fid} is for Classes {f.lo}-{f.hi}")
    env: dict = {}
    syms = {v.sym for v in f.vars}
    for var in f.vars:
        raw = p.get(var.sym)
        if raw is None:  # the textbook's letter or word for it ("b" for breadth, "radius")
            for alt in [*_VAR_ALIAS.get(var.sym, []), var.name, var.name.replace(" ", "_")]:
                if alt not in syms and p.get(alt) is not None:
                    raw = p[alt]
                    break
        env[var.sym] = _num(raw, var)
    pi_txt = str(p.get("pi") or "22/7")
    if pi_txt not in {"22/7", "3.14"}:
        raise SceneError("pi must be 22/7 or 3.14")
    pi = Fraction(22, 7) if pi_txt == "22/7" else Fraction(314, 100)
    if f.rule and not eval(compile(ast.parse(f.rule, mode="eval"), "<rule>", "eval"), {"__builtins__": {}}, dict(env)):  # noqa: S307 - fixed rule strings from this file only
        raise SceneError(f"these numbers break the rule: {f.rule}")
    full = dict(env)
    for k, e in f.derived.items():
        full[k] = evaluate(e, full)
    result = evaluate(f.expr, {**full, "pi": pi})
    if isinstance(result, float) and not math.isfinite(result):
        raise SceneError("answer is not a number")
    # Physics units follow the inputs the step uses; maths units follow the length unit.
    unit = str(p.get("unit") or "").strip()
    length_unit = unit if unit in {"mm", "cm", "m", "km"} else "cm"
    res_unit = f.unit.replace("cm", length_unit) if f.subject == "math" else f.unit
    sub = _fill(f.sub, full)
    uses_pi = "pi" in f.expr
    steps = [
        f"We want the {f.result}.",
        f"Formula: {f.result_sym + ' = ' if f.result_sym else ''}{f.text}.",
    ]
    if uses_pi:
        steps.append(f"We use π = {pi_txt}.")
    steps.append("Put in the numbers: {sub}.")
    answer = f"₹{{result}}" if res_unit == "₹" else f"{{result}} {res_unit}".strip()
    steps.append(f"So the {f.result} = {answer}.")
    values = {k: (fmt(v) if isinstance(v, (Fraction, float)) else v) for k, v in full.items()}
    values.update({"result": fmt_q(result) if isinstance(result, Fraction) else fmt(result), "sub": sub,
                   "resultNum": float(result)})
    sliders = []
    for var in f.vars:
        x = env[var.sym]
        # Positive inputs never slide to 0 (no ÷ 0, no zero-size shapes).
        lo = max(var.lo, var.step) if x > 0 else var.lo
        hi = min(var.hi, max(float(x) * 3, float(x) + 10))
        step = var.step if float(x).is_integer() or var.step < 1 else 0.1
        sliders.append({"id": var.sym, "label": var.name.capitalize(), "min": float(lo), "max": float(hi),
                        "step": step, "default": float(x)})
    return {
        "title": f"{f.result.capitalize()}: {f.text}",
        "params": {"formula": fid, "pi": pi_txt, "unit": length_unit, **{k: float(v) if not float(v).is_integer() else int(v) for k, v in env.items()}},
        "values": values,
        "steps": steps,
        "sliders": sliders,
        "claims": [
            _claim("answer computed from the formula in code", True),
            _claim("answer is a real number", math.isfinite(float(result))),
            _claim("no negative length or area", not (f.subject == "math" and f.shape not in {"ap", "points", "money", "percent"} and result < 0)),
        ],
        "extra": {"expr": f.expr, "subTemplate": f.sub, "derived": f.derived, "shape": f.shape,
                  "resultUnit": res_unit, "vars": [v.sym for v in f.vars], "resultName": f.result,
                  "formulaText": f"{f.result_sym + ' = ' if f.result_sym else ''}{f.text}",
                  "usesPi": uses_pi, "piText": pi_txt},
    }


def _formula_scene(p: dict, c: SceneCtx) -> dict:
    built = _formula(p, c)
    extra = built.pop("extra")
    built["values"].update(extra)
    return built


def _formula_grounded_keys() -> tuple[str, ...]:
    keys: list[str] = []
    for f in FORMULAS.values():
        for v in f.vars:
            if v.sym not in keys:
                keys.append(v.sym)
    return tuple(keys)


register(
    "formula", _formula_scene, 4, 10, subject="both", grounded=_formula_grounded_keys(),
    title="Use the formula",
    guide="{formula: one of " + ", ".join(FORMULAS) + "; then its inputs by symbol, e.g. "
          "{formula:'cuboid_volume', l:5, b:4, h:3, unit:'cm'} or {formula:'speed', d:100, t:20}; "
          "pi '22/7' or '3.14'}: formula, put in the numbers, answer",
)
