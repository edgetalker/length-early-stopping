"""Math answer extraction, normalization, equivalence grading, and voting keys.

Prefers `math_verify` when installed and requested, with a pure-Python + SymPy
fallback so grading and unit tests work cleanly offline without antlr4.
"""

from __future__ import annotations

import math
import re
from typing import Optional

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    _HAS_SYMPY = True
except ImportError:
    sp = None  # type: ignore[assignment]
    _HAS_SYMPY = False

try:
    from math_verify import parse as _mv_parse
    from math_verify import verify as _mv_verify

    _HAS_MATH_VERIFY = True
except Exception:
    _mv_parse = None
    _mv_verify = None
    _HAS_MATH_VERIFY = False


_BOXED_CMD_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_GSM8K_HASH_RE = re.compile(r"####\s*([^\n]+)")
_COMMA_NUMBER_RE = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$", re.IGNORECASE)
_TEXT_WRAP_RE = re.compile(r"\\text\s*\{([^{}]*)\}")
_SYMPY_TRANSFORMS = (
    standard_transformations + (implicit_multiplication_application, convert_xor)
    if _HAS_SYMPY
    else ()
)


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Return index of the closing brace matching text[open_idx] == '{', or -1."""
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def extract_last_boxed(text: str) -> tuple[Optional[str], bool]:
    """Extract content of the last \\boxed{...} or \\fbox{...} via brace matching.

    Returns (answer_str, has_boxed). If no boxed expression is found, falls back
    to the last GSM8K-style `#### <ans>` line with has_boxed=False.
    """
    if not text:
        return None, False

    matches = list(_BOXED_CMD_RE.finditer(text))
    for match in reversed(matches):
        open_brace = match.end() - 1
        close_brace = _find_matching_brace(text, open_brace)
        if close_brace != -1:
            content = text[open_brace + 1 : close_brace].strip()
            return content, True

    hash_matches = list(_GSM8K_HASH_RE.finditer(text))
    if hash_matches:
        return hash_matches[-1].group(1).strip(), False

    return None, False


def extract_gsm8k_gold(answer_field: str) -> str:
    """Extract canonical gold answer after `####` in GSM8K answer strings."""
    if not answer_field:
        return ""
    if "####" in answer_field:
        return normalize_math_str(answer_field.split("####")[-1].strip())
    return normalize_math_str(answer_field.strip())


def normalize_math_str(s: str) -> str:
    """Normalize common LaTeX formatting noise without changing math value."""
    s = s.strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", " ").replace("\\;", " ")
    s = s.replace("\u2212", "-")  # Unicode minus sign
    s = s.replace("\\%", "%")
    s = _TEXT_WRAP_RE.sub(r"\1", s)
    # Strip trailing period/punctuation common at end of sentences.
    s = s.rstrip(".").strip()
    # Collapse redundant whitespace.
    s = re.sub(r"\s+", " ", s)
    # Remove thousands commas inside numbers, preserving tuple commas like (1, 2).
    while _COMMA_NUMBER_RE.search(s):
        s = _COMMA_NUMBER_RE.sub("", s)
    return s


def _replace_frac_and_sqrt(expr: str) -> str:
    """Iteratively replace LaTeX \\frac{a}{b} and \\sqrt[n]{a} / \\sqrt{a}."""
    # Handle \frac{a}{b}
    while "\\frac" in expr:
        pos = expr.rfind("\\frac")
        after = pos + len("\\frac")
        while after < len(expr) and expr[after].isspace():
            after += 1
        if after < len(expr) and expr[after] == "{":
            num_end = _find_matching_brace(expr, after)
            if num_end == -1:
                break
            num = expr[after + 1 : num_end]
            den_start = num_end + 1
            while den_start < len(expr) and expr[den_start].isspace():
                den_start += 1
            if den_start < len(expr) and expr[den_start] == "{":
                den_end = _find_matching_brace(expr, den_start)
                if den_end == -1:
                    break
                den = expr[den_start + 1 : den_end]
                expr = expr[:pos] + f"(({num})/({den}))" + expr[den_end + 1 :]
                continue
        # Shorthand \frac12
        m = re.match(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", expr[pos:])
        if m:
            expr = expr[:pos] + f"(({m.group(1)})/({m.group(2)}))" + expr[pos + m.end() :]
        else:
            break

    # Handle \sqrt[n]{a} and \sqrt{a}
    while "\\sqrt" in expr:
        pos = expr.rfind("\\sqrt")
        after = pos + len("\\sqrt")
        while after < len(expr) and expr[after].isspace():
            after += 1
        degree = None
        if after < len(expr) and expr[after] == "[":
            deg_end = expr.find("]", after)
            if deg_end == -1:
                break
            degree = expr[after + 1 : deg_end]
            after = deg_end + 1
            while after < len(expr) and expr[after].isspace():
                after += 1
        if after < len(expr) and expr[after] == "{":
            rad_end = _find_matching_brace(expr, after)
            if rad_end == -1:
                break
            rad = expr[after + 1 : rad_end]
            if degree is not None:
                repl = f"(({rad})**(1/({degree})))"
            else:
                repl = f"sqrt({rad})"
            expr = expr[:pos] + repl + expr[rad_end + 1 :]
            continue
        m = re.match(r"\\sqrt\s*([0-9a-zA-Z]+)", expr[pos:])
        if m:
            expr = expr[:pos] + f"sqrt({m.group(1)})" + expr[pos + m.end() :]
        else:
            break

    return expr


def latex_to_sympy(expr_str: str):
    """Safely convert a normalized LaTeX math expression into a SymPy object."""
    if not _HAS_SYMPY:
        return None
    s = normalize_math_str(expr_str)
    if not s or "=" in s:
        return None
    # Strip trailing percent sign and scale by 1/100 only for standalone numeric percents.
    is_percent = False
    if s.endswith("%"):
        candidate = s[:-1].strip()
        if _PLAIN_NUM_RE.match(candidate):
            s = candidate
            is_percent = True

    s = _replace_frac_and_sqrt(s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\infty", "oo").replace("\\pi", "pi")
    s = s.replace("\\pm", "")
    # Replace remaining curly braces used for exponents like 2^{10}
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    # Insert multiplication before `pi` or `sqrt(` when preceded by a digit/closing paren.
    s = re.sub(r"(\d|\))\s*(pi|sqrt\()", r"\1*\2", s)
    # Remove any leftover backslashes from unsupported commands.
    if "\\" in s:
        return None

    try:
        local_dict = {"pi": sp.pi, "e": sp.E, "sqrt": sp.sqrt, "oo": sp.oo}
        parsed = parse_expr(s, local_dict=local_dict, transformations=_SYMPY_TRANSFORMS, evaluate=True)
        if is_percent:
            parsed = parsed / sp.Integer(100)
        return parsed
    except Exception:
        return None


def _split_top_level_tuple(s: str) -> Optional[list[str]]:
    """Split a tuple/interval like `(1, 2)` or `(-\\infty, 3]` into components."""
    s = normalize_math_str(s)
    if len(s) < 3 or s[0] not in "([" or s[-1] not in ")]":
        return None
    inner = s[1:-1]
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(inner):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(inner[start:idx].strip())
            start = idx + 1
    if not parts:
        return None
    parts.append(inner[start:].strip())
    return parts


def _try_float(s: str) -> Optional[float]:
    s_norm = normalize_math_str(s)
    if s_norm.endswith("%"):
        inner = s_norm[:-1].strip()
        if _PLAIN_NUM_RE.match(inner):
            return float(inner) / 100.0
    if _PLAIN_NUM_RE.match(s_norm):
        return float(s_norm)
    return None


def is_math_equivalent(pred: Optional[str], gold: str, use_math_verify: bool = True) -> bool:
    """Check mathematical equivalence between predicted and gold answer strings."""
    if pred is None:
        return False
    pred_norm = normalize_math_str(pred)
    gold_norm = normalize_math_str(gold)
    if not pred_norm or not gold_norm:
        return False

    # 1. Exact normalized match (fastest path).
    if pred_norm == gold_norm:
        return True

    # 2. Optional math_verify check (recommended on GPU host for full MATH-500).
    if use_math_verify and _HAS_MATH_VERIFY:
        try:
            g_parsed = _mv_parse(f"${gold}$")
            p_parsed = _mv_parse(f"${pred}$")
            if g_parsed and p_parsed and bool(_mv_verify(g_parsed, p_parsed)):
                return True
        except Exception:
            pass

    # 3. Direct float comparison with tight tolerance.
    p_flt = _try_float(pred_norm)
    g_flt = _try_float(gold_norm)
    if p_flt is not None and g_flt is not None:
        return math.isclose(p_flt, g_flt, rel_tol=1e-6, abs_tol=1e-6)

    # 4. Tuple / interval component-wise comparison (require matching brackets).
    p_parts = _split_top_level_tuple(pred_norm)
    g_parts = _split_top_level_tuple(gold_norm)
    if p_parts is not None and g_parts is not None:
        if pred_norm[0] != gold_norm[0] or pred_norm[-1] != gold_norm[-1]:
            return False
        if len(p_parts) != len(g_parts):
            return False
        return all(
            is_math_equivalent(pp, gp, use_math_verify=False)
            for pp, gp in zip(p_parts, g_parts)
        )

    # 5. SymPy symbolic equivalence check.
    if _HAS_SYMPY:
        p_sym = latex_to_sympy(pred_norm)
        g_sym = latex_to_sympy(gold_norm)
        if p_sym is not None and g_sym is not None:
            try:
                if p_sym == g_sym:
                    return True
                diff = sp.simplify(p_sym - g_sym)
                if diff == 0:
                    return True
                # Fallback numeric evaluation when symbolic simplification stalls.
                if p_sym.is_number and g_sym.is_number:
                    p_val = complex(p_sym.evalf())
                    g_val = complex(g_sym.evalf())
                    return (
                        math.isclose(p_val.real, g_val.real, rel_tol=1e-6, abs_tol=1e-6)
                        and math.isclose(p_val.imag, g_val.imag, rel_tol=1e-6, abs_tol=1e-6)
                    )
            except Exception:
                pass

    return False


def canonicalize_answer_key(ans: Optional[str]) -> str:
    """Map an extracted answer to a canonical string key for majority voting."""
    if ans is None:
        return "__EMPTY__"
    norm = normalize_math_str(ans)
    if not norm:
        return "__EMPTY__"

    if _HAS_SYMPY:
        sym = latex_to_sympy(norm)
        if sym is not None:
            try:
                if sym.is_Rational:
                    return f"RAT:{sp.Rational(sym)}"
                if sym.is_number:
                    simplified = sp.simplify(sym)
                    if simplified.is_Rational:
                        return f"RAT:{sp.Rational(simplified)}"
                    if isinstance(simplified, sp.Float):
                        fval = float(simplified)
                        if math.isfinite(fval):
                            rat = sp.Rational(str(simplified)).limit_denominator(10**6)
                            if math.isclose(float(rat), fval, rel_tol=1e-9, abs_tol=1e-9):
                                return f"RAT:{rat}"
                            return f"FLT:{fval:.8g}"
                    return f"SYM:{sp.srepr(simplified)}"
                return f"SYM:{sp.srepr(sp.simplify(sym))}"
            except Exception:
                pass

    flt = _try_float(norm)
    if flt is not None:
        if math.isfinite(flt):
            if flt.is_integer():
                return f"INT:{int(flt)}"
            return f"FLT:{flt:.8g}"

    return f"STR:{norm.lower()}"
