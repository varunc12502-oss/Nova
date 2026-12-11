"""Nova Programming Language CLI Compiler (novac.py).

Compiles `.nova` source files into optimized native binaries via C/OpenMP
while keeping all diagnostics and CLI UX strictly Nova-centric.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

NovaType = Tuple[str, int]  # e.g. ("int", 0), ("float", 0), ("str", 0), ("vec", 4)


def parse_type(nova_type: str) -> NovaType:
    """Parse a Nova type annotation into a (kind, size) tuple."""
    nova_type = nova_type.strip()
    vec_match = re.fullmatch(r"vec\[(\d+)\]", nova_type)
    if vec_match:
        return ("vec", int(vec_match.group(1)))
    if nova_type in ("int", "float", "str", "void", "bool"):
        return (nova_type, 0)
    raise SyntaxError(f"Unknown Nova type: {nova_type}")


def strip_comment(line: str) -> str:
    """Strip `#` comments outside of double-quoted string literals."""
    in_str = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if ch == "#" and not in_str:
            return line[:idx].rstrip()
    return line.rstrip()


def split_top_level(text: str, sep: str) -> List[str]:
    """Split `text` by `sep` only at bracket/paren depth 0 and outside strings."""
    parts: List[str] = []
    depth = 0
    in_str = False
    escaped = False
    start = 0
    i = 0
    sep_len = len(sep)
    while i < len(text):
        ch = text[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\" and in_str:
            escaped = True
            i += 1
            continue
        if ch == '"':
            in_str = not in_str
            i += 1
            continue
        if not in_str:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            elif depth == 0 and text[i : i + sep_len] == sep:
                parts.append(text[start:i].strip())
                i += sep_len
                start = i
                continue
        i += 1
    parts.append(text[start:].strip())
    return parts


def desugar_pipes(expr: str) -> str:
    """Desugar left-to-right `|>` pipeline expressions into nested calls."""
    stages = split_top_level(expr, "|>")
    if len(stages) == 1:
        return expr
    acc = stages[0]
    for stage in stages[1:]:
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\((.*)\)", stage)
        if not m:
            raise SyntaxError(f"Invalid pipeline stage: {stage}")
        fn_name, args = m.groups()
        args = args.strip()
        acc = f"{fn_name}({acc}, {args})" if args else f"{fn_name}({acc})"
    return acc


def c_type(t: NovaType) -> str:
    """Map a NovaType to its C representation."""
    kind, size = t
    if kind == "int":
        return "int"
    if kind == "float":
        return "double"
    if kind == "str":
        return "const char*"
    if kind == "bool":
        return "int"
    if kind == "void":
        return "void"
    if kind == "vec":
        return f"nova_vec_{size}"
    raise SyntaxError(f"Unsupported type for lowering: {t}")


def infer_expr_type(
    expr: str,
    env: Dict[str, NovaType],
    fn_ret_types: Dict[str, NovaType],
) -> NovaType:
    """Infer the NovaType of an expression."""
    expr = expr.strip()
    if expr.startswith('"') and expr.endswith('"'):
        return ("str", 0)
    if expr.startswith("[") and expr.endswith("]"):
        items = split_top_level(expr[1:-1], ",")
        items = [x for x in items if x]
        return ("vec", len(items))
    if re.fullmatch(r"-?\d+", expr):
        return ("int", 0)
    if re.fullmatch(r"-?\d+\.\d*", expr) or re.fullmatch(r"-?\d*\.\d+", expr):
        return ("float", 0)
    if expr in env:
        return env[expr]

    # Indexing v[i]
    idx_match = re.fullmatch(r"([A-Za-z_]\w*)\[(.+)\]", expr)
    if idx_match:
        base = idx_match.group(1)
        if base in env and env[base][0] == "vec":
            return ("float", 0)

    # Function call fn(...)
    call_match = re.fullmatch(r"([A-Za-z_]\w*)\((.*)\)", expr)
    if call_match:
        fn_name = call_match.group(1)
        if fn_name in ("sqrt", "sin", "cos", "exp", "log", "pow", "fabs"):
            return ("float", 0)
        if fn_name in fn_ret_types:
            return fn_ret_types[fn_name]

    # Strip outer parens
    if expr.startswith("(") and expr.endswith(")"):
        return infer_expr_type(expr[1:-1], env, fn_ret_types)

    # Binary operators at top level (lowest precedence first)
    for op in ("==", "!=", ">=", "<=", ">", "<"):
        parts = split_top_level(expr, op)
        if len(parts) > 1:
            return ("bool", 0)

    for op in ("+", "-", "*", "/"):
        parts = split_top_level(expr, op)
        if len(parts) > 1:
            types = [infer_expr_type(p, env, fn_ret_types) for p in parts if p]
            for t in types:
                if t[0] == "vec":
                    return t
            if op == "/" or any(t[0] == "float" for t in types):
                return ("float", 0)
            return ("int", 0)

    return ("float", 0)


def lower_expr(
    expr: str,
    env: Dict[str, NovaType],
    fn_ret_types: Dict[str, NovaType],
    vec_sizes: Set[int],
) -> str:
    """Lower a Nova expression (including vector ops and indexing) to C."""
    expr = desugar_pipes(expr.strip())

    if expr.startswith('"') and expr.endswith('"'):
        return expr

    if expr.startswith("[") and expr.endswith("]"):
        items = [x for x in split_top_level(expr[1:-1], ",") if x]
        n = len(items)
        vec_sizes.add(n)
        lowered_items = ", ".join(lower_expr(it, env, fn_ret_types, vec_sizes) for it in items)
        return f"(nova_vec_{n}){{{{{lowered_items}}}}}"

    if expr.startswith("(") and expr.endswith(")"):
        # Verify the parens wrap the entire expression
        depth = 0
        wraps_all = True
        in_str = False
        for i, ch in enumerate(expr):
            if ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < len(expr) - 1:
                        wraps_all = False
                        break
        if wraps_all:
            return f"({lower_expr(expr[1:-1], env, fn_ret_types, vec_sizes)})"

    # Binary ops (lowest precedence first)
    for op in ("==", "!=", ">=", "<=", ">", "<"):
        parts = split_top_level(expr, op)
        if len(parts) > 1:
            lowered = [lower_expr(p, env, fn_ret_types, vec_sizes) for p in parts]
            return f" {op} ".join(lowered)

    for op_group, op_names in (
        (("+", "-"), {"+": "add", "-": "sub"}),
        (("*", "/"), {"*": "mul", "/": "div"}),
    ):
        # Find rightmost top-level operator in op_group
        depth = 0
        in_str = False
        escaped = False
        split_idx = -1
        split_op = ""
        for i, ch in enumerate(expr):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch in "([":
                    depth += 1
                elif ch in ")]":
                    depth = max(0, depth - 1)
                elif depth == 0 and ch in op_group and i > 0:
                    # Avoid splitting unary +/-
                    prev = expr[:i].rstrip()
                    if prev and prev[-1] not in "+-*/(,[=<>!":
                        split_idx = i
                        split_op = ch
        if split_idx != -1:
            lhs_raw = expr[:split_idx].strip()
            rhs_raw = expr[split_idx + 1 :].strip()
            lhs_t = infer_expr_type(lhs_raw, env, fn_ret_types)
            rhs_t = infer_expr_type(rhs_raw, env, fn_ret_types)
            lhs_c = lower_expr(lhs_raw, env, fn_ret_types, vec_sizes)
            rhs_c = lower_expr(rhs_raw, env, fn_ret_types, vec_sizes)
            if lhs_t[0] == "vec" and rhs_t[0] == "vec":
                n = lhs_t[1]
                vec_sizes.add(n)
                return f"nova_vec_{n}_{op_names[split_op]}({lhs_c}, {rhs_c})"
            if lhs_t[0] == "vec":
                n = lhs_t[1]
                vec_sizes.add(n)
                return f"nova_vec_{n}_{op_names[split_op]}_scalar({lhs_c}, (double)({rhs_c}))"
            if rhs_t[0] == "vec" and split_op in ("+", "*"):
                n = rhs_t[1]
                vec_sizes.add(n)
                return f"nova_vec_{n}_{op_names[split_op]}_scalar({rhs_c}, (double)({lhs_c}))"
            return f"{lhs_c} {split_op} {rhs_c}"

    # Vector indexing v[i]
    idx_match = re.fullmatch(r"([A-Za-z_]\w*)\[(.+)\]", expr)
    if idx_match:
        base, idx_expr = idx_match.groups()
        if base in env and env[base][0] == "vec":
            return f"{base}.data[{lower_expr(idx_expr, env, fn_ret_types, vec_sizes)}]"

    # Function call
    call_match = re.fullmatch(r"([A-Za-z_]\w*)\((.*)\)", expr)
    if call_match:
        fn_name, args_raw = call_match.groups()
        if args_raw.strip():
            args = [lower_expr(a, env, fn_ret_types, vec_sizes) for a in split_top_level(args_raw, ",")]
            return f"{fn_name}({', '.join(args)})"
        return f"{fn_name}()"

    return expr


def _emit_vec_helpers(vec_sizes: Set[int]) -> List[str]:
    """Emit C struct definitions and inline vector helpers for all used vec[N] sizes."""
    helpers: List[str] = []
    for n in sorted(vec_sizes):
        helpers.extend(
            [
                f"typedef struct {{ double data[{n}]; }} nova_vec_{n};",
                f"static inline nova_vec_{n} nova_vec_{n}_add(nova_vec_{n} a, nova_vec_{n} b) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] + b.data[i]; return r;",
                "}",
                f"static inline nova_vec_{n} nova_vec_{n}_sub(nova_vec_{n} a, nova_vec_{n} b) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] - b.data[i]; return r;",
                "}",
                f"static inline nova_vec_{n} nova_vec_{n}_mul(nova_vec_{n} a, nova_vec_{n} b) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] * b.data[i]; return r;",
                "}",
                f"static inline nova_vec_{n} nova_vec_{n}_div(nova_vec_{n} a, nova_vec_{n} b) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] / b.data[i]; return r;",
                "}",
                f"static inline nova_vec_{n} nova_vec_{n}_add_scalar(nova_vec_{n} a, double s) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] + s; return r;",
                "}",
                f"static inline nova_vec_{n} nova_vec_{n}_sub_scalar(nova_vec_{n} a, double s) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] - s; return r;",
                "}",
                f"static inline nova_vec_{n} nova_vec_{n}_mul_scalar(nova_vec_{n} a, double s) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] * s; return r;",
                "}",
                f"static inline nova_vec_{n} nova_vec_{n}_div_scalar(nova_vec_{n} a, double s) {{",
                f"    nova_vec_{n} r; for (int i = 0; i < {n}; i++) r.data[i] = a.data[i] / s; return r;",
                "}",
                f"static inline void nova_print_vec_{n}(nova_vec_{n} v) {{",
                f'    printf("["); for (int i = 0; i < {n}; i++) printf("%s%f", i ? ", " : "", v.data[i]); printf("]\\n");',
                "}",
                "",
            ]
        )
    return helpers


def lower_nova(source: str) -> str:
    """Lower Nova source code into C/OpenMP source."""
    lines = source.splitlines()
    body_out: List[str] = []
    fn_ret_types: Dict[str, NovaType] = {}
    fn_env: Dict[str, NovaType] = {}
    vec_sizes: Set[int] = set()
    indent_stack = [0]
    pending_parallel = False
    in_main = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = strip_comment(raw_line)
        if not stripped.strip():
            continue

        indent = len(stripped) - len(stripped.lstrip(" "))
        stmt = stripped.strip()

        # Handle elif/else at the same indentation as their matching if
        is_elif_or_else = stmt.startswith("elif ") or stmt == "else:"

        while len(indent_stack) > 1 and indent < indent_stack[-1]:
            popped = indent_stack.pop()
            if popped == indent_stack[-1]:
                continue
            if in_main and len(indent_stack) == 1:
                body_out.append("    return 0;")
                in_main = False
            body_out.append(" " * indent_stack[-1] + "}")
            if indent_stack[-1] == 0:
                fn_env = {}

        if is_elif_or_else:
            if stmt.startswith("elif "):
                cond_raw = stmt[5:-1].strip()
                cond_c = lower_expr(cond_raw, fn_env, fn_ret_types, vec_sizes)
                body_out.append(" " * indent + f"}} else if ({cond_c}) {{")
            else:
                body_out.append(" " * indent + "} else {")
            continue

        if stmt == "@parallel":
            pending_parallel = True
            continue

        fn_match = re.match(
            r"^fn\s+([A-Za-z_]\w*)\((.*?)\)(?:\s*->\s*([A-Za-z0-9_\[\]]+))?\s*:$",
            stmt,
        )
        if fn_match:
            name, params_raw, ret_raw = fn_match.groups()
            ret_t = parse_type(ret_raw) if ret_raw else ("void", 0)
            if ret_t[0] == "vec":
                vec_sizes.add(ret_t[1])
            fn_ret_types[name] = ret_t
            fn_env = {}

            c_params: List[str] = []
            if params_raw.strip():
                for p in split_top_level(params_raw, ","):
                    pm = re.fullmatch(r"([A-Za-z_]\w*)\s*:\s*([A-Za-z0-9_\[\]]+)", p)
                    if not pm:
                        raise SyntaxError(f"Line {line_no}: Invalid parameter '{p}'")
                    pname, ptype_raw = pm.groups()
                    pt = parse_type(ptype_raw)
                    if pt[0] == "vec":
                        vec_sizes.add(pt[1])
                    fn_env[pname] = pt
                    c_params.append(f"{c_type(pt)} {pname}")

            param_sig = ", ".join(c_params) if c_params else "void"
            if name == "main":
                in_main = True
                body_out.append(f"int main(void) {{")
            else:
                body_out.append(f"{c_type(ret_t)} {name}({param_sig}) {{")
            indent_stack.append(indent + 4)
            continue

        # for i in start..end:
        for_match = re.match(r"^for\s+([A-Za-z_]\w*)\s+in\s+(.+?)\.\.(.+?):$", stmt)
        if for_match:
            var, start_raw, end_raw = for_match.groups()
            start_c = lower_expr(start_raw, fn_env, fn_ret_types, vec_sizes)
            end_c = lower_expr(end_raw, fn_env, fn_ret_types, vec_sizes)
            fn_env[var] = ("int", 0)
            if pending_parallel:
                # Look ahead for scalar reduction variable (e.g., dot += ...)
                reduction_clause = ""
                for ahead in lines[line_no:]:
                    ahead_clean = strip_comment(ahead)
                    if not ahead_clean.strip():
                        continue
                    ahead_indent = len(ahead_clean) - len(ahead_clean.lstrip(" "))
                    if ahead_indent <= indent:
                        break
                    red_m = re.match(r"^\s*([A-Za-z_]\w*)\s*(\+=|\*=)\s*", ahead_clean)
                    if red_m:
                        rvar, rop = red_m.groups()
                        if rvar in fn_env and fn_env[rvar][0] in ("int", "float"):
                            reduction_clause = f" reduction({rop[0]}:{rvar})"
                            break
                body_out.append(" " * indent + f"#pragma omp parallel for{reduction_clause}")
                pending_parallel = False
            body_out.append(" " * indent + f"for (int {var} = {start_c}; {var} < {end_c}; {var}++) {{")
            indent_stack.append(indent + 4)
            continue

        if pending_parallel:
            raise SyntaxError(f"Line {line_no}: @parallel must be placed directly above a 'for' loop")

        # if cond:
        if stmt.startswith("if ") and stmt.endswith(":"):
            cond_c = lower_expr(stmt[3:-1].strip(), fn_env, fn_ret_types, vec_sizes)
            body_out.append(" " * indent + f"if ({cond_c}) {{")
            indent_stack.append(indent + 4)
            continue

        # let var[: type] = expr
        let_match = re.match(r"^let\s+([A-Za-z_]\w*)(?:\s*:\s*([A-Za-z0-9_\[\]]+))?\s*=\s*(.+)$", stmt)
        if let_match:
            vname, vtype_raw, expr_raw = let_match.groups()
            expr_desugared = desugar_pipes(expr_raw.strip())
            vt = parse_type(vtype_raw) if vtype_raw else infer_expr_type(expr_desugared, fn_env, fn_ret_types)
            if vt[0] == "vec":
                vec_sizes.add(vt[1])
            fn_env[vname] = vt
            if vt[0] == "vec" and expr_desugared.startswith("[") and expr_desugared.endswith("]"):
                items = [x for x in split_top_level(expr_desugared[1:-1], ",") if x]
                lowered_items = ", ".join(lower_expr(it, fn_env, fn_ret_types, vec_sizes) for it in items)
                body_out.append(" " * indent + f"{c_type(vt)} {vname} = {{{{{lowered_items}}}}};")
            else:
                rhs_c = lower_expr(expr_desugared, fn_env, fn_ret_types, vec_sizes)
                body_out.append(" " * indent + f"{c_type(vt)} {vname} = {rhs_c};")
            continue

        # return [expr]
        if stmt == "return":
            body_out.append(" " * indent + ("return 0;" if in_main else "return;"))
            continue
        if stmt.startswith("return "):
            expr_c = lower_expr(stmt[7:].strip(), fn_env, fn_ret_types, vec_sizes)
            body_out.append(" " * indent + f"return {expr_c};")
            continue

        # print(expr)
        print_match = re.fullmatch(r"print\((.+)\)", stmt)
        if print_match:
            arg_raw = desugar_pipes(print_match.group(1).strip())
            arg_t = infer_expr_type(arg_raw, fn_env, fn_ret_types)
            arg_c = lower_expr(arg_raw, fn_env, fn_ret_types, vec_sizes)
            if arg_t[0] == "int":
                body_out.append(" " * indent + f'printf("%d\\n", {arg_c});')
            elif arg_t[0] == "str":
                body_out.append(" " * indent + f'printf("%s\\n", {arg_c});')
            elif arg_t[0] == "vec":
                vec_sizes.add(arg_t[1])
                body_out.append(" " * indent + f"nova_print_vec_{arg_t[1]}({arg_c});")
            else:
                body_out.append(" " * indent + f'printf("%f\\n", (double)({arg_c}));')
            continue

        # Compound assignment: x += expr, etc.
        aug_match = re.match(r"^([A-Za-z_]\w*(?:\[.+?\])?)\s*(\+=|-=|\*=|/=)\s*(.+)$", stmt)
        if aug_match:
            lhs, op, rhs = aug_match.groups()
            lhs_c = lower_expr(lhs, fn_env, fn_ret_types, vec_sizes)
            rhs_c = lower_expr(rhs, fn_env, fn_ret_types, vec_sizes)
            body_out.append(" " * indent + f"{lhs_c} {op} {rhs_c};")
            continue

        # Assignment: x = expr
        assign_match = re.match(r"^([A-Za-z_]\w*(?:\[.+?\])?)\s*=\s*(.+)$", stmt)
        if assign_match:
            lhs, rhs = assign_match.groups()
            lhs_c = lower_expr(lhs, fn_env, fn_ret_types, vec_sizes)
            rhs_c = lower_expr(rhs, fn_env, fn_ret_types, vec_sizes)
            body_out.append(" " * indent + f"{lhs_c} = {rhs_c};")
            continue

        # Expression statement
        body_out.append(" " * indent + f"{lower_expr(stmt, fn_env, fn_ret_types, vec_sizes)};")

    while len(indent_stack) > 1:
        indent_stack.pop()
        if in_main and len(indent_stack) == 1:
            body_out.append("    return 0;")
            in_main = False
        body_out.append(" " * indent_stack[-1] + "}")

    header = ["#include <stdio.h>", "#include <math.h>", ""]
    header.extend(_emit_vec_helpers(vec_sizes))
    return "\n".join(header + body_out) + "\n"


def find_native_compiler() -> Optional[str]:
    """Locate a local C compiler (gcc or clang) on PATH."""
    for candidate in ("gcc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def compile_file(
    source_path: Path,
    output_path: Optional[Path] = None,
    emit_c: bool = False,
) -> Path:
    """Compile a `.nova` file into a native executable (or `.c` if emit_c is True)."""
    source = source_path.read_text(encoding="utf-8")
    lowered = lower_nova(source)

    if output_path is None:
        output_path = source_path.with_suffix(".c" if emit_c else ".out")

    if emit_c:
        output_path.write_text(lowered, encoding="utf-8")
        return output_path

    cc = find_native_compiler()
    if not cc:
        raise RuntimeError("No native compiler backend (gcc or clang) found on PATH.")

    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False, encoding="utf-8") as tmp:
        tmp.write(lowered)
        tmp_path = Path(tmp.name)

    try:
        cmd = [cc, "-O3", "-fopenmp", str(tmp_path), "-o", str(output_path), "-lm"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 and "fopenmp" in proc.stderr.lower():
            # Fallback if local compiler lacks OpenMP runtime
            cmd = [cc, "-O3", str(tmp_path), "-o", str(output_path), "-lm"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Nova compilation failed:\n{proc.stderr.strip()}")
    finally:
        if tmp_path.exists():
            os.unlink(tmp_path)

    return output_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="novac",
        description="Nova Programming Language CLI Compiler",
    )
    parser.add_argument("source", help="Path to the .nova source file")
    parser.add_argument("-o", "--output", help="Output binary path")
    parser.add_argument("--emit-c", action="store_true", help="Emit lowered intermediate source only")
    parser.add_argument("--run", action="store_true", help="Execute the compiled binary immediately")
    args = parser.parse_args(argv)

    src_path = Path(args.source)
    if not src_path.exists():
        print(f"nova: error: file not found: {src_path}", file=sys.stderr)
        return 1

    out_path = Path(args.output) if args.output else None
    try:
        artifact = compile_file(src_path, output_path=out_path, emit_c=args.emit_c)
        print(f"nova compile {src_path} -> {artifact}")
    except (SyntaxError, RuntimeError) as exc:
        print(f"nova: error: {exc}", file=sys.stderr)
        return 1

    if args.run and not args.emit_c:
        res = subprocess.run([str(artifact.resolve())])
        return res.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
