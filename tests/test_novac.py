from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compiler"))

import novac


def test_parse_type():
    assert novac.parse_type("int") == ("int", 0)
    assert novac.parse_type("float") == ("float", 0)
    assert novac.parse_type("vec[4]") == ("vec", 4)


def test_desugar_pipes():
    expr = "query |> normalize() |> dot_product(normalize(doc))"
    assert novac.desugar_pipes(expr) == "dot_product(normalize(query), normalize(doc))"


def test_lower_nova_examples():
    root = Path(__file__).resolve().parents[1]
    for name in ("test.nova", "calculator.nova", "ai_similarity.nova"):
        src = (root / "examples" / name).read_text(encoding="utf-8")
        c_code = novac.lower_nova(src)
        assert "int main(void)" in c_code
        if name in ("test.nova", "ai_similarity.nova"):
            assert "nova_vec_4" in c_code
            assert "#pragma omp parallel for reduction(+:dot)" in c_code
