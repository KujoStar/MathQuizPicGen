from mathquizpicgen.parser import rule_based_spec


def test_rectangle_rule_parser_has_primitives() -> None:
    spec = rule_based_spec("Draw a rectangle with length 12 and width 5.")
    assert spec.primitives
    assert any(primitive.kind == "rectangle" for primitive in spec.primitives)


def test_triangle_rule_parser_has_labels() -> None:
    spec = rule_based_spec("三角形ABC，AB=8，AC=8")
    labels = [primitive.data.get("text") for primitive in spec.primitives if primitive.kind == "text"]
    assert "A" in labels
    assert "B" in labels
    assert "C" in labels
