from mathquizpicgen.dsl import DslCompiler, DslParser


def test_dsl_parser_compiles_square_cut_grid() -> None:
    diagram = DslParser().parse(
        "下面是一个长为4.2厘米，宽为2.4厘米的长方形纸板，"
        "如果将它剪成边长为1厘米的小正方形，最多能剪多少个？"
    )

    assert diagram is not None
    assert diagram.intent == "cut_rectangle_into_squares"
    spec = DslCompiler().compile(diagram)
    assert spec is not None
    assert any(primitive.kind == "line" for primitive in spec.primitives)
    assert any(
        primitive.kind == "text" and primitive.data.get("text") == "4 x 2 = 8"
        for primitive in spec.primitives
    )


def test_dsl_parser_compiles_rectangle_dimensions() -> None:
    diagram = DslParser().parse("Draw a rectangle with length 12 and width 5.")

    assert diagram is not None
    assert diagram.intent == "draw_rectangle"
    spec = DslCompiler().compile(diagram)
    assert spec is not None
    labels = [primitive.data.get("text") for primitive in spec.primitives if primitive.kind == "text"]
    assert "12" in labels
    assert "5" in labels


def test_dsl_triangle_keeps_side_and_area_semantics_separate() -> None:
    diagram = DslParser().parse("在△ABC中，AB=AC=5，△ABC的面积为10，则BC=")

    assert diagram is not None
    sides = {
        measurement.target: measurement.value
        for measurement in diagram.measurements
        if measurement.kind == "side"
    }
    areas = [measurement.value for measurement in diagram.measurements if measurement.kind == "area"]
    unknowns = [measurement.target for measurement in diagram.measurements if measurement.kind == "unknown_side"]
    assert sides == {"AB": 5.0, "AC": 5.0}
    assert areas == [10.0]
    assert unknowns == ["BC"]

    spec = DslCompiler().compile(diagram)
    assert spec is not None
    texts = [primitive.data.get("text") for primitive in spec.primitives if primitive.kind == "text"]
    assert texts.count("5") == 2
    assert "S=10" in texts
    assert "10" not in texts
