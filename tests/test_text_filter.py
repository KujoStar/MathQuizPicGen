from mathquizpicgen.schemas import OcrResult
from mathquizpicgen.text_filter import ProblemTextFilter


def test_text_filter_ignores_noise_lines() -> None:
    ocr = OcrResult(
        text="\n".join(
            [
                "Math worksheet Page 12 Name: ____",
                "Draw a rectangle ABCD with length 12 and width 5.",
                "Then find its perimeter.",
                "Answer: 34 Scan with CamScanner",
                "www.example.com",
            ]
        ),
        confidence=0.9,
        engine="test",
        lines=[
            "Math worksheet Page 12 Name: ____",
            "Draw a rectangle ABCD with length 12 and width 5.",
            "Then find its perimeter.",
            "Answer: 34 Scan with CamScanner",
            "www.example.com",
        ],
    )

    result = ProblemTextFilter().clean(ocr)

    assert "rectangle" in result.text
    assert "perimeter" in result.text
    assert "CamScanner" not in result.text
    assert "example.com" not in result.text
