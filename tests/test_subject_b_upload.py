import io
import re
import unittest
from unittest.mock import patch

from PIL import Image

import app


class FakeOCRReader:
    def __init__(self, samples=None):
        self.samples = samples

    def readtext(self, *_args, **_kwargs):
        samples = self.samples or [
            (10, 10, "What is printed?"),
            (10, 50, "A."),
            (30, 50, "4"),
            (10, 75, "B."),
            (30, 75, "5"),
            (10, 100, "C."),
            (30, 100, "6"),
            (10, 125, "D."),
            (30, 125, "7"),
            (10, 175, "total = 0"),
            (10, 200, "for i in [1, 2, 3]:"),
            (25, 225, "total += i"),
            (10, 250, "print(total)"),
        ]
        results = []
        for left, top, text in samples:
            right = left + max(8, len(text) * 8)
            bbox = [
                [left, top],
                [right, top],
                [right, top + 16],
                [left, top + 16],
            ]
            results.append((bbox, text, 0.99))
        return results


class SubjectBUploadTests(unittest.TestCase):
    def test_uploaded_problem_image_shows_question_choices_answer_and_explanation(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (40, 40), "white").save(image_bytes, format="PNG")
        image_bytes.seek(0)

        with patch.object(app, "get_reader", return_value=FakeOCRReader()):
            response = app.app.test_client().post(
                "/subject-b",
                data={"subject_image": (image_bytes, "philnits.png")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        page = re.sub(r"\s+", " ", response.get_data(as_text=True))
        self.assertIn("What is printed?", page)
        self.assertIn("ANSWER CHOICES", page)
        self.assertIn("C — 6", page)
        self.assertIn("Tracing the Python code gives 6", page)
        self.assertIn("total += i", page)
        self.assertIn("Updates a variable", page)

    def test_uploaded_recursive_pseudocode_shows_answer_and_trace(self):
        samples = [
            (10, 10, "Examine recursion for arr = [4, 7, 2, 9, 6]:"),
            (10, 40, "function traceProc(arr: array[1..5] of integer, idx: integer, acc: integer): integer"),
            (10, 65, "if idx > 5 then"),
            (25, 90, "return acc"),
            (10, 115, "endif"),
            (10, 140, "if (arr[idx] mod 2) = 0 then"),
            (25, 165, "return traceProc(arr, idx + 1, acc + arr[idx])"),
            (10, 190, "else"),
            (25, 215, "return traceProc(arr, idx + 1, acc - 1)"),
            (10, 240, "endif"),
            (10, 265, "endfunction"),
            (10, 295, "What value is returned by traceProc(arr, 1, 0)?"),
            (10, 330, "A."),
            (35, 330, "12"),
            (10, 355, "B."),
            (35, 355, "8"),
            (10, 380, "C."),
            (35, 380, "10"),
            (10, 405, "D."),
            (35, 405, "14"),
        ]
        image_bytes = io.BytesIO()
        Image.new("RGB", (40, 40), "white").save(image_bytes, format="PNG")
        image_bytes.seek(0)

        with patch.object(app, "get_reader", return_value=FakeOCRReader(samples)):
            response = app.app.test_client().post(
                "/subject-b",
                data={"subject_image": (image_bytes, "recursive-question.png")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        page = re.sub(r"\s+", " ", response.get_data(as_text=True))
        self.assertIn("What value is returned", page)
        self.assertIn("C — 10", page)
        self.assertIn("recursive calls return 10", page)
        self.assertIn("arr[idx]=4", page)
        self.assertIn("acc=10", page)


if __name__ == "__main__":
    unittest.main()
