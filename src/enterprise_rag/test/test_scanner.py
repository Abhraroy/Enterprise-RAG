import tempfile
import unittest
from pathlib import Path

from enterprise_rag.ingestion.scanner import PDFFile, scan_pdf_files


class TestScanner(unittest.TestCase):
    def test_scan_pdf_files_recursively_in_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "top.pdf").write_bytes(b"%PDF-1.4 top")
            (root / "ignore.txt").write_text("not a pdf", encoding="utf-8")
            nested = root / "dept" / "hr"
            nested.mkdir(parents=True)
            (nested / "POLICY.PDF").write_bytes(b"%PDF-1.4 nested policy")

            results = scan_pdf_files(root)

            self.assertEqual(len(results), 2)
            self.assertTrue(all(isinstance(item, PDFFile) for item in results))

            by_name = {item.file_name: item for item in results}
            self.assertIn("top.pdf", by_name)
            self.assertIn("POLICY.PDF", by_name)

            nested_pdf = by_name["POLICY.PDF"]
            self.assertEqual(nested_pdf.title, "POLICY")
            self.assertEqual(nested_pdf.relative_path, Path("dept") / "hr" / "POLICY.PDF")
            self.assertEqual(nested_pdf.size_bytes, len(b"%PDF-1.4 nested policy"))
            self.assertEqual(nested_pdf.content_type, "application/pdf")

    def test_scan_pdf_files_single_absolute_pdf_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = (Path(tmpdir) / "report.pdf").resolve()
            pdf_path.write_bytes(b"%PDF-1.4 single file")

            results = scan_pdf_files(pdf_path)

            self.assertEqual(len(results), 1)
            item = results[0]
            self.assertEqual(item.file_path, pdf_path)
            self.assertEqual(item.relative_path, Path("report.pdf"))
            self.assertEqual(item.file_name, "report.pdf")
            self.assertEqual(item.title, "report")
            self.assertEqual(item.size_bytes, len(b"%PDF-1.4 single file"))
            self.assertEqual(item.content_type, "application/pdf")

    def test_scan_pdf_files_raises_on_invalid_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist"
            with self.assertRaises(FileNotFoundError):
                scan_pdf_files(missing)

            txt_path = Path(tmpdir) / "notes.txt"
            txt_path.write_text("plain text", encoding="utf-8")
            with self.assertRaises(ValueError):
                scan_pdf_files(txt_path)


if __name__ == "__main__":
    unittest.main()
