"""Render every dashboard page once inside a Streamlit run to catch errors.

This file is BOTH:
  * a Streamlit script rendered by tests/_render_all_pages.py via AppTest, and
  * a pytest module — `python -m pytest tests/smoke_pages.py` or
    `python tests/smoke_pages.py` runs the AppTest smoke check directly.

Run from the project root:
    python tests/smoke_pages.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def render_all_pages():
    """Streamlit-side: import app and invoke every page function."""
    import app  # noqa: F401  (import renders Home via st.navigation)

    app.page_overview()
    app.page_risk()
    app.page_comparison()
    app.page_performance()
    app.page_shap()
    app.page_lime()
    app.page_report()
    app.page_about()


# --- pytest entry point -----------------------------------------------------

def _run_app_test(script: Path, timeout: int = 600):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(script), default_timeout=timeout)
    at.run()
    return at


def test_all_pages_render_without_exceptions(tmp_path):
    """AppTest smoke test: every page renders with zero exceptions."""
    helper = tmp_path / "_render_all_pages.py"
    helper.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "sys.path.insert(0, "
        f"{str(Path(__file__).resolve().parent)!r})\n"
        "from smoke_pages import render_all_pages\n"
        "render_all_pages()\n",
        encoding="utf-8",
    )
    # smoke_pages.py lives in tests/; make it importable
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    at = _run_app_test(helper)
    errors = [e.value for e in at.exception]
    assert not errors, f"Page render exceptions: {errors}"


if __name__ == "__main__":
    # Runnable directly: python tests/smoke_pages.py
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        helper = Path(td) / "_render_all_pages.py"
        helper.write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
            "from smoke_pages import render_all_pages\n"
            "render_all_pages()\n",
            encoding="utf-8",
        )
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        at = _run_app_test(helper)
        errors = [e.value for e in at.exception]
        if errors:
            print("FAIL — page exceptions:")
            for e in errors:
                print(" -", e)
            raise SystemExit(1)
        print("OK — all pages rendered without exceptions.")
