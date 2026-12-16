"""Render every dashboard page once inside a Streamlit run to catch errors."""
import app  # noqa: F401  (import triggers navigation/home render)

app.page_overview()
app.page_risk()
app.page_comparison()
app.page_performance()
app.page_shap()
app.page_lime()
app.page_report()
app.page_about()
