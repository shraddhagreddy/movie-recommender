"""Run the Streamlit app headless and fail if any page raises an error.

    python tools/app_smoke.py

Uses Streamlit's built-in AppTest, so no browser is needed. It loads the app
(which trains the three models), then switches the sidebar to each model.
"""
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("../app.py", default_timeout=600).run()
assert not at.exception, at.exception

models = at.sidebar.radio[0].options
print("Models in the sidebar:", models)
for name in models:
    at.sidebar.radio[0].set_value(name).run()
    assert not at.exception, f"{name}: {at.exception}"
    html = " ".join(m.value for m in at.markdown)
    assert "Top 10 picks" in html, f"{name}: no recommendations shown"
    print(f"  {name}: recommendations render")
print("App OK")
