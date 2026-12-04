"""The Streamlit app runs, predicts on a sample article and rejects bad input."""

from streamlit.testing.v1 import AppTest

import common

APP = str(common.ROOT / "app.py")


def new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [m.label for m in at.metric] + [str(m.value) for m in at.metric]
    parts += [h.value for h in at.header] + [c.value for c in at.caption] + [w.value for w in at.warning]
    return "\n".join(parts)


def test_app_starts():
    at = new_app()
    assert at.button(key="predict")
    assert at.number_input(key="num_imgs")
    assert at.selectbox(key="channel")


def test_sample_article_prediction_and_diagnostics():
    at = new_app()
    at.button(key="load_sample").click().run()
    at.button(key="predict").click().run()
    assert not at.exception
    assert not at.error
    text = all_text(at)
    for expected in ["Predicted class", "P(popular)", "P(not popular)",
                     "Fidelity R² (weighted)", "Black-box probability", "Surrogate prediction",
                     "Baseline (expected value)", "Reconstructed output", "|Error|",
                     "Scale: probability of 'popular'", "Top-3 agreement", "Directional agreement",
                     "Limitations"]:
        assert expected in text, expected


def test_out_of_range_input_shows_error_and_no_prediction():
    at = new_app()
    at.number_input(key="num_imgs").set_value(100000).run()
    at.button(key="predict").click().run()
    assert not at.exception
    assert any("num_imgs" in e.value for e in at.error)
    assert "Predicted class" not in all_text(at)
