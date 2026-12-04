"""The Streamlit app runs, predicts on a sample article and rejects bad input."""

from streamlit.testing.v1 import AppTest

import common

APP = str(common.ROOT / "app.py")


def new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def predicted_app() -> AppTest:
    """App after loading a sample article and pressing Predict."""
    at = new_app()
    at.button(key="load_sample").click().run()
    at.button(key="predict").click().run()
    assert not at.exception
    assert not at.error
    return at


def all_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [m.label for m in at.metric] + [str(m.value) for m in at.metric]
    parts += [h.value for h in at.header] + [c.value for c in at.caption] + [w.value for w in at.warning]
    parts += [s.value for s in at.success]
    return "\n".join(parts)


def test_app_starts():
    at = new_app()
    assert at.button(key="predict")
    assert at.number_input(key="num_imgs").label == "Images"
    assert at.selectbox(key="channel")


def test_sample_article_prediction_and_diagnostics():
    at = predicted_app()
    text = all_text(at)
    assert any(e.value in ("Prediction: **Popular**", "Prediction: **Not popular**")
               for e in list(at.success) + list(at.warning))
    for expected in ["Prediction: ", "P(popular)", "P(not popular)",
                     "Fidelity R² (weighted)", "Black-box probability", "Surrogate prediction",
                     "Baseline (expected value)", "Reconstructed output", "|Error|",
                     "Scale: probability of 'popular'", "Top-3 agreement", "Directional agreement",
                     "Limitations"]:
        assert expected in text, expected


def test_results_persist_after_rerun_and_flag_changed_inputs():
    at = predicted_app()
    at.run()  # an unrelated rerun
    assert "Prediction: " in all_text(at)
    assert not at.info

    at.number_input(key="num_imgs").set_value(at.number_input(key="num_imgs").value + 1).run()
    assert "Prediction: " in all_text(at)
    assert any("inputs have changed" in i.value for i in at.info)


def test_selectbox_shows_readable_names_but_stores_raw_codes():
    at = new_app()
    box = at.selectbox(key="channel")
    assert "Business" in box.options and "bus" not in box.options
    box.set_value("tech").run()
    assert not at.exception
    assert at.selectbox(key="channel").value == "tech"
    assert at.session_state["channel"] == "tech"


def test_out_of_range_input_shows_error_and_no_prediction():
    at = new_app()
    at.number_input(key="num_imgs").set_value(100000).run()
    at.button(key="predict").click().run()
    assert not at.exception
    assert any(e.value.startswith("Images:") for e in at.error)
    assert "Prediction: " not in all_text(at)
