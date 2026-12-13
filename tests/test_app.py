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
    """App after loading a real example, which is predicted straight away."""
    at = new_app()
    at.button(key="load_sample").click().run()
    assert not at.exception
    assert not at.error
    return at


def all_text(at: AppTest) -> str:
    return "\n".join(e.value for e in list(at.markdown) + list(at.caption))


def test_app_starts():
    at = new_app()
    assert at.button(key="predict")
    assert at.number_input(key="num_imgs").label == "Images"
    assert at.pills(key="channel")
    assert "Prediction: " in all_text(at)  # the first visit already shows a typical article


def test_every_feature_has_an_input():
    at = new_app()
    keys = {w.key for w in list(at.number_input) + list(at.pills) + list(at.slider)}
    assert set(common.feature_columns(common.load_clean())) == keys


def test_sample_article_prediction_and_diagnostics():
    at = predicted_app()
    text = all_text(at)
    for expected in ["Prediction: ", "probability of 1,400+ shares", "Popular ", "Not popular ",
                     "Fidelity R² (weighted)", "Black-box prediction", "Surrogate prediction",
                     "Baseline (expected value)", "Reconstructed output", "Absolute error",
                     "Scale: probability of", "Top-3 agreement", "Directional agreement",
                     "in probability: ", "Limitations"]:
        assert expected in text, expected


def test_predict_button_updates_the_answer():
    at = new_app()
    before = all_text(at)
    at.pills(key="weekday").set_value("saturday").run()
    at.button(key="predict").click().run()
    assert not at.exception and not at.info
    assert all_text(at) != before


def test_results_persist_after_rerun_and_flag_changed_inputs():
    at = predicted_app()
    at.run()  # an unrelated rerun
    assert "Prediction: " in all_text(at)
    assert not at.info

    at.number_input(key="num_imgs").set_value(at.number_input(key="num_imgs").value + 1).run()
    assert "Prediction: " in all_text(at)
    assert any("inputs have changed" in i.value for i in at.info)


def test_buttons_show_readable_names_but_store_raw_codes():
    at = new_app()
    section = at.pills(key="channel")
    assert "Business" in section.options and "bus" not in section.options
    section.set_value("tech").run()
    assert not at.exception
    assert at.session_state["channel"] == "tech"


def test_out_of_range_input_shows_error_and_no_prediction():
    at = new_app()
    at.number_input(key="num_imgs").set_value(100000).run()
    at.button(key="predict").click().run()
    assert not at.exception
    assert any(e.value.startswith("Images:") for e in at.error)
    assert "Prediction: " not in all_text(at)

    at.number_input(key="num_imgs").set_value(3).run()  # corrected: the error goes away
    assert not at.error
    assert at.info
