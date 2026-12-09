
#!/usr/bin/env python3
"""
Assignment 3 -- Web-attack payload detector (Streamlit app)


Loads my fine-tuned model from my Hugging Face Hub repo and classifies pasted
HTTP request / query string / URL path / log-like text as Benign or Payload
(web attack), with a confidence percentage.


Safety: teaching prototype only -- not a production security control.
"""


import streamlit as st
from transformers import AutoTokenizer, pipeline


PATCH = "Patch v1"
STUDENT_ID = "21412593"                       
HUB_MODEL_ID = "bhsum/web-attack-bert-small"  
MAX_LENGTH = 128          # same max length as in fine-tuning
MAX_INPUT_CHARS = 5000    # longer input is cut (from the start) before classifying
PREVIEW_CHARS = 200       # how much of the input to echo back on screen
LABEL_INFO = {
    "Payload": {"display": "Payload (web attack)", "advice": "Looks like an attack. Review or block."},
    "Benign": {"display": "Benign", "advice": "Looks like a normal request."},
}
EXAMPLES = {
    "SQL injection": "GET /search?query=456') AND 8379=(SELECT COUNT(*) FROM users) AND ('a' LIKE 'a",
    "XSS": "GET /comment?text=<script>alert(document.cookie)</script> HTTP/1.1",
    "Path traversal": "GET /download?file=../../../../etc/passwd HTTP/1.1",
    "Normal request": "GET /products/shoes?colour=black&size=42 HTTP/1.1",
}
NOTE = "Teaching prototype only -- not a production security control."



def get_token():
    """
    Read HF_TOKEN from Streamlit secrets, if one is set.


    Returns:
        str or None: the token, or None when no secret is configured
        (fine for a public Hub repo).
    """
    try:
        return st.secrets.get("HF_TOKEN")
    except Exception:
        return None



@st.cache_resource
def load_classifier(model_id):
    """
    Load the fine-tuned model from the Hub as a CPU text-classification pipeline.


    Parameters:
        model_id (str): Hugging Face Hub repo id of the fine-tuned model.


    Returns:
        transformers.Pipeline: the classifier, cached so it loads only once.
    """
    token = get_token()
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    # Same as training: keep the END of long requests, where the payload sits.
    tokenizer.truncation_side = "left"
    return pipeline(
        "text-classification",
        model=model_id,
        tokenizer=tokenizer,
        device="cpu",
        token=token,
        model_kwargs={"low_cpu_mem_usage": False},
    )



def check_input(text):
    """
    Validate and tidy the pasted text.


    Parameters:
        text (str): raw text from the text box.


    Returns:
        dict: {"text": cleaned text or "", "error": message or None,
               "warning": message or None}
    """
    cleaned = text.strip()
    if not cleaned:
        return {"text": "", "error": "Please paste a request or log line first.", "warning": None}
    if len(cleaned) > MAX_INPUT_CHARS:
        return {
            "text": cleaned[-MAX_INPUT_CHARS:],
            "error": None,
            "warning": (f"Input is {len(cleaned):,} characters; only the last "
                        f"{MAX_INPUT_CHARS:,} were classified."),
        }
    return {"text": cleaned, "error": None, "warning": None}



def classify(classifier, text):
    """
    Run the model on one piece of text.


    Parameters:
        classifier (transformers.Pipeline): the loaded classifier.
        text (str): cleaned input text.


    Returns:
        dict: {"label": "Benign" or "Payload", "confidence": float between 0 and 1}
    """
    result = classifier(text, truncation=True, max_length=MAX_LENGTH)[0]
    return {"label": result["label"], "confidence": float(result["score"])}



def shorten(text, limit=PREVIEW_CHARS):
    """
    Shorten long text for display.


    Parameters:
        text (str): text to show.
        limit (int): maximum number of characters to keep.


    Returns:
        str: the text, cut with "..." if longer than limit.
    """
    return text if len(text) <= limit else text[:limit] + "..."



def show_result(prediction, text):
    """
    Show the label, confidence percentage and a short note on screen.


    Parameters:
        prediction (dict): output of classify().
        text (str): the text that was classified.


    Returns:
        None
    """
    info = LABEL_INFO.get(prediction["label"], {"display": prediction["label"], "advice": ""})
    confidence_pct = f"{prediction['confidence'] * 100:.1f}%"
    col_label, col_conf = st.columns(2)
    col_label.metric("Prediction", info["display"])
    col_conf.metric("Confidence", confidence_pct)
    if prediction["label"] == "Payload":
        st.error(info["advice"])
    else:
        st.success(info["advice"])
    st.caption(f"Input checked: {shorten(text)}")
    print(f"{PATCH} | {info['display']:<22} | {confidence_pct:>6} | {shorten(text, 60)}")



def main():
    """
    Build the Streamlit page: header, input box, examples and result.


    Returns:
        None
    """
    print(f"{PATCH} -- web-attack detector app started")
    st.set_page_config(page_title="Web-Attack Detector", page_icon=None)
    st.title("Web-Attack Payload Detector")
    st.write(f"Student ID: **{STUDENT_ID}**")
    st.warning(NOTE)
    st.caption(f"Model: {HUB_MODEL_ID}  |  {PATCH}")


    try:
        classifier = load_classifier(HUB_MODEL_ID)
    except Exception as err:
        st.error(f"Could not load the model from the Hub ({HUB_MODEL_ID}). Check the repo id "
                 f"and HF_TOKEN secret. Details: {err}")
        print(f"{PATCH} -- model load failed: {err}")
        return


    example = st.selectbox("Try an example (optional)", ["(none)"] + list(EXAMPLES))
    default_text = EXAMPLES.get(example, "")
    text = st.text_area(
        "Paste an HTTP request, query string, URL path or log line:",
        value=default_text,
        height=180,
    )


    if st.button("Classify"):
        checked = check_input(text)
        if checked["error"]:
            st.info(checked["error"])
            return
        if checked["warning"]:
            st.warning(checked["warning"])
        try:
            prediction = classify(classifier, checked["text"])
        except Exception as err:
            st.error(f"The model could not classify this input. Details: {err}")
            print(f"{PATCH} -- classification failed: {err}")
            return
        show_result(prediction, checked["text"])



if __name__ == "__main__":
    main()