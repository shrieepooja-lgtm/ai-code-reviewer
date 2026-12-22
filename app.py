import streamlit as st

from review_engine import inspect_code, refactor_preview, train_model
from training_data import examples


SAMPLES = {
    "Nested lookup": "def find(items, targets):\n    found = []\n    for item in items:\n        for target in targets:\n            if item == target:\n                found.append(item)\n    return found",
    "Repeated sorting": "def rank(groups, values):\n    result = []\n    for group in groups:\n        result.append(sorted(values)[0] if values else None)\n    return result",
    "Single pass": "def positive(values):\n    result = []\n    for value in values:\n        if value > 0:\n            result.append(value)\n    return result",
}


@st.cache_resource
def get_model():
    return train_model()


def load_sample():
    st.session_state["code_input"] = SAMPLES[st.session_state["sample"]]


st.set_page_config(page_title="AI Code Reviewer", page_icon="🐍", layout="wide")
st.title("AI Code Reviewer")
st.caption("Python quality analysis · Local machine learning · No API key required")
with st.sidebar:
    st.header("Review guide")
    st.write("1. Pick an example or paste Python code.\n2. Run the review.\n3. Inspect suggestions and any refactor preview.")
    st.caption("Pasted code is parsed for structure and is never executed.")

review_tab, model_tab, guide_tab = st.tabs(["Review code", "Model & data", "Project guide"])

with review_tab:
    st.write("Paste a Python function to inspect its structure and get optimization suggestions.")
    st.selectbox("Load an example", list(SAMPLES), key="sample", on_change=load_sample)
    if "code_input" not in st.session_state:
        st.session_state["code_input"] = SAMPLES["Nested lookup"]
    code = st.text_area("Python code", height=270, key="code_input")
    if st.button("Review code", type="primary"):
        if not code.strip():
            st.warning("Enter some Python code first.")
        else:
            try:
                result = inspect_code(code)
            except SyntaxError as exc:
                st.error(f"Python syntax could not be parsed (line {exc.lineno}).")
            except (ValueError, RecursionError) as exc:
                st.error(str(exc))
            else:
                score = get_model().score(result["features"])
                cols = st.columns(4)
                cols[0].metric("Review signal", f"{score:.0%}")
                cols[1].metric("Loops", result["loops"])
                cols[2].metric("Loop depth", result["depth"])
                cols[3].metric("Branches", result["branches"])
                st.caption("The signal compares structural patterns with a small synthetic training set. It is not a probability of a bug.")
                st.subheader("Suggestions")
                if not result["findings"]:
                    st.success("No nested-loop or repeated-operation patterns found by these rules.")
                for finding in result["findings"][:20]:
                    with st.expander(f"Line {finding.line} · {finding.title}", expanded=True):
                        st.write(finding.explanation)
                        st.write(finding.suggestion)
                if len(result["findings"]) > 20:
                    st.info("Showing the first 20 suggestions.")
                try:
                    preview = refactor_preview(code)
                except (ValueError, RecursionError):
                    preview = None
                if preview:
                    st.subheader("Refactor preview")
                    st.warning("Review this candidate before using it. The input must stay unchanged, and the operation must be safe to run even if the loop is empty. Formatting and comments may change.")
                    st.code(preview, language="python")

with model_tab:
    model = get_model()
    st.subheader("Training data")
    st.write("A logistic regression model learns from labelled synthetic Python examples. Whole example families are held out for testing.")
    cols = st.columns(3)
    cols[0].metric("Training examples", model.train_count)
    cols[1].metric("Held-out examples", model.test_count)
    cols[2].metric("Held-out accuracy", f"{model.test_accuracy:.0%}")
    st.caption("This small synthetic test measures the example families only. It does not establish accuracy on real projects.")
    st.dataframe(examples(), width="stretch", hide_index=True)

with guide_tab:
    st.subheader("How it works")
    st.markdown("""
1. Python's AST parser reads the structure of the snippet without running it.
2. The app counts loops, nesting, branches, repeated operations and AST nodes.
3. A locally trained logistic regression model produces a review signal.
4. Explainable rules show locations and suggestions for patterns worth checking.

Suggestions need human review. Some nested loops and repeated calls are necessary.
""")
