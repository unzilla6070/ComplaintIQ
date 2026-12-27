from fractions import Fraction

import pandas as pd
import streamlit as st

from hmm import HMM_EXAMPLES, build_hmm_model, viterbi_with_trace


st.title("Assignment HMM: five-step POS tagging", icon=":material/account_tree:")
st.caption(
    "Worked examples follow the uploaded “Assignment 2 – Part 3 Hidden Markov "
    "Model (Solved).pdf”. This educational POS model is separate from complaint classification."
)

example_by_id = {example["id"]: example for example in HMM_EXAMPLES}
example_id = st.selectbox(
    "Solved assignment example",
    list(example_by_id),
    format_func=lambda value: example_by_id[value]["title"],
    key="hmm_example",
)
example = example_by_id[example_id]
states = example["states"]
model = build_hmm_model(example["sentences"], states)
tokens = example["tokens"]

tabs = st.tabs(
    [
        "1. Training corpus",
        "2. Emission matrix",
        "3. Transition matrix",
        "4. Test sentence",
        "5. Viterbi",
    ]
)

with tabs[0]:
    st.subheader("Training corpus and tag counts")
    corpus = pd.DataFrame(
        {
            "Sentence": [
                "<S> " + " ".join(words) + " <E>"
                for words, _ in example["sentences"]
            ],
            "Correct POS tags": [
                " ".join(tags) for _, tags in example["sentences"]
            ],
        }
    )
    st.dataframe(
        corpus,
        hide_index=True,
        alt="Training sentences and their correct POS tag sequences",
    )
    tag_counts = pd.DataFrame(
        {
            "POS tag": states,
            "Count": [model["tag_counts"][state] for state in states],
        }
    )
    st.dataframe(
        tag_counts,
        hide_index=True,
        alt="Count of each POS tag in the assignment training corpus",
    )
    st.caption(f"Total tagged words: {sum(model['tag_counts'].values())}.")

with tabs[1]:
    st.subheader("Emission probability matrix")
    emission_rows = [
        {
            "Word": word,
            **{
                state: str(model["emissions"][state].get(word, Fraction(0)))
                for state in states
            },
        }
        for word in model["vocabulary"]
    ]
    emission_rows.append(
        {
            "Word": "Σ (tag counts)",
            **{
                state: str(model["tag_counts"][state]) for state in states
            },
        }
    )
    st.dataframe(
        pd.DataFrame(emission_rows).set_index("Word"),
        alt="Exact word-given-tag probabilities from the assignment",
    )
    st.caption("P(word | tag) = count(tag, word) / count(tag).")

with tabs[2]:
    st.subheader("State transition probability matrix")
    transition_rows = []
    row_labels = ["<S>", *states]
    columns = [*states, "<E>"]
    for previous in row_labels:
        transition_rows.append(
            {
                next_state: str(
                    model["transitions"].get(previous, {}).get(
                        next_state, Fraction(0)
                    )
                )
                for next_state in columns
            }
        )
    st.dataframe(
        pd.DataFrame(transition_rows, index=row_labels, columns=columns),
        alt="Exact POS state transitions, including sentence start and end",
    )
    st.caption(
        "P(next tag | previous tag) = transition count / outgoing count. "
        "Rows are previous states; columns include the sentence-end state <E>."
    )

with tabs[3]:
    st.subheader("Test sentence and possible POS tags")
    st.code("<S> " + " ".join(tokens) + " <E>")
    step4 = pd.DataFrame(
        {
            "Word": tokens,
            "PDF Step 4 tags": example["step4_tags"],
        }
    )
    st.dataframe(
        step4,
        hide_index=True,
        alt="Words and possible POS tags listed in the assignment",
    )
    st.metric("Possible tags for each word", example["pdf_known_ways"])
    if example_id == "question_2":
        st.caption(
            "The PDF counts the known-word paths as 2. Expanding the unseen "
            "“cricket” to all five tags gives 10 complete candidate sequences."
        )
    st.info(example["pdf_note"], icon=":material/info:")

with tabs[4]:
    st.subheader("Viterbi calculations, word by word")
    path, probability, steps, trace = viterbi_with_trace(
        tokens,
        states,
        model["emissions"],
        model["transitions"],
    )
    result = pd.DataFrame({"Word": tokens, "Viterbi POS tag": path})
    st.dataframe(
        result,
        hide_index=True,
        alt="Most likely POS tag for each word in the assignment sentence",
    )
    st.metric(
        "Final best-path probability",
        f"{float(probability):.8f}",
        help=f"Exact fraction: {probability}",
    )
    st.caption("Exact fraction: " + str(probability))
    st.markdown("**Best score at each word**")
    best_steps = []
    for position, (token, state_scores) in enumerate(zip(tokens, steps), start=1):
        best_state = max(states, key=lambda state: state_scores[state])
        best_steps.append(
            {
                "Position": position,
                "Word": token,
                "Best tag": best_state,
                "Cumulative probability": str(state_scores[best_state]),
            }
        )
    st.dataframe(
        pd.DataFrame(best_steps),
        hide_index=True,
        alt="Highest cumulative Viterbi score after each word",
    )
    trace_frame = pd.DataFrame(
        [
            {
                key: str(value) if isinstance(value, Fraction) else value
                for key, value in row.items()
            }
            for row in trace
        ]
    )
    st.dataframe(
        trace_frame,
        hide_index=True,
        alt="Viterbi emissions, transitions, previous scores, and candidate path scores",
    )
    st.info(
        "As specified in the PDF, every zero emission or transition used by "
        "Viterbi is replaced with 1/1000. The example's final path score stops "
        "at the last observed word; the <E> probabilities remain visible in "
        "the transition matrix.",
        icon=":material/info:",
    )
