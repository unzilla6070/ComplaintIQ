from collections import Counter
from functools import lru_cache
from fractions import Fraction


TRAINING_TOKENS = ["The", "dog", "barks"]
TRAINING_TAGS = ["DT", "NN", "VBZ"]

HMM_EXAMPLES = (
    {
        "id": "question_1",
        "title": "Question 1 — They can play cricket",
        "tokens": ["They", "can", "play", "cricket"],
        "states": ["N", "MD", "V", "P", "DET", "IN"],
        "sentences": [
            (["John", "can", "play", "cricket"], ["N", "MD", "V", "N"]),
            (["She", "can", "cook", "food"], ["P", "MD", "V", "N"]),
            (["They", "saw", "a", "can"], ["P", "V", "DET", "N"]),
            (["I", "will", "can", "the", "soup"], ["P", "MD", "V", "DET", "N"]),
            (["The", "can", "is", "on", "the", "table"], ["DET", "N", "V", "IN", "DET", "N"]),
        ],
        "pdf_known_ways": "1 × 3 × 1 × 1 = 3",
        "step4_tags": ["P", "MD / N / V", "V", "N"],
        "pdf_note": "The word “can” is seen as a noun, modal verb, and verb.",
    },
    {
        "id": "question_2",
        "title": "Question 2 — They can play cricket (unseen word)",
        "tokens": ["They", "can", "play", "cricket"],
        "states": ["P", "MD", "V", "N", "DET"],
        "sentences": [
            (["They", "can", "play", "games"], ["P", "MD", "V", "N"]),
            (["The", "can", "fell"], ["DET", "N", "V"]),
            (["We", "can", "cook", "food"], ["P", "MD", "V", "N"]),
            (["A", "can", "fell"], ["DET", "N", "V"]),
        ],
        "pdf_known_ways": "1 × 2 × 1 = 2 known-word paths",
        "step4_tags": ["P", "MD / N", "V", "not in corpus"],
        "pdf_note": (
            "“Cricket” is out of vocabulary. The PDF assigns its zero emission "
            "probability 1/1000 for each tag, then lets transitions decide."
        ),
    },
    {
        "id": "question_3",
        "title": "Question 3 — The boy watches birds",
        "tokens": ["The", "boy", "watches", "birds"],
        "states": ["P", "V", "N", "DET"],
        "sentences": [
            (["I", "watch", "birds"], ["P", "V", "N"]),
            (["The", "watch", "fell"], ["DET", "N", "V"]),
            (["They", "play", "games"], ["P", "V", "N"]),
            (["A", "boy", "watches", "TV"], ["DET", "N", "V", "N"]),
        ],
        "pdf_known_ways": "1 × 1 × 1 × 1 = 1 listed path",
        "step4_tags": ["DET", "N", "V / N (checked)", "N"],
        "pdf_note": (
            "The PDF also checks “watches” as a noun because “watch” is "
            "ambiguous in the training corpus."
        ),
    },
)


def emission_counts(tokens, tags):
    counts = {}
    for tag in sorted(set(tags)):
        counts[tag] = Counter()
    for token, tag in zip(tokens, tags):
        counts[tag][token] += 1
    return counts


def emission_probabilities(tokens, tags):
    counts = emission_counts(tokens, tags)
    token_totals = {tag: sum(counter.values()) for tag, counter in counts.items()}
    emission = {}
    for tag, counter in counts.items():
        emission[tag] = {
            token: counter[token] / token_totals[tag]
            for token in sorted(set(tokens))
            if token in counter
        }
    return emission


def transition_probabilities(tags):
    tags = ["START"] + list(tags)
    transitions = {tag: Counter() for tag in sorted(set(tags))}
    for a, b in zip(tags, tags[1:]):
        transitions[a][b] += 1
    result = {}
    for source, counter in transitions.items():
        total = sum(counter.values())
        result[source] = {target: count / total for target, count in counter.items()} if total else {}
    return result


def viterbi(tokens, states, start_probabilities, emission, transition):
    @lru_cache(maxsize=None)
    def start(state):
        return float(start_probabilities.get(state, 0.0))

    scores = {state: start(state) * emission.get(state, {}).get(tokens[0], 0.0) for state in states}
    paths = {state: [state] for state in states}
    steps = [{state: scores[state] for state in states}]
    backpointers = []
    for token in tokens[1:]:
        new_scores = {}
        new_paths = {}
        step_backpointers = {}
        for state in states:
            candidates = [
                (scores[previous] * transition.get(previous, {}).get(state, 0.0), previous)
                for previous in states
            ]
            if candidates:
                value, previous = max(candidates, key=lambda item: item[0])
            else:
                value, previous = 0.0, states[0]
            value *= emission.get(state, {}).get(token, 0.0)
            new_scores[state] = value
            new_paths[state] = paths[previous] + [state]
            step_backpointers[state] = previous
        scores = new_scores
        paths = new_paths
        steps.append({state: scores[state] for state in states})
        backpointers.append(step_backpointers)
    final_state = max(states, key=lambda state: scores[state])
    return paths[final_state], scores[final_state], steps


def build_hmm_model(sentences, states):
    emission_counts = {state: Counter() for state in states}
    transition_counts = {state: Counter() for state in ["<S>", *states]}
    vocabulary = []

    for tokens, tags in sentences:
        if len(tokens) != len(tags):
            raise ValueError("Every training token needs exactly one POS tag.")
        previous = "<S>"
        for token, tag in zip(tokens, tags):
            if tag not in emission_counts:
                raise ValueError(f"Training data contains unknown POS tag: {tag}")
            word = token.lower()
            if not any(word == known for known in vocabulary):
                vocabulary.append(word)
            emission_counts[tag][word] += 1
            transition_counts[previous][tag] += 1
            previous = tag
        transition_counts[previous]["<E>"] += 1

    emissions = {}
    for state in states:
        denominator = sum(emission_counts[state].values())
        emissions[state] = {
            word: Fraction(emission_counts[state][word], denominator)
            for word in vocabulary
            if emission_counts[state][word]
        }

    transitions = {}
    for previous, counts in transition_counts.items():
        denominator = sum(counts.values())
        transitions[previous] = {
            next_state: Fraction(count, denominator)
            for next_state, count in counts.items()
        } if denominator else {}

    return {
        "emission_counts": emission_counts,
        "transition_counts": transition_counts,
        "emissions": emissions,
        "transitions": transitions,
        "vocabulary": vocabulary,
        "tag_counts": {
            state: sum(emission_counts[state].values()) for state in states
        },
    }


def viterbi_with_trace(tokens, states, emissions, transitions):
    if not tokens:
        raise ValueError("The Viterbi sentence must contain at least one word.")

    zero_probability = Fraction(1, 1000)
    previous_scores = {"<S>": Fraction(1)}
    previous_paths = {"<S>": []}
    previous_states = ["<S>"]
    steps = []
    trace = []

    for position, token in enumerate(tokens, start=1):
        word = token.lower()
        scores = {}
        paths = {}
        step = {}
        for state in states:
            emission_probability = emissions.get(state, {}).get(word, Fraction(0))
            used_emission = emission_probability or zero_probability
            candidates = []
            for previous in previous_states:
                transition_probability = (
                    transitions.get(previous, {}).get(state, Fraction(0))
                )
                used_transition = transition_probability or zero_probability
                prior = previous_scores[previous]
                score = prior * used_transition * used_emission
                candidates.append(
                    (score, previous, transition_probability, used_transition, prior)
                )
            score, previous, transition_probability, used_transition, prior = max(
                candidates, key=lambda candidate: candidate[0]
            )
            scores[state] = score
            paths[state] = previous_paths[previous] + [state]
            step[state] = score
            trace.append(
                {
                    "Position": position,
                    "Word": token,
                    "Candidate tag": state,
                    "Best previous tag": previous,
                    "P(word | tag)": emission_probability,
                    "Emission used": used_emission,
                    "P(tag | previous)": transition_probability,
                    "Transition used": used_transition,
                    "Previous best score": prior,
                    "Step probability": used_emission * used_transition,
                    "Cumulative score": score,
                }
            )
        steps.append(step)
        previous_scores = scores
        previous_paths = paths
        previous_states = states

    final_state = max(states, key=lambda state: previous_scores[state])
    return previous_paths[final_state], previous_scores[final_state], steps, trace
