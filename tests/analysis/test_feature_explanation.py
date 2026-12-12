from collections.abc import Sequence

import pytest

from sae_lens.analysis import ActivationExample, explain_feature, token_change
from sae_lens.analysis.feature_explanation import (
    ExplanationGenerator,
    ExplanationScorer,
)
from sae_lens.analysis.neuronpedia_integration import (
    NeuronpediaActivation,
    NeuronpediaFeature,
    explain_neuronpedia_feature,
)


def _examples() -> list[ActivationExample]:
    return [
        ActivationExample(tokens=["The", "date", "was"], values=[0.0, 3.2, 1.1]),
        ActivationExample(tokens=["on", "Tuesday", "again"], values=[0.4, 2.7, 0.9]),
    ]


def _scripted_explainer(
    texts: list[str], scores: list[float]
) -> tuple[
    ExplanationGenerator,
    ExplanationScorer,
    list[tuple[list[ActivationExample], str | None, float | None]],
    list[tuple[str, list[ActivationExample]]],
]:
    generate_args: list[tuple[list[ActivationExample], str | None, float | None]] = []
    score_args: list[tuple[str, list[ActivationExample]]] = []

    def generate(
        examples: Sequence[ActivationExample],
        previous: str | None,
        previous_score: float | None,
    ) -> str:
        generate_args.append((list(examples), previous, previous_score))
        return texts[len(generate_args) - 1]

    def score(explanation: str, examples: Sequence[ActivationExample]) -> float:
        score_args.append((explanation, list(examples)))
        return scores[len(score_args) - 1]

    return generate, score, generate_args, score_args


def test_token_change_is_zero_for_equivalent_texts():
    assert token_change("fires on dates", "fires on dates") == 0.0
    assert (
        token_change("The feature fires on dates", "the feature fires on DATES") == 0.0
    )


def test_token_change_is_one_for_disjoint_content():
    assert token_change("calendar dates", "molecular bonds") == 1.0


def test_token_change_counts_partial_overlap():
    assert token_change("fires dates", "fires years") == pytest.approx(2 / 3)


def test_score_stagnation_handoff_stops_before_the_full_budget():
    texts = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "theta",
        "iota",
        "kappa",
    ]
    scores = [0.30, 0.60, 0.62, 0.63, 0.63, 0.63, 0.63, 0.63, 0.63, 0.63]

    early_generate, early_score, _, _ = _scripted_explainer(texts, scores)
    early = explain_feature(
        _examples(),
        early_generate,
        early_score,
        max_rounds=10,
        patience=2,
        min_score_improvement=0.05,
    )

    fixed_generate, fixed_score, _, _ = _scripted_explainer(texts, scores)
    fixed = explain_feature(
        _examples(),
        fixed_generate,
        fixed_score,
        max_rounds=10,
        patience=20,
        min_score_improvement=0.05,
    )

    assert early.stop_reason == "score_stagnation"
    assert early.rounds == 4
    assert early.rounds < fixed.rounds
    assert fixed.rounds == 10
    assert fixed.stop_reason == "max_rounds"
    # Quality is maintained while the round (token) budget shrinks.
    assert early.explanation == fixed.explanation == "delta"
    assert early.score == pytest.approx(fixed.score)
    assert early.score == pytest.approx(0.63)
    # The explanation text was still churning at handoff, so the
    # output-side evidence does not corroborate the stop.
    assert early.token_change == 1.0
    assert early.verified is False


def test_best_explanation_survives_a_worse_late_candidate():
    texts = ["one", "two", "three", "four", "five", "six", "seven"]
    scores = [0.5, 0.9, 0.4, 0.35, 0.3, 0.2, 0.1]
    generate, score, _, _ = _scripted_explainer(texts, scores)

    outcome = explain_feature(
        _examples(),
        generate,
        score,
        max_rounds=10,
        patience=2,
        min_score_improvement=0.05,
    )

    assert outcome.explanation == "two"
    assert outcome.score == pytest.approx(0.9)
    assert outcome.rounds == 4
    assert outcome.stop_reason == "score_stagnation"


def test_settled_text_stops_the_loop_even_while_scores_improve():
    texts = ["stable hypothesis words"] * 7
    scores = [0.10, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    generate, score, _, _ = _scripted_explainer(texts, scores)

    outcome = explain_feature(
        _examples(),
        generate,
        score,
        max_rounds=10,
        patience=2,
        min_score_improvement=0.05,
    )

    assert outcome.stop_reason == "token_stagnation"
    assert outcome.rounds == 3
    assert outcome.score == pytest.approx(0.60)
    assert outcome.explanation == "stable hypothesis words"
    assert outcome.token_change == 0.0
    assert outcome.verified is True


def test_single_round_run_reports_no_refinement_evidence():
    generate, score, _, _ = _scripted_explainer(["only hypothesis"], [0.7])

    outcome = explain_feature(_examples(), generate, score, max_rounds=1)

    assert outcome.rounds == 1
    assert outcome.stop_reason == "max_rounds"
    assert outcome.explanation == "only hypothesis"
    assert outcome.score == pytest.approx(0.7)
    assert outcome.token_change == 0.0
    assert outcome.verified is False


def test_generator_receives_examples_then_best_hypothesis_and_score():
    texts = ["first", "second", "third"]
    scores = [0.2, 0.8, 0.3]
    generate, score, generate_args, _ = _scripted_explainer(texts, scores)
    examples = _examples()

    outcome = explain_feature(_examples(), generate, score, max_rounds=3, patience=5)

    assert outcome.rounds == 3
    assert generate_args[0] == (examples, None, None)
    assert generate_args[1] == (examples, "first", 0.2)
    assert generate_args[2] == (examples, "second", 0.8)


def test_explain_neuronpedia_feature_populates_autointerp_fields():
    feature = NeuronpediaFeature(
        modelId="gpt2-small",
        layer=0,
        dataset="res-jb",
        feature=7,
        activations=[
            NeuronpediaActivation(
                id="0", tokens=["The", "date", "was"], act_values=[0.0, 3.2, 1.1]
            ),
            NeuronpediaActivation(
                id="1", tokens=["on", "Tuesday", "again"], act_values=[0.4, 2.7, 0.9]
            ),
        ],
    )
    generate, score, generate_args, _ = _scripted_explainer(
        ["generic", "calendar dates", "calendar dates", "calendar dates"],
        [0.2, 0.9, 0.9, 0.9],
    )

    outcome = explain_neuronpedia_feature(
        feature, generate, score, max_rounds=5, patience=2
    )

    assert feature.autointerp_explanation == "calendar dates"
    assert feature.autointerp_explanation_score == pytest.approx(0.9)
    assert outcome.explanation == "calendar dates"
    assert outcome.score == pytest.approx(0.9)
    assert outcome.stop_reason == "score_stagnation"
    assert outcome.rounds == 4
    # Neuronpedia activations are passed through as token/value examples.
    assert generate_args[0][0] == _examples()


def test_explain_neuronpedia_feature_requires_activations():
    feature = NeuronpediaFeature(
        modelId="gpt2-small", layer=0, dataset="res-jb", feature=7, activations=None
    )
    generate, score, _, _ = _scripted_explainer(["unused"], [0.5])

    with pytest.raises(ValueError):
        explain_neuronpedia_feature(feature, generate, score)
