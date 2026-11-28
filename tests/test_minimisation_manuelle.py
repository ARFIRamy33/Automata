"""Minimisation puis export Graphviz (ignoré si Graphviz n'est pas installé)."""

import shutil

import pytest

from automata_extensions.fa.dfa import ExtendedDFA


@pytest.mark.skipif(shutil.which("dot") is None, reason="Graphviz (dot) non installé")
def test_minimisation_avec_graphviz(tmp_path):
    automate = ExtendedDFA(
        states={"A", "B", "C", "D", "E"},
        input_symbols={"a", "b"},
        transitions={
            "A": {"a": "B", "b": "D"},
            "B": {"a": "C", "b": "E"},
            "C": {"a": "C", "b": "E"},
            "D": {"a": "E", "b": "C"},
            "E": {"a": "E", "b": "C"},
        },
        initial_state="A",
        final_states={"C", "E"},
        allow_partial=False,
    )

    # les fichiers sont écrits dans un dossier temporaire de pytest
    automate.svg(tmp_path / "automate_initial.svg")
    automate_minimal = automate.minimize()
    automate_minimal.svg(tmp_path / "automate_minimise.svg")

    assert (tmp_path / "automate_minimise.svg").stat().st_size > 0
    assert len(automate_minimal.states) == 3
    assert automate_minimal.is_minimal()
