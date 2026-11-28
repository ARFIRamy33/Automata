"""Charge les exemples de la documentation, les exécute et vérifie la couverture.

Usage (depuis la racine du projet) : python docs/source/run_examples.py
"""
from __future__ import annotations

import importlib
import inspect
import os
import pkgutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

PREAMBLES = {
    "DFA": '''from automata_extensions.fa import ExtendedDFA

# mots sur {a, b} qui finissent par "ab" ; q3 est inaccessible
dfa = ExtendedDFA(
    states={"q0", "q1", "q2", "q3"}, input_symbols={"a", "b"},
    transitions={"q0": {"a": "q1", "b": "q0"}, "q1": {"a": "q1", "b": "q2"},
                 "q2": {"a": "q1", "b": "q0"}, "q3": {"a": "q3", "b": "q3"}},
    initial_state="q0", final_states={"q2"})''',
    "PARTIAL": '''from automata_extensions.fa import ExtendedDFA

# DFA partiel : a b*
partial = ExtendedDFA(
    states={"p0", "p1"}, input_symbols={"a", "b"},
    transitions={"p0": {"a": "p1"}, "p1": {"b": "p1"}},
    initial_state="p0", final_states={"p1"}, allow_partial=True)''',
    "EVEN": '''from automata_extensions.fa import ExtendedDFA

# nombre pair de "a"
even = ExtendedDFA(
    states={"pair", "impair"}, input_symbols={"a", "b"},
    transitions={"pair": {"a": "impair", "b": "pair"},
                 "impair": {"a": "pair", "b": "impair"}},
    initial_state="pair", final_states={"pair"})''',
    "ALL": '''from automata_extensions.fa import ExtendedDFA

# tous les mots sur {a, b}
everything = ExtendedDFA(
    states={0}, input_symbols={"a", "b"}, transitions={0: {"a": 0, "b": 0}},
    initial_state=0, final_states={0})''',
    "NFA": '''from automata_extensions.fa import ExtendedNFA

# a* b, avec une transition epsilon (clé "")
nfa = ExtendedNFA(
    states={0, 1, 2}, input_symbols={"a", "b"},
    transitions={0: {"a": {0}, "": {1}}, 1: {"b": {2}}, 2: {}},
    initial_state=0, final_states={2})''',
    "SYS": '''from automata_extensions.regex import EquationSystem, Regex

# X = aX | bY   et   Y = ε
system = EquationSystem.build(
    ["X", "Y"],
    coefficients={("X", "X"): Regex.parse("a"), ("X", "Y"): Regex.parse("b")},
    constants={"Y": Regex.parse("ε")})''',
    "G": '''from automata_extensions.grammar import RegularGrammar

g = RegularGrammar.from_rules("S", {"S": ["aS", "b"]})''',
    "AMB": '''from automata_extensions.grammar import RegularGrammar

# grammaire ambiguë : deux façons d'obtenir "a"
g = RegularGrammar.from_rules("S", {"S": ["a", "aA"], "A": [""]})''',
    "LG": '''from automata_extensions.grammar import LeftRegularGrammar

g = LeftRegularGrammar.from_rules("S", {"S": ["Sa", "b"]})''',
    "TREE": '''from automata_extensions.grammar import RegularGrammar

g = RegularGrammar.from_rules("S", {"S": ["aS", "b"]})
tree = g.parse("ab")''',
}


def load():
    """Retourne la liste [(section, [(nom, description, code)])]."""
    sections = []
    for path in sorted(HERE.glob("exemples_*.txt")):
        entry = None
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.startswith("=== "):
                sections.append((line[4:], []))
                entry = None
            elif line.startswith("@@ "):
                entry = [line[3:].strip(), None, []]
                sections[-1][1].append(entry)
            elif entry is not None:
                if entry[1] is None:
                    entry[1] = line
                else:
                    entry[2].append(line)
    return [(title, [(n, d, expand(c)) for n, d, c in entries]) for title, entries in sections]


def expand(lines):
    """Remplace les marqueurs %NOM par le code complet (exemple autonome)."""
    prepared, body = [], []
    for line in lines:
        if line.startswith("%"):
            prepared.append(PREAMBLES[line[1:]])
        else:
            body.append(line)
    return "\n\n".join(prepared + ["\n".join(body).strip()]).strip()


def run(code):
    """Exécute un exemple dans un nouveau processus et un dossier temporaire."""
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run([sys.executable, "-c", code], cwd=folder, env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
    return done.returncode, done.stdout.rstrip(), done.stderr


def public_api():
    """Noms de toutes les classes, fonctions et méthodes publiques du paquet."""
    sys.path.insert(0, str(ROOT))
    import automata_extensions

    names = set()
    dunders = {"__str__", "__len__", "__iter__", "__call__"}
    for info in pkgutil.walk_packages(automata_extensions.__path__, "automata_extensions."):
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            if getattr(obj, "__module__", None) != info.name:
                continue
            if inspect.isfunction(obj) and not name.startswith("_"):
                names.add(name)
            if not inspect.isclass(obj):
                continue
            owners = [name]
            if name == "_LinearGrammar":
                owners = ["RegularGrammar", "LeftRegularGrammar"]
            elif name.startswith("_"):
                continue
            else:
                names.add(name)
            for key, value in vars(obj).items():
                if key.startswith("_") and key not in dunders:
                    continue
                func = getattr(value, "__func__", None) or getattr(value, "fget", None) or value
                if inspect.isfunction(func) and func.__code__.co_filename != "<string>":
                    names.update(f"{owner}.{key}" for owner in owners)
    # morphism_violations existe en fonction et en méthode : les deux sont listées
    return names


def main():
    entries = [e for _, group in load() for e in group]
    documented = {name for name, _, _ in entries}
    missing = sorted(public_api() - documented)
    failures = []
    for name, _, code in entries:
        status, _, error = run(code)
        if status:
            failures.append((name, error.strip().splitlines()[-1]))
    print(f"{len(entries)} exemples, {len(entries) - len(failures)} réussis")
    print("Non documentés :", missing or "aucun")
    for name, error in failures:
        print("ECHEC", name, "->", error)
    return 1 if failures or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
