# automata-extensions

Extension **par héritage et mixins** de la bibliothèque Python
[`automata-lib`](https://github.com/caleb531/automata), version **9.2.0**, sans jamais modifier son code.

Projet pédagogique de L2 Informatique : « Langages, Automates, Grammaires et Extensions Python ».

> **Auteur original d'`automata-lib` : Caleb Evans**, projet d'origine :
> <https://github.com/caleb531/automata> (licence MIT).
> Ce dépôt ajoute des algorithmes par-dessus cette bibliothèque ; il ne la copie pas.

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Installation](#installation)
- [Exemples d'usage courant](#exemples-dusage-courant)
- [Documentation et démonstration](#documentation-et-démonstration)
- [Tests](#tests)
- [Structure du projet](#structure-du-projet)
- [Limites connues](#limites-connues)
- [Licence et crédits](#licence-et-crédits)

## Fonctionnalités

| Domaine | Ce que fait le projet | Principales méthodes |
|---|---|---|
| Parcours et accessibilité | DFS, BFS, états accessibles, coaccessibles, utiles, émondage | `bfs`, `accessible_states`, `trim` |
| Graphe | composantes fortement connexes, cycles | `strongly_connected_components`, `has_cycle` |
| Mots et langages | reconnaissance, trace, langage vide, infini, universel | `accepts`, `execution_trace`, `is_empty` |
| Comparaisons | inclusion, égalité, isomorphisme, préfixe-clos | `is_included_in`, `has_same_language_as` |
| Minimisation | états distinguables, classes de Myhill-Nerode, DFA minimal | `minimize`, `nerode_partition` |
| Transformations | ε-fermeture, déterminisation, suppression des ε, miroir | `determinize`, `remove_epsilon_transitions` |
| Opérations | complément, union, intersection, différence, concaténation, étoile, quotients | `complemented`, `language_union` |
| Expressions rationnelles | dérivées de Brzozowski, Thompson, élimination d'états, lemme d'Arden | `Regex`, `to_regex_arden`, `solve_arden` |
| Grammaires | grammaires linéaires à droite et à gauche, arbres de dérivation | `RegularGrammar`, `ParseTree` |
| Algèbre | morphismes, monoïdes de transition et syntaxique, automate résiduel | `morphism_to`, `syntactic_monoid` |
| Visualisation | DOT, SVG, PDF, TikZ | `dot`, `svg`, `pdf`, `latex_tikz` |

Le détail des 62 fonctionnalités du cahier des charges est dans [`docs/CONFORMITE.md`](docs/CONFORMITE.md).

Principes suivis : les automates sont **immuables** (une transformation renvoie un nouvel objet), les
ensembles résultats sont des `frozenset`, aucun *monkey patching*, et les noms des méthodes natives
d'`automata-lib` (`complement`, `reverse`, `union`…) ne sont pas réutilisés.

## Installation

| Élément | Version | Obligatoire ? |
|---|---|---|
| Python | **3.10 ou plus** (exigé par `automata-lib` 9.2.0) | oui |
| `automata-lib` | **9.2.0** (version fixée) | oui |
| Graphviz (programme `dot`) | version récente | seulement pour `svg()` et `pdf()` |
| `pytest` | 8 ou plus | pour les tests |
| `reportlab` | 4 ou plus | pour régénérer le PDF |
| `notebook` | 7 ou plus | pour la démonstration |
| LaTeX (`pdflatex`) | — | seulement pour compiler le TikZ |

```bash
git clone https://github.com/ARFIRamy33/Automata.git
cd Automata
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install -e .           # installe aussi automata-lib==9.2.0
```

Pour installer en plus les outils de développement : `python -m pip install -r requirements-dev.txt`.

Graphviz : `winget install Graphviz.Graphviz` (Windows), `sudo apt install graphviz` (Debian, Ubuntu) ou
`brew install graphviz` (macOS). Rouvrez ensuite le terminal.

## Exemples d'usage courant

Les blocs de code sont à exécuter dans l'ordre, dans la même session Python.

### Créer et analyser un automate

```python
from automata_extensions.fa import ExtendedDFA

# mots sur {a, b} qui finissent par "ab" ; q3 est inaccessible
dfa = ExtendedDFA(
    states={"q0", "q1", "q2", "q3"}, input_symbols={"a", "b"},
    transitions={"q0": {"a": "q1", "b": "q0"}, "q1": {"a": "q1", "b": "q2"},
                 "q2": {"a": "q1", "b": "q0"}, "q3": {"a": "q3", "b": "q3"}},
    initial_state="q0", final_states={"q2"},
)

print(sorted(dfa.accessible_states()))          # ['q0', 'q1', 'q2']
print(dfa.accepts("aab"), dfa.accepts("ba"))    # True False
print(dfa.execution_trace("aab").configurations)  # ('q0', 'q1', 'q1', 'q2')
print(dfa.is_empty(), dfa.is_infinite())        # False True
```

### Transformer sans modifier l'original

```python
small = dfa.trim().minimize()
print(len(dfa.states), len(small.states))       # 4 3
print(dfa.has_same_language_as(small))          # True
print(dfa.complemented().accepts("aab"))        # False
print(dfa.to_regex_elimination())               # b*aa*b((bb*a|a)a*b)*
```

### Partir d'un NFA avec transitions ε

```python
from automata_extensions.fa import ExtendedNFA

nfa = ExtendedNFA(                              # langage a*b ; "" désigne ε
    states={0, 1, 2}, input_symbols={"a", "b"},
    transitions={0: {"a": {0}, "": {1}}, 1: {"b": {2}}, 2: {}},
    initial_state=0, final_states={2},
)
print(nfa.determinize().accepts("aab"))         # True
print(nfa.language_union(dfa).accepts("b"))     # True
```

### Expressions rationnelles

```python
from automata_extensions.regex import Regex, solve_arden

r = Regex.parse("(a|b)*ab")
print(r.derivative("a"))                        # (a|b)*ab|b
print(len(r.brzozowski_dfa().states))           # 3
print(r.to_nfa().accepts("bab"))                # True
print(solve_arden(Regex.parse("a"), Regex.parse("b")))  # a*b  (X = aX ∪ b)
```

Syntaxe : `|` union, `*` étoile, juxtaposition = concaténation, `ε` mot vide, `∅` langage vide,
`\x` pour un symbole spécial. Ce n'est **pas** la syntaxe `re` de Python.

### Grammaires régulières

```python
from automata_extensions.grammar import RegularGrammar

g = RegularGrammar.from_text("S -> a S | b")
print(g.accepts("aab"))                         # True
print(g.parse("ab").pretty())                   # arbre de dérivation
print(dfa.trim().to_right_grammar())            # automate → grammaire
```

### Monoïde syntaxique et classes de Myhill-Nerode

```python
monoid = dfa.syntactic_monoid()
print(len(monoid), [e.word for e in monoid])    # 5 ['', 'a', 'b', 'ab', 'bb']
print(dfa.nerode_partition().representatives()) # ('', 'a', 'ab')
```

### Dessiner

```python
print(dfa.dot())                                # sans Graphviz
dfa.latex_tikz("automate.tex", standalone=True) # sans Graphviz
dfa.trim().svg("automate.svg")                  # avec Graphviz
```

![Exemple de dessin](docs/images/dfa_exemple.svg)

## Documentation et démonstration

| Fichier | Contenu |
|---|---|
| [`docs/documentation.pdf`](docs/documentation.pdf) | toutes les classes, fonctions et méthodes publiques, avec un exemple autonome et sa sortie |
| [`notebooks/demonstration.ipynb`](notebooks/demonstration.ipynb) | parcours guidé des fonctionnalités |
| [`docs/CONFORMITE.md`](docs/CONFORMITE.md) | statut des 62 fonctionnalités |
| [`video/`](video/) | emplacement de la vidéo de présentation |

```bash
python docs/source/run_examples.py       # exécute tous les exemples et vérifie qu'aucun nom n'est oublié
python docs/source/build_pdf.py          # régénère le PDF (reportlab et polices DejaVu)
jupyter notebook notebooks/demonstration.ipynb
```

Sous Windows, `build_pdf.py` a besoin des [polices DejaVu](https://dejavu-fonts.github.io/) : indiquez leur
dossier avec la variable d'environnement `DEJAVU_DIR`.

## Tests

```bash
python -m pytest
python -m pytest tests/test_audit.py -v
```

Les tests comparent les algorithmes à des **oracles indépendants** (simulateurs écrits à part, module `re`
de Python, énumération bornée de mots). Les tests « native » comparent en plus avec les méthodes natives
d'`automata-lib` et sont ignorés (`skipped`) si la méthode native est absente.

## Structure du projet

```
automata_extensions/
├── fa/                  automates finis
│   ├── dfa.py           ExtendedDFA
│   ├── nfa.py           ExtendedNFA
│   ├── nerode.py        classes de Myhill-Nerode
│   ├── morphism.py      morphismes
│   ├── monoid.py        monoïdes
│   └── mixins/          analyse, conversions, grammaire, morphisme, visualisation
├── regex/               expressions, Arden, systèmes d'équations, résiduels
└── grammar/             grammaires régulières, arbres de dérivation
tests/                   tests unitaires pytest
docs/                    documentation PDF, conformité, images, sources du PDF
notebooks/               démonstration
video/                   vidéo de présentation
requirements.txt         dépendance d'exécution
requirements-dev.txt     outils de développement
LICENSE                  licence MIT
```

Les mixins sont placés avant la classe d'`automata-lib` dans l'ordre d'héritage :
`ExtendedDFA(VisualisationMixin, GrammaireMixin, MorphismeMixin, ConversionMixin, AnalyseMixin, DFA)`.
Un algorithme commun aux DFA et aux NFA est donc écrit **une seule fois**, dans un mixin.

## Limites connues

- Les fonctions 19 à 32 sont définies pour `ExtendedDFA` ; pour un NFA, passez d'abord par `to_dfa()`.
- Pas de GNFA, d'automate à pile ni de machine de Turing.
- La fonction 39 repose sur une définition d'« ε-AFEND normalisé » choisie par le projet
  (voir `is_normalized`), car le cahier des charges ne la précise pas.
- La fonction 50 est l'automate des dérivées de Brzozowski. La double opération
  « miroir puis déterminisation » conserve le langage mais n'est pas toujours minimale.
- La taille d'une expression obtenue depuis un automate peut croître exponentiellement ; les expressions
  ne sont pas toujours simplifiées au maximum.
- La documentation PDF ne décrit pas les méthodes héritées d'`automata-lib`.

## Licence et crédits

Distribué sous licence **MIT** : voir [`LICENSE`](LICENSE).

- Bibliothèque d'origine : [**automata-lib**](https://github.com/caleb531/automata),
  créée par **Caleb Evans** (`caleb531`), maintenue avec **Eliot W. Robson**, licence MIT,
  Copyright (c) 2016-2025 Caleb Evans.
- Extensions : ARFIRamy33.
