"""Génère docs/documentation.pdf à partir des exemples (chaque exemple est exécuté).

Usage (depuis la racine du projet) :
    python -m pip install -e ".[docs]"
    python docs/source/build_pdf.py
Polices : DejaVu (paquet "fonts-dejavu" ou variable DEJAVU_DIR).
"""
from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import os
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, PageBreak, PageTemplate,
                                Paragraph, Preformatted, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

import run_examples

ROOT = run_examples.ROOT
FONTS = Path(os.environ.get("DEJAVU_DIR", "/usr/share/fonts/truetype/dejavu"))
for name, file in (("Sans", "DejaVuSans"), ("Bold", "DejaVuSans-Bold"),
                   ("Mono", "DejaVuSansMono"), ("MonoBold", "DejaVuSansMono-Bold")):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"{file}.ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Bold", italic="Sans", boldItalic="Bold")

INK = colors.HexColor("#1c2430")
ACCENT = colors.HexColor("#1f5f99")
GREY = colors.HexColor("#5b6675")


def style(name, **kw):
    base = dict(fontName="Sans", fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=4)
    base.update(kw)
    return ParagraphStyle(name, **base)


TITLE = style("title", fontName="Bold", fontSize=27, leading=33, textColor=ACCENT)
H1 = style("h1", fontName="Bold", fontSize=15, leading=20, textColor=ACCENT, spaceAfter=10)
H2 = style("h2", fontName="MonoBold", fontSize=10.5, leading=14, spaceBefore=9, spaceAfter=2)
BODY = style("body")
SIG = style("sig", fontName="Mono", fontSize=7.8, leading=10.5, textColor=GREY)
CODE = style("code", fontName="Mono", fontSize=7.8, leading=10.2, spaceAfter=0)


def box(text, background, border):
    lines = []
    for line in text.split("\n"):
        lines.extend(textwrap.wrap(line, 98, subsequent_indent="    ", replace_whitespace=False,
                                   drop_whitespace=False) or [""])
    # une ligne de tableau par ligne de texte : la boîte peut passer à la page suivante
    table = Table([[Preformatted(line, CODE) if line else Spacer(1, CODE.leading)] for line in lines], colWidths=[174 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), background),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, 0), 5), ("BOTTOMPADDING", (0, -1), (-1, -1), 5),
    ]))
    return table


class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                         topMargin=18 * mm, bottomMargin=18 * mm,
                         title="automata-extensions : documentation", author="ARFIRamy33")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height,
                      leftPadding=0, rightPadding=0, id="f")
        self.addPageTemplates(PageTemplate("p", [frame], onPage=self.footer))

    def footer(self, canvas, doc):
        if doc.page > 1:
            canvas.setFont("Sans", 8)
            canvas.setFillColor(GREY)
            canvas.drawString(18 * mm, 10 * mm, "automata-extensions : documentation")
            canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, str(doc.page))

    def afterFlowable(self, flowable):
        level = getattr(flowable, "toc_level", None)
        if level is None:
            return
        text, key = flowable.toc_text, flowable.toc_key
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level, closed=level == 0)
        self.notify("TOCEntry", (level, escape(text), self.page, key))


def heading(text, level, key):
    paragraph = Paragraph(escape(text), H1 if level == 0 else H2)
    paragraph.toc_level, paragraph.toc_text, paragraph.toc_key = level, text, key
    return paragraph


def signature(name):
    """Signature réelle, lue dans le code."""
    modules = ["fa", "fa.mixins.analyse", "fa.mixins.conversions", "fa.mixins.grammaire",
               "fa.mixins.morphisme", "fa.mixins.visualisation", "fa.morphism", "fa.nerode",
               "fa.monoid", "regex", "regex.residual", "grammar"]
    first, _, member = name.partition(".")
    for module in modules:
        mod = importlib.import_module(f"automata_extensions.{module}")
        obj = getattr(mod, first, None)
        if obj is None or inspect.ismodule(obj):
            continue
        if member:
            raw = inspect.getattr_static(obj, member, None)
            if isinstance(raw, property):
                return f"{first}.{member}  (propriété, sans parenthèses)"
            obj = getattr(obj, member)
        elif inspect.isclass(obj):
            return f"class {first}   —   {obj.__module__}"
        text = str(inspect.signature(obj)).replace("'", "")
        return f"{name}{text}"
    raise LookupError(name)


def library_note():
    try:
        version = importlib.metadata.version("automata-lib")
    except importlib.metadata.PackageNotFoundError:
        return ("<b>Attention :</b> les sorties de ce document ont été obtenues avec un substitut "
                "minimal de <i>automata-lib</i> (la bibliothèque réelle n'était pas installée). "
                "Après installation, relancez <font name='Mono'>python docs/source/build_pdf.py</font> "
                "pour les confirmer.")
    return f"Les sorties de ce document ont été obtenues avec automata-lib {escape(version)}."


def build():
    story = [Spacer(1, 55 * mm), Paragraph("automata-extensions", TITLE),
             Paragraph("Documentation des classes, fonctions et méthodes", H1),
             Paragraph("Extension par héritage et mixins de la bibliothèque automata-lib 9.2.0 "
                       "(auteur original : Caleb Evans, licence MIT)<br/>"
                       "<link href='https://github.com/caleb531/automata' color='#1f5f99'>"
                       "https://github.com/caleb531/automata</link>", BODY),
             Spacer(1, 6 * mm),
             Paragraph("Projet : <link href='https://github.com/ARFIRamy33/Automata' color='#1f5f99'>"
                       "https://github.com/ARFIRamy33/Automata</link>", BODY),
             PageBreak(), Paragraph("Comment lire ce document", H1),
             Paragraph("Installez le projet depuis sa racine : "
                       "<font name='Mono'>python -m pip install -e .</font> (Python 3.10 ou plus).", BODY),
             Paragraph("Chaque entrée donne la signature, une description, un exemple complet "
                       "(à copier, coller et exécuter) puis sa sortie. Les exemples qui écrivent un "
                       "fichier l'écrivent dans le dossier courant.", BODY),
             Paragraph("Les méthodes des mixins (AnalyseMixin, ConversionMixin…) s'appellent sur un "
                       "ExtendedDFA ou un ExtendedNFA. Les méthodes listées sous ExtendedDFA ne "
                       "concernent que les DFA. Les méthodes privées (nom commençant par « _ ») ne "
                       "sont pas documentées. Les méthodes héritées d'automata-lib sont décrites dans "
                       "sa propre documentation.", BODY),
             Paragraph("Graphviz (programme <font name='Mono'>dot</font>) est nécessaire pour svg() "
                       "et pdf() des automates.", BODY),
             Paragraph(library_note(), BODY), PageBreak(), Paragraph("Sommaire", H1)]
    toc = TableOfContents(dotsMinLevel=0)
    toc.levelStyles = [
        style("t0", fontName="Bold", fontSize=10, leading=15, spaceBefore=6, spaceAfter=1),
        style("t1", fontName="Mono", fontSize=7.8, leading=10.4, leftIndent=10, spaceAfter=0),
    ]
    story += [toc]
    number = 0
    for index, (title, entries) in enumerate(run_examples.load()):
        story += [PageBreak(), heading(f"{index + 1}. {title}", 0, f"s{index}")]
        for name, description, code in entries:
            number += 1
            status, output, error = run_examples.run(code)
            if status:
                raise SystemExit(f"L'exemple {name} a échoué :\n{error}")
            story += [CondPageBreak(62 * mm), heading(name, 1, f"e{number}"),
                      Paragraph(escape(signature(name)), SIG),
                      Paragraph(escape(description), BODY),
                      box(code, colors.HexColor("#f2f5f9"), ACCENT)]
            if output:
                story += [Spacer(1, 1.5 * mm), Paragraph("Sortie :", SIG),
                          box(output, colors.HexColor("#f4f8f2"), colors.HexColor("#4f8a3c"))]
    path = ROOT / "docs" / "documentation.pdf"
    Doc(path).multiBuild(story)
    print(f"{path} : {number} exemples")


if __name__ == "__main__":
    os.chdir(ROOT)
    build()
