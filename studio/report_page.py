"""Saves the steps of a Pipeline: all pictures, and a web page that shows them with their texts. The page
looks like the lab, and it takes its fonts along: so it is the same on a computer without this project."""
import html
import os
import re
import shutil
import time

from .media import write_picture
from .notes import written
from .texts import language, tr
from .theme import ASSETS, BLACK, DAYS, DEEPS, HUES, THEMES, WHITE, mixed

FONTS = ("Rubik.ttf", "Rubik-LICENSE.txt")

STYLE = """
@font-face { font-family: Rubik; src: url(fonts/Rubik.ttf); font-weight: 300 900; }
* { box-sizing: border-box; }
body { margin: 0; padding: 22px; background: DESK; color: INK; font: 16px/1.65 Rubik, "Segoe UI", Tahoma, sans-serif; }
main { max-width: 1340px; margin: auto; display: grid; gap: 12px; }
nav, .text, .views { background: #fff; border-radius: 12px; }
bdi { font-weight: 600; font-feature-settings: "tnum"; line-height: 1; }
i { font-style: normal; font-size: .62em; color: QUIET; padding-inline-start: .2em; }
header { display: flex; align-items: center; gap: 18px; padding: 4px 6px 10px; }
header svg { width: 46px; flex: none; }
h1 { font-size: 28px; font-weight: 700; line-height: 1.3; margin: 0; flex: 1; overflow-wrap: anywhere; }
header bdi { font-size: 28px; } header i { color: inherit; }
nav { display: flex; gap: 8px; padding: 14px; overflow-x: auto; }
nav a { flex: 1 0 58px; color: inherit; text-decoration: none; border-radius: 6px; }
nav img { width: 100%; height: 46px; object-fit: cover; display: block; border-radius: 6px; opacity: .75; }
nav a:hover img, nav a:focus img { opacity: 1; outline: 3px solid HUE; outline-offset: 1px; }
nav span { display: block; background: CELL; border-radius: 2px; margin: 8px 0 4px; }
nav b { display: block; height: 4px; border-radius: 2px; background: DEEP; } nav bdi { font-size: 13px; }
section { display: grid; grid-template-columns: 360px minmax(0, 1fr); gap: 12px; scroll-margin-top: 12px; }
.text { padding: 14px 20px 18px; }
.views { padding: 16px; display: grid; gap: 16px; align-items: start; }
.views { grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); }
.top { display: flex; justify-content: space-between; align-items: baseline; }
.top bdi { font-size: 44px; } .top bdi + bdi { font-size: 19px; } .top bdi:first-child i { font-size: .5em; padding: 0; }
.fail .top bdi:first-child { color: BAD; }
h2 { font-size: 21px; font-weight: 600; line-height: 1.35; margin: 8px 0 6px; } p { margin: 0 0 14px; white-space: pre-line; }
table { border-collapse: collapse; width: 100%; font-size: 14px; } .facts > tbody > tr + tr { border-top: 1px solid CELL; }
td { padding: 5px 0; color: SOFT; } td bdi { font-size: 15px; color: INK; } td:last-child { text-align: end; }
.matrix { background: CELL; border-radius: 8px; margin-top: 4px; direction: ltr; }
.matrix td { padding: 4px 12px; text-align: right; } .matrix bdi { font-size: 13px; }
figure { margin: 0; } figure a { display: block; border-radius: 8px; } figure a:focus { outline: 3px solid HUE; }
figure img { width: 100%; max-height: 560px; object-fit: contain; display: block; border-radius: 8px; }
figcaption { font-size: 14px; color: SOFT; padding-top: 6px; text-align: center; }
@media (max-width: 860px) { section { grid-template-columns: 1fr; } }
@media print { body { background: none; padding: 0; } nav { display: none; } section { break-inside: avoid; }
  .text, .views { border: 1px solid CELL; } }
"""
for _name, _tone in dict(DESK=DAYS["lab"], CELL=mixed(DAYS["lab"], WHITE, .62), HUE=HUES["lab"], DEEP=DEEPS["lab"], INK=BLACK,
                         SOFT=THEMES["light"]["ink2"], QUIET=THEMES["light"]["ink3"], BAD=THEMES["light"]["bad"]).items():
    STYLE = STYLE.replace(_name, _tone)

LOGO = ('<svg viewBox="0 0 100 100" aria-hidden="true">'
        + "".join(f'<rect x="{35.33 * c:.1f}" y="{35.33 * r:.1f}" width="29.3" height="29.3" rx="5" fill="{BLACK}"/>'
                  for r in range(3) for c in range(3))
        + f'<path d="M14.7 14.7L85.3 85.3" stroke="{WHITE}" stroke-width="21.7" stroke-linecap="round"/></svg>')


def _row(name, value):
    """One line of the table. A matrix gets a block of its own."""
    name = html.escape(name)
    if "\n" in value:
        lines = "".join("<tr>" + "".join(f"<td><bdi>{number}</bdi></td>" for number in line.split()) + "</tr>"
                        for line in value.split("\n"))
        return f'<tr><td colspan="2" style="text-align: start">{name}<table class="matrix">{lines}</table></td></tr>'
    face = "" if re.search("[\u0600-\u06ff]", value) else ' dir="ltr"'
    value = f"<bdi{face}>{html.escape(value)}</bdi>" if face else html.escape(value)
    return f"<tr><td>{name}</td><td>{value}</td></tr>"


def save_report(pipeline, steps, name, folder):
    """Returns the path of index.html in a new folder. OSError when nothing can be written there."""
    clean = re.sub(r'[\\/:*?"<>|·\s]+', "_", os.path.splitext(name)[0]).strip("_") or "steps"
    out = os.path.join(folder, f"{clean}_{time.strftime('%H%M%S')}")
    os.makedirs(os.path.join(out, "fonts"))
    for font in FONTS:
        shutil.copyfile(os.path.join(ASSETS, font), os.path.join(out, "fonts", font))
    film, sections, most = [], [], max(1.0, *(step.ms for step in steps))
    for i, step in enumerate(steps, start=1):
        pictures = []
        for view in step.views:
            file = f"{i:02d}_{step.name}_{view.name.strip('#')}.png"
            if not write_picture(os.path.join(out, file), written(view.image, view.notes)):
                raise OSError(file)
            title = view.name if view.name.startswith("#") else tr("view." + view.name)
            pictures.append((file, html.escape(title)))
        first = pictures[0][0]                                     # the application shows the result first
        pictures.sort(key=lambda p: not p[0].endswith("_before.png"))
        title, text = tr("step." + step.name), tr("step." + step.name + ".text")
        if step.status == "fail":
            text = tr("lab.stopped") + "\n\n" + text
        facts = [(tr("fact." + key), str(value)) for key, value in step.facts] + [(tr("lab.where"), step.code)]
        if step.lecture:
            facts.append((tr("lab.lecture"), step.lecture))
        film.append(f'<a href="#step{i}" title="{html.escape(title)}"><img src="{first}" alt="">'
                    f'<span><b style="width: {100 * step.ms / most:.0f}%"></b></span>'
                    f'<bdi dir="ltr">{step.ms:.0f}<i>ms</i></bdi></a>')
        sections.append(
            f'<section id="step{i}" class="{step.status}"><div class="text"><div class="top">'
            f'<bdi dir="ltr">{i}<i>/{len(steps)}</i></bdi><bdi dir="ltr">{step.ms:.1f}<i>ms</i></bdi></div>'
            f"<h2>{html.escape(title)}</h2><p>{html.escape(text)}</p>"
            f'<table class="facts">{"".join(_row(*fact) for fact in facts)}</table></div><div class="views">'
            + "".join(f'<figure><a href="{file}"><img src="{file}" alt="{title}" loading="lazy"></a>'
                      f"<figcaption>{title}</figcaption></figure>" for file, title in pictures) + "</div></section>")
    side = "rtl" if language() == "ar" else "ltr"
    page = os.path.join(out, "index.html")
    with open(page, "w", encoding="utf-8") as f:
        f.write(f'<!DOCTYPE html>\n<html lang="{language()}" dir="{side}"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width"><title>{html.escape(name)}</title>'
                f"<style>{STYLE}</style></head>\n<body><main><header>{LOGO}<h1>{html.escape(name)}</h1>"
                f'<bdi dir="ltr" title="{html.escape(tr("lab.total", ms=f"{pipeline.total:.0f}"))}">'
                f"{pipeline.total:.0f}<i>ms</i></bdi></header>\n<nav>{''.join(film)}</nav>\n"
                + "\n".join(sections) + "</main></body></html>\n")
    return page
