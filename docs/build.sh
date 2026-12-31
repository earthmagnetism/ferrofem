#!/bin/sh
# Rebuild index.html from web_intro.md, USER_MANUAL.md and web_end.md (needs pandoc 3).
cd "$(dirname "$0")" && python3 - <<'P'
import os, subprocess
manual = open("USER_MANUAL.md", encoding="utf-8").read()
text = "\n\n".join([open("web_intro.md", encoding="utf-8").read(), manual[manual.index("## 1. Meshes"):],
                    open("web_end.md", encoding="utf-8").read()])
template = open("template.html").read().replace("$styles.css()$", open("style.css").read())
open("_template.html", "w").write(template)
subprocess.run(["pandoc", "-f", "markdown", "-t", "html5", "-s", "--toc", "--toc-depth=2", "--no-highlight",
                "--shift-heading-level-by=-1", "-M", "title=ferrofem", "-M", "lang=en",
                "-M", "subtitle=Batched finite-element/boundary-element micromagnetics for isolated and interacting grains",
                "--template=_template.html", "-o", "index.html"], input=text, text=True, encoding="utf-8", check=True)
os.remove("_template.html")
P
