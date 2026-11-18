"""Wrap app.html (artifact fragment) into a full standalone HTML document.

    python physics_sim/make_standalone.py      -> physics_sim/app_standalone.html
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(here, "app.html")).read()
i = s.index("</style>") + len("</style>")
doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>html{{color-scheme:light dark}} body{{margin:0}} [hidden]{{display:none!important}}</style>
{s[:i]}
</head>
<body>
{s[i:]}
</body>
</html>
"""
open(os.path.join(here, "app_standalone.html"), "w").write(doc)
print("wrote", os.path.join(here, "app_standalone.html"))
