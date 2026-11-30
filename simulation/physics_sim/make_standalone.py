"""Wrap app.html (artifact fragment) + injury_gp.json into one standalone HTML document.

    python physics_sim/make_standalone.py      -> physics_sim/app_standalone.html
"""
import os

here = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(here, "app.html")).read()
i = s.index("</style>") + len("</style>")
# embed the injury-model parameters so the page also works when opened from disk (no fetch over file://)
gp = open(os.path.join(here, "injury_gp.json")).read()
s = s[:i] + "\n<script>window.__INJURY_GP__ = " + gp + ";</script>" + s[i:]
i = s.index("</script>", i) + len("</script>")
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
