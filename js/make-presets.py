"""Write src/presets.mjs from judith/presets.py, so that both packages ask the same: python js/make-presets.py"""
import json
import os
import runpy

here = os.path.dirname(os.path.abspath(__file__))
sets = runpy.run_path(os.path.join(here, "..", "judith", "presets.py"))["PRESETS"]
with open(os.path.join(here, "src", "presets.mjs"), "w", encoding="utf8", newline="\n") as f:
    f.write("// Written by make-presets.py from judith/presets.py.\n")
    f.write("export default " + json.dumps(sets, ensure_ascii=False, indent=2) + ";\n")
