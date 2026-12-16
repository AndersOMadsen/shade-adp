#!/usr/bin/env python3
"""
Build the in-browser (stlite) version of the SHADE app into web/dist/.

    python web/build.py            # then serve web/dist/ with any static web server,
                                   # e.g.  python -m http.server -d web/dist 8000

The page loads Pyodide + Streamlit (stlite) from the jsDelivr CDN and mounts the
shade_adp source files into the browser's virtual file system.  All computation runs in
the visitor's browser; the CIF is never sent anywhere.  dist/ can be published as is,
e.g. on GitHub Pages.

selftest.html runs SHADE on the example structure COD 4118219 automatically, and
selftest3.html runs SHADE3 on the HCN example with its CRYSTAL23 output (for checking a
build).
"""

import json
import os
import shutil

STLITE_VERSION = '1.12.2'          # bundles Streamlit 1.65.0, Python 3.14 (Pyodide)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, 'src', 'shade_adp')
DIST = os.path.join(HERE, 'dist')
SKIP = {'gui.py', '__main__.py', 'cli.py'}

ENTRY = 'from shade_adp.app import main\n\nmain()\n'
SELFTEST_ENTRY = '''import streamlit as st
from shade_adp.app import main

if 'cif_text' not in st.session_state:
    st.session_state['cif_text'] = open('selftest.cif').read()
    st.session_state['cif_name'] = 'selftest.cif'
main()
'''

SELFTEST3_ENTRY = '''import streamlit as st
from shade_adp import examples
from shade_adp.app import SHADE3, main

if 'cif_text' not in st.session_state:
    st.session_state['mode'] = SHADE3
    st.session_state['cif_text'] = examples.text('hcn')
    st.session_state['cif_name'] = 'hcn.cif'
    st.session_state['crystal_text'] = examples.crystal_text('hcn')
main()
'''

PAGE = '''<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SHADE – hydrogen ADPs</title>
  <meta name="description" content="Anisotropic displacement parameters for hydrogen atoms (SHADE), computed in your browser." />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@{ver}/build/stlite.css" />
  <style>
    body {{ margin: 0; background: #ffffff; }}
    @media (prefers-color-scheme: dark) {{ body {{ background: #0e1117; }} }}
  </style>
</head>
<body>
  <div id="root"></div>
  <script type="module">
    import {{ mount }} from "https://cdn.jsdelivr.net/npm/@stlite/browser@{ver}/build/stlite.js";
    mount(
      {{
        requirements: ["numpy"],
        entrypoint: "{entry}",
        files: {files},
        streamlitConfig: {{
          "client.toolbarMode": "viewer",
          "browser.gatherUsageStats": false
        }}
      }},
      document.getElementById("root")
    );
  </script>
</body>
</html>
'''


def main():
    if os.path.isdir(DIST):
        shutil.rmtree(DIST)
    files = {}
    for sub, ext in (('', '.py'), ('examples', '.py'), ('examples', '.cif'), ('examples', '.out'),
                     ('assets', '.png')):
        src = os.path.join(PKG, sub)
        os.makedirs(os.path.join(DIST, 'app', 'shade_adp', sub), exist_ok=True)
        for fn in sorted(os.listdir(src)):
            if fn.endswith(ext) and fn not in SKIP:
                rel = '/'.join(x for x in ('shade_adp', sub, fn) if x)
                shutil.copy(os.path.join(src, fn), os.path.join(DIST, 'app', rel))
                files[rel] = {'url': './app/' + rel}
    with open(os.path.join(DIST, 'app', 'streamlit_app.py'), 'w') as fh:
        fh.write(ENTRY)
    with open(os.path.join(DIST, 'app', 'selftest_app.py'), 'w') as fh:
        fh.write(SELFTEST_ENTRY)
    with open(os.path.join(DIST, 'app', 'selftest3_app.py'), 'w') as fh:
        fh.write(SELFTEST3_ENTRY)
    shutil.copy(os.path.join(PKG, 'examples', 'cod_4118219.cif'), os.path.join(DIST, 'app', 'selftest.cif'))

    main_files = dict(files, **{'streamlit_app.py': {'url': './app/streamlit_app.py'}})
    test_files = dict(files, **{'selftest_app.py': {'url': './app/selftest_app.py'},
                                'selftest.cif': {'url': './app/selftest.cif'}})
    test3_files = dict(files, **{'selftest3_app.py': {'url': './app/selftest3_app.py'}})
    for name, entry, fl in (('index.html', 'streamlit_app.py', main_files),
                            ('selftest.html', 'selftest_app.py', test_files),
                            ('selftest3.html', 'selftest3_app.py', test3_files)):
        with open(os.path.join(DIST, name), 'w') as fh:
            fh.write(PAGE.format(ver=STLITE_VERSION, entry=entry, files=json.dumps(fl, indent=10)))
    print('Built %s (%d package files, stlite %s)' % (DIST, len(files), STLITE_VERSION))


if __name__ == '__main__':
    main()
