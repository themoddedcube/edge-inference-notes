# Edge Inference Notes

Source for the site at https://themoddedcube.github.io/edge-inference-notes/.

- `docs/`: posts (Markdown, built with MkDocs Material)
- `code/`: measurement scripts and figure scripts
- `data/`: raw results behind every number

Build locally:

    pip install mkdocs-material==9.6.14
    python code/make_figures.py
    mkdocs serve
