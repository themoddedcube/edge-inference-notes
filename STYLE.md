# Post style

Every post follows the same shape:

1. **Foreword**: two to four sentences on what the post measures and why.
2. **Numbered sections** (1., 1.1, ...), each short.
3. **Figures**: every figure is followed by its caption (the takeaway in one sentence) and
   two or three bold-lead bullets ("**The ridge halves.** ..."). Figures come from
   `code/make_figures.py`, use its shared style, and pass the overlap check before
   publishing.
4. **Math** in `$...$` / `$$...$$`; longer derivations go in a collapsed
   `??? info "Derivation: ..."` block.
5. **What it means**: three bold-lead bullets, ending with what comes next.
6. **Data and code**: a table linking the raw data and scripts.

State the evidence level near the top (single day vs confirmed). Publish measured
research only.
