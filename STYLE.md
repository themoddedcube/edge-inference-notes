# Post style

Posts read as prose that walks the reader through the figures, not as lists. Every post follows
the same shape:

1. **Series bar** (if the post belongs to a series): an `abstract` admonition listing every part,
   the current one in bold, the others linked.
2. **Foreword**: one paragraph that states the question and gives the answer, with its numbers,
   then one line on what the post covers. A reader who stops here should know the result.
3. **Evidence level**: a `note` admonition right after the foreword (single run vs confirmed,
   dates, whether the protocol was pre-registered and reviewed).
4. **Numbered sections** (1., 2., ...) whose headings state the finding ("No format differs from
   BF16 on either benchmark"), not the topic ("Results"). Each is one to three short paragraphs.
   Bullets only for genuinely parallel items that are not an argument (rarely). Tables hold the
   numbers the prose refers to; the prose does not repeat every cell.
5. **Figures**: the figure first, then a paragraph that tells the reader how to read it ("Each dot
   is ...; right of the dashed line is worse") and what it shows. Caption: one sentence with the
   takeaway. See the figure rules below.
6. **What this does not show**: limitations as paragraphs.
7. **What it means**: at most three paragraphs, each opening with a bold sentence that is the
   point; the last one says what comes next (in a series, the next part's question).
8. **Data and code**: a two-column table (What / Where) linking the raw data and scripts.

Publish measured research only: nothing about our own designs, plans or methods that are not
already public.

## Figures

Figures are clean, hand-built SVG drawn through the shared helper `code/svg_charts.py` (fonts, colours, type
sizes and marks defined once), in the
style of a designed blog chart rather than a plotting-library default, and get a visual check of the
rendered image before publishing.

- **Answer first.** One message per figure; the caption carries the title and takeaway, so there is no
  title inside the figure.
- **Signs in figures**: plain ASCII `-` and `+`. Figures are images, so they render in the reader's system
  fonts, and some lack the Unicode minus (it shows as a box).
- **Alignment**: use the shared layout in `svg_charts.py` (`LEFT`, `LABEL_R`, `X0`/`X1`, `XY0`/`XY1`) and
  `middle=True` for labels beside marks; check each figure in a browser at blog width before publishing.
- **Marks**: bars with rounded ends (`rx="3"`), points as dots with a white ring; no error whiskers. Where an
  interval is the point of the figure, draw it as a soft rounded band behind the dot
  (`svg_charts.interval_rows`); otherwise intervals go in the prose or a table.
- **Labels**: category labels bold in ink (`#0f172a`); value labels bold at the end of the mark; axis
  labels and ticks muted (`#64748b`), saying which direction is better.
- **Reference lines**: one dashed ink line for the reference (BF16, real time, ...), labelled once in
  plain text beside it.
- **Colour has a job**: one colour per family or meaning (purple `#6250d6`, teal `#0e9aa7`, amber
  `#eda100`, pink `#e87ba4`, red `#e5484d`, slate `#475569`, light `#cbd5e1`), a legend of rounded
  squares across the top when there is more than one family.
- **No chart junk**: no box, no spines, no tick marks, light vertical grid (`#e2e8f0`) only, Inter
  font stack, white background.
