# Reference labels, Window A

`reference_labels_window_A.csv` holds article-level lean labels for the 40
articles in `reference_sample_key.csv` (ids R01-R40), sampled stratified by
the hybrid `lean_article` label (10 each of Lean Left, Center, Lean Right,
Right; the pool contains no articles the hybrid labels Left).

Provenance, stated plainly: these labels were assigned by Link (a large
language model acting as the research assistant) on 2026-11-13, reading the
headline plus the first ~2,600 characters of each article, blind to the
outlet, the AllSides rating, the classifier label, and all panel scores.
They are article-level judgments of framing and word choice on the AllSides
five-point scale. They are NOT human hand labels; the group should replace
or audit them with human labels when time allows. Until then they are the
frozen reference set every lean instrument is graded against: panel,
classifier hybrid, and pairwise comparisons alike.

Frozen: do not edit labels in place. Corrections go in a new versioned
file with the reason recorded.
