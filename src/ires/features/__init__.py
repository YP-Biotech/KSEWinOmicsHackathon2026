"""Sequence and structure features. Owner: see the README ownership table.

Keep each feature family in its own module with a function
`compute(sequences: pd.Series) -> pd.DataFrame`, so they compose and so a
pull request can add one without touching the others.
"""
