# Manual quality-review script. Not pass/fail like tests/test_recommend.py — prints full
# results for a fixed set of sample titles/keywords so a human can eyeball match quality
# (e.g. whether FRANCHISE_FUZZY_THRESHOLD is too loose/strict).

import sys

import recommend

SAMPLE_QUERIES = [
    'One Piece',       # long-running franchise, stress-tests the exclusion rule
    'Naruto',          # another large franchise, different genre mix
    'Frieren',         # recent, high-score, little spinoff noise -- sanity baseline
    'isekai',          # keyword search, not an exact title -- exercises substring matching
    'Sen to Chihiro',  # Ghibli movie (Spirited Away) -- makes studio-overlap tiebreaking visible
    'Death Note',      # small franchise (1-2 variants), easy to eyeball completeness
]

DESCRIPTION_PREVIEW_LENGTH = 150


def main():
    # Some titles/descriptions contain characters outside Windows' default console codepage
    # (e.g. cp1252) -- force UTF-8 stdout so those don't crash printing.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    df = recommend.load_data()

    for query in SAMPLE_QUERIES:
        print(f'=== Query: "{query}" ===')
        results = recommend.recommend(query, df=df)

        if not results:
            print('  (no results)')
            print()
            continue

        for r in results:
            print(f'  {r["title"]}  (match_score={r["match_score"]:.3f}, rating={r["rating"]})')
            print(f'    genres={r["genres"]}  themes={r["themes"]}  studio={r["studio"]}')
            print(f'    reason: {r["reason"]}')
            preview = r['description'][:DESCRIPTION_PREVIEW_LENGTH]
            print(f'    {preview}...')
        print()


if __name__ == '__main__':
    main()
