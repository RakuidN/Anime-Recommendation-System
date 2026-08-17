# Anime Recommendation System

## Project Overview

A content-based anime/manga recommender: given a title or keyword, return 2-3 closely-matched recommendations. Data cleaning is done; recommendation logic (`src/recommend.py`) is not yet implemented.

## Structure

- `Datasets/Clean/` — cleaned dataset(s), e.g. `anime_entries_clean.csv`
- `src/clean.py` — data cleaning pipeline
- `src/recommend.py` — recommendation logic (not yet implemented)
- `Practise-Concepts/` — scratch/learning scripts, not part of the pipeline

## Conventions

- Python env: venv + requirements.txt
- Setup (Windows): `python -m venv venv && venv\Scripts\activate && pip install -r requirements.txt`
- Add any new dependency to `requirements.txt` in the same change that introduces it
- Run cleaning: `python src/clean.py`
- Run recommender: `python src/recommend.py "<title or keyword>"`
- Prefer pandas + scikit-learn for data/ML work unless a task says otherwise
- Keep `Practise-Concepts/` untouched by pipeline changes — it's scratch space, not imported by `src/`

## Recommendation logic — matching rules

Rank candidates in this order:

1. **Description similarity** — TF-IDF vectorization + cosine similarity over the description/synopsis column. This is the primary signal.
2. **Genres** — overlap count, used to re-rank ties from step 1.
3. **Themes** — overlap count, next tiebreaker.
4. **Studios** — overlap, final tiebreaker.

**Exclusion rule:** never recommend a same-franchise variant of the input (e.g. searching "One Piece" must not return "One Piece Movie: Red"). Before implementing this, inspect the dataset for a franchise/relation/parent-ID column and group-exclude by it if one exists. Only fall back to fuzzy/prefix title matching (e.g. rapidfuzz) if no such column exists, and note it as a known limitation in a code comment if so.

**Output:** max 2-3 results, sorted by combined score; use community score/rating as a final tiebreaker if the dataset has one.

Each recommendation printed/returned must include these fields (skip a field with a clear placeholder, e.g. `"N/A"`, if the dataset doesn't have it — don't fabricate data):

- `title`
- `match_score` — the computed similarity/ranking score from this system (not the anime's own rating)
- `rating` — the anime/manga's own community rating from the dataset (e.g. MAL score)
- `description`
- `genres`
- `themes`
- `studio`
- `link` — URL to the anime/manga's page (check the dataset for a URL/ID column to build this from)

## Testing

- `tests/test_recommend.py` (pytest) — automated pass/fail checks:
  - input "One Piece" never returns franchise variants ("One Piece Movie: Red", etc.)
  - output is always ≤ 3 results
  - results are sorted by `match_score` descending
  - all required output fields (see list above) are present and non-null for each result
  - run with: `pytest tests/test_recommend.py`
- `src/eyeball_recommend.py` — interactive review script: loops over a fixed list of sample titles/keywords, runs the recommender on each, and prints full results side by side for manual quality review. Not pass/fail — for spotting bad matches the automated tests wouldn't catch.

## Feedback & personalization (bonus)

- After each `src/recommend.py` run, prompt the user to rate each returned recommendation (1-5) before exiting.
- Store every run in a local history store (CSV or SQLite) with: timestamp, input query, each recommended title, its `match_score`, and the user's 1-5 rating.
- Once there's enough history, use it to bias future rankings toward genres/themes/studios the user has rated highly and away from ones rated poorly — implement this only after the base recommender and feedback storage both work; treat it as a separate, later task.

## Tasks

<!-- Add tasks here for Claude to work on. One per item, with enough context to act on. -->

1. Inspect `Datasets/Clean/anime_entries_clean.csv` (`df.columns`, `df.head()`, `df.dtypes`) and report which columns exist for genres, themes, studios, franchise/relation IDs, score/rating, and a URL/link. Confirm the matching plan and output fields above are feasible before writing any recommender code.
2. Implement `src/recommend.py`: TF-IDF over descriptions → cosine similarity for a given input title/keyword → exclude same-franchise variants → re-rank by genre/theme/studio overlap → return top 2-3 with all required output fields.
3. Add a CLI entry point: `python src/recommend.py "One Piece"` should print ranked recommendations with all fields and why each matched (e.g. "similar description, shares 2 genres").
4. Add the CLI feedback prompt: after printing results, ask the user to rate each recommendation 1-5 and persist it via the feedback store described above.
5. Write `tests/test_recommend.py` covering the automated checks listed under Testing.
6. Write `src/eyeball_recommend.py` for manual review, per the Testing section.
7. (Bonus, after everything above works) Wire up the personalization step described in Feedback & personalization.
</content>