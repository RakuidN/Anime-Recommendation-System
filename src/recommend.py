import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Constants
DATA_PATH = Path(__file__).resolve().parent.parent / 'Datasets' / 'Clean' / 'anime_entries_clean.csv'
FEEDBACK_PATH = Path(__file__).resolve().parent.parent / 'Datasets' / 'Feedback' / 'feedback_history.csv'
FEEDBACK_COLUMNS = ['timestamp', 'input_query', 'recommended_title', 'match_score', 'user_rating']
UNLISTED = 'Unlisted'
MAX_RESULTS = 3
FRANCHISE_FUZZY_THRESHOLD = 85
# Weighted composite score: description similarity is the primary signal (per CLAUDE.md),
# so it gets the majority weight; genres/themes/studios get progressively less, matching the
# priority order in the spec. Weights sum to 1.0. Description similarity alone rarely ties
# exactly (it's a continuous float), so a pure sequential-tiebreak scheme would let it veto
# genre/theme/studio entirely -- weighting keeps those signals meaningfully influential.
DESC_WEIGHT = 0.6
GENRE_WEIGHT = 0.25
THEME_WEIGHT = 0.10
STUDIO_WEIGHT = 0.05
# Raw TF-IDF cosine similarities over these descriptions typically land well under 0.4, even
# for genuinely close matches -- a fixed ceiling (rather than a per-query dynamic max) rescales
# desc_sim into the same 0-1 range as the overlap fractions without letting a single outlier
# (e.g. two unrelated shows that happen to share a character's name) get stretched to "1.0
# perfect match" just for being the best of a mediocre pool.
DESC_SIM_CEILING = 0.3
MIN_FEEDBACK_ROWS_FOR_PERSONALIZATION = 10
BASE_TITLE_SPLIT_PATTERN = re.compile(
    r'(:|-|\bMovie\b|\bFilm\b|\bOVA\b|\bONA\b|\bSpecial\b|\bSeason\b|\bPart\b|\bRecap\b|\d)',
    re.IGNORECASE,
)

# Module-level cache so a TF-IDF fit (over ~15k descriptions) only happens once per process
_TFIDF_CACHE = {}


# Data loading

def load_data(path=DATA_PATH):
    return pd.read_csv(path)


# Functions

def split_tags(cell):
    # genres/themes/studios are comma-separated strings; 'Unlisted' means "no value", not a real tag
    if pd.isna(cell):
        return set()
    tags = {t.strip() for t in str(cell).split(',')}
    tags.discard('')
    tags.discard(UNLISTED)
    return tags


def find_title_matches(df, query):
    query = (query or '').strip()
    if not query:
        return df.iloc[0:0]
    pattern = re.escape(query)
    mask = df['title_name'].str.contains(pattern, case=False, regex=True, na=False)
    return df[mask]


def base_title(title):
    # Strips a trailing "Movie 14: Stampede" / ": Episode of Merry" / "Season 2" style suffix
    # to get at the franchise's core name, e.g. "One Piece Movie 14: Stampede" -> "One Piece"
    title = title.strip()
    match = BASE_TITLE_SPLIT_PATTERN.search(title)
    if match and match.start() > 0:
        return title[:match.start()].strip(' :-')
    return title


def is_franchise_variant(anchor_title, candidate_title, threshold=FRANCHISE_FUZZY_THRESHOLD):
    # KNOWN LIMITATION: the dataset has no franchise/relation/parent-ID column, so this falls
    # back to prefix + fuzzy title matching on a derived "base title". That misses franchise
    # entries that don't share a title prefix, e.g. "Koisuru One Piece" or
    # "Tokyo One Piece Tower: ..." are NOT recognized as One Piece variants by this check.
    anchor_base = base_title(anchor_title).lower()
    candidate_base = base_title(candidate_title).lower()
    if not anchor_base or not candidate_base:
        return False
    if candidate_base.startswith(anchor_base) or anchor_base.startswith(candidate_base):
        return True
    return fuzz.token_sort_ratio(anchor_base, candidate_base) >= threshold


def resolve_anchor(matches, query, pick=None):
    if pick is not None and 0 <= pick < len(matches):
        return matches.iloc[pick]

    # Prefer an exact title match over a higher-rated substring match, so querying the
    # main series' own title (e.g. "One Piece") doesn't anchor on an unrelated spinoff/
    # special that happens to score higher (e.g. "One Piece Fan Letter").
    exact = matches[matches['title_name'].str.lower() == query.strip().lower()]
    if not exact.empty:
        return exact.sort_values('score', ascending=False).iloc[0]

    if len(matches) == 1:
        return matches.iloc[0]

    return matches.sort_values('score', ascending=False).iloc[0]


def tag_overlap_count(anchor_tags, candidate_tags):
    return len(anchor_tags & candidate_tags)


def normalized_overlap(anchor_tags, candidate_tags):
    # Fraction of the anchor's own tags that the candidate shares, so overlap counts (small
    # integers) become comparable to description similarity (a 0-1 float) in the composite score.
    if not anchor_tags:
        return 0.0
    return len(anchor_tags & candidate_tags) / len(anchor_tags)


def compute_match_score(desc_sim_scaled, genre_overlap_frac, theme_overlap_frac, studio_overlap_frac):
    return (
        DESC_WEIGHT * desc_sim_scaled
        + GENRE_WEIGHT * genre_overlap_frac
        + THEME_WEIGHT * theme_overlap_frac
        + STUDIO_WEIGHT * studio_overlap_frac
    )


def rescale_desc_sim(desc_sim, ceiling=DESC_SIM_CEILING):
    return min(desc_sim / ceiling, 1.0) if ceiling > 0 else 0.0


def build_match_reason(desc_sim, genre_overlap, theme_overlap, studio_overlap):
    parts = [f'similar description ({desc_sim:.2f} similarity)']
    if genre_overlap > 0:
        parts.append(f'shares {genre_overlap} genre{"s" if genre_overlap != 1 else ""}')
    if theme_overlap > 0:
        parts.append(f'shares {theme_overlap} theme{"s" if theme_overlap != 1 else ""}')
    if studio_overlap > 0:
        parts.append('same studio' if studio_overlap == 1 else f'shares {studio_overlap} studios')
    return ', '.join(parts)


def get_tfidf(df):
    # KNOWN LIMITATION: plain TF-IDF over synopsis text has no notion of character names vs.
    # topical vocabulary, so two otherwise-unrelated shows that happen to share a rare proper
    # noun (e.g. a character both call "Chihiro") can score a deceptively high description
    # similarity. Genre/theme/studio weighting (below) tempers this but can't fully correct it
    # without named-entity-aware preprocessing, which is out of scope here.
    key = id(df)
    if key not in _TFIDF_CACHE:
        vectorizer = TfidfVectorizer(stop_words='english')
        matrix = vectorizer.fit_transform(df['description'].fillna(''))
        _TFIDF_CACHE[key] = (vectorizer, matrix)
    return _TFIDF_CACHE[key]


def load_feedback_history(path=FEEDBACK_PATH):
    if not path.exists():
        return None
    return pd.read_csv(path)


def compute_tag_bias(feedback_df, anime_df):
    # Centered average rating per genre/theme/studio tag, so a neutral 3/5 rating contributes
    # zero bias, ratings above 3 nudge the tag up, ratings below 3 nudge it down.
    rated = feedback_df.dropna(subset=['user_rating'])
    if rated.empty:
        return {}

    title_to_tags = {
        row['title_name']: split_tags(row['genres']) | split_tags(row['themes']) | split_tags(row['studios'])
        for _, row in anime_df.iterrows()
    }

    tag_ratings = {}
    for _, row in rated.iterrows():
        tags = title_to_tags.get(row['recommended_title'])
        if not tags:
            continue
        for tag in tags:
            tag_ratings.setdefault(tag, []).append(row['user_rating'])

    return {tag: (sum(ratings) / len(ratings)) - 3.0 for tag, ratings in tag_ratings.items()}


def apply_personalization(candidates, bias):
    if not bias:
        return candidates
    for c in candidates:
        tags = split_tags(c['genres']) | split_tags(c['themes']) | split_tags(c['studio'])
        bonus = sum(bias.get(tag, 0.0) for tag in tags)
        c['_sort_key'] = c['_sort_key'] + (-bonus,)
    return candidates


def recommend(query, df=None, top_n=MAX_RESULTS, pick=None):
    if df is None:
        df = load_data()

    matches = find_title_matches(df, query)
    if matches.empty:
        return []

    anchor = resolve_anchor(matches, query, pick)
    anchor_idx = anchor.name
    anchor_title = anchor['title_name']
    anchor_genres = split_tags(anchor['genres'])
    anchor_themes = split_tags(anchor['themes'])
    anchor_studios = split_tags(anchor['studios'])

    vectorizer, matrix = get_tfidf(df)
    anchor_pos = df.index.get_loc(anchor_idx)
    sims = cosine_similarity(matrix[anchor_pos], matrix).flatten()

    candidates = []
    for pos, (idx, row) in enumerate(df.iterrows()):
        if idx == anchor_idx:
            continue
        if is_franchise_variant(anchor_title, row['title_name']):
            continue

        desc_sim = float(sims[pos])
        candidate_genres = split_tags(row['genres'])
        candidate_themes = split_tags(row['themes'])
        candidate_studios = split_tags(row['studios'])
        genre_overlap = tag_overlap_count(anchor_genres, candidate_genres)
        theme_overlap = tag_overlap_count(anchor_themes, candidate_themes)
        studio_overlap = tag_overlap_count(anchor_studios, candidate_studios)
        match_score = compute_match_score(
            rescale_desc_sim(desc_sim),
            normalized_overlap(anchor_genres, candidate_genres),
            normalized_overlap(anchor_themes, candidate_themes),
            normalized_overlap(anchor_studios, candidate_studios),
        )
        rating = float(row['score']) if pd.notna(row['score']) else 'N/A'

        candidates.append({
            'title': row['title_name'],
            'match_score': match_score,
            'rating': rating,
            'description': row['description'] if pd.notna(row['description']) else 'N/A',
            'genres': row['genres'] if pd.notna(row['genres']) else 'N/A',
            'themes': row['themes'] if pd.notna(row['themes']) else 'N/A',
            'studio': row['studios'] if pd.notna(row['studios']) else 'N/A',
            'link': row['link'] if pd.notna(row['link']) else 'N/A',
            'reason': build_match_reason(desc_sim, genre_overlap, theme_overlap, studio_overlap),
            '_sort_key': (-match_score, -(rating if rating != 'N/A' else 0.0)),
        })

    feedback_history = load_feedback_history()
    if feedback_history is not None:
        rated_count = feedback_history['user_rating'].notna().sum()
        if rated_count >= MIN_FEEDBACK_ROWS_FOR_PERSONALIZATION:
            bias = compute_tag_bias(feedback_history, df)
            candidates = apply_personalization(candidates, bias)

    candidates.sort(key=lambda c: c['_sort_key'])
    top = candidates[:top_n]
    for c in top:
        del c['_sort_key']
    return top


# CLI

def format_results_for_cli(results):
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(f'{i}. {r["title"]}  (match_score={r["match_score"]:.3f}, rating={r["rating"]})')
        lines.append(f'   genres: {r["genres"]}')
        lines.append(f'   themes: {r["themes"]}')
        lines.append(f'   studio: {r["studio"]}')
        lines.append(f'   reason: {r["reason"]}')
        lines.append(f'   link: {r["link"]}')
        lines.append(f'   {r["description"]}')
        lines.append('')
    return '\n'.join(lines)


def append_feedback_row(timestamp, query, title, match_score, rating):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = FEEDBACK_PATH.exists()
    with open(FEEDBACK_PATH, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(FEEDBACK_COLUMNS)
        writer.writerow([timestamp, query, title, match_score, rating if rating is not None else ''])


def collect_feedback(query, results):
    timestamp = datetime.now().isoformat()
    for r in results:
        raw = input(f'Rate "{r["title"]}" 1-5 (Enter to skip): ').strip()
        rating = int(raw) if raw.isdigit() and 1 <= int(raw) <= 5 else None
        append_feedback_row(timestamp, query, r['title'], r['match_score'], rating)


def main():
    # Some titles/descriptions contain characters outside Windows' default console codepage
    # (e.g. cp1252) -- force UTF-8 stdout so those don't crash printing.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(description='Content-based anime recommender')
    parser.add_argument('query', help='Anime title or keyword to base recommendations on')
    parser.add_argument('--top-n', type=int, default=MAX_RESULTS, help='Number of recommendations to return')
    parser.add_argument('--pick', type=int, default=None, help='Index to disambiguate multiple title matches')
    args = parser.parse_args()

    df = load_data()
    matches = find_title_matches(df, args.query)

    if matches.empty:
        print(f'No anime found matching "{args.query}"')
        return

    if len(matches) > 1:
        anchor = resolve_anchor(matches, args.query, args.pick)
        other_titles = [t for t in matches['title_name'] if t != anchor['title_name']]
        print(f'Multiple matches for "{args.query}" - using "{anchor["title_name"]}".')
        if other_titles:
            print(f'Other matches: {", ".join(other_titles[:10])}')
        print()

    results = recommend(args.query, df=df, top_n=args.top_n, pick=args.pick)

    if not results:
        print('No recommendations found.')
        return

    print(format_results_for_cli(results))
    collect_feedback(args.query, results)


if __name__ == '__main__':
    main()
