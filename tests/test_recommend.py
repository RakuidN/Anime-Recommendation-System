import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import recommend  # noqa: E402


@pytest.fixture(scope='module')
def df():
    return recommend.load_data()


def test_one_piece_excludes_franchise_variants(df):
    results = recommend.recommend('One Piece', df=df)
    titles = [r['title'] for r in results]

    assert 'One Piece Film: Red' not in titles
    assert not any(recommend.is_franchise_variant('One Piece', t) for t in titles)


def test_max_three_results(df):
    for query in ['One Piece', 'Naruto', 'Frieren']:
        assert len(recommend.recommend(query, df=df)) <= 3


def test_results_sorted_by_match_score_descending(df):
    results = recommend.recommend('One Piece', df=df)
    scores = [r['match_score'] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_required_output_fields_present_and_non_null(df):
    required_fields = ['title', 'match_score', 'rating', 'description', 'genres', 'themes', 'studio', 'link']
    results = recommend.recommend('One Piece', df=df)

    assert results, 'expected at least one recommendation for "One Piece"'
    for result in results:
        for field in required_fields:
            assert field in result
            assert result[field] is not None and result[field] != ''
