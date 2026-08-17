"""Streamlit UI for the anime recommender.

Thin presentation layer over recommend.py -- all matching/ranking/feedback-storage
logic lives there; this file only handles input widgets and rendering.

Run with:
    streamlit run src/app.py
"""
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# Streamlit adds the script's own directory to sys.path automatically, but pin it
# explicitly so `import recommend` also works if this is ever invoked differently.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import recommend as rec

st.set_page_config(page_title='Anime Recommender', page_icon='🎬', layout='wide')


@st.cache_resource
def get_data():
    return rec.load_data()


df = get_data()

st.title('🎬 Anime Recommender')
st.caption('Content-based recommendations: description similarity (TF-IDF) re-ranked by shared genres/themes/studios.')

with st.form('search_form'):
    query = st.text_input('Anime title or keyword', placeholder='e.g. One Piece')
    top_n = st.slider('Number of recommendations', min_value=1, max_value=3, value=3)
    submitted = st.form_submit_button('Search')

if submitted and query.strip():
    st.session_state['query'] = query.strip()
    st.session_state['top_n'] = top_n
    st.session_state.pop('pick', None)
    st.session_state.pop('results', None)

if 'query' in st.session_state:
    query = st.session_state['query']
    top_n = st.session_state['top_n']
    matches = rec.find_title_matches(df, query)

    if matches.empty:
        st.warning(f'No anime found matching "{query}"')
        st.session_state.pop('results', None)
    else:
        pick = st.session_state.get('pick')

        if len(matches) > 1:
            titles = matches['title_name'].tolist()
            anchor = rec.resolve_anchor(matches, query, pick)
            default_idx = titles.index(anchor['title_name'])
            chosen_title = st.selectbox(
                f'{len(titles)} titles match "{query}" — pick one to anchor on:',
                titles,
                index=default_idx,
            )
            pick = titles.index(chosen_title)
            st.session_state['pick'] = pick

        st.session_state['results'] = rec.recommend(query, df=df, top_n=top_n, pick=pick)

results = st.session_state.get('results')
if results:
    query = st.session_state['query']
    st.subheader(f'Recommendations for "{query}"')

    match_scores = {}
    for i, r in enumerate(results):
        match_scores[r['title']] = r['match_score']
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.markdown(f'#### {r["title"]}')
                st.write(r['description'])
                st.markdown(
                    f'**Genres:** {r["genres"]}  \n'
                    f'**Themes:** {r["themes"]}  \n'
                    f'**Studio:** {r["studio"]}'
                )
                st.caption(f'Why it matched: {r["reason"]}')
                if r['link'] != 'N/A':
                    st.markdown(f'[View source page]({r["link"]})')
            with right:
                st.metric('Match score', f'{r["match_score"]:.3f}')
                st.metric('Community rating', r['rating'])
                st.select_slider(
                    'Your rating',
                    options=['Skip', 1, 2, 3, 4, 5],
                    key=f'rating_{i}',
                )

    if st.button('Submit feedback', type='primary'):
        timestamp = datetime.now().isoformat()
        for i, r in enumerate(results):
            rating = st.session_state.get(f'rating_{i}', 'Skip')
            rec.append_feedback_row(
                timestamp,
                query,
                r['title'],
                match_scores[r['title']],
                rating if rating != 'Skip' else None,
            )
        st.success('Feedback saved — thanks!')
