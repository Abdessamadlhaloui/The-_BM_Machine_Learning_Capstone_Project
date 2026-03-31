import streamlit as st
import pandas as pd
import numpy as np
import os
from data_pipeline import DataPipeline
from content_engine import ContentEngine
from collaborative_filters import CollaborativeFilteringEngine
from neural_recommender import NeuralRecommender
from config import ARTIFACTS_DIR
st.set_page_config(page_title='SkillMatch AI', layout='wide', page_icon='🎓')
st.markdown("\n<style>\n    h1,h2 { color: #1e3a8a; font-family: 'Inter', sans-serif; }\n    .rec-card { background: #f8fafc; border-left: 5px solid #2563eb; padding: 15px; border-radius: 8px; margin-bottom:10px; }\n</style>\n", unsafe_allow_html=True)
st.title('🎓 SkillMatch AI: Intelligent Course Recommendation Engine')
st.markdown('*A production-grade recommender comparing Content-Based, Memory CF, Latent CF, and Deep Neural Networks.*')
st.markdown('---')

@st.cache_resource
def load_all_engines():
    pipe = DataPipeline()
    course_df, ratings_df = pipe.load_data()
    train_df, test_df, u_map, i_map = pipe.prepare_data()
    reverse_i_map = {v: k for k, v in i_map.items()}
    c_engine = ContentEngine(course_df, ratings_df)
    c_engine.build_course_similarity()
    cf_engine = CollaborativeFilteringEngine(ratings_df, course_df)
    cf_engine.train_knn()
    cf_engine.train_nmf()
    n_engine = NeuralRecommender(len(u_map), len(i_map), course_df, reverse_i_map)
    model_path = os.path.join(ARTIFACTS_DIR, 'neuralcf_model.h5')
    if os.path.exists(model_path):
        import tensorflow as tf
        from keras.models import load_model
        try:
            n_engine.model = load_model(model_path)
            print('Loaded saved NeuralCF Model.')
        except:
            n_engine.train(train_df, test_df)
    else:
        n_engine.train(train_df, test_df)
    return (u_map, reverse_i_map, train_df, course_df, ratings_df, c_engine, cf_engine, n_engine)
with st.spinner('Initializing models and loading matrices (this takes ~10s)...'):
    u_map, reverse_i_map, train_df, course_df, ratings_df, c_engine, cf_engine, n_engine = load_all_engines()
tab1, tab2, tab3 = st.tabs(['🎯 Live Recommendations', '🏆 Model Tournament', '📊 Global EDA'])
with tab1:
    col1, col2 = st.columns([1, 3])
    with col1:
        st.subheader('Select User')
        active_users = ratings_df['user'].value_counts()
        valid_users = active_users[active_users >= 5].index.tolist()[:50]
        selected_user = st.selectbox('Simulate Recommendations for:', valid_users)
        top_n = st.slider('Number of Recommendations', min_value=3, max_value=10, value=5)
        st.markdown('### User History (Rated 4-5⭐)')
        history = ratings_df[(ratings_df['user'] == selected_user) & (ratings_df['rating'] >= 4)]
        history_titles = course_df[course_df['COURSE_ID'].isin(history['item'])]['TITLE'].tolist()
        for title in history_titles[:5]:
            st.markdown(f'- {title}')
        if len(history_titles) > 5:
            st.markdown(f'- *...and {len(history_titles) - 5} more*')
    with col2:
        st.subheader('Algorithm Predictions')
        rev_u_map = {v: k for k, v in u_map.items()}
        selected_user_idx = rev_u_map[selected_user]
        seen_items = train_df[train_df['user_idx'] == selected_user_idx]['item_idx'].values
        c1, c2 = st.columns(2)
        c3, c4 = st.columns(2)
        with c1:
            st.markdown('#### Content-Based (User Profiles)')
            st.caption("Matches course genres with the user's aggregated genre profile.")
            recs = c_engine.recommend_for_user(selected_user, top_n)
            if not recs.empty:
                for _, r in recs.iterrows():
                    st.markdown(f"<div class='rec-card'><b>{r['TITLE']}</b><br/><small>Similarity Score: {r['Score']:.2f}</small></div>", unsafe_allow_html=True)
            else:
                st.warning('Not enough user data.')
        with c2:
            st.markdown('#### Memory-Based CF (Item KNN)')
            st.caption('People who liked that course also liked this course.')
            recs = cf_engine.recommend_knn(selected_user, top_n)
            if not recs.empty:
                for _, r in recs.iterrows():
                    st.markdown(f"<div class='rec-card'><b>{r['TITLE']}</b><br/><small>KNN Score: {r['Score']:.2f}</small></div>", unsafe_allow_html=True)
            else:
                st.warning('KNN generated no recs.')
        with c3:
            st.markdown('#### Model-Based CF (NMF)')
            st.caption('Reconstructs the User-Item matrix using Latent Themes.')
            recs = cf_engine.recommend_nmf(selected_user, top_n)
            if not recs.empty:
                for _, r in recs.iterrows():
                    st.markdown(f"<div class='rec-card'><b>{r['TITLE']}</b><br/><small>Prediction: {r['Score']:.2f}⭐</small></div>", unsafe_allow_html=True)
        with c4:
            st.markdown('#### Deep Learning (NeuralCF)')
            st.caption('Learns non-linear dense embeddings via Keras MLP.')
            recs = n_engine.recommend_for_user(selected_user_idx, seen_items, top_n)
            if not recs.empty:
                for _, r in recs.iterrows():
                    st.markdown(f"<div class='rec-card'><b>{r['TITLE']}</b><br/><small>Predicted Rating: {r['Score']:.2f}⭐</small></div>", unsafe_allow_html=True)
with tab2:
    st.subheader('Model Tournament Benchmark')
    st.markdown('Comparing NMF Latent Variables against Deep Learning Densities.')
    lb_path = os.path.join(ARTIFACTS_DIR, 'model_leaderboard.csv')
    if os.path.exists(lb_path):
        df_lb = pd.read_csv(lb_path)
        st.dataframe(df_lb.style.background_gradient(cmap='Blues'), use_container_width=True, hide_index=True)
    else:
        st.warning('Run `python main.py` to evaluate models first.')
    colA, colB = st.columns(2)
    with colA:
        tk_path = os.path.join(ARTIFACTS_DIR, 'neuralcf_training.png')
        if os.path.exists(tk_path):
            st.image(tk_path, caption='NeuralCF MSE Convergence', use_container_width=True)
with tab3:
    st.subheader('Dataset Exploratory Analysis')
    colX, colY = st.columns(2)
    with colX:
        wc_path = os.path.join(ARTIFACTS_DIR, 'course_wordcloud.png')
        if os.path.exists(wc_path):
            st.image(wc_path, caption='NLP Wordcloud of Course Lexicons', use_container_width=True)
    with colY:
        dist_path = os.path.join(ARTIFACTS_DIR, 'top_enrolled_courses.png')
        if os.path.exists(dist_path):
            st.image(dist_path, caption='Top Enrolled Courses', use_container_width=True)