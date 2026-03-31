import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import argparse

class ContentEngine:

    def __init__(self, course_df, ratings_df):
        self.course_df = course_df.copy()
        self.ratings_df = ratings_df.copy()
        self.similarity_matrix = None
        self.feature_cols = self.course_df.columns[2:]

    def build_course_similarity(self):
        print('🧠 Building Content-Based Course Similarity Matrix...')
        course_features = self.course_df[self.feature_cols].values
        self.similarity_matrix = cosine_similarity(course_features, course_features)
        print(f'✅ Similarity Matrix Shape: {self.similarity_matrix.shape}')
        return self.similarity_matrix

    def get_similar_courses(self, course_id, top_n=5):
        if self.similarity_matrix is None:
            self.build_course_similarity()
        try:
            course_idx = self.course_df[self.course_df['COURSE_ID'] == course_id].index[0]
        except IndexError:
            return []
        sim_scores = list(enumerate(self.similarity_matrix[course_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n + 1]
        similar_course_indices = [i[0] for i in sim_scores]
        return self.course_df.iloc[similar_course_indices][['COURSE_ID', 'TITLE']].to_dict('records')

    def generate_user_profile(self, user_id):
        user_ratings = self.ratings_df[self.ratings_df['user'] == user_id]
        positive_ratings = user_ratings[user_ratings['rating'] >= 4]
        if positive_ratings.empty:
            return np.zeros(len(self.feature_cols))
        liked_course_ids = positive_ratings['item'].values
        liked_courses_df = self.course_df[self.course_df['COURSE_ID'].isin(liked_course_ids)]
        if liked_courses_df.empty:
            return np.zeros(len(self.feature_cols))
        user_profile = liked_courses_df[self.feature_cols].sum(axis=0).values
        user_profile = user_profile / np.max(user_profile) if np.max(user_profile) > 0 else user_profile
        return user_profile

    def recommend_for_user(self, user_id, top_n=5):
        user_profile = self.generate_user_profile(user_id)
        if np.sum(user_profile) == 0:
            print(f'⚠️ User {user_id} has no positive ratings. Content filtering impossible.')
            return pd.DataFrame()
        seen_courses = self.ratings_df[self.ratings_df['user'] == user_id]['item'].values
        unseen_courses_df = self.course_df[~self.course_df['COURSE_ID'].isin(seen_courses)]
        unseen_features = unseen_courses_df[self.feature_cols].values
        recommendation_scores = np.dot(unseen_features, user_profile)
        unseen_courses_df = unseen_courses_df.copy()
        unseen_courses_df['Score'] = recommendation_scores
        top_recs = unseen_courses_df.sort_values(by='Score', ascending=False).head(top_n)
        return top_recs[['COURSE_ID', 'TITLE', 'Score']]
if __name__ == '__main__':
    from data_pipeline import DataPipeline
    pipe = DataPipeline()
    course_df, ratings_df = pipe.load_data()
    engine = ContentEngine(course_df, ratings_df)
    engine.build_course_similarity()
    sample_user = ratings_df['user'].iloc[0]
    print(f'\n👤 Content-Based Recommendations for User: {sample_user}')
    recs = engine.recommend_for_user(sample_user, top_n=5)
    print(recs)