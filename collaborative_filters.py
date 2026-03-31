import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import NMF
import joblib
import os
from config import KNN_NEIGHBORS, NMF_COMPONENTS, ARTIFACTS_DIR

class CollaborativeFilteringEngine:

    def __init__(self, ratings_df, course_df):
        self.ratings_df = ratings_df.copy()
        self.course_df = course_df.copy()
        self.user_item_matrix = None
        self.knn_model = None
        self.nmf_model = None
        self.user_mapping = None
        self.item_mapping = None
        self.n_users = 0
        self.n_items = 0

    def _build_sparse_matrix(self):
        print('🧱 Building User-Item Sparse Matrix...')
        users = self.ratings_df['user'].unique()
        items = self.course_df['COURSE_ID'].unique()
        self.n_users = len(users)
        self.n_items = len(items)
        self.user_mapping = {user: i for i, user in enumerate(users)}
        self.item_mapping = {item: i for i, item in enumerate(items)}
        self.reverse_item_mapping = {i: item for item, i in self.item_mapping.items()}
        self.ratings_df['user_idx'] = self.ratings_df['user'].map(self.user_mapping)
        self.ratings_df['item_idx'] = self.ratings_df['item'].map(self.item_mapping)
        self.user_item_matrix = np.zeros((self.n_users, self.n_items))
        for _, row in self.ratings_df.iterrows():
            if pd.notna(row['item_idx']) and pd.notna(row['user_idx']):
                self.user_item_matrix[int(row['user_idx']), int(row['item_idx'])] = row['rating']
        print(f'✅ Matrix Shape: {self.user_item_matrix.shape}')

    def train_knn(self):
        if self.user_item_matrix is None:
            self._build_sparse_matrix()
        print(f'🏘️ Training Item-Based KNN Recommender (k={KNN_NEIGHBORS})...')
        item_user_matrix = self.user_item_matrix.T
        self.knn_model = NearestNeighbors(n_neighbors=KNN_NEIGHBORS, metric='cosine', algorithm='brute')
        self.knn_model.fit(item_user_matrix)
        print('✅ KNN Model Trained.')

    def recommend_knn(self, user_id, top_n=5):
        if self.knn_model is None:
            self.train_knn()
        if user_id not in self.user_mapping:
            return pd.DataFrame()
        user_idx = self.user_mapping[user_id]
        user_ratings = self.user_item_matrix[user_idx]
        liked_item_indices = np.where(user_ratings >= 4)[0]
        if len(liked_item_indices) == 0:
            return pd.DataFrame()
        candidate_scores = {}
        for item_idx in liked_item_indices:
            distances, indices = self.knn_model.kneighbors(self.user_item_matrix.T[item_idx].reshape(1, -1))
            for i, similar_idx in enumerate(indices[0]):
                if similar_idx not in liked_item_indices:
                    sim_score = 1 - distances[0][i]
                    if similar_idx in candidate_scores:
                        candidate_scores[similar_idx] += sim_score
                    else:
                        candidate_scores[similar_idx] = sim_score
        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        rec_ids = [self.reverse_item_mapping[idx] for idx, _ in sorted_candidates]
        scores = [score for _, score in sorted_candidates]
        recs = self.course_df[self.course_df['COURSE_ID'].isin(rec_ids)].copy()
        recs['Score'] = recs['COURSE_ID'].map(dict(zip(rec_ids, scores)))
        return recs.sort_values('Score', ascending=False)[['COURSE_ID', 'TITLE', 'Score']]

    def train_nmf(self):
        if self.user_item_matrix is None:
            self._build_sparse_matrix()
        print(f'🧬 Training Non-Negative Matrix Factorization (Latent Factors={NMF_COMPONENTS})...')
        self.nmf_model = NMF(n_components=NMF_COMPONENTS, init='nndsvd', random_state=42, max_iter=500)
        self.user_factors = self.nmf_model.fit_transform(self.user_item_matrix)
        self.item_factors = self.nmf_model.components_
        self.predicted_matrix = np.dot(self.user_factors, self.item_factors)
        print('✅ NMF Model Trained.')

    def recommend_nmf(self, user_id, top_n=5):
        if self.nmf_model is None:
            self.train_nmf()
        if user_id not in self.user_mapping:
            return pd.DataFrame()
        user_idx = self.user_mapping[user_id]
        predictions = self.predicted_matrix[user_idx]
        seen_items = np.where(self.user_item_matrix[user_idx] > 0)[0]
        candidate_scores = {}
        for idx_item, score in enumerate(predictions):
            if idx_item not in seen_items:
                candidate_scores[idx_item] = score
        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        rec_ids = [self.reverse_item_mapping[idx] for idx, _ in sorted_candidates]
        scores = [score for _, score in sorted_candidates]
        recs = self.course_df[self.course_df['COURSE_ID'].isin(rec_ids)].copy()
        recs['Score'] = recs['COURSE_ID'].map(dict(zip(rec_ids, scores)))
        return recs.sort_values('Score', ascending=False)[['COURSE_ID', 'TITLE', 'Score']]

    def save_models(self):
        if self.knn_model:
            joblib.dump(self.knn_model, os.path.join(ARTIFACTS_DIR, 'knn_recommender.pkl'))
        if self.nmf_model:
            joblib.dump(self.nmf_model, os.path.join(ARTIFACTS_DIR, 'nmf_recommender.pkl'))
        print('💾 CF Models saved to artifacts/')
if __name__ == '__main__':
    from data_pipeline import DataPipeline
    pipe = DataPipeline()
    course_df, ratings_df = pipe.load_data()
    cf_engine = CollaborativeFilteringEngine(ratings_df, course_df)
    sample_user = ratings_df['user'].iloc[0]
    print(f'\n--- Item-Based KNN Recommendations for User {sample_user} ---')
    print(cf_engine.recommend_knn(sample_user))
    print(f'\n--- NMF Latent Factor Recommendations for User {sample_user} ---')
    print(cf_engine.recommend_nmf(sample_user))