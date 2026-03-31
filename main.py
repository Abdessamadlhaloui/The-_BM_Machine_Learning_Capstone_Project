import time
from data_pipeline import DataPipeline
from content_engine import ContentEngine
from collaborative_filters import CollaborativeFilteringEngine
from neural_recommender import NeuralRecommender
from evaluation import Evaluator

def main():
    start_time = time.time()
    pipe = DataPipeline()
    course_df, ratings_df = pipe.load_data()
    pipe.perform_eda()
    train_df, test_df, u_map, i_map = pipe.prepare_data()
    reverse_i_map = {v: k for k, v in i_map.items()}
    print('\n---------------------------------------------------------')
    content_engine = ContentEngine(course_df, ratings_df)
    content_engine.build_course_similarity()
    print('\n---------------------------------------------------------')
    cf_engine = CollaborativeFilteringEngine(ratings_df, course_df)
    cf_engine.train_knn()
    cf_engine.train_nmf()
    cf_engine.save_models()
    print('\n---------------------------------------------------------')
    num_u = len(u_map)
    num_i = len(i_map)
    neural_engine = NeuralRecommender(num_u, num_i, course_df, reverse_i_map)
    neural_engine.train(train_df, test_df)
    print('\n---------------------------------------------------------')
    evaluator = Evaluator(test_df, cf_engine, neural_engine)
    evaluator.generate_report()
    sample_user_id = u_map[0]
    sample_user_idx = 0
    seen = train_df[train_df['user_idx'] == sample_user_idx]['item_idx'].values
    print(f'\n🌟 DEMONSTRATING REAL-TIME RECOMMENDATIONS FOR USER: {sample_user_id} 🌟')
    print('---------------------------------------------------------')
    print('\n(A) Content-Based User Profile Matches:')
    print(content_engine.recommend_for_user(sample_user_id, top_n=3))
    print('\n(B) Memory-Based CF (Item-KNN):')
    print(cf_engine.recommend_knn(sample_user_id, top_n=3))
    print('\n(C) Model-Based CF (NMF Latent Factors):')
    print(cf_engine.recommend_nmf(sample_user_id, top_n=3))
    print('\n(D) Deep Learning (NeuralCF Dense Vectors):')
    print(neural_engine.recommend_for_user(sample_user_idx, seen, top_n=3))
    print(f'\n✅ Pipeline Complete in {round(time.time() - start_time, 2)} seconds.')
if __name__ == '__main__':
    main()