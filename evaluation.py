import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
from config import ARTIFACTS_DIR

class Evaluator:

    def __init__(self, test_df, nmf_engine, neural_engine):
        self.test_df = test_df
        self.nmf_engine = nmf_engine
        self.neural_engine = neural_engine

    def evaluate_nmf(self):
        print('📏 Evaluating NMF Model...')
        y_true = []
        y_pred = []
        for _, row in self.test_df.iterrows():
            user_idx = int(row['user_idx'])
            item_idx = int(row['item_idx'])
            rating = row['rating']
            pred = self.nmf_engine.predicted_matrix[user_idx, item_idx]
            y_true.append(rating)
            y_pred.append(pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        return (rmse, mae)

    def evaluate_neural(self):
        print('📏 Evaluating NeuralCF Model...')
        user_array = self.test_df['user_idx'].values
        item_array = self.test_df['item_idx'].values
        y_true = self.test_df['rating'].values
        predictions = self.neural_engine.model.predict([user_array, item_array], batch_size=512, verbose=0).flatten()
        rmse = np.sqrt(mean_squared_error(y_true, predictions))
        mae = mean_absolute_error(y_true, predictions)
        return (rmse, mae)

    def generate_report(self):
        print('\n================== 🏆 MODEL TOURNAMENT ==================')
        nmf_rmse, nmf_mae = self.evaluate_nmf()
        neural_rmse, neural_mae = self.evaluate_neural()
        results = [{'Model': 'Non-Negative Matrix Factorization', 'RMSE': round(nmf_rmse, 4), 'MAE': round(nmf_mae, 4)}, {'Model': 'Neural Collaborative Filtering', 'RMSE': round(neural_rmse, 4), 'MAE': round(neural_mae, 4)}]
        df_results = pd.DataFrame(results).sort_values(by='RMSE')
        print('\n')
        print(df_results.to_string(index=False))
        print('=========================================================\n')
        df_results.to_csv(os.path.join(ARTIFACTS_DIR, 'model_leaderboard.csv'), index=False)
        print('✅ Leaderboard saved to artifacts/model_leaderboard.csv')
        return df_results