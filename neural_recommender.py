import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Dense, Concatenate, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import os
from config import EMBEDDING_SIZE, NN_EPOCHS, NN_BATCH_SIZE, NN_LEARNING_RATE, ARTIFACTS_DIR

class NeuralRecommender:

    def __init__(self, num_users, num_items, course_df, reverse_item_mapping):
        self.num_users = num_users
        self.num_items = num_items
        self.course_df = course_df
        self.reverse_item_mapping = reverse_item_mapping
        self.model = None

    def build_regression_model(self):
        user_input = Input(shape=(1,), name='User_Input')
        user_embedding = Embedding(input_dim=self.num_users, output_dim=EMBEDDING_SIZE, name='User_Embedding')(user_input)
        user_vec = Flatten(name='User_Flatten')(user_embedding)
        item_input = Input(shape=(1,), name='Item_Input')
        item_embedding = Embedding(input_dim=self.num_items, output_dim=EMBEDDING_SIZE, name='Item_Embedding')(item_input)
        item_vec = Flatten(name='Item_Flatten')(item_embedding)
        concat = Concatenate(name='Concatenate')([user_vec, item_vec])
        x = Dense(128, activation='relu')(concat)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = Dense(32, activation='relu')(x)
        output = Dense(1, activation='linear', name='Rating_Prediction')(x)
        self.model = Model(inputs=[user_input, item_input], outputs=output)
        optimizer = Adam(learning_rate=NN_LEARNING_RATE)
        self.model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae', 'RootMeanSquaredError'])
        print('🧠 NeuralCF Regression Model Compiled Successfully.')
        self.model.summary()

    def train(self, train_df, val_df=None):
        if self.model is None:
            self.build_regression_model()
        print('🚀 Training Neural Recommender...')
        X_train = [train_df['user_idx'].values, train_df['item_idx'].values]
        y_train = train_df['rating'].values
        callbacks = [EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True), ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-05)]
        if val_df is not None:
            X_val = [val_df['user_idx'].values, val_df['item_idx'].values]
            y_val = val_df['rating'].values
            history = self.model.fit(x=X_train, y=y_train, validation_data=(X_val, y_val), epochs=NN_EPOCHS, batch_size=NN_BATCH_SIZE, callbacks=callbacks, verbose=1)
        else:
            history = self.model.fit(x=X_train, y=y_train, validation_split=0.2, epochs=NN_EPOCHS, batch_size=NN_BATCH_SIZE, callbacks=callbacks, verbose=1)
        print('✅ NeuralCF Training Complete.')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history.history['loss'], label='Train MSE')
        if 'val_loss' in history.history:
            ax.plot(history.history['val_loss'], label='Val MSE')
        ax.set_title('NeuralCF Training History')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Mean Squared Error')
        ax.legend()
        fig.savefig(os.path.join(ARTIFACTS_DIR, 'neuralcf_training.png'))
        plt.close(fig)
        self.model.save(os.path.join(ARTIFACTS_DIR, 'neuralcf_model.h5'))
        return history

    def recommend_for_user(self, user_idx, seen_items, top_n=5):
        if self.model is None:
            print('⚠️ Model not trained.')
            return pd.DataFrame()
        all_items = np.arange(self.num_items)
        candidate_items = np.setdiff1d(all_items, seen_items)
        if len(candidate_items) == 0:
            return pd.DataFrame()
        user_array = np.array([user_idx] * len(candidate_items))
        predictions = self.model.predict([user_array, candidate_items], batch_size=512, verbose=0).flatten()
        top_indices = np.argsort(predictions)[::-1][:top_n]
        top_item_indices = candidate_items[top_indices]
        top_scores = predictions[top_indices]
        rec_ids = [self.reverse_item_mapping[idx] for idx in top_item_indices]
        recs = self.course_df[self.course_df['COURSE_ID'].isin(rec_ids)].copy()
        recs['Score'] = recs['COURSE_ID'].map(dict(zip(rec_ids, top_scores)))
        return recs.sort_values('Score', ascending=False)[['COURSE_ID', 'TITLE', 'Score']]
if __name__ == '__main__':
    from data_pipeline import DataPipeline
    pipe = DataPipeline()
    course_df, ratings_df = pipe.load_data()
    train_df, test_df, u_map, i_map = pipe.prepare_data()
    num_u = len(u_map)
    num_i = len(i_map)
    reverse_i_map = {v: k for k, v in i_map.items()}
    recommender = NeuralRecommender(num_u, num_i, course_df, reverse_i_map)
    recommender.train(train_df, test_df)
    sample_user_id = u_map[0]
    sample_user_idx = 0
    seen = train_df[train_df['user_idx'] == sample_user_idx]['item_idx'].values
    print(f'\n--- Deep Learning Recommendations for {sample_user_id} ---')
    print(recommender.recommend_for_user(sample_user_idx, seen, top_n=5))