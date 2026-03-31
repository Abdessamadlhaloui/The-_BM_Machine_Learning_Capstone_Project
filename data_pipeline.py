import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS
from sklearn.model_selection import train_test_split
from config import COURSE_URL, RATINGS_URL, DATA_DIR, ARTIFACTS_DIR, RANDOM_STATE, TEST_SIZE

class DataPipeline:

    def __init__(self):
        self.course_df = None
        self.ratings_df = None

    def load_data(self):
        print('📥 Fetching data from IBM Cloud...')
        course_cache = os.path.join(DATA_DIR, 'course_genre.csv')
        rating_cache = os.path.join(DATA_DIR, 'ratings.csv')
        if os.path.exists(course_cache):
            self.course_df = pd.read_csv(course_cache)
        else:
            self.course_df = pd.read_csv(COURSE_URL)
            self.course_df.to_csv(course_cache, index=False)
        if os.path.exists(rating_cache):
            self.ratings_df = pd.read_csv(rating_cache)
        else:
            self.ratings_df = pd.read_csv(RATINGS_URL)
            self.ratings_df.to_csv(rating_cache, index=False)
        print(f'✅ Loaded {len(self.course_df)} courses and {len(self.ratings_df)} ratings.')
        return (self.course_df, self.ratings_df)

    def perform_eda(self):
        print('📊 Performing Exploratory Data Analysis...')
        titles = ' '.join((title for title in self.course_df['TITLE'].astype(str)))
        stopwords = set(STOPWORDS)
        stopwords.update(['getting started', 'using', 'enabling', 'template', 'university', 'end', 'introduction', 'basic'])
        wordcloud = WordCloud(stopwords=stopwords, background_color='white', width=800, height=400).generate(titles)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title('Most Common Keywords in Course Titles (IBM Skills Network)')
        plt.tight_layout()
        fig.savefig(os.path.join(ARTIFACTS_DIR, 'course_wordcloud.png'))
        plt.close(fig)
        item_counts = self.ratings_df.groupby('item').size().reset_index(name='Ratings')
        top_courses = item_counts.sort_values(by='Ratings', ascending=False).head(20)
        top_courses = pd.merge(top_courses, self.course_df[['COURSE_ID', 'TITLE']], how='left', left_on='item', right_on='COURSE_ID')
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.barplot(x='Ratings', y='TITLE', data=top_courses, palette='viridis', ax=ax)
        ax.set_title('Top 20 Most Enrolled Courses')
        ax.set_xlabel('Total Enrollments/Ratings')
        ax.set_ylabel('')
        plt.tight_layout()
        fig.savefig(os.path.join(ARTIFACTS_DIR, 'top_enrolled_courses.png'))
        plt.close(fig)
        num_users = self.ratings_df['user'].nunique()
        num_items = self.course_df['COURSE_ID'].nunique()
        num_ratings = len(self.ratings_df)
        sparsity = 1.0 - num_ratings / (num_users * num_items)
        print(f'   Users: {num_users} | Courses: {num_items}')
        print(f'   Matrix Sparsity: {sparsity:.2%}')
        print('✅ EDA complete. Visualizations saved to artifacts/')

    def prepare_data(self):
        print(f'✂️ Splitting data into train/test (Test Size = {TEST_SIZE})...')
        self.ratings_df['user_idx'] = self.ratings_df['user'].astype('category').cat.codes.values
        self.ratings_df['item_idx'] = self.ratings_df['item'].astype('category').cat.codes.values
        user_mapping = dict(enumerate(self.ratings_df['user'].astype('category').cat.categories))
        item_mapping = dict(enumerate(self.ratings_df['item'].astype('category').cat.categories))
        train_df, test_df = train_test_split(self.ratings_df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        print(f'✅ Train: {len(train_df)} | Test: {len(test_df)}')
        return (train_df, test_df, user_mapping, item_mapping)
if __name__ == '__main__':
    pipeline = DataPipeline()
    pipeline.load_data()
    pipeline.perform_eda()
    train, test, u_map, i_map = pipeline.prepare_data()