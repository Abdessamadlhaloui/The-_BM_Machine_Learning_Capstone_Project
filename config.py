import os
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, 'artifacts')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
for d in [DATA_DIR, ARTIFACTS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)
COURSE_URL = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-ML321EN-SkillsNetwork/labs/datasets/course_genre.csv'
RATINGS_URL = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMSkillsNetwork-ML0321EN-Coursera/labs/v2/module_3/ratings.csv'
RANDOM_STATE = 42
TEST_SIZE = 0.2
KNN_NEIGHBORS = 15
NMF_COMPONENTS = 16
EMBEDDING_SIZE = 16
NN_EPOCHS = 20
NN_BATCH_SIZE = 64
NN_LEARNING_RATE = 0.001