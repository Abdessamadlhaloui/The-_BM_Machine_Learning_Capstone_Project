# 🎓 SkillMatch AI: Multi-Modal Online Course Recommendation Engine

> **The IBM Machine Learning Capstone Project**
>
> A production-grade recommender system mimicking the architecture of top-tier platforms (Netflix, Coursera). This engine ingests course metadata and user ratings, then applies 4 distinct recommendation paradigms: Content-Based, Memory-Based Collaborative Filtering (KNN), Latent Factor Models (NMF), and Deep Neural Networks (NeuralCF).

---

## 🏗 Architecture

```
SkillMatch_AI/
│
├── config.py                  # Hyperparameters and Cloud data URLs
├── data_pipeline.py           # Ingestion, Train/Test split, Sparse tracking, EDA
├── content_engine.py          # Bag-of-Words Cosine Similarity, User Profile Match
├── collaborative_filters.py   # Item-KNN CF and NMF Latent Factor Extraction
├── neural_recommender.py      # Keras MLP with Concatenated Embeddings
├── evaluation.py              # Tournament framework (RMSE, MAE validation)
├── main.py                    # Master orchestrator script
├── app.py                     # Interactive Streamlit Model Dashboard
│
└── artifacts/                 # Generated models and plots
    ├── course_wordcloud.png
    ├── top_enrolled_courses.png
    ├── neuralcf_training.png
    └── model_leaderboard.csv
```

## 🚀 Quick Start

```bash
# Provide python environment with requirements
pip install -r requirements.txt

# Run the complete pipeline (ETL -> Train 4 Models -> Benchmark)
python main.py

# Launch the interactive Recommender Dashboard
streamlit run app.py
```

## 🧠 The Four Engines

This project doesn't rely just on a generic "Dot Product" or a pre-built lib. It builds the engines simultaneously to benchmark their strengths:

1. **Content-Based Filtering**: Transforms Course genres into a Bag-of-Words similarity matrix. Generates user "DNA" by tracking the semantic clusters they consistently rate highly. Handles the **Cold Start Item** problem.
2. **Item-KNN Collaborative Filtering**: The classic Amazon algorithm. "Users who like X also learned Y." Measured using Cosine Distance on a sparse User-Item Matrix.
3. **Latent Factors (NMF)**: Non-Negative Matrix Factorization deconstructs the sparse matrix into two dense matrices (`W` and `H`), discovering hidden thematic components linking seemingly unrelated courses mathematically.
4. **Deep Learning (NeuralCF)**: A feed-forward Keras neural network that learns dense, 16-dimensional `Embeddings` for Users and Items, concatenates them, and feeds them into a fully connected Multi-Layer Perceptron (MLP) with BatchNormalization and Dropout — capturing non-linear interaction geometries that matrix multiplication misses.

## 📊 Evaluation Metrics
- Models are graded on **Root Mean Squared Error (RMSE)** and **Mean Absolute Error (MAE)** against unseen test-split ratings.
- The pipeline tracks NeuralCF training convergence via `ReduceLROnPlateau` and `EarlyStopping`.
