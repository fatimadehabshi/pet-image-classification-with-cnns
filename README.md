# Face Clustering Using Deep Features

This project implements **unsupervised clustering of face images** using **deep feature embeddings** extracted from pre-trained convolutional neural networks.  
The goal is to group similar faces without any labels by leveraging high-level semantic representations learned by deep models.

---

## Project Overview

Traditional image clustering struggles with raw pixel data.  
To solve this, this project uses **deep CNN embeddings** as the feature space and applies classical clustering methods to discover natural group structures.

The pipeline includes:

1. **Preprocessing**  
   - Image resizing, normalization  
   - Feature extraction with pre-trained CNNs (e.g., VGG16, ResNet-based features)

2. **Deep Feature Extraction**  
   - Using penultimate-layer activations as embeddings  
   - Dimensionality reduction with **PCA** and **t-SNE** for visualization

3. **Clustering Algorithms**  
   Implemented and compared:
   - **K-Means**
   - **DBSCAN**
   - **Agglomerative Clustering**
   - **Mean Shift**

4. **Evaluation**  
   - Cluster quality assessment using:
     - Rand Index
     - Silhouette Score
   - Visual cluster inspection

---

## Key Concepts

- **Deep Feature Representation**  
  High-level features from CNNs significantly improve clustering quality.

- **Unsupervised Learning**  
  No labels were used; only similarity in embedding space determines grouping.

- **Dimensionality Reduction**  
  PCA/t-SNE used to visualize separability of clusters.

---

## Technologies Used

- Python  
- NumPy, Pandas  
- Scikit-learn  
- Matplotlib / Seaborn  
- TensorFlow / Keras (for pre-trained CNN feature extraction)
