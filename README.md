# Covertype Dataset: Comparison of Models

The following models are tested here to predict categorical classes on the UCI Covertype dataset:
1. Linear Discriminant Analysis
2. Quadratic Discriminant Analysis
3. Softmax Regression
4. Random Forests
5. ReLU-Activated Neural Network
6. XGBoost
7. RBF Sampler - Nystrom's Method
---
## Performance Results

| Model | Train Time (s) | Inf Time (µs) | Peak RAM (MB) | Accuracy | F1-Macro |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LDA** | 2.90 | 1.02 | 823.7 | 0.6792 | 0.5074 |
| **QDA** | 2.08 | 5.54 | 850.6 | 0.0883 | 0.1287 |
| **Softmax** | 41.59 | 0.72 | 890.5 | 0.7236 | 0.5300 |
| **RandomForest** | 45.73 | 11.94 | 2352.3 | **0.9541** | **0.9245** |
| **ReLU NN** | 82.70 | 2.05 | 2374.8 | 0.8837 | 0.8261 |
| **XGBoost** | 22.38 | 8.90 | 2499.5 | 0.8682 | 0.8518 |
| **RBF Sampler** | 489.52 | 14.22 | 2519.8 | 0.7701 | 0.6762 |

---
**Observations**

1. **RBF Sampler vs. Softmax Regression**

These models worked similarly since they both tried fitting a straight line (hyperplane) onto the data.

* **RBF Sampler** -> F1-Macro Score: 0.67 -> Linear SVC Kernel onto Feature Mappings to mimic activity of RBF-Kernel
* **Softmax** -> F1-Macro Score: 0.53 -> Multi-class implementation of Logistic Regression

This proves that projecting the data into higher dimensions helps the model to predict complex patterns better.

2. **Linear vs. Quadratic Discriminant Analysis**
* **Linear DA** -> F1-Macro Score: 0.5
* **Quadratic DA** -> F1-Macro Score: 0.12

Quadratic DA severely underperforms since it forces the creation of a covariance matrix for each class, while Linear DA keeps one covariance matrix for all columns. When QDA encounters a class that doesn't have enough instances to fill in all the cells of its covariance matrix, the matrix becomes **singular**, which leads to nonsensical predictions when it tries to invert its matrix. As can be seen here, QDA's accuracy (0.08) is worse than simply guessing (P(Correct Guess) = 0.14)

3. **XGBoost vs Random Forest**

* **XGBoost** -> F1-Macro Score: 0.85
* **Random Forest** -> F1-Macro Score: 0.92

While XGBoost is considered to be a great model for the classification of tabular data, it loses out to Random Forests since it has not been set up (tuned) to predict in full capacity. The `max_depth` for XGBoost is set to =6 by default, while Random Forests can go as deep as 30 levels (1000s of nodes). They are also "turn-key", in that not much tuning is required for them. Alongside this, the fact that Random Forest forces the trees within it to only predict on random selections of features helps it focus on relations that other models would not have focussed on.

---
**Final Conclusion**

While Random Forest achieved the highest predictive power (F1=0.92), the ReLU Neural Network emerged as the most "production-ready" model, offering a strong balance between high accuracy (0.88) and extremely low inference latency (2.05 $\mu s$).
