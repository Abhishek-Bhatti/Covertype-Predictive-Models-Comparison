from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

def get_model_pipeline_list():
    """Returns a list of tuples containing (ModelName, Estimator/Pipeline)."""
    
    models = [
        ("LDA", LinearDiscriminantAnalysis()),
        ("QDA", QuadraticDiscriminantAnalysis()),
        ("Softmax", LogisticRegression(multi_class='multinomial', max_iter=500, n_jobs=-1)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, n_jobs=-1, verbose=1)),
        ("ReLU NN", MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=20, verbose=True)),
        ("XGBoost", XGBClassifier(n_estimators=100, n_jobs=-1, tree_method='hist', verbosity=1)),
        ("RBF Sampler", Pipeline([
            ("sampler", RBFSampler(gamma=0.1, n_components=500)),
            ("svc", LinearSVC(dual=False))
        ]))
    ]
    return models