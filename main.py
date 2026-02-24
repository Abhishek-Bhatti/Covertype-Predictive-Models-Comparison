import time
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# Import our modular components
from preprocessing import load_and_split_data, get_preprocessor, get_memory_usage
from models import get_model_pipeline_list

def run_experiment():
    # 1. Setup Data
    print(f"[{get_memory_usage():.1f} MB] Initializing Data...")
    X_train, X_test, y_train, y_test = load_and_split_data()
    preprocessor = get_preprocessor()
    
    # 2. Get Models
    models_to_test = get_model_pipeline_list()
    results = []

    print("\n" + "="*85)
    print(f"{'Model':<15} | {'Train(s)':<10} | {'Inf(µs)':<12} | {'RAM(MB)':<10} | {'Acc':<8}")
    print("-" * 85)

    # 3. Execution Loop
    for name, model in models_to_test:
        # Build the specific pipeline for this model
        if not isinstance(model, Pipeline):
            clf_pipeline = Pipeline([('prep', preprocessor), ('model', model)])
        else:
            # If it's already a pipeline (like RBF Sampler), prepend preprocessor
            clf_pipeline = Pipeline([('prep', preprocessor)] + list(model.steps))
        
        # Training
        start_train = time.perf_counter()
        clf_pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - start_train
        mem_used = get_memory_usage()
        
        # Inference
        start_inf = time.perf_counter()
        y_pred = clf_pipeline.predict(X_test)
        total_inf_time = time.perf_counter() - start_inf
        inf_time_per_sample = (total_inf_time / len(X_test)) * 1e6
        
        # Scoring
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        
        results.append({
            "Model": name,
            "Train Time (s)": round(train_time, 2),
            "Inf Time (µs)": round(inf_time_per_sample, 2),
            "Peak RAM (MB)": round(mem_used, 1),
            "Accuracy": round(acc, 4),
            "F1-Macro": round(f1, 4)
        })
        
        print(f"{name:<15} | {train_time:<10.2f} | {inf_time_per_sample:<12.2f} | {mem_used:<10.1f} | {acc:<8.4f}")

    # 4. Save and Return
    df_comparison = pd.DataFrame(results)
    df_comparison.to_csv("model_comparison_results.csv", index=False)
    print("\nResults saved to model_comparison_results.csv")
    return df_comparison

if __name__ == "__main__":
    run_experiment()