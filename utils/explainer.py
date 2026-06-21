import numpy as np

def explain_prediction(text, preprocess_func, vectorizer, model):
    """
    Computes mathematical local attribution (SHAP-like) for the prediction.
    Supports:
    1. Logistic Regression (sklearn) via coef_ * tfidf
    2. Naive Bayes (PurePythonNaiveBayes) via log-odds contribution
    3. Other models (Random Forest) via TF-IDF weight * feature importance fallback
    """
    # Check if this is the Pure-Python fallback Naive Bayes model
    # PurePythonNaiveBayes has self.feature_log_probs_ but not coef_
    is_fallback_nb = hasattr(model, 'feature_log_probs_') and not hasattr(model, 'coef_')
    
    if is_fallback_nb:
        cleaned_text = preprocess_func(text)
        # Vectorizer transform returns list of dicts in fallback mode
        transformed_list = vectorizer.transform([cleaned_text])
        if not transformed_list:
            return {
                "base_value": 0.0,
                "prediction_value": 0.0,
                "probability_real": 0.5,
                "real_contributors": [],
                "fake_contributors": [],
                "all_contributions": {}
            }
        transformed = transformed_list[0]
        
        explanation = model.explain(transformed)
        
        # Sort contributions
        sorted_contrib = sorted(explanation.items(), key=lambda x: x[1])
        fake_contributors = []
        real_contributors = []
        
        for word, val in sorted_contrib:
            if val < 0:
                fake_contributors.append({
                    "word": word,
                    "weight": round(val, 4),
                    "tfidf": round(transformed.get(word, 0.0), 4)
                })
            elif val > 0:
                real_contributors.append({
                    "word": word,
                    "weight": round(val, 4),
                    "tfidf": round(transformed.get(word, 0.0), 4)
                })
                
        real_contributors = sorted(real_contributors, key=lambda x: x["weight"], reverse=True)
        
        # Get probability
        probs = model.predict_proba([transformed])[0]
        prob_real = float(probs[1])
        
        return {
            "base_value": 0.0,
            "prediction_value": 0.0,
            "probability_real": round(prob_real, 4),
            "real_contributors": real_contributors[:15],
            "fake_contributors": fake_contributors[:15],
            "all_contributions": {w: round(v, 4) for w, v in explanation.items()}
        }

    # Standard scikit-learn models
    cleaned_text = preprocess_func(text)
    tfidf_matrix = vectorizer.transform([cleaned_text])
    
    feature_names = vectorizer.get_feature_names_out()
    coo = tfidf_matrix.tocoo()
    
    word_weights = {}
    
    has_coef = hasattr(model, 'coef_') and model.coef_ is not None
    has_intercept = hasattr(model, 'intercept_') and model.intercept_ is not None
    
    base_value = float(model.intercept_[0]) if (has_coef and has_intercept) else 0.0
    
    # Compute contributions
    for col, val in zip(coo.col, coo.data):
        word = feature_names[col]
        tfidf_val = float(val)
        
        if has_coef:
            # Logistic Regression attribution: w_i * x_i
            coef = float(model.coef_[0][col])
            contribution = coef * tfidf_val
        else:
            # Fallback for Random Forest / Tree models
            if hasattr(model, 'feature_importances_'):
                importance = float(model.feature_importances_[col])
            else:
                importance = 1.0
            contribution = tfidf_val * importance
            
        word_weights[word] = {
            "tfidf": tfidf_val,
            "contribution": contribution
        }
        
    # Sort contributions
    sorted_contrib = sorted(word_weights.items(), key=lambda x: x[1]["contribution"])
    
    # Negative contributions (Fake News drivers)
    fake_contributors = []
    # Positive contributions (Real News drivers)
    real_contributors = []
    
    for word, weights in sorted_contrib:
        contrib = weights["contribution"]
        if contrib < 0:
            fake_contributors.append({
                "word": word,
                "weight": round(contrib, 4),
                "tfidf": round(weights["tfidf"], 4)
            })
        elif contrib > 0:
            real_contributors.append({
                "word": word,
                "weight": round(contrib, 4),
                "tfidf": round(weights["tfidf"], 4)
            })
            
    real_contributors = sorted(real_contributors, key=lambda x: x["weight"], reverse=True)
    
    sum_contributions = sum(w["contribution"] for w in word_weights.values())
    raw_prediction = base_value + sum_contributions
    
    # Calculate probability of Real
    if has_coef:
        # Sigmoid function
        prob_real = 1.0 / (1.0 + np.exp(-raw_prediction))
    else:
        try:
            prob_real = float(model.predict_proba(tfidf_matrix)[0][1])
        except Exception:
            prob_real = 0.5
            
    return {
        "base_value": round(base_value, 4),
        "prediction_value": round(raw_prediction, 4),
        "probability_real": round(prob_real, 4),
        "real_contributors": real_contributors[:15],
        "fake_contributors": fake_contributors[:15],
        "all_contributions": {w: round(weights["contribution"], 4) for w, weights in word_weights.items()}
    }
